//! Multi-step rollout for physics prediction evaluation

use crate::PhysicsTrainer;
use anyhow::Result;
use burn::tensor::{Device, Tensor};
use dataset::{NormalizationStats, MODEL_INPUT_FEATURES};
use polars::prelude::*;
use std::collections::BTreeSet;
use std::path::Path;

/// Physical standard deviations needed to apply raw deltas to normalized state.
#[derive(Debug, Clone, Copy)]
pub struct RolloutScales {
    pub position: [f32; 3],
    pub velocity: [f32; 3],
}

impl RolloutScales {
    pub fn from_normalization_stats(stats: &NormalizationStats) -> Result<Self> {
        fn scales(stats: &NormalizationStats, names: [&str; 3]) -> Result<[f32; 3]> {
            let mut values = [0.0; 3];
            for (index, name) in names.into_iter().enumerate() {
                let (_, std) = stats
                    .get_stat(name)
                    .ok_or_else(|| anyhow::anyhow!("Missing normalization stat: {name}"))?;
                if !std.is_finite() || std <= 0.0 {
                    anyhow::bail!("Invalid normalization std for {name}: {std}");
                }
                values[index] = std as f32;
            }
            Ok(values)
        }

        Ok(Self {
            position: scales(stats, ["pos_x", "pos_y", "pos_z"])?,
            velocity: scales(stats, ["vel_x", "vel_y", "vel_z"])?,
        })
    }

    pub fn unit() -> Self {
        Self {
            position: [1.0; 3],
            velocity: [1.0; 3],
        }
    }
}

/// Identity and temporal boundaries of one rollout evaluation window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RolloutWindow {
    pub simulation_id: String,
    pub object_id: String,
    pub start_frame: i64,
    pub end_frame: i64,
}

/// Descriptive statistics for per-window errors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistributionSummary {
    pub count: usize,
    pub mean: f32,
    pub median: f32,
    pub std_dev: f32,
    pub p90: f32,
    pub p95: f32,
    pub max: f32,
}

impl DistributionSummary {
    pub fn from_values(values: &[f32]) -> Result<Self> {
        if values.is_empty() {
            anyhow::bail!("Cannot summarize an empty distribution");
        }
        if values.iter().any(|value| !value.is_finite()) {
            anyhow::bail!("Cannot summarize non-finite rollout errors");
        }

        let mut sorted = values.to_vec();
        sorted.sort_by(f32::total_cmp);
        let count = sorted.len();
        let mean = sorted.iter().sum::<f32>() / count as f32;
        let variance = sorted
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f32>()
            / count as f32;

        Ok(Self {
            count,
            mean,
            median: percentile(&sorted, 0.5),
            std_dev: variance.sqrt(),
            p90: percentile(&sorted, 0.9),
            p95: percentile(&sorted, 0.95),
            max: *sorted.last().expect("distribution is non-empty"),
        })
    }
}

fn percentile(sorted: &[f32], fraction: f32) -> f32 {
    let position = (sorted.len() - 1) as f32 * fraction;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    if lower == upper {
        sorted[lower]
    } else {
        let weight = position - lower as f32;
        sorted[lower] * (1.0 - weight) + sorted[upper] * weight
    }
}

/// Rollout metrics tracking error accumulation over time
#[derive(Debug, Clone)]
pub struct RolloutMetrics {
    /// Number of timesteps in rollout
    pub num_steps: usize,
    /// Position RMSE at each timestep [num_steps]
    pub position_rmse_per_step: Vec<f32>,
    /// Velocity RMSE at each timestep [num_steps]
    pub velocity_rmse_per_step: Vec<f32>,
    /// Final position RMSE (at last timestep)
    pub final_position_rmse: f32,
    /// Final velocity RMSE (at last timestep)
    pub final_velocity_rmse: f32,
    /// Number of samples evaluated
    pub num_samples: usize,
    /// Final-step position RMSE for every rollout window.
    pub final_position_rmse_per_window: Vec<f32>,
    /// Final-step velocity RMSE for every rollout window.
    pub final_velocity_rmse_per_window: Vec<f32>,
}

impl RolloutMetrics {
    pub fn position_distribution(&self) -> Result<DistributionSummary> {
        DistributionSummary::from_values(&self.final_position_rmse_per_window)
    }

    pub fn velocity_distribution(&self) -> Result<DistributionSummary> {
        DistributionSummary::from_values(&self.final_velocity_rmse_per_window)
    }
}

impl std::fmt::Display for RolloutMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "Rollout Metrics ({} steps):", self.num_steps)?;
        writeln!(f, "  Samples: {}", self.num_samples)?;
        writeln!(
            f,
            "  Final Position RMSE: {:.6} m",
            self.final_position_rmse
        )?;
        writeln!(
            f,
            "  Final Velocity RMSE: {:.6} m/s",
            self.final_velocity_rmse
        )?;

        if let Ok(summary) = self.position_distribution() {
            writeln!(f, "  Window Position RMSE Distribution:")?;
            writeln!(f, "    Mean / Median: {:.6} / {:.6} m", summary.mean, summary.median)?;
            writeln!(f, "    P90 / P95:     {:.6} / {:.6} m", summary.p90, summary.p95)?;
            writeln!(f, "    Max:           {:.6} m", summary.max)?;
        }

        // Show drift progression (first, middle, last)
        if self.num_steps >= 3 {
            let mid = self.num_steps / 2;
            writeln!(f, "\n  Position Drift:")?;
            writeln!(f, "    Step 1:   {:.6} m", self.position_rmse_per_step[0])?;
            writeln!(
                f,
                "    Step {}:  {:.6} m",
                mid,
                self.position_rmse_per_step[mid - 1]
            )?;
            writeln!(
                f,
                "    Step {}:  {:.6} m",
                self.num_steps,
                self.position_rmse_per_step[self.num_steps - 1]
            )?;
        }

        Ok(())
    }
}

/// Perform autoregressive rollout prediction
///
/// # Arguments
/// - `trainer`: Trained physics model
/// - `initial_state`: Initial state [batch, 13] (x, y, z, vx, vy, vz, mass, ...)
/// - `ground_truth_states`: Ground truth trajectory [batch, num_steps, 13]
/// - `num_steps`: Number of steps to predict
///
/// # Returns
/// - Predicted trajectory [batch, num_steps, 13]
/// - Rollout metrics
pub fn autoregressive_rollout(
    trainer: &PhysicsTrainer,
    initial_state: Tensor<2>,
    ground_truth_states: Tensor<3>,
    num_steps: usize,
    scales: RolloutScales,
) -> Result<(Tensor<3>, RolloutMetrics)> {
    if num_steps == 0 {
        anyhow::bail!("Rollout length must be greater than zero");
    }

    let device = initial_state.device();
    let batch_size = initial_state.shape().dims::<2>()[0];
    let ground_truth_shape = ground_truth_states.shape().dims::<3>();
    if ground_truth_shape[0] != batch_size || ground_truth_shape[1] < num_steps {
        anyhow::bail!(
            "Ground truth shape {:?} is incompatible with batch {} and {} steps",
            ground_truth_shape,
            batch_size,
            num_steps
        );
    }

    let position_scale = Tensor::<2>::from_floats([scales.position], &device);
    let velocity_scale = Tensor::<2>::from_floats([scales.velocity], &device);

    // Initialize trajectory storage [batch, num_steps, 13]
    let mut predicted_states = Vec::with_capacity(num_steps);
    let mut current_state = initial_state.clone();

    // Metrics accumulation
    let mut position_rmse_per_step = Vec::with_capacity(num_steps);
    let mut velocity_rmse_per_step = Vec::with_capacity(num_steps);

    // Rollout loop
    for step in 0..num_steps {
        // Predict delta (residual)
        let delta = trainer.predict(current_state.clone());

        // Apply delta to get next state
        // delta: [batch, 6] (delta_x, delta_y, delta_z, delta_vx, delta_vy, delta_vz)
        // Update position and velocity
        let pos = current_state.clone().slice([0..batch_size, 0..3]);
        let vel = current_state.clone().slice([0..batch_size, 3..6]);
        let static_features = current_state.clone().slice([0..batch_size, 6..13]);

        let delta_pos = delta.clone().slice([0..batch_size, 0..3]);
        let delta_vel = delta.clone().slice([0..batch_size, 3..6]);

        // Inputs are normalized but targets/deltas are in physical units.
        // Convert raw deltas to normalized deltas before updating state.
        let new_pos = pos + delta_pos / position_scale.clone();
        let new_vel = vel + delta_vel / velocity_scale.clone();

        // Reconstruct full state [batch, 13]
        current_state = Tensor::cat(vec![new_pos.clone(), new_vel.clone(), static_features], 1);

        // Store prediction
        predicted_states.push(current_state.clone());

        // Compute metrics for this step
        // Ground truth state at this step: [batch, 13]
        let gt_state = ground_truth_states
            .clone()
            .slice([0..batch_size, step..step + 1, 0..13]);
        // Reshape from [batch, 1, 13] to [batch, 13]
        let gt_state = gt_state.reshape([batch_size, 13]);

        let gt_pos = gt_state.clone().slice([0..batch_size, 0..3]);
        let gt_vel = gt_state.clone().slice([0..batch_size, 3..6]);

        // Position RMSE
        let pos_error = ((new_pos.clone() - gt_pos) * position_scale.clone())
            .powf_scalar(2.0)
            .mean();
        let pos_rmse = pos_error.into_scalar::<f32>().sqrt();
        position_rmse_per_step.push(pos_rmse);

        // Velocity RMSE
        let vel_error = ((new_vel.clone() - gt_vel) * velocity_scale.clone())
            .powf_scalar(2.0)
            .mean();
        let vel_rmse = vel_error.into_scalar::<f32>().sqrt();
        velocity_rmse_per_step.push(vel_rmse);
    }

    // Insert the time dimension between batch and feature dimensions.
    let predicted_trajectory = Tensor::stack::<3>(predicted_states, 1);

    let metrics = RolloutMetrics {
        num_steps,
        position_rmse_per_step: position_rmse_per_step.clone(),
        velocity_rmse_per_step: velocity_rmse_per_step.clone(),
        final_position_rmse: *position_rmse_per_step.last().unwrap(),
        final_velocity_rmse: *velocity_rmse_per_step.last().unwrap(),
        num_samples: batch_size,
        final_position_rmse_per_window: vec![*position_rmse_per_step.last().unwrap()],
        final_velocity_rmse_per_window: vec![*velocity_rmse_per_step.last().unwrap()],
    };

    Ok((predicted_trajectory, metrics))
}

/// Load sequential data for rollout evaluation
///
/// Loads consecutive frames from a simulation for rollout testing
///
/// # Arguments
/// - `parquet_path`: Path to parquet file with sequential data
/// - `device`: Device to load tensors on
/// - `max_rollout_length`: Maximum rollout length to support
///
/// # Returns
/// - Initial states [num_sequences, 13]
/// - Ground truth trajectories [num_sequences, max_rollout_length, 13]
/// - Actual lengths per sequence (some may be shorter)
pub fn load_rollout_data(
    parquet_path: impl AsRef<Path>,
    device: &Device,
    max_rollout_length: usize,
) -> Result<(Tensor<2>, Tensor<3>, Vec<usize>)> {
    if max_rollout_length == 0 {
        anyhow::bail!("Rollout length must be greater than zero");
    }

    // Load full dataset
    let df = ParquetReader::new(std::fs::File::open(parquet_path.as_ref())?)
        .finish()
        .map_err(|e| anyhow::anyhow!("Polars read error: {}", e))?;

    // Sort every independent object trajectory in temporal order.
    let df = df
        .sort(
            ["sim_id", "object_id", "frame_num"],
            SortMultipleOptions::default(),
        )
        .map_err(|e| anyhow::anyhow!("Sort error: {}", e))?;

    for required in ["sim_id", "object_id", "frame_num"] {
        df.column(required)
            .map_err(|e| anyhow::anyhow!("Required rollout column '{required}' missing: {e}"))?;
    }

    // The model input contract is explicit; Parquet column order is irrelevant.
    for feature in MODEL_INPUT_FEATURES {
        df.column(feature).map_err(|error| {
            anyhow::anyhow!("Required model feature '{feature}' missing: {error}")
        })?;
    }

    // Group by (simulation, object) so multiple objects never share a rollout.
    let sim_ids = df.column("sim_id")?.str()?;
    let object_ids = df.column("object_id")?.str()?;
    let mut sequence_keys = BTreeSet::new();
    for row_idx in 0..df.height() {
        let sim_id = sim_ids
            .get(row_idx)
            .ok_or_else(|| anyhow::anyhow!("Null sim_id at row {row_idx}"))?;
        let object_id = object_ids
            .get(row_idx)
            .ok_or_else(|| anyhow::anyhow!("Null object_id at row {row_idx}"))?;
        sequence_keys.insert((sim_id.to_owned(), object_id.to_owned()));
    }

    let mut initial_states = Vec::new();
    let mut trajectories = Vec::new();
    let mut actual_lengths = Vec::new();

    // Iterate over each simulation/object sequence.
    for (sim_id, object_id) in sequence_keys {
        let mask = df.column("sim_id")?.str()?.equal(sim_id.as_str())
            & df.column("object_id")?.str()?.equal(object_id.as_str());

        let seq_df = df
            .filter(&mask)
            .map_err(|e| anyhow::anyhow!("Filter error: {}", e))?;

        let features = seq_df.select(MODEL_INPUT_FEATURES).map_err(|e| {
            anyhow::anyhow!("Feature select error for sequence {sim_id}/{object_id}: {e}")
        })?;
        let frame_series = seq_df.column("frame_num")?.cast(&DataType::Int64)?;
        let frame_values = frame_series.i64()?;
        let frames = (0..seq_df.height())
            .map(|row| {
                frame_values.get(row).ok_or_else(|| {
                    anyhow::anyhow!("Null frame_num for {sim_id}/{object_id} at row {row}")
                })
            })
            .collect::<Result<Vec<_>>>()?;

        // A frame gap starts a new sequence. Never evaluate a synthetic jump as
        // though it were one physical time step.
        let mut segment_start = 0;
        for segment_end in 1..=frames.len() {
            let boundary =
                segment_end == frames.len() || frames[segment_end] != frames[segment_end - 1] + 1;
            if !boundary {
                continue;
            }

            let segment_len = segment_end - segment_start;
            if segment_len > max_rollout_length {
                let mut state_vecs = Vec::with_capacity(max_rollout_length + 1);
                for row_idx in segment_start..segment_start + max_rollout_length + 1 {
                    let mut row_data = Vec::with_capacity(MODEL_INPUT_FEATURES.len());
                    for col_name in MODEL_INPUT_FEATURES {
                        let value = features
                            .column(col_name)?
                            .get(row_idx)?
                            .try_extract::<f64>()
                            .map_err(|error| {
                                anyhow::anyhow!(
                                    "Invalid feature {col_name} for {sim_id}/{object_id} at row {row_idx}: {error}"
                                )
                            })?;
                        if !value.is_finite() {
                            anyhow::bail!(
                                "Non-finite feature {col_name} for {sim_id}/{object_id} at row {row_idx}"
                            );
                        }
                        row_data.push(value as f32);
                    }
                    state_vecs.push(row_data);
                }

                initial_states.push(state_vecs[0].clone());
                trajectories.push(state_vecs[1..].to_vec());
                actual_lengths.push(max_rollout_length);
            }
            segment_start = segment_end;
        }
    }

    if initial_states.is_empty() {
        anyhow::bail!(
            "No sequences found with length >= {}",
            max_rollout_length + 1
        );
    }

    // Convert to tensors
    let num_sequences = initial_states.len();

    // Flatten initial states: Vec<Vec<f32>> -> Vec<f32>
    let flat_initial: Vec<f32> = initial_states.into_iter().flatten().collect();

    // Initial states: [num_sequences, 13]
    let initial_tensor =
        Tensor::<1>::from_floats(flat_initial.as_slice(), device).reshape([num_sequences, 13]);

    // Flatten trajectories: Vec<Vec<Vec<f32>>> -> Vec<f32>
    let flat_traj: Vec<f32> = trajectories
        .into_iter()
        .flat_map(|traj| traj.into_iter().flatten())
        .collect();

    // Trajectories: [num_sequences, max_rollout_length, 13]
    let traj_tensor = Tensor::<1>::from_floats(flat_traj.as_slice(), device).reshape([
        num_sequences,
        max_rollout_length,
        13,
    ]);

    Ok((initial_tensor, traj_tensor, actual_lengths))
}

/// Save rollout metrics to CSV
pub fn save_rollout_metrics_to_csv(
    metrics: &RolloutMetrics,
    _rollout_length: usize,
    output_path: impl AsRef<Path>,
) -> Result<()> {
    // Create per-step DataFrame
    let steps: Vec<i64> = (1..=metrics.num_steps as i64).collect();

    let df = df! {
        "step" => steps,
        "position_rmse" => metrics.position_rmse_per_step.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        "velocity_rmse" => metrics.velocity_rmse_per_step.iter().map(|&v| v as f64).collect::<Vec<_>>(),
    }
    .map_err(|e| anyhow::anyhow!("DataFrame creation error: {}", e))?;

    let mut file = std::fs::File::create(output_path.as_ref())
        .map_err(|e| anyhow::anyhow!("File creation error: {}", e))?;

    CsvWriter::new(&mut file)
        .finish(&mut df.clone())
        .map_err(|e| anyhow::anyhow!("CSV write error: {}", e))?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TrainingConfig;
    use tempfile::tempdir;

    #[test]
    fn test_rollout_metrics_display() {
        let metrics = RolloutMetrics {
            num_steps: 10,
            position_rmse_per_step: vec![
                0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10,
            ],
            velocity_rmse_per_step: vec![
                0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10,
            ],
            final_position_rmse: 0.10,
            final_velocity_rmse: 0.10,
            num_samples: 100,
            final_position_rmse_per_window: vec![0.10, 0.12, 0.08],
            final_velocity_rmse_per_window: vec![0.10, 0.11, 0.09],
        };

        let display = format!("{}", metrics);
        assert!(display.contains("10 steps"));
        assert!(display.contains("100"));
    }

    #[test]
    fn test_autoregressive_rollout_shape() {
        let device = Device::default();
        let config = TrainingConfig::smoke_test();
        let trainer = PhysicsTrainer::new(config, device.clone());

        // Mock data
        let batch_size = 2;
        let num_steps = 5;

        let initial_state = Tensor::<2>::zeros([batch_size, 13], &device);
        let ground_truth = Tensor::<3>::zeros([batch_size, num_steps, 13], &device);

        let result = autoregressive_rollout(
            &trainer,
            initial_state,
            ground_truth,
            num_steps,
            RolloutScales::unit(),
        );

        assert!(result.is_ok());
        let (predicted_traj, metrics) = result.unwrap();

        // Check shape
        let shape = predicted_traj.shape().dims::<3>();
        assert_eq!(shape, [batch_size, num_steps, 13]);

        // Check metrics
        assert_eq!(metrics.num_steps, num_steps);
        assert_eq!(metrics.position_rmse_per_step.len(), num_steps);
        assert_eq!(metrics.num_samples, batch_size);
    }

    #[test]
    fn load_rollout_splits_frame_gaps_and_uses_contract_order() -> Result<()> {
        let directory = tempdir()?;
        let path = directory.path().join("rollout.parquet");
        let rows = 6;
        let mut dataframe = df! {
            "sim_id" => vec!["sim-a"; rows],
            "object_id" => vec!["object-a"; rows],
            "frame_num" => [0_i64, 1, 2, 5, 6, 7],
            // Intentionally put features in a different physical column order.
            "dt_s" => vec![13.0_f64; rows],
            "grav_z" => vec![12.0_f64; rows],
            "grav_y" => vec![11.0_f64; rows],
            "grav_x" => vec![10.0_f64; rows],
            "mass_kg" => vec![7.0_f64; rows],
            "vel_z" => vec![6.0_f64; rows],
            "vel_y" => vec![5.0_f64; rows],
            "vel_x" => vec![4.0_f64; rows],
            "pos_z" => vec![3.0_f64; rows],
            "pos_y" => vec![2.0_f64; rows],
            "pos_x" => vec![1.0_f64; rows],
            "restitution" => vec![9.0_f64; rows],
            "friction" => vec![8.0_f64; rows],
        }?;
        let file = std::fs::File::create(&path)?;
        ParquetWriter::new(file).finish(&mut dataframe)?;

        let device = Device::default();
        let (initial, trajectories, lengths) = load_rollout_data(&path, &device, 2)?;

        assert_eq!(initial.shape().dims::<2>(), [2, 13]);
        assert_eq!(trajectories.shape().dims::<3>(), [2, 2, 13]);
        assert_eq!(lengths, vec![2, 2]);
        let values = initial.to_data().try_to_vec::<f32>().expect("tensor data");
        assert_eq!(
            &values[..13],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0, 11.0, 12.0, 7.0, 8.0, 9.0, 13.0]
        );
        Ok(())
    }
}

/// Generic autoregressive rollout for any physics model
///
/// Same as autoregressive_rollout but works with PhysicsModel instead of PhysicsTrainer
pub fn autoregressive_rollout_generic(
    model: &crate::PhysicsModel,
    initial_state: Tensor<2>,
    ground_truth_states: Tensor<3>,
    num_steps: usize,
    scales: RolloutScales,
) -> Result<(Tensor<3>, RolloutMetrics)> {
    if num_steps == 0 {
        anyhow::bail!("Rollout length must be greater than zero");
    }

    let device = initial_state.device();
    let batch_size = initial_state.shape().dims::<2>()[0];
    let ground_truth_shape = ground_truth_states.shape().dims::<3>();
    if ground_truth_shape[0] != batch_size || ground_truth_shape[1] < num_steps {
        anyhow::bail!(
            "Ground truth shape {:?} is incompatible with batch {} and {} steps",
            ground_truth_shape,
            batch_size,
            num_steps
        );
    }

    let position_scale = Tensor::<2>::from_floats([scales.position], &device);
    let velocity_scale = Tensor::<2>::from_floats([scales.velocity], &device);

    // Initialize trajectory storage [batch, num_steps, 13]
    let mut predicted_states = Vec::with_capacity(num_steps);
    let mut current_state = initial_state.clone();

    // Metrics accumulation
    let mut position_rmse_per_step = Vec::with_capacity(num_steps);
    let mut velocity_rmse_per_step = Vec::with_capacity(num_steps);

    // Rollout loop
    for step in 0..num_steps {
        // Predict delta (residual) - use model.forward instead of trainer.predict
        let delta = model.forward(current_state.clone());

        // Apply delta to get next state
        // delta: [batch, 6] (delta_x, delta_y, delta_z, delta_vx, delta_vy, delta_vz)
        // Update position and velocity
        let pos = current_state.clone().slice([0..batch_size, 0..3]);
        let vel = current_state.clone().slice([0..batch_size, 3..6]);
        let static_features = current_state.clone().slice([0..batch_size, 6..13]);

        let delta_pos = delta.clone().slice([0..batch_size, 0..3]);
        let delta_vel = delta.clone().slice([0..batch_size, 3..6]);

        // Inputs are normalized but targets/deltas are in physical units.
        // Convert raw deltas to normalized deltas before updating state.
        let new_pos = pos + delta_pos / position_scale.clone();
        let new_vel = vel + delta_vel / velocity_scale.clone();

        // Reconstruct full state [batch, 13]
        current_state = Tensor::cat(vec![new_pos.clone(), new_vel.clone(), static_features], 1);

        // Store prediction
        predicted_states.push(current_state.clone());

        // Compute metrics for this step
        // Ground truth state at this step: [batch, 13]
        let gt_state = ground_truth_states
            .clone()
            .slice([0..batch_size, step..step + 1, 0..13]);
        // Reshape from [batch, 1, 13] to [batch, 13]
        let gt_state = gt_state.reshape([batch_size, 13]);

        let gt_pos = gt_state.clone().slice([0..batch_size, 0..3]);
        let gt_vel = gt_state.clone().slice([0..batch_size, 3..6]);

        // Position RMSE
        let pos_error = ((new_pos.clone() - gt_pos) * position_scale.clone())
            .powf_scalar(2.0)
            .mean();
        let pos_rmse = pos_error.into_scalar::<f32>().sqrt();
        position_rmse_per_step.push(pos_rmse);

        // Velocity RMSE
        let vel_error = ((new_vel.clone() - gt_vel) * velocity_scale.clone())
            .powf_scalar(2.0)
            .mean();
        let vel_rmse = vel_error.into_scalar::<f32>().sqrt();
        velocity_rmse_per_step.push(vel_rmse);
    }

    // Insert the time dimension between batch and feature dimensions.
    let predicted_trajectory = Tensor::stack::<3>(predicted_states, 1);

    let metrics = RolloutMetrics {
        num_steps,
        position_rmse_per_step: position_rmse_per_step.clone(),
        velocity_rmse_per_step: velocity_rmse_per_step.clone(),
        final_position_rmse: *position_rmse_per_step.last().unwrap(),
        final_velocity_rmse: *velocity_rmse_per_step.last().unwrap(),
        num_samples: batch_size,
        final_position_rmse_per_window: vec![*position_rmse_per_step.last().unwrap()],
        final_velocity_rmse_per_window: vec![*velocity_rmse_per_step.last().unwrap()],
    };

    Ok((predicted_trajectory, metrics))
}
