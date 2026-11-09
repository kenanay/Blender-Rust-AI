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
    pub position_mean: [f32; 3],
    pub position: [f32; 3],
    pub velocity_mean: [f32; 3],
    pub velocity: [f32; 3],
    pub feature_mean: [f32; 13],
    pub feature_std: [f32; 13],
}

impl RolloutScales {
    pub fn from_normalization_stats(stats: &NormalizationStats) -> Result<Self> {
        fn values(
            stats: &NormalizationStats,
            names: [&str; 3],
        ) -> Result<([f32; 3], [f32; 3])> {
            let mut means = [0.0; 3];
            let mut standard_deviations = [0.0; 3];
            for (index, name) in names.into_iter().enumerate() {
                let (mean, std) = stats
                    .get_stat(name)
                    .ok_or_else(|| anyhow::anyhow!("Missing normalization stat: {name}"))?;
                if !mean.is_finite() || !std.is_finite() || std <= 0.0 {
                    anyhow::bail!("Invalid normalization values for {name}: mean={mean}, std={std}");
                }
                means[index] = mean as f32;
                standard_deviations[index] = std as f32;
            }
            Ok((means, standard_deviations))
        }

        let (position_mean, position) = values(stats, ["pos_x", "pos_y", "pos_z"])?;
        let (velocity_mean, velocity) = values(stats, ["vel_x", "vel_y", "vel_z"])?;
        let mut feature_mean = [0.0_f32; 13];
        let mut feature_std = [0.0_f32; 13];
        for (index, name) in MODEL_INPUT_FEATURES.iter().enumerate() {
            let (mean, std) = stats
                .get_stat(name)
                .ok_or_else(|| anyhow::anyhow!("Missing normalization stat: {name}"))?;
            if !mean.is_finite() || !std.is_finite() || std <= 0.0 {
                anyhow::bail!("Invalid normalization values for {name}: mean={mean}, std={std}");
            }
            feature_mean[index] = mean as f32;
            feature_std[index] = std as f32;
        }

        Ok(Self {
            position_mean,
            position,
            velocity_mean,
            velocity,
            feature_mean,
            feature_std,
        })
    }

    pub fn unit() -> Self {
        Self {
            position_mean: [0.0; 3],
            position: [1.0; 3],
            velocity_mean: [0.0; 3],
            velocity: [1.0; 3],
            feature_mean: [0.0; 13],
            feature_std: [1.0; 13],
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
            writeln!(
                f,
                "    Mean / Median: {:.6} / {:.6} m",
                summary.mean, summary.median
            )?;
            writeln!(
                f,
                "    P90 / P95:     {:.6} / {:.6} m",
                summary.p90, summary.p95
            )?;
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
    let mut final_position_rmse_per_window = Vec::new();
    let mut final_velocity_rmse_per_window = Vec::new();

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
        let pos_squared = ((new_pos.clone() - gt_pos) * position_scale.clone()).powf_scalar(2.0);
        let pos_rmse = pos_squared.clone().mean().into_scalar::<f32>().sqrt();
        position_rmse_per_step.push(pos_rmse);

        // Velocity RMSE
        let vel_squared = ((new_vel.clone() - gt_vel) * velocity_scale.clone()).powf_scalar(2.0);
        let vel_rmse = vel_squared.clone().mean().into_scalar::<f32>().sqrt();
        velocity_rmse_per_step.push(vel_rmse);

        if step + 1 == num_steps {
            final_position_rmse_per_window = per_window_rmse(pos_squared)?;
            final_velocity_rmse_per_window = per_window_rmse(vel_squared)?;
        }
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
        final_position_rmse_per_window,
        final_velocity_rmse_per_window,
    };

    Ok((predicted_trajectory, metrics))
}

fn per_window_rmse(squared_errors: Tensor<2>) -> Result<Vec<f32>> {
    squared_errors
        .mean_dim(1)
        .sqrt()
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|error| anyhow::anyhow!("Failed to read per-window rollout errors: {error}"))
}

/// Load sequential data using every valid start frame (`stride = 1`).
pub fn load_rollout_data(
    parquet_path: impl AsRef<Path>,
    device: &Device,
    max_rollout_length: usize,
) -> Result<(Tensor<2>, Tensor<3>, Vec<usize>)> {
    let (initial, trajectories, windows) =
        load_rollout_windows(parquet_path, device, max_rollout_length)?;
    let lengths = vec![max_rollout_length; windows.len()];
    Ok((initial, trajectories, lengths))
}

/// Load sequential data for sliding-window rollout evaluation.
///
/// Frame gaps and object boundaries split trajectories. Every valid window
/// inside a continuous segment is returned according to `stride`.
///
/// # Arguments
/// - `parquet_path`: Path to parquet file with sequential data
/// - `device`: Device to load tensors on
/// - `max_rollout_length`: Number of future steps in each window
/// - `stride`: Distance between consecutive start frames
///
/// # Returns
/// - Initial states [num_sequences, 13]
/// - Ground truth trajectories [num_sequences, max_rollout_length, 13]
/// - Metadata for each window
pub fn load_rollout_windows(
    parquet_path: impl AsRef<Path>,
    device: &Device,
    max_rollout_length: usize,
) -> Result<(Tensor<2>, Tensor<3>, Vec<RolloutWindow>)> {
    load_rollout_windows_with_stride(parquet_path, device, max_rollout_length, 1)
}

pub fn load_rollout_windows_with_stride(
    parquet_path: impl AsRef<Path>,
    device: &Device,
    max_rollout_length: usize,
    stride: usize,
) -> Result<(Tensor<2>, Tensor<3>, Vec<RolloutWindow>)> {
    if max_rollout_length == 0 {
        anyhow::bail!("Rollout length must be greater than zero");
    }
    if stride == 0 {
        anyhow::bail!("Rollout window stride must be greater than zero");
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
    let mut windows = Vec::new();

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
                let final_window_start = segment_end - max_rollout_length - 1;
                for window_start in (segment_start..=final_window_start).step_by(stride) {
                    let mut state_vecs = Vec::with_capacity(max_rollout_length + 1);
                    for row_idx in window_start..window_start + max_rollout_length + 1 {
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
                    windows.push(RolloutWindow {
                        simulation_id: sim_id.clone(),
                        object_id: object_id.clone(),
                        start_frame: frames[window_start],
                        end_frame: frames[window_start + max_rollout_length],
                    });
                }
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

    Ok((initial_tensor, traj_tensor, windows))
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

/// Save one final-step error row for every sliding rollout window.
pub fn save_rollout_window_metrics_to_csv(
    metrics: &RolloutMetrics,
    windows: &[RolloutWindow],
    output_path: impl AsRef<Path>,
) -> Result<()> {
    if windows.len() != metrics.final_position_rmse_per_window.len()
        || windows.len() != metrics.final_velocity_rmse_per_window.len()
    {
        anyhow::bail!(
            "Rollout metadata/error mismatch: {} windows, {} position errors, {} velocity errors",
            windows.len(),
            metrics.final_position_rmse_per_window.len(),
            metrics.final_velocity_rmse_per_window.len()
        );
    }

    let mut dataframe = df! {
        "simulation_id" => windows.iter().map(|window| window.simulation_id.clone()).collect::<Vec<_>>(),
        "object_id" => windows.iter().map(|window| window.object_id.clone()).collect::<Vec<_>>(),
        "start_frame" => windows.iter().map(|window| window.start_frame).collect::<Vec<_>>(),
        "end_frame" => windows.iter().map(|window| window.end_frame).collect::<Vec<_>>(),
        "rollout_steps" => vec![metrics.num_steps as i64; windows.len()],
        "final_position_rmse" => metrics.final_position_rmse_per_window.iter().map(|value| *value as f64).collect::<Vec<_>>(),
        "final_velocity_rmse" => metrics.final_velocity_rmse_per_window.iter().map(|value| *value as f64).collect::<Vec<_>>(),
    }?;
    let mut file = std::fs::File::create(output_path.as_ref())?;
    CsvWriter::new(&mut file).finish(&mut dataframe)?;
    Ok(())
}

/// Save aggregate final-step distributions and coverage for one rollout length.
pub fn save_rollout_summary_to_csv(
    metrics: &RolloutMetrics,
    windows: &[RolloutWindow],
    stride: usize,
    output_path: impl AsRef<Path>,
) -> Result<()> {
    let position = metrics.position_distribution()?;
    let velocity = metrics.velocity_distribution()?;
    let simulation_count = windows
        .iter()
        .map(|window| window.simulation_id.as_str())
        .collect::<BTreeSet<_>>()
        .len();
    let object_count = windows
        .iter()
        .map(|window| (window.simulation_id.as_str(), window.object_id.as_str()))
        .collect::<BTreeSet<_>>()
        .len();

    let summaries = [position, velocity];
    let mut dataframe = df! {
        "metric" => ["position_rmse", "velocity_rmse"],
        "rollout_steps" => [metrics.num_steps as i64; 2],
        "stride" => [stride as i64; 2],
        "window_count" => [windows.len() as i64; 2],
        "simulation_count" => [simulation_count as i64; 2],
        "object_trajectory_count" => [object_count as i64; 2],
        "global_rmse" => [metrics.final_position_rmse as f64, metrics.final_velocity_rmse as f64],
        "mean" => summaries.map(|summary| summary.mean as f64),
        "median" => summaries.map(|summary| summary.median as f64),
        "std_dev" => summaries.map(|summary| summary.std_dev as f64),
        "p90" => summaries.map(|summary| summary.p90 as f64),
        "p95" => summaries.map(|summary| summary.p95 as f64),
        "max" => summaries.map(|summary| summary.max as f64),
    }?;
    let mut file = std::fs::File::create(output_path.as_ref())?;
    CsvWriter::new(&mut file).finish(&mut dataframe)?;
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
        assert_eq!(metrics.final_position_rmse_per_window.len(), batch_size);
        assert_eq!(metrics.final_velocity_rmse_per_window.len(), batch_size);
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

    #[test]
    fn load_rollout_uses_all_sliding_windows_and_stride() -> Result<()> {
        let directory = tempdir()?;
        let path = directory.path().join("sliding.parquet");
        let rows = 6;
        let mut columns = vec![
            Column::new("sim_id".into(), vec!["sim-a"; rows]),
            Column::new("object_id".into(), vec!["object-a"; rows]),
            Column::new("frame_num".into(), [10_i64, 11, 12, 13, 14, 15]),
        ];
        for (index, feature) in MODEL_INPUT_FEATURES.iter().enumerate() {
            columns.push(Column::new((*feature).into(), vec![index as f64; rows]));
        }
        let mut dataframe = DataFrame::new(rows, columns)?;
        ParquetWriter::new(std::fs::File::create(&path)?).finish(&mut dataframe)?;

        let device = Device::default();
        let (_, _, stride_one) = load_rollout_windows_with_stride(&path, &device, 2, 1)?;
        let (_, _, stride_two) = load_rollout_windows_with_stride(&path, &device, 2, 2)?;

        assert_eq!(stride_one.len(), 4);
        assert_eq!(
            stride_one
                .iter()
                .map(|window| window.start_frame)
                .collect::<Vec<_>>(),
            vec![10, 11, 12, 13]
        );
        assert_eq!(stride_two.len(), 2);
        assert_eq!(stride_two[1].start_frame, 12);
        assert_eq!(stride_two[1].end_frame, 14);
        Ok(())
    }

    #[test]
    fn distribution_summary_reports_percentiles() -> Result<()> {
        let summary = DistributionSummary::from_values(&[1.0, 2.0, 3.0, 4.0, 5.0])?;
        assert_eq!(summary.count, 5);
        assert_eq!(summary.mean, 3.0);
        assert_eq!(summary.median, 3.0);
        assert!((summary.p90 - 4.6).abs() < 1e-6);
        assert!((summary.p95 - 4.8).abs() < 1e-6);
        assert_eq!(summary.max, 5.0);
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
    let mut final_position_rmse_per_window = Vec::new();
    let mut final_velocity_rmse_per_window = Vec::new();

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
        let pos_squared = ((new_pos.clone() - gt_pos) * position_scale.clone()).powf_scalar(2.0);
        let pos_rmse = pos_squared.clone().mean().into_scalar::<f32>().sqrt();
        position_rmse_per_step.push(pos_rmse);

        // Velocity RMSE
        let vel_squared = ((new_vel.clone() - gt_vel) * velocity_scale.clone()).powf_scalar(2.0);
        let vel_rmse = vel_squared.clone().mean().into_scalar::<f32>().sqrt();
        velocity_rmse_per_step.push(vel_rmse);

        if step + 1 == num_steps {
            final_position_rmse_per_window = per_window_rmse(pos_squared)?;
            final_velocity_rmse_per_window = per_window_rmse(vel_squared)?;
        }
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
        final_position_rmse_per_window,
        final_velocity_rmse_per_window,
    };

    Ok((predicted_trajectory, metrics))
}

/// Autoregressive rollout with a ground-contact constraint applied in physical space.
///
/// Unlike the legacy scalar helper, this function uses the complete per-feature
/// normalization means and standard deviations. Each window keeps its own
/// friction, restitution, gravity, and time-step values.
pub fn autoregressive_rollout_generic_hybrid(
    model: &crate::PhysicsModel,
    initial_state: Tensor<2>,
    ground_truth_states: Tensor<3>,
    num_steps: usize,
    scales: RolloutScales,
    ground_level: f32,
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
    let mut predicted_states = Vec::with_capacity(num_steps);
    let mut current_state = initial_state;
    let mut position_rmse_per_step = Vec::with_capacity(num_steps);
    let mut velocity_rmse_per_step = Vec::with_capacity(num_steps);
    let mut final_position_rmse_per_window = Vec::new();
    let mut final_velocity_rmse_per_window = Vec::new();

    for step in 0..num_steps {
        let delta = model.forward(current_state.clone());
        let mut states = current_state
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|error| anyhow::anyhow!("Failed to read hybrid state tensor: {error}"))?;
        let deltas = delta
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|error| anyhow::anyhow!("Failed to read hybrid delta tensor: {error}"))?;

        for sample in 0..batch_size {
            let state_offset = sample * 13;
            let delta_offset = sample * 6;
            let physical = |feature: usize| {
                states[state_offset + feature] * scales.feature_std[feature]
                    + scales.feature_mean[feature]
            };
            let predicted_position = [
                physical(0) + deltas[delta_offset],
                physical(1) + deltas[delta_offset + 1],
                physical(2) + deltas[delta_offset + 2],
            ];
            let predicted_velocity = [
                physical(3) + deltas[delta_offset + 3],
                physical(4) + deltas[delta_offset + 4],
                physical(5) + deltas[delta_offset + 5],
            ];
            let params = crate::PhysicsParams {
                ground_level: ground_level as f64,
                restitution: physical(11).clamp(0.0, 1.0) as f64,
                friction: physical(10).max(0.0) as f64,
                gravity: [physical(6) as f64, physical(7) as f64, physical(8) as f64],
                dt: physical(12).max(f32::EPSILON) as f64,
            };
            let (position, velocity) = crate::apply_physics_constraints(
                predicted_position.map(f64::from),
                predicted_velocity.map(f64::from),
                &params,
            );
            for axis in 0..3 {
                states[state_offset + axis] =
                    (position[axis] as f32 - scales.feature_mean[axis])
                        / scales.feature_std[axis];
                states[state_offset + 3 + axis] =
                    (velocity[axis] as f32 - scales.feature_mean[3 + axis])
                        / scales.feature_std[3 + axis];
            }
        }

        current_state =
            Tensor::<1>::from_floats(states.as_slice(), &device).reshape([batch_size, 13]);
        predicted_states.push(current_state.clone());

        let ground_truth = ground_truth_states
            .clone()
            .slice([0..batch_size, step..step + 1, 0..13])
            .reshape([batch_size, 13]);
        let predicted_position = current_state.clone().slice([0..batch_size, 0..3]);
        let predicted_velocity = current_state.clone().slice([0..batch_size, 3..6]);
        let target_position = ground_truth.clone().slice([0..batch_size, 0..3]);
        let target_velocity = ground_truth.slice([0..batch_size, 3..6]);
        let position_squared =
            ((predicted_position - target_position) * position_scale.clone()).powf_scalar(2.0);
        let velocity_squared =
            ((predicted_velocity - target_velocity) * velocity_scale.clone()).powf_scalar(2.0);
        position_rmse_per_step.push(position_squared.clone().mean().into_scalar::<f32>().sqrt());
        velocity_rmse_per_step.push(velocity_squared.clone().mean().into_scalar::<f32>().sqrt());
        if step + 1 == num_steps {
            final_position_rmse_per_window = per_window_rmse(position_squared)?;
            final_velocity_rmse_per_window = per_window_rmse(velocity_squared)?;
        }
    }

    let predicted_trajectory = Tensor::stack::<3>(predicted_states, 1);
    let metrics = RolloutMetrics {
        num_steps,
        final_position_rmse: *position_rmse_per_step
            .last()
            .ok_or_else(|| anyhow::anyhow!("No position rollout metrics produced"))?,
        final_velocity_rmse: *velocity_rmse_per_step
            .last()
            .ok_or_else(|| anyhow::anyhow!("No velocity rollout metrics produced"))?,
        position_rmse_per_step,
        velocity_rmse_per_step,
        num_samples: batch_size,
        final_position_rmse_per_window,
        final_velocity_rmse_per_window,
    };
    Ok((predicted_trajectory, metrics))
}

/// Physics-compliance diagnostics for a predicted rollout.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhysicsComplianceMetrics {
    pub evaluated_states: usize,
    pub penetration_count: usize,
    pub max_penetration_depth_m: f32,
    pub energy_increase_windows: usize,
    pub mean_absolute_relative_energy_drift: f32,
    pub mean_signed_relative_energy_change: f32,
}

/// Evaluate ground penetration and initial-to-final mechanical-energy drift.
pub fn evaluate_physics_compliance(
    initial_states: Tensor<2>,
    predicted_trajectory: Tensor<3>,
    scales: RolloutScales,
    ground_level: f32,
) -> Result<PhysicsComplianceMetrics> {
    let initial_shape = initial_states.shape().dims::<2>();
    let trajectory_shape = predicted_trajectory.shape().dims::<3>();
    if initial_shape[0] != trajectory_shape[0]
        || initial_shape[1] != 13
        || trajectory_shape[2] != 13
        || trajectory_shape[1] == 0
    {
        anyhow::bail!(
            "Invalid compliance shapes: initial={initial_shape:?}, trajectory={trajectory_shape:?}"
        );
    }

    let initial = initial_states
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|error| anyhow::anyhow!("Failed to read initial states: {error}"))?;
    let trajectory = predicted_trajectory
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|error| anyhow::anyhow!("Failed to read predicted trajectory: {error}"))?;
    let batch_size = trajectory_shape[0];
    let steps = trajectory_shape[1];
    let physical = |normalized: f32, feature: usize| {
        normalized * scales.feature_std[feature] + scales.feature_mean[feature]
    };
    let energy = |state: &[f32]| {
        let velocity = [
            physical(state[3], 3),
            physical(state[4], 4),
            physical(state[5], 5),
        ];
        let gravity = [
            physical(state[6], 6),
            physical(state[7], 7),
            physical(state[8], 8),
        ];
        let mass = physical(state[9], 9).max(f32::EPSILON);
        let height = (physical(state[2], 2) - ground_level).max(0.0);
        let speed_squared = velocity.iter().map(|value| value * value).sum::<f32>();
        let gravity_magnitude = gravity.iter().map(|value| value * value).sum::<f32>().sqrt();
        0.5 * mass * speed_squared + mass * gravity_magnitude * height
    };

    let mut penetration_count = 0;
    let mut max_penetration_depth_m = 0.0_f32;
    let mut energy_increase_windows = 0;
    let mut absolute_energy_drift_sum = 0.0_f32;
    let mut signed_energy_change_sum = 0.0_f32;
    for sample in 0..batch_size {
        for step in 0..steps {
            let offset = (sample * steps + step) * 13;
            let z = physical(trajectory[offset + 2], 2);
            if z < ground_level {
                penetration_count += 1;
                max_penetration_depth_m = max_penetration_depth_m.max(ground_level - z);
            }
        }

        let initial_state = &initial[sample * 13..(sample + 1) * 13];
        let final_offset = (sample * steps + steps - 1) * 13;
        let final_state = &trajectory[final_offset..final_offset + 13];
        let initial_energy = energy(initial_state);
        let final_energy = energy(final_state);
        let denominator = initial_energy.abs().max(1e-6);
        let relative_change = (final_energy - initial_energy) / denominator;
        absolute_energy_drift_sum += relative_change.abs();
        signed_energy_change_sum += relative_change;
        if relative_change > 0.01 {
            energy_increase_windows += 1;
        }
    }

    Ok(PhysicsComplianceMetrics {
        evaluated_states: batch_size * steps,
        penetration_count,
        max_penetration_depth_m,
        energy_increase_windows,
        mean_absolute_relative_energy_drift: absolute_energy_drift_sum / batch_size as f32,
        mean_signed_relative_energy_change: signed_energy_change_sum / batch_size as f32,
    })
}
