//! Multi-step rollout for physics prediction evaluation

use crate::PhysicsTrainer;
use anyhow::Result;
use burn::tensor::{Device, Tensor};
use polars::prelude::*;
use std::path::Path;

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
}

impl std::fmt::Display for RolloutMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "Rollout Metrics ({} steps):", self.num_steps)?;
        writeln!(f, "  Samples: {}", self.num_samples)?;
        writeln!(f, "  Final Position RMSE: {:.6} m", self.final_position_rmse)?;
        writeln!(f, "  Final Velocity RMSE: {:.6} m/s", self.final_velocity_rmse)?;
        
        // Show drift progression (first, middle, last)
        if self.num_steps >= 3 {
            let mid = self.num_steps / 2;
            writeln!(f, "\n  Position Drift:")?;
            writeln!(f, "    Step 1:   {:.6} m", self.position_rmse_per_step[0])?;
            writeln!(f, "    Step {}:  {:.6} m", mid, self.position_rmse_per_step[mid - 1])?;
            writeln!(f, "    Step {}:  {:.6} m", self.num_steps, self.position_rmse_per_step[self.num_steps - 1])?;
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
) -> Result<(Tensor<3>, RolloutMetrics)> {
    let device = initial_state.device();
    let batch_size = initial_state.shape().dims::<2>()[0];
    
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
        
        let new_pos = pos + delta_pos;
        let new_vel = vel + delta_vel;
        
        // Reconstruct full state [batch, 13]
        current_state = Tensor::cat(vec![new_pos.clone(), new_vel.clone(), static_features], 1);
        
        // Store prediction
        predicted_states.push(current_state.clone());
        
        // Compute metrics for this step
        // Ground truth state at this step: [batch, 13]
        let gt_state = ground_truth_states.clone().slice([0..batch_size, step..step+1, 0..13]);
        // Reshape from [batch, 1, 13] to [batch, 13]
        let gt_state = gt_state.reshape([batch_size, 13]);
        
        let gt_pos = gt_state.clone().slice([0..batch_size, 0..3]);
        let gt_vel = gt_state.clone().slice([0..batch_size, 3..6]);
        
        // Position RMSE
        let pos_error = (new_pos.clone() - gt_pos).powf_scalar(2.0).mean();
        let pos_rmse = pos_error.into_scalar::<f32>().sqrt();
        position_rmse_per_step.push(pos_rmse);
        
        // Velocity RMSE
        let vel_error = (new_vel.clone() - gt_vel).powf_scalar(2.0).mean();
        let vel_rmse = vel_error.into_scalar::<f32>().sqrt();
        velocity_rmse_per_step.push(vel_rmse);
    }
    
    // Stack predictions into [batch, num_steps, 13]
    // Each state is [batch, 13], we need [batch, num_steps, 13]
    let mut stacked_data = Vec::new();
    for state in predicted_states {
        let data = state.to_data().try_to_vec::<f32>()
            .map_err(|e| anyhow::anyhow!("Tensor to vec failed: {:?}", e))?;
        stacked_data.push(data);
    }
    
    // Flatten to [batch * num_steps * 13]
    let flat_data: Vec<f32> = stacked_data.into_iter().flatten().collect();
    let predicted_trajectory = Tensor::<1>::from_floats(flat_data.as_slice(), &device)
        .reshape([batch_size, num_steps, 13]);
    
    let metrics = RolloutMetrics {
        num_steps,
        position_rmse_per_step: position_rmse_per_step.clone(),
        velocity_rmse_per_step: velocity_rmse_per_step.clone(),
        final_position_rmse: *position_rmse_per_step.last().unwrap(),
        final_velocity_rmse: *velocity_rmse_per_step.last().unwrap(),
        num_samples: batch_size,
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
    // Load full dataset
    let df = ParquetReader::new(std::fs::File::open(parquet_path.as_ref())?)
        .finish()
        .map_err(|e| anyhow::anyhow!("Polars read error: {}", e))?;
    
    // Sort by sim_id and frame_num
    let df = df
        .sort(
            ["sim_id", "frame_num"],
            SortMultipleOptions::default(),
        )
        .map_err(|e| anyhow::anyhow!("Sort error: {}", e))?;
    
    // Feature columns (all except sim_id, frame_num, and delta_*)
    let all_cols: Vec<String> = df.columns().iter().map(|c| c.name().to_string()).collect();
    let feature_cols: Vec<String> = all_cols
        .iter()
        .filter(|c| !c.starts_with("delta_") && *c != "sim_id" && *c != "frame_num")
        .cloned()
        .collect();
    
    if feature_cols.len() != 13 {
        anyhow::bail!(
            "Expected 13 feature columns, found {}: {:?}",
            feature_cols.len(),
            feature_cols
        );
    }
    
    // Group by sim_id and collect sequences
    let sim_ids = df
        .column("sim_id")
        .map_err(|e| anyhow::anyhow!("sim_id column error: {}", e))?
        .unique()
        .map_err(|e| anyhow::anyhow!("unique error: {}", e))?;
    
    let num_sims = sim_ids.len();
    
    let mut initial_states = Vec::new();
    let mut trajectories = Vec::new();
    let mut actual_lengths = Vec::new();
    
    // Iterate over each simulation
    for sim_idx in 0..num_sims {
        let sim_id_val = sim_ids.get(sim_idx)
            .map_err(|e| anyhow::anyhow!("Get sim_id error: {}", e))?;
        
        // Filter for this simulation
        let sim_id_str = sim_id_val.get_str()
            .ok_or_else(|| anyhow::anyhow!("sim_id is not a string"))?;
        
        let sim_id_col = df
            .column("sim_id")
            .map_err(|e| anyhow::anyhow!("sim_id column error: {}", e))?;
        
        let mask = sim_id_col
            .str()
            .map_err(|e| anyhow::anyhow!("str cast error: {}", e))?
            .equal(sim_id_str);
        
        let seq_df = df
            .filter(&mask)
            .map_err(|e| anyhow::anyhow!("Filter error: {}", e))?;
        
        let seq_len = seq_df.height();
        
        // Skip sequences shorter than rollout length + 1 (need initial + steps)
        if seq_len < max_rollout_length + 1 {
            continue;
        }
        
        // Extract features (skip sim_id and frame_num)
        let features = seq_df
            .select(feature_cols.clone())
            .map_err(|e| anyhow::anyhow!("Feature select error for {}: {}", feature_cols[0], e))?;
        
        // Convert to f32 vectors
        let mut state_vecs = Vec::new();
        for row_idx in 0..seq_len.min(max_rollout_length + 1) {
            let mut row_data = Vec::with_capacity(13);
            for col_name in &feature_cols {
                let col = features
                    .column(col_name)
                    .map_err(|e| anyhow::anyhow!("Column access error: {}", e))?;
                let val = col.get(row_idx)
                    .map_err(|e| anyhow::anyhow!("Value access error: {}", e))?;
                let f_val = val.try_extract::<f64>()
                    .map_err(|e| anyhow::anyhow!("Extract error: {}", e))? as f32;
                row_data.push(f_val);
            }
            state_vecs.push(row_data);
        }
        
        // Initial state (frame 0)
        initial_states.push(state_vecs[0].clone());
        
        // Trajectory (frames 1..max_rollout_length+1)
        let traj: Vec<Vec<f32>> = state_vecs[1..].to_vec();
        trajectories.push(traj);
        actual_lengths.push(seq_len.min(max_rollout_length));
    }
    
    if initial_states.is_empty() {
        anyhow::bail!("No sequences found with length >= {}", max_rollout_length + 1);
    }
    
    // Convert to tensors
    let num_sequences = initial_states.len();
    
    // Flatten initial states: Vec<Vec<f32>> -> Vec<f32>
    let flat_initial: Vec<f32> = initial_states.into_iter().flatten().collect();
    
    // Initial states: [num_sequences, 13]
    let initial_tensor = Tensor::<1>::from_floats(flat_initial.as_slice(), device)
        .reshape([num_sequences, 13]);
    
    // Flatten trajectories: Vec<Vec<Vec<f32>>> -> Vec<f32>
    let flat_traj: Vec<f32> = trajectories.into_iter()
        .flat_map(|traj| traj.into_iter().flatten())
        .collect();
    
    // Trajectories: [num_sequences, max_rollout_length, 13]
    let traj_tensor = Tensor::<1>::from_floats(flat_traj.as_slice(), device)
        .reshape([num_sequences, max_rollout_length, 13]);
    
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
    
    #[test]
    fn test_rollout_metrics_display() {
        let metrics = RolloutMetrics {
            num_steps: 10,
            position_rmse_per_step: vec![0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10],
            velocity_rmse_per_step: vec![0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10],
            final_position_rmse: 0.10,
            final_velocity_rmse: 0.10,
            num_samples: 100,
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
        
        let result = autoregressive_rollout(&trainer, initial_state, ground_truth, num_steps);
        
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
}
