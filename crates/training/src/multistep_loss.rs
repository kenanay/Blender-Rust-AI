//! Multi-step loss for training on rollouts

use burn::tensor::{Device, Tensor};

/// Compute multi-step prediction loss
///
/// Trains model to predict multiple steps ahead using its own predictions.
/// This forces the model to learn error correction and reduces drift.
///
/// # Arguments
/// - `model_forward`: Closure that performs forward pass
/// - `initial_state`: Starting state [batch, 13]
/// - `target_sequence`: Ground truth sequence [batch, num_steps, 13]
/// - `num_steps`: Number of rollout steps
/// - `position_scale`: Denormalization scale for position
/// - `velocity_scale`: Denormalization scale for velocity
///
/// # Returns
/// - Combined loss across all rollout steps
pub fn multistep_rollout_loss<F>(
    model_forward: F,
    initial_state: Tensor<2>,
    target_sequence: Tensor<3>,
    num_steps: usize,
    position_scale: f32,
    velocity_scale: f32,
) -> Tensor<1>
where
    F: Fn(Tensor<2>) -> Tensor<2>,
{
    let device = initial_state.device();
    let batch_size = initial_state.shape().dims::<2>()[0];
    
    let position_scale_tensor = Tensor::<2>::from_floats([[position_scale]], &device);
    let velocity_scale_tensor = Tensor::<2>::from_floats([[velocity_scale]], &device);
    
    let mut current_state = initial_state.clone();
    let mut step_losses = Vec::with_capacity(num_steps);
    
    // Autoregressive rollout with loss at each step
    for step in 0..num_steps {
        // Predict delta
        let delta = model_forward(current_state.clone());
        
        // Apply delta to get next state (normalized space)
        let pos = current_state.clone().slice([0..batch_size, 0..3]);
        let vel = current_state.clone().slice([0..batch_size, 3..6]);
        let static_features = current_state.clone().slice([0..batch_size, 6..13]);
        
        let delta_pos = delta.clone().slice([0..batch_size, 0..3]);
        let delta_vel = delta.clone().slice([0..batch_size, 3..6]);
        
        // Convert deltas to normalized space
        let new_pos = pos + delta_pos / position_scale_tensor.clone();
        let new_vel = vel + delta_vel / velocity_scale_tensor.clone();
        
        // Update state
        current_state = Tensor::cat(vec![new_pos.clone(), new_vel.clone(), static_features], 1);
        
        // Get ground truth for this step
        let target_state = target_sequence
            .clone()
            .slice([0..batch_size, step..step + 1, 0..13])
            .reshape([batch_size, 13]);
        
        let target_pos = target_state.clone().slice([0..batch_size, 0..3]);
        let target_vel = target_state.clone().slice([0..batch_size, 3..6]);
        
        // Compute MSE loss for this step (in physical units)
        let pos_error = ((new_pos - target_pos) * position_scale_tensor.clone())
            .powf_scalar(2.0)
            .mean();
        let vel_error = ((new_vel - target_vel) * velocity_scale_tensor.clone())
            .powf_scalar(2.0)
            .mean();
        
        let step_loss = pos_error + vel_error;
        step_losses.push(step_loss);
    }
    
    // Average loss across all steps
    let total_loss = step_losses.into_iter().reduce(|a, b| a + b).unwrap();
    total_loss / (num_steps as f64)
}

/// Weighted multi-step loss
///
/// Gives more weight to later steps to emphasize drift reduction
///
/// # Arguments
/// - Same as multistep_rollout_loss
/// - `weights`: Weight for each step [num_steps]
///
/// # Returns
/// - Weighted loss across all rollout steps
pub fn weighted_multistep_loss<F>(
    model_forward: F,
    initial_state: Tensor<2>,
    target_sequence: Tensor<3>,
    num_steps: usize,
    position_scale: f32,
    velocity_scale: f32,
    weights: Vec<f32>,
) -> Tensor<1>
where
    F: Fn(Tensor<2>) -> Tensor<2>,
{
    assert_eq!(weights.len(), num_steps, "Weights length must match num_steps");
    
    let device = initial_state.device();
    let batch_size = initial_state.shape().dims::<2>()[0];
    
    let position_scale_tensor = Tensor::<2>::from_floats([[position_scale]], &device);
    let velocity_scale_tensor = Tensor::<2>::from_floats([[velocity_scale]], &device);
    
    let mut current_state = initial_state.clone();
    let mut weighted_losses = Vec::with_capacity(num_steps);
    
    // Autoregressive rollout with weighted loss at each step
    for step in 0..num_steps {
        // Predict delta
        let delta = model_forward(current_state.clone());
        
        // Apply delta to get next state
        let pos = current_state.clone().slice([0..batch_size, 0..3]);
        let vel = current_state.clone().slice([0..batch_size, 3..6]);
        let static_features = current_state.clone().slice([0..batch_size, 6..13]);
        
        let delta_pos = delta.clone().slice([0..batch_size, 0..3]);
        let delta_vel = delta.clone().slice([0..batch_size, 3..6]);
        
        let new_pos = pos + delta_pos / position_scale_tensor.clone();
        let new_vel = vel + delta_vel / velocity_scale_tensor.clone();
        
        current_state = Tensor::cat(vec![new_pos.clone(), new_vel.clone(), static_features], 1);
        
        // Get ground truth
        let target_state = target_sequence
            .clone()
            .slice([0..batch_size, step..step + 1, 0..13])
            .reshape([batch_size, 13]);
        
        let target_pos = target_state.clone().slice([0..batch_size, 0..3]);
        let target_vel = target_state.clone().slice([0..batch_size, 3..6]);
        
        // Compute loss
        let pos_error = ((new_pos - target_pos) * position_scale_tensor.clone())
            .powf_scalar(2.0)
            .mean();
        let vel_error = ((new_vel - target_vel) * velocity_scale_tensor.clone())
            .powf_scalar(2.0)
            .mean();
        
        let step_loss = pos_error + vel_error;
        
        // Apply weight
        let weight_scalar = weights[step] as f64;
        let weighted_loss = step_loss * weight_scalar;
        weighted_losses.push(weighted_loss);
    }
    
    // Sum weighted losses
    let total_loss = weighted_losses.into_iter().reduce(|a, b| a + b).unwrap();
    total_loss / weights.iter().map(|w| *w as f64).sum::<f64>()
}

/// Create linearly increasing weights for multi-step loss
///
/// Later steps get more weight to emphasize drift reduction
///
/// # Example
/// ```
/// use training::linear_weights;
/// let weights = linear_weights(5);
/// assert_eq!(weights, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
/// ```
pub fn linear_weights(num_steps: usize) -> Vec<f32> {
    (1..=num_steps).map(|i| i as f32).collect()
}

/// Create exponentially increasing weights
///
/// # Example
/// ```
/// use training::exponential_weights;
/// let weights = exponential_weights(3, 2.0);
/// assert_eq!(weights, vec![1.0, 2.0, 4.0]);
/// ```
pub fn exponential_weights(num_steps: usize, base: f32) -> Vec<f32> {
    (0..num_steps).map(|i| base.powi(i as i32)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_linear_weights() {
        let weights = linear_weights(5);
        assert_eq!(weights, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn test_exponential_weights() {
        let weights = exponential_weights(3, 2.0);
        assert_eq!(weights, vec![1.0, 2.0, 4.0]);
    }

    #[test]
    fn test_weights_length() {
        assert_eq!(linear_weights(10).len(), 10);
        assert_eq!(exponential_weights(7, 1.5).len(), 7);
    }
}
