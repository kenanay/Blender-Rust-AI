//! Multi-step loss for training on rollouts

use burn::tensor::{activation, Tensor};

/// Physical units per normalized unit along the three spatial axes.
pub struct AxisScales([f32; 3]);

/// Physics-informed regularization terms applied during multi-step rollout loss.
#[derive(Debug, Clone, Copy)]
pub struct PhysicsLossConfig {
    /// Weight on squared ground penetration depth: ReLU(ground_z - z_phys)^2
    pub penetration_weight: f32,
    /// Weight on spurious mechanical energy gain: ReLU(E_t - E_{t-1})^2
    pub energy_weight: f32,
    /// Ground plane height in meters (default 0.0)
    pub ground_z: f32,
    /// Gravity magnitude in m/s^2 (default 9.81)
    pub gravity_mag: f32,
    /// Position normalization mean [x, y, z]
    pub position_mean: [f32; 3],
    /// Velocity normalization mean [vx, vy, vz]
    pub velocity_mean: [f32; 3],
}

impl From<f32> for AxisScales {
    fn from(uniform: f32) -> Self {
        Self([uniform; 3])
    }
}

impl From<[f32; 3]> for AxisScales {
    fn from(axes: [f32; 3]) -> Self {
        Self(axes)
    }
}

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
    position_scale: impl Into<AxisScales>,
    velocity_scale: impl Into<AxisScales>,
) -> Tensor<1>
where
    F: Fn(Tensor<2>) -> Tensor<2>,
{
    weighted_multistep_loss(
        model_forward,
        initial_state,
        target_sequence,
        num_steps,
        position_scale,
        velocity_scale,
        vec![1.0; num_steps],
    )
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
    position_scale: impl Into<AxisScales>,
    velocity_scale: impl Into<AxisScales>,
    weights: Vec<f32>,
) -> Tensor<1>
where
    F: Fn(Tensor<2>) -> Tensor<2>,
{
    assert_eq!(
        weights.len(),
        num_steps,
        "Weights length must match num_steps"
    );

    let device = initial_state.device();
    let batch_size = initial_state.shape().dims::<2>()[0];

    let position_scale_tensor = Tensor::<2>::from_floats([position_scale.into().0], &device);
    let velocity_scale_tensor = Tensor::<2>::from_floats([velocity_scale.into().0], &device);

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

/// Physics-informed weighted multi-step rollout loss.
///
/// Combines trajectory MSE with differentiable physics penalties:
/// - Soft ground penetration penalty: `ReLU(ground_z - z_phys)^2`
/// - Soft energy-increase penalty: `ReLU(E_t - E_{t-1})^2` (allows dissipation on bounce)
pub fn physics_informed_multistep_loss<F>(
    model_forward: F,
    initial_state: Tensor<2>,
    target_sequence: Tensor<3>,
    num_steps: usize,
    position_scale: impl Into<AxisScales>,
    velocity_scale: impl Into<AxisScales>,
    weights: Vec<f32>,
    physics: PhysicsLossConfig,
) -> Tensor<1>
where
    F: Fn(Tensor<2>) -> Tensor<2>,
{
    assert_eq!(
        weights.len(),
        num_steps,
        "Weights length must match num_steps"
    );

    let device = initial_state.device();
    let batch_size = initial_state.shape().dims::<2>()[0];

    let pos_scales = position_scale.into().0;
    let vel_scales = velocity_scale.into().0;
    let position_scale_tensor = Tensor::<2>::from_floats([pos_scales], &device);
    let velocity_scale_tensor = Tensor::<2>::from_floats([vel_scales], &device);
    let position_mean_tensor = Tensor::<2>::from_floats([physics.position_mean], &device);
    let velocity_mean_tensor = Tensor::<2>::from_floats([physics.velocity_mean], &device);

    let compute_specific_energy = |pos_norm: &Tensor<2>, vel_norm: &Tensor<2>| -> Tensor<2> {
        let pos_phys = pos_norm.clone() * position_scale_tensor.clone() + position_mean_tensor.clone();
        let vel_phys = vel_norm.clone() * velocity_scale_tensor.clone() + velocity_mean_tensor.clone();
        let z_phys = pos_phys.slice([0..batch_size, 2..3]);
        let ke = vel_phys.powf_scalar(2.0).sum_dim(1) * 0.5;
        let pe = activation::relu(z_phys - physics.ground_z) * (physics.gravity_mag as f64);
        ke + pe
    };

    let init_pos = initial_state.clone().slice([0..batch_size, 0..3]);
    let init_vel = initial_state.clone().slice([0..batch_size, 3..6]);
    let mut prev_energy = compute_specific_energy(&init_pos, &init_vel);

    let mut current_state = initial_state.clone();
    let mut weighted_losses = Vec::with_capacity(num_steps);

    for step in 0..num_steps {
        let delta = model_forward(current_state.clone());

        let pos = current_state.clone().slice([0..batch_size, 0..3]);
        let vel = current_state.clone().slice([0..batch_size, 3..6]);
        let static_features = current_state.clone().slice([0..batch_size, 6..13]);

        let delta_pos = delta.clone().slice([0..batch_size, 0..3]);
        let delta_vel = delta.clone().slice([0..batch_size, 3..6]);

        let new_pos = pos + delta_pos / position_scale_tensor.clone();
        let new_vel = vel + delta_vel / velocity_scale_tensor.clone();

        current_state = Tensor::cat(vec![new_pos.clone(), new_vel.clone(), static_features], 1);

        let target_state = target_sequence
            .clone()
            .slice([0..batch_size, step..step + 1, 0..13])
            .reshape([batch_size, 13]);

        let target_pos = target_state.clone().slice([0..batch_size, 0..3]);
        let target_vel = target_state.clone().slice([0..batch_size, 3..6]);

        let pos_error = ((new_pos.clone() - target_pos) * position_scale_tensor.clone())
            .powf_scalar(2.0)
            .mean();
        let vel_error = ((new_vel.clone() - target_vel) * velocity_scale_tensor.clone())
            .powf_scalar(2.0)
            .mean();

        let mut step_loss = pos_error + vel_error;

        if physics.penetration_weight > 0.0 {
            let z_phys = new_pos.clone().slice([0..batch_size, 2..3])
                * (pos_scales[2] as f64)
                + (physics.position_mean[2] as f64);
            let pen_loss = activation::relu((physics.ground_z as f64) - z_phys)
                .powf_scalar(2.0)
                .mean();
            step_loss = step_loss + pen_loss * (physics.penetration_weight as f64);
        }

        if physics.energy_weight > 0.0 {
            let curr_energy = compute_specific_energy(&new_pos, &new_vel);
            let energy_gain = activation::relu(curr_energy.clone() - prev_energy)
                .powf_scalar(2.0)
                .mean();
            step_loss = step_loss + energy_gain * (physics.energy_weight as f64);
            prev_energy = curr_energy;
        }

        let weight_scalar = weights[step] as f64;
        weighted_losses.push(step_loss * weight_scalar);
    }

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
    fn rollout_loss_converts_each_axis_to_physical_units() {
        let device = burn::tensor::Device::default();
        let initial = Tensor::zeros([1, 13], &device);
        let mut future = [[0.0_f32; 13]; 2];
        future[0][..6].copy_from_slice(&[1.0; 6]);
        future[1][..6].copy_from_slice(&[2.0; 6]);
        let targets = Tensor::from_floats([future], &device);
        let forward = |_| Tensor::from_floats([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]], &device);
        let loss = weighted_multistep_loss(
            forward,
            initial,
            targets,
            2,
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            vec![1.0, 2.0],
        );
        assert_eq!(loss.into_scalar::<f32>(), 0.0);
    }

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

    #[test]
    fn physics_informed_loss_penalizes_ground_penetration_and_energy_gain() {
        let device = burn::tensor::Device::default();
        let initial = Tensor::zeros([1, 13], &device);
        let mut future = [[0.0_f32; 13]; 1];
        future[0][2] = -0.5; // below ground
        future[0][5] = 2.0; // spurious velocity increase
        let targets = Tensor::from_floats([future], &device);
        // Model matches target exactly -> data MSE is 0, only physics penalty remains
        let forward = |_| Tensor::from_floats([[0.0, 0.0, -0.5, 0.0, 0.0, 2.0]], &device);
        let phys = PhysicsLossConfig {
            penetration_weight: 2.0,
            energy_weight: 0.1,
            ground_z: 0.0,
            gravity_mag: 9.81,
            position_mean: [0.0, 0.0, 0.0],
            velocity_mean: [0.0, 0.0, 0.0],
        };
        let loss = physics_informed_multistep_loss(
            forward,
            initial,
            targets,
            1,
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            vec![1.0],
            phys,
        );
        // pen_loss = (-(-0.5))^2 = 0.25 -> * 2.0 = 0.5
        // energy_gain = (0.5 * 4.0 - 0.0)^2 = 4.0 -> * 0.1 = 0.4
        let val = loss.into_scalar::<f32>();
        assert!((val - 0.9).abs() < 1e-4, "expected 0.9, got {val}");
    }
}
