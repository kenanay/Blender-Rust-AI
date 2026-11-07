//! # Model: Physics Prediction MLP
//!
//! 13→64→64→6 residual prediction network.
//!
//! ## Architecture
//! ```text
//! Input (13 features)
//!   ↓
//! Dense(64) + ReLU
//!   ↓
//! Dense(64) + ReLU
//!   ↓
//! Dense(6 deltas)
//!   ↓
//! Output (6 targets)
//! ```
//!
//! ## Parameters
//! - Layer 1: (13 × 64) + 64 = 896
//! - Layer 2: (64 × 64) + 64 = 4160
//! - Layer 3: (64 × 6) + 6 = 390
//! - **Total: 5,446 parameters**

use burn::{
    module::Module,
    nn::{Linear, LinearConfig, Relu},
    tensor::{Device, Tensor},
};

/// Physics prediction MLP: 13 → 64 → 64 → 6
///
/// Predicts residual deltas from current state:
/// - Input: [pos_xyz, vel_xyz, grav_xyz, mass, friction, restitution, dt] (13)
/// - Output: [delta_pos_xyz, delta_vel_xyz] (6)
#[derive(Module, Debug)]
pub struct PhysicsMLP {
    fc1: Linear,
    fc2: Linear,
    fc3: Linear,
    activation: Relu,
}

impl PhysicsMLP {
    /// Create a new PhysicsMLP with the standard architecture.
    ///
    /// # Architecture
    /// - Input: 13 features
    /// - Hidden 1: 64 neurons + ReLU
    /// - Hidden 2: 64 neurons + ReLU
    /// - Output: 6 deltas
    pub fn new(device: &Device) -> Self {
        let fc1 = LinearConfig::new(13, 64).init(device);
        let fc2 = LinearConfig::new(64, 64).init(device);
        let fc3 = LinearConfig::new(64, 6).init(device);
        let activation = Relu::new();

        Self {
            fc1,
            fc2,
            fc3,
            activation,
        }
    }

    /// Forward pass: input [batch, 13] -> output [batch, 6]
    ///
    /// # Arguments
    /// - `x`: Input tensor [batch_size, 13]
    ///
    /// # Returns
    /// - Output tensor [batch_size, 6] with predicted deltas
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let x = self.fc1.forward(x);
        let x = self.activation.forward(x);
        let x = self.fc2.forward(x);
        let x = self.activation.forward(x);
        self.fc3.forward(x)
    }

    /// Get number of parameters in the model
    pub fn num_params() -> usize {
        (13 * 64 + 64) + (64 * 64 + 64) + (64 * 6 + 6)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_creation() {
        let device = Device::default();
        let _model = PhysicsMLP::new(&device);

        // Basic smoke test: model should be created successfully
        assert_eq!(PhysicsMLP::num_params(), 5446);
    }

    #[test]
    fn test_forward_pass_shape() {
        let device = Device::default();
        let model = PhysicsMLP::new(&device);

        // Create dummy input: [batch_size=4, features=13]
        let input = Tensor::<2>::zeros([4, 13], &device);

        // Forward pass
        let output = model.forward(input);

        // Check output shape: [batch_size=4, targets=6]
        let shape = output.shape();
        let dims = shape.dims::<2>();
        assert_eq!(dims[0], 4, "Batch size should be preserved");
        assert_eq!(dims[1], 6, "Output should have 6 features");
    }

    #[test]
    fn test_forward_pass_deterministic() {
        let device = Device::default();
        let model = PhysicsMLP::new(&device);

        // Same input should produce same output (deterministic)
        let input = Tensor::<2>::ones([2, 13], &device);

        let output1 = model.forward(input.clone());
        let output2 = model.forward(input);

        // Outputs should be identical
        let diff = output1.clone() - output2.clone();
        let max_diff: f32 = diff.abs().max().try_into_scalar().unwrap();

        assert!(
            max_diff < 1e-6,
            "Forward pass should be deterministic, got max_diff={}",
            max_diff
        );
    }

    #[test]
    fn test_output_range() {
        let device = Device::default();
        let model = PhysicsMLP::new(&device);

        // Random-like input
        let input = Tensor::<2>::ones([8, 13], &device) * 0.5;
        let output = model.forward(input);

        // Output should be finite (no NaN or Inf)
        let data = output.try_into_data().unwrap();
        for value in data.try_to_vec::<f32>().unwrap() {
            assert!(value.is_finite(), "Output contains non-finite values");
        }
    }
}
