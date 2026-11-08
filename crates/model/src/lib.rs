//! # Model: Physics Prediction Networks
//!
//! Two architectures available:
//! 1. **PhysicsMLP**: Simple 13→64→64→6 network (5,446 params)
//! 2. **PhysicsResNet**: ResNet-style with skip connections (35,974 params)
//!
//! ## PhysicsResNet Architecture
//! ```text
//! Input (13) → Dense(128) → ReLU
//!              ↓
//!         ResBlock(128) → Dense(128) → ReLU → Dense(128) → ReLU
//!              ↓    ↑
//!              └────┘ (skip connection)
//!              ↓
//!         ResBlock(128) → Dense(128) → ReLU → Dense(128) → ReLU
//!              ↓    ↑
//!              └────┘ (skip connection)
//!              ↓
//!         Dense(64) → ReLU
//!              ↓
//!         Dense(6 deltas)
//! ```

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

/// Residual Block with skip connection
///
/// # Architecture
/// ```text
/// input → Linear(hidden) → ReLU → Linear(hidden) → ReLU → output
///   ↓                                                        ↑
///   └────────────────────────────────────────────────────────┘
///                        (skip connection)
/// ```
#[derive(Module, Debug)]
pub struct ResBlock {
    fc1: Linear,
    fc2: Linear,
    activation: Relu,
}

impl ResBlock {
    /// Create a new residual block
    ///
    /// # Arguments
    /// - `hidden_size`: Number of neurons (both input and output)
    /// - `device`: Device to initialize the block on
    pub fn new(hidden_size: usize, device: &Device) -> Self {
        let fc1 = LinearConfig::new(hidden_size, hidden_size).init(device);
        let fc2 = LinearConfig::new(hidden_size, hidden_size).init(device);
        let activation = Relu::new();

        Self {
            fc1,
            fc2,
            activation,
        }
    }

    /// Forward pass with skip connection
    ///
    /// # Arguments
    /// - `x`: Input tensor [batch_size, hidden_size]
    ///
    /// # Returns
    /// - Output tensor [batch_size, hidden_size] with residual added
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let residual = x.clone();
        let x = self.fc1.forward(x);
        let x = self.activation.forward(x);
        let x = self.fc2.forward(x);
        let x = self.activation.forward(x);
        x + residual // Skip connection
    }
}

/// Physics prediction ResNet: 13 → 128 → ResBlock(128) × 2 → 64 → 6
///
/// ResNet-style architecture with skip connections for better gradient flow
/// and stability in multi-step rollouts.
///
/// # Architecture
/// - Input: 13 features
/// - Hidden 1: 128 neurons + ReLU
/// - ResBlock 1: 128 → 128 → 128 (with skip)
/// - ResBlock 2: 128 → 128 → 128 (with skip)
/// - Hidden 2: 64 neurons + ReLU
/// - Output: 6 deltas
///
/// # Parameters
/// - Layer 1: (13 × 128) + 128 = 1,792
/// - ResBlock1 fc1: (128 × 128) + 128 = 16,512
/// - ResBlock1 fc2: (128 × 128) + 128 = 16,512
/// - ResBlock2 fc1: (128 × 128) + 128 = 16,512
/// - ResBlock2 fc2: (128 × 128) + 128 = 16,512
/// - Layer 2: (128 × 64) + 64 = 8,256
/// - Output: (64 × 6) + 6 = 390
/// - **Total: 76,486 parameters**
#[derive(Module, Debug)]
pub struct PhysicsResNet {
    fc1: Linear,
    res_block1: ResBlock,
    res_block2: ResBlock,
    fc2: Linear,
    fc_out: Linear,
    activation: Relu,
}

impl PhysicsResNet {
    /// Create a new PhysicsResNet with ResNet-style architecture
    pub fn new(device: &Device) -> Self {
        let fc1 = LinearConfig::new(13, 128).init(device);
        let res_block1 = ResBlock::new(128, device);
        let res_block2 = ResBlock::new(128, device);
        let fc2 = LinearConfig::new(128, 64).init(device);
        let fc_out = LinearConfig::new(64, 6).init(device);
        let activation = Relu::new();

        Self {
            fc1,
            res_block1,
            res_block2,
            fc2,
            fc_out,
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
        let x = self.res_block1.forward(x);
        let x = self.res_block2.forward(x);
        let x = self.fc2.forward(x);
        let x = self.activation.forward(x);
        self.fc_out.forward(x)
    }

    /// Get number of parameters in the model
    pub fn num_params() -> usize {
        // fc1: 13 × 128 + 128
        let fc1_params = 13 * 128 + 128;
        // res_block1: (128×128 + 128) × 2 layers
        let res1_params = (128 * 128 + 128) * 2;
        // res_block2: (128×128 + 128) × 2 layers
        let res2_params = (128 * 128 + 128) * 2;
        // fc2: 128 × 64 + 64
        let fc2_params = 128 * 64 + 64;
        // fc_out: 64 × 6 + 6
        let out_params = 64 * 6 + 6;

        fc1_params + res1_params + res2_params + fc2_params + out_params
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
    fn test_resnet_creation() {
        let device = Device::default();
        let _model = PhysicsResNet::new(&device);

        // ResNet should have ~76K parameters
        assert_eq!(PhysicsResNet::num_params(), 76486);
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
    fn test_resnet_forward_pass_shape() {
        let device = Device::default();
        let model = PhysicsResNet::new(&device);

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

    #[test]
    fn test_resnet_output_range() {
        let device = Device::default();
        let model = PhysicsResNet::new(&device);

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
