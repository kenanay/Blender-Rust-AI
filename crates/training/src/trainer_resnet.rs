//! Physics ResNet trainer with MSE loss and AdamW optimizer

use crate::{PhysicsMetrics, TrainingConfig};
use burn::{
    module::Module,
    optim::{AdamWConfig, ModuleOptimizer},
    tensor::{Device, Tensor},
};
use model::PhysicsResNet;

/// Physics ResNet trainer
pub struct PhysicsResNetTrainer {
    /// The ResNet model
    model: PhysicsResNet,

    /// Optimizer state
    optimizer: Option<ModuleOptimizer>,

    /// Training configuration
    pub config: TrainingConfig,

    /// Device for training
    device: Device,

    /// Best validation loss seen so far
    pub best_val_loss: f32,

    /// Epochs without improvement
    epochs_without_improvement: usize,
}

impl PhysicsResNetTrainer {
    /// Create a new trainer with the given configuration
    pub fn new(config: TrainingConfig, device: Device) -> Self {
        let model = PhysicsResNet::new(&device);

        Self {
            model,
            optimizer: None,
            config,
            device,
            best_val_loss: f32::INFINITY,
            epochs_without_improvement: 0,
        }
    }

    /// Initialize the optimizer with autodiff
    ///
    /// This must be called before training. It enables gradients on the model.
    pub fn init_optimizer(&mut self) {
        // Enable autodiff on device
        let device_autodiff = self.device.clone().autodiff();

        // Move model to autodiff device for training
        self.model = self.model.clone().fork(&device_autodiff);

        // Create AdamW optimizer (Burn 0.22 API)
        let optimizer_config =
            AdamWConfig::new().with_weight_decay(self.config.weight_decay as f32);

        self.optimizer = Some(optimizer_config.init());
    }

    /// Compute MSE loss between predictions and targets
    fn compute_loss(predictions: &Tensor<2>, targets: &Tensor<2>) -> Tensor<1> {
        let diff = predictions.clone() - targets.clone();
        let squared = diff.powf_scalar(2.0);
        squared.mean()
    }

    /// Training step for a single batch
    ///
    /// # Arguments
    /// - `features`: [batch, 13] input tensor
    /// - `targets`: [batch, 6] target delta tensor
    ///
    /// # Returns
    /// - Training loss for this batch
    pub fn train_batch(&mut self, features: Tensor<2>, targets: Tensor<2>) -> f32 {
        use burn::optim::GradientsParams;

        let optimizer = self
            .optimizer
            .as_mut()
            .expect("Optimizer not initialized. Call init_optimizer() first.");

        // Move to autodiff device and require grad
        let features = features.to_device(&self.model.devices()[0]).require_grad();
        let targets = targets.to_device(&self.model.devices()[0]);

        // Forward pass
        let predictions = self.model.forward(features);

        // Compute loss
        let loss = Self::compute_loss(&predictions, &targets);

        // Backward pass - get gradients
        let grads = loss.backward();

        // Map gradients to parameters
        let grads = GradientsParams::from_grads(grads, &self.model);

        // Update weights
        self.model = optimizer.step(self.config.learning_rate, self.model.clone(), grads);

        // Return scalar loss
        loss.into_scalar::<f32>()
    }

    /// Validation step for a single batch (no gradient computation)
    ///
    /// # Arguments
    /// - `features`: [batch, 13] input tensor
    /// - `targets`: [batch, 6] target delta tensor
    ///
    /// # Returns
    /// - Validation loss for this batch
    pub fn val_batch(&self, features: Tensor<2>, targets: Tensor<2>) -> f32 {
        // Forward pass (no autodiff, model is in eval mode)
        let model_valid = self.model.valid();
        let predictions = model_valid.forward(features);

        // Compute loss
        let loss = Self::compute_loss(&predictions, &targets);

        // Return scalar loss
        loss.into_scalar::<f32>()
    }

    /// Evaluate model and compute physics metrics
    ///
    /// # Arguments
    /// - `features`: [batch, 13] input tensor
    /// - `targets`: [batch, 6] target delta tensor
    ///
    /// # Returns
    /// - Physics metrics for this batch
    pub fn evaluate_batch(&self, features: Tensor<2>, targets: Tensor<2>) -> PhysicsMetrics {
        let model_valid = self.model.valid();
        let predictions = model_valid.forward(features);
        PhysicsMetrics::from_tensors(&predictions, &targets)
    }

    /// Check if training should stop (early stopping)
    pub fn should_stop(&self) -> bool {
        self.epochs_without_improvement >= self.config.patience
    }

    /// Update early stopping state
    ///
    /// # Arguments
    /// - `val_loss`: Current validation loss
    ///
    /// # Returns
    /// - `true` if this is a new best model
    pub fn update_early_stopping(&mut self, val_loss: f32) -> bool {
        if val_loss < self.best_val_loss {
            self.best_val_loss = val_loss;
            self.epochs_without_improvement = 0;
            true
        } else {
            self.epochs_without_improvement += 1;
            false
        }
    }

    /// Get reference to the model
    pub fn model(&self) -> &PhysicsResNet {
        &self.model
    }

    /// Get mutable reference to the model
    pub fn model_mut(&mut self) -> &mut PhysicsResNet {
        &mut self.model
    }

    /// Make predictions on input features (inference mode)
    ///
    /// # Arguments
    /// - `features`: [batch, 13] input tensor
    ///
    /// # Returns
    /// - Predictions [batch, 6] tensor
    pub fn predict(&self, features: Tensor<2>) -> Tensor<2> {
        let model_valid = self.model.valid();
        model_valid.forward(features)
    }

    /// Multi-step training batch with autodiff through rollout
    ///
    /// This is the core of drift reduction: train on model's own predictions.
    ///
    /// # Arguments
    /// - `initial_state`: Starting state [batch, 13]
    /// - `target_sequence`: Ground truth sequence [batch, num_steps, 13]
    /// - `num_steps`: Number of rollout steps
    /// - `position_scale`: Denormalization scale for position
    /// - `velocity_scale`: Denormalization scale for velocity
    /// - `step_weights`: Weight for each step (if None, use uniform)
    ///
    /// # Returns
    /// - Training loss for this batch
    pub fn train_multistep_batch(
        &mut self,
        initial_state: Tensor<2>,
        target_sequence: Tensor<3>,
        num_steps: usize,
        position_scale: impl Into<crate::AxisScales>,
        velocity_scale: impl Into<crate::AxisScales>,
        step_weights: Option<Vec<f32>>,
    ) -> f32 {
        self.train_multistep_batch_with_physics(
            initial_state,
            target_sequence,
            num_steps,
            position_scale,
            velocity_scale,
            step_weights,
            None,
        )
    }

    pub fn train_multistep_batch_with_physics(
        &mut self,
        initial_state: Tensor<2>,
        target_sequence: Tensor<3>,
        num_steps: usize,
        position_scale: impl Into<crate::AxisScales>,
        velocity_scale: impl Into<crate::AxisScales>,
        step_weights: Option<Vec<f32>>,
        physics: Option<crate::PhysicsLossConfig>,
    ) -> f32 {
        use burn::optim::GradientsParams;

        let optimizer = self
            .optimizer
            .as_mut()
            .expect("Optimizer not initialized. Call init_optimizer() first.");

        // Move to autodiff device and require grad
        let initial_state = initial_state
            .to_device(&self.model.devices()[0])
            .require_grad();
        let target_sequence = target_sequence.to_device(&self.model.devices()[0]);

        // Create forward closure that preserves gradients
        let model = &self.model;
        let forward_fn = |state: Tensor<2>| model.forward(state);

        // Compute multi-step loss with autodiff
        let loss = if let Some(phys) = physics {
            let weights = step_weights.unwrap_or_else(|| vec![1.0; num_steps]);
            crate::physics_informed_multistep_loss(
                forward_fn,
                initial_state,
                target_sequence,
                num_steps,
                position_scale,
                velocity_scale,
                weights,
                phys,
            )
        } else if let Some(weights) = step_weights {
            crate::weighted_multistep_loss(
                forward_fn,
                initial_state,
                target_sequence,
                num_steps,
                position_scale,
                velocity_scale,
                weights,
            )
        } else {
            crate::multistep_rollout_loss(
                forward_fn,
                initial_state,
                target_sequence,
                num_steps,
                position_scale,
                velocity_scale,
            )
        };

        // Backward pass - get gradients
        let grads = loss.backward();

        // Map gradients to parameters
        let grads = GradientsParams::from_grads(grads, &self.model);

        // Update weights
        self.model = optimizer.step(self.config.learning_rate, self.model.clone(), grads);

        // Return scalar loss
        loss.into_scalar::<f32>()
    }

    /// Validation multi-step batch (no gradient computation)
    ///
    /// # Arguments
    /// - `initial_state`: Starting state [batch, 13]
    /// - `target_sequence`: Ground truth sequence [batch, num_steps, 13]
    /// - `num_steps`: Number of rollout steps
    /// - `position_scale`: Denormalization scale for position
    /// - `velocity_scale`: Denormalization scale for velocity
    /// - `step_weights`: Weight for each step (if None, use uniform)
    ///
    /// # Returns
    /// - Validation loss for this batch
    pub fn val_multistep_batch(
        &self,
        initial_state: Tensor<2>,
        target_sequence: Tensor<3>,
        num_steps: usize,
        position_scale: impl Into<crate::AxisScales>,
        velocity_scale: impl Into<crate::AxisScales>,
        step_weights: Option<Vec<f32>>,
    ) -> f32 {
        self.val_multistep_batch_with_physics(
            initial_state,
            target_sequence,
            num_steps,
            position_scale,
            velocity_scale,
            step_weights,
            None,
        )
    }

    pub fn val_multistep_batch_with_physics(
        &self,
        initial_state: Tensor<2>,
        target_sequence: Tensor<3>,
        num_steps: usize,
        position_scale: impl Into<crate::AxisScales>,
        velocity_scale: impl Into<crate::AxisScales>,
        step_weights: Option<Vec<f32>>,
        physics: Option<crate::PhysicsLossConfig>,
    ) -> f32 {
        let model_valid = self.model.valid();
        let forward_fn = |state: Tensor<2>| model_valid.forward(state);

        // Compute multi-step loss without autodiff
        let loss = if let Some(phys) = physics {
            let weights = step_weights.unwrap_or_else(|| vec![1.0; num_steps]);
            crate::physics_informed_multistep_loss(
                forward_fn,
                initial_state,
                target_sequence,
                num_steps,
                position_scale,
                velocity_scale,
                weights,
                phys,
            )
        } else if let Some(weights) = step_weights {
            crate::weighted_multistep_loss(
                forward_fn,
                initial_state,
                target_sequence,
                num_steps,
                position_scale,
                velocity_scale,
                weights,
            )
        } else {
            crate::multistep_rollout_loss(
                forward_fn,
                initial_state,
                target_sequence,
                num_steps,
                position_scale,
                velocity_scale,
            )
        };

        loss.into_scalar::<f32>()
    }

    /// Save model to file
    ///
    /// # Arguments
    /// - `path`: Path to save the model
    pub fn save_model(&self, path: impl AsRef<std::path::Path>) -> anyhow::Result<()> {
        use burn_store::{BurnpackStore, ModuleSnapshot};

        // Create store and save model
        let mut store = BurnpackStore::from_file(path.as_ref()).overwrite(true);
        self.model
            .save_into(&mut store)
            .map_err(|e| anyhow::anyhow!("Failed to save model: {:?}", e))?;

        Ok(())
    }

    /// Load model from file
    ///
    /// # Arguments
    /// - `path`: Path to load the model from
    pub fn load_model(&mut self, path: impl AsRef<std::path::Path>) -> anyhow::Result<()> {
        use burn_store::{BurnpackStore, ModuleSnapshot};

        // Load from store
        let mut store = BurnpackStore::from_file(path.as_ref());
        self.model
            .load_from(&mut store)
            .map_err(|e| anyhow::anyhow!("Failed to load model: {:?}", e))?;

        Ok(())
    }
}
