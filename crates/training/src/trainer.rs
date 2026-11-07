//! Physics model trainer with MSE loss and AdamW optimizer

use crate::{PhysicsMetrics, TrainingConfig};
use burn::{
    module::Module,
    optim::{AdamWConfig, ModuleOptimizer},
    tensor::{Device, Tensor},
};
use model::PhysicsMLP;

/// Physics model trainer
pub struct PhysicsTrainer {
    /// The MLP model
    model: PhysicsMLP,
    
    /// Optimizer state
    optimizer: Option<ModuleOptimizer>,
    
    /// Training configuration
    config: TrainingConfig,
    
    /// Device for training
    device: Device,
    
    /// Best validation loss seen so far
    pub best_val_loss: f32,
    
    /// Epochs without improvement
    epochs_without_improvement: usize,
}

impl PhysicsTrainer {
    /// Create a new trainer with the given configuration
    pub fn new(config: TrainingConfig, device: Device) -> Self {
        let model = PhysicsMLP::new(&device);
        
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
        let optimizer_config = AdamWConfig::new()
            .with_weight_decay(self.config.weight_decay as f32);
        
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
        
        let optimizer = self.optimizer.as_mut().expect("Optimizer not initialized. Call init_optimizer() first.");
        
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
    pub fn model(&self) -> &PhysicsMLP {
        &self.model
    }
    
    /// Get mutable reference to the model
    pub fn model_mut(&mut self) -> &mut PhysicsMLP {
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
    
    /// Save model to file
    ///
    /// # Arguments
    /// - `path`: Path to save the model
    pub fn save_model(&self, path: impl AsRef<std::path::Path>) -> anyhow::Result<()> {
        use burn_store::{BurnpackStore, ModuleSnapshot};
        
        // Create store and save model
        let mut store = BurnpackStore::from_file(path.as_ref()).overwrite(true);
        self.model.save_into(&mut store)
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
        self.model.load_from(&mut store)
            .map_err(|e| anyhow::anyhow!("Failed to load model: {:?}", e))?;
        
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_trainer_creation() {
        let config = TrainingConfig::default();
        let device = Device::default();
        let trainer = PhysicsTrainer::new(config, device);
        
        // Trainer should be created successfully
        assert_eq!(trainer.epochs_without_improvement, 0);
        assert_eq!(trainer.best_val_loss, f32::INFINITY);
    }
    
    #[test]
    fn test_compute_loss() {
        let device = Device::default();
        
        // Predictions and targets
        let predictions = Tensor::<2>::from_floats([[1.0, 2.0], [3.0, 4.0]], &device);
        let targets = Tensor::<2>::from_floats([[1.0, 2.0], [3.0, 4.0]], &device);
        
        // Perfect prediction should have zero loss
        let loss = PhysicsTrainer::compute_loss(&predictions, &targets);
        let loss_value: f32 = loss.into_scalar();
        
        assert!(loss_value < 1e-6, "Perfect prediction should have ~0 loss, got {}", loss_value);
    }
    
    #[test]
    fn test_early_stopping() {
        let config = TrainingConfig::default();
        let device = Device::default();
        let mut trainer = PhysicsTrainer::new(config, device);
        
        // First update: should be improvement
        assert!(trainer.update_early_stopping(1.0));
        assert_eq!(trainer.epochs_without_improvement, 0);
        
        // Worse loss: should not improve
        assert!(!trainer.update_early_stopping(2.0));
        assert_eq!(trainer.epochs_without_improvement, 1);
        
        // Better loss: should improve
        assert!(trainer.update_early_stopping(0.5));
        assert_eq!(trainer.epochs_without_improvement, 0);
    }
}
