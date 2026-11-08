//! Training configuration

/// Training hyperparameters and settings
#[derive(Debug, Clone)]
pub struct TrainingConfig {
    /// Learning rate for AdamW optimizer
    pub learning_rate: f64,

    /// Batch size for training
    pub batch_size: usize,

    /// Maximum number of epochs
    pub max_epochs: usize,

    /// Early stopping patience (epochs without improvement)
    pub patience: usize,

    /// Weight decay for AdamW
    pub weight_decay: f64,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            learning_rate: 1e-3,
            batch_size: 32,
            max_epochs: 100,
            patience: 10,
            weight_decay: 1e-4,
        }
    }
}

impl TrainingConfig {
    /// Create a configuration for smoke testing (overfitting check)
    pub fn smoke_test() -> Self {
        Self {
            learning_rate: 1e-3,
            batch_size: 16,
            max_epochs: 200,
            patience: 50,
            weight_decay: 0.0, // No regularization for overfit test
        }
    }

    /// Stage 5.3: Extended training with moderate regularization
    pub fn extended_training() -> Self {
        Self {
            learning_rate: 1e-3,
            batch_size: 16,
            max_epochs: 500,
            patience: 100,
            weight_decay: 1e-4, // Light regularization
        }
    }

    /// Stage 5.3: Long training with learning rate scheduling
    pub fn long_training() -> Self {
        Self {
            learning_rate: 1e-3,
            batch_size: 16,
            max_epochs: 1000,
            patience: 150,
            weight_decay: 1e-4,
        }
    }

    /// Stage 5.3: Optimized training (tuned hyperparameters)
    pub fn optimized() -> Self {
        Self {
            learning_rate: 5e-4, // Lower initial LR
            batch_size: 32,      // Larger batch for stability
            max_epochs: 1000,
            patience: 200,
            weight_decay: 1e-3, // Stronger regularization
        }
    }
    
    /// Stage 6.3: Quick training for collision physics (20 epochs)
    pub fn quick_collision() -> Self {
        Self {
            learning_rate: 1e-3,
            batch_size: 16,
            max_epochs: 20,
            patience: 10,
            weight_decay: 1e-4,
        }
    }
}
