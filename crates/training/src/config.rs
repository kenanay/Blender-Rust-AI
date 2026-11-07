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
}
