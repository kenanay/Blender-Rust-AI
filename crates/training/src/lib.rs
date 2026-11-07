//! # Training: Physics Model Training
//!
//! Training loop, optimizer, loss functions for the physics prediction model.

mod config;
mod metrics;
mod trainer;

pub use config::TrainingConfig;
pub use metrics::{PhysicsMetrics, TrainingMetrics};
pub use trainer::PhysicsTrainer;

// Re-export burn types for convenience
pub use burn::tensor::{Device, Tensor};
