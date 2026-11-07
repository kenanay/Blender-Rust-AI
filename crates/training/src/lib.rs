//! # Training: Physics Model Training
//!
//! Training loop, optimizer, loss functions for the physics prediction model.

mod config;
mod data_loader;
mod metrics;
mod smoke_test;
mod trainer;

pub use config::TrainingConfig;
pub use data_loader::{create_batches, load_tensors_from_parquet};
pub use metrics::{PhysicsMetrics, TrainingMetrics};
pub use smoke_test::run_smoke_test;
pub use trainer::PhysicsTrainer;

// Re-export burn types for convenience
pub use burn::tensor::{Device, Tensor};
