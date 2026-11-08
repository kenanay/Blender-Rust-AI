//! # Training: Physics Model Training
//!
//! Training loop, optimizer, loss functions for the physics prediction model.

mod config;
mod data_loader;
mod evaluation;
mod metrics;
mod rollout;
mod smoke_test;
mod trainer;

pub use config::TrainingConfig;
pub use data_loader::{create_batches, load_tensors_from_parquet};
pub use evaluation::{
    evaluate_model, load_dataframes_from_parquet, save_metrics_to_csv,
    save_predictions_to_parquet, EvaluationMetrics,
};
pub use metrics::{PhysicsMetrics, TrainingMetrics};
pub use rollout::{
    autoregressive_rollout, load_rollout_data, save_rollout_metrics_to_csv, RolloutMetrics,
};
pub use smoke_test::run_smoke_test;
pub use trainer::PhysicsTrainer;

// Re-export burn types for convenience
pub use burn::tensor::{Device, Tensor};
