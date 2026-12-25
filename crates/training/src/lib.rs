//! # Training: Physics Model Training
//!
//! Training loop, optimizer, loss functions for the physics prediction model.

mod config;
mod data_loader;
mod evaluation;
mod metrics;
mod model_wrapper;
mod multistep_loss;
mod physics_constraints;
mod rollout;
mod scheduler;
mod smoke_test;
mod smoke_test_resnet;
mod train_multistep;
mod train_resnet;
mod trainer;
mod trainer_cloth;
mod trainer_fluid;
mod trainer_inverse;
mod trainer_multibody;
mod trainer_resnet;
mod trainer_secondary;
mod trainer_temporal;

pub use config::TrainingConfig;
pub use data_loader::{create_batches, load_tensors_from_parquet};
pub use evaluation::{
    evaluate_analytic_baseline_from_parquet, evaluate_model, evaluate_model_generic,
    load_dataframes_from_parquet, save_metrics_to_csv, save_predictions_to_parquet,
    EvaluationMetrics,
};
pub use metrics::{PhysicsMetrics, TrainingMetrics};
pub use model_wrapper::{ModelArchitecture, PhysicsModel};
pub use multistep_loss::{
    exponential_weights, linear_weights, multistep_rollout_loss, physics_informed_multistep_loss,
    weighted_multistep_loss, AxisScales, PhysicsLossConfig,
};
pub use physics_constraints::{
    apply_bounce, apply_physics_constraints, calculate_energy, hybrid_rollout,
    is_penetrating_ground, PhysicsParams,
};
pub use rollout::{
    autoregressive_rollout, autoregressive_rollout_generic,
    autoregressive_rollout_generic_hybrid, evaluate_physics_compliance, load_rollout_data,
    load_rollout_windows, load_rollout_windows_with_stride, save_rollout_metrics_to_csv,
    save_rollout_summary_to_csv, save_rollout_window_metrics_to_csv, DistributionSummary,
    PhysicsComplianceMetrics, RolloutMetrics, RolloutScales, RolloutWindow,
};
pub use scheduler::{ConstantLR, CosineAnnealingLR, LRScheduler, StepLR};
pub use smoke_test::{run_smoke_test, save_training_history_to_csv};
pub use smoke_test_resnet::run_smoke_test_resnet;
pub use train_multistep::{
    train_multistep_curriculum, train_multistep_resnet, CurriculumPhase, MultiStepConfig,
};
pub use train_resnet::train_resnet_full;
pub use trainer::PhysicsTrainer;
pub use trainer_cloth::{
    train_and_evaluate_cloth_mesh, ClothEvaluationReport, ClothPreviewClip, ClothPreviewFrame,
};
pub use trainer_fluid::{
    train_and_evaluate_fluid_particles, FluidEvaluationReport, FluidPreviewFrame,
    FluidPreviewScene,
};
pub use trainer_inverse::{
    train_and_evaluate_inverse_physics, InverseEvaluationReport, InverseParamMetrics,
    InverseSamplePrediction,
};
pub use trainer_multibody::{
    train_and_evaluate_multibody_6dof, MultiBodyEvaluationReport, MultiBodyPreviewFrame,
    MultiBodyPreviewScene,
};
pub use trainer_resnet::PhysicsResNetTrainer;
pub use trainer_secondary::{
    train_and_evaluate_secondary_motion, BoneAngleMetrics, SecondaryClipPreview,
    SecondaryEvaluationReport,
};
pub use trainer_temporal::{train_multistep_temporal, PhysicsTemporalTrainer};

// Re-export burn types for convenience
pub use burn::tensor::{Device, Tensor};
