//! Multi-step training for drift reduction

use crate::{
    load_rollout_data, PhysicsResNetTrainer, RolloutScales, TrainingConfig, TrainingMetrics,
};
use anyhow::{Context, Result};
use burn::tensor::Device;
use dataset::NormalizationStats;
use std::path::Path;

/// Multi-step training configuration
#[derive(Debug, Clone)]
pub struct MultiStepConfig {
    /// Base training config
    pub base_config: TrainingConfig,

    /// Rollout length for multi-step loss
    pub rollout_steps: usize,

    /// Use weighted loss (emphasize later steps)
    pub use_weighted_loss: bool,

    /// Weight growth factor (for exponential weights)
    pub weight_factor: f32,
}

impl MultiStepConfig {
    /// Stage 7.1: 5-step rollout with mini-batch (optimized)
    pub fn stage7_five_step() -> Self {
        let mut config = TrainingConfig::quick_collision();
        config.batch_size = 64;  // Mini-batch for stable gradients
        config.learning_rate = 5e-4;  // Lower LR for multi-step training
        config.max_epochs = 40;  // More epochs (multi-step is harder)
        config.patience = 15;

        Self {
            base_config: config,
            rollout_steps: 5,
            use_weighted_loss: true,
            weight_factor: 1.5,  // Exponential weighting
        }
    }

    /// Stage 7.1: 3-step rollout (baseline comparison)
    pub fn stage7_three_step() -> Self {
        let mut config = TrainingConfig::quick_collision();
        config.batch_size = 64;
        config.learning_rate = 5e-4;
        config.max_epochs = 30;
        config.patience = 12;

        Self {
            base_config: config,
            rollout_steps: 3,
            use_weighted_loss: true,
            weight_factor: 1.5,
        }
    }

    /// Stage 7.1: 7-step rollout (stretch goal)
    pub fn stage7_seven_step() -> Self {
        let mut config = TrainingConfig::quick_collision();
        config.batch_size = 48;  // Smaller batch for longer rollout
        config.learning_rate = 3e-4;  // Even lower LR
        config.max_epochs = 50;
        config.patience = 20;

        Self {
            base_config: config,
            rollout_steps: 7,
            use_weighted_loss: true,
            weight_factor: 1.5,
        }
    }

    /// Stage 5.4: 5-step rollout training (legacy)
    pub fn five_step() -> Self {
        Self {
            base_config: TrainingConfig::extended_training(),
            rollout_steps: 5,
            use_weighted_loss: true,
            weight_factor: 1.5,
        }
    }

    /// Stage 5.4: 10-step rollout training (legacy)
    pub fn ten_step() -> Self {
        Self {
            base_config: TrainingConfig::long_training(),
            rollout_steps: 10,
            use_weighted_loss: true,
            weight_factor: 1.5,
        }
    }

    /// Curriculum learning: start with short rollouts
    pub fn curriculum_start() -> Self {
        Self {
            base_config: TrainingConfig::extended_training(),
            rollout_steps: 3,
            use_weighted_loss: false,
            weight_factor: 1.0,
        }
    }

    /// Debug: 3-step with only 10 epochs for quick testing
    pub fn debug_three_step() -> Self {
        let mut config = TrainingConfig::smoke_test();
        config.max_epochs = 10;
        config.patience = 20;

        Self {
            base_config: config,
            rollout_steps: 3,
            use_weighted_loss: true,
            weight_factor: 1.5,
        }
    }
}

/// Train ResNet with multi-step rollout loss
///
/// This is the key to reducing drift: train the model on its own predictions.
///
/// # Arguments
/// - `train_parquet`: Training data path
/// - `val_parquet`: Validation data path
/// - `stats_path`: Normalization stats for denormalization
/// - `device`: Training device
/// - `config`: Multi-step training configuration
/// - `model_save_path`: Where to save best model
///
/// # Returns
/// - Training history
pub fn train_multistep_resnet(
    train_parquet: impl AsRef<Path>,
    val_parquet: impl AsRef<Path>,
    stats_path: impl AsRef<Path>,
    device: Device,
    config: MultiStepConfig,
    model_save_path: Option<impl AsRef<Path>>,
) -> Result<Vec<TrainingMetrics>> {
    println!("=== Multi-Step ResNet Training ===");
    println!("Configuration:");
    println!("  Rollout Steps: {}", config.rollout_steps);
    println!("  Weighted Loss: {}", config.use_weighted_loss);
    println!("  Learning Rate: {}", config.base_config.learning_rate);
    println!("  Max Epochs: {}", config.base_config.max_epochs);
    println!("  Patience: {}", config.base_config.patience);

    // Load normalization stats
    let norm_stats =
        NormalizationStats::load_json(&stats_path).context("Failed to load normalization stats")?;
    let scales = RolloutScales::from_normalization_stats(&norm_stats)?;

    // Load rollout data (sequences)
    println!("\nLoading sequential data...");
    let (train_initial, train_sequences, _) =
        load_rollout_data(&train_parquet, &device, config.rollout_steps)?;

    let (val_initial, val_sequences, _) =
        load_rollout_data(&val_parquet, &device, config.rollout_steps)?;

    let n_train = train_initial.shape().dims::<2>()[0];
    let n_val = val_initial.shape().dims::<2>()[0];

    println!("  Train sequences: {}", n_train);
    println!("  Val sequences: {}", n_val);
    println!("  Train sequence shape: {:?}", train_sequences.shape());
    println!("  Val sequence shape: {:?}", val_sequences.shape());

    // Initialize trainer
    println!("\nInitializing ResNet model and optimizer...");
    let mut trainer = PhysicsResNetTrainer::new(config.base_config.clone(), device);
    trainer.init_optimizer();

    println!("  Model parameters: {}", model::PhysicsResNet::num_params());

    // Prepare weights if needed
    let weights = if config.use_weighted_loss {
        crate::exponential_weights(config.rollout_steps, config.weight_factor)
    } else {
        vec![1.0; config.rollout_steps]
    };

    // Prepare step weights
    let step_weights = if config.use_weighted_loss {
        Some(weights.clone())
    } else {
        None
    };

    // Convert scale arrays to scalars (use mean of components)
    let position_scale = (scales.position[0] + scales.position[1] + scales.position[2]) / 3.0;
    let velocity_scale = (scales.velocity[0] + scales.velocity[1] + scales.velocity[2]) / 3.0;

    // Create mini-batches for training
    let batch_size = config.base_config.batch_size;
    let num_train_batches = (n_train + batch_size - 1) / batch_size; // Ceiling division
    
    println!("\nCreating mini-batches...");
    println!("  Batch size: {}", batch_size);
    println!("  Train batches per epoch: {}", num_train_batches);

    // Training loop
    println!("\nStarting mini-batch multi-step training...");
    let mut history = Vec::new();
    let mut best_val_loss = f32::INFINITY;
    let mut epochs_without_improvement = 0;

    for epoch in 0..config.base_config.max_epochs {
        // Training phase - iterate over mini-batches
        let mut train_batch_losses = Vec::new();
        
        for batch_idx in 0..num_train_batches {
            let start_idx = batch_idx * batch_size;
            let end_idx = ((start_idx + batch_size).min(n_train)).min(n_train);
            
            // Skip incomplete final batch if too small
            if end_idx - start_idx < batch_size / 2 {
                continue;
            }
            
            let batch_initial = train_initial.clone().slice([start_idx..end_idx, 0..13]);
            let batch_sequences = train_sequences.clone().slice([start_idx..end_idx, 0..config.rollout_steps, 0..13]);
            
            let batch_loss = trainer.train_multistep_batch(
                batch_initial,
                batch_sequences,
                config.rollout_steps,
                position_scale,
                velocity_scale,
                step_weights.clone(),
            );
            
            train_batch_losses.push(batch_loss);
        }
        
        let train_loss = train_batch_losses.iter().sum::<f32>() / train_batch_losses.len() as f32;

        // Validation phase - use full validation set (it's small enough)
        let val_loss = trainer.val_multistep_batch(
            val_initial.clone(),
            val_sequences.clone(),
            config.rollout_steps,
            position_scale,
            velocity_scale,
            step_weights.clone(),
        );

        // Log progress
        println!(
            "Epoch {:3} | Train Loss: {:.6} | Val Loss: {:.6}",
            epoch + 1,
            train_loss,
            val_loss
        );

        // Check for improvement
        let is_best = val_loss < best_val_loss;
        if is_best {
            best_val_loss = val_loss;
            epochs_without_improvement = 0;

            // Save best model
            if let Some(save_path) = model_save_path.as_ref() {
                trainer
                    .save_model(save_path)
                    .context("Failed to save model")?;
                println!("  ✓ Saved new best model (val_loss: {:.6})", val_loss);
            }
        } else {
            epochs_without_improvement += 1;
        }

        // Record metrics
        let metrics = TrainingMetrics {
            epoch: epoch + 1,
            train_loss,
            val_loss: Some(val_loss),
        };
        history.push(metrics);

        // Early stopping check
        if epochs_without_improvement >= config.base_config.patience {
            println!(
                "\n⚠️  Early stopping: {} epochs without improvement",
                config.base_config.patience
            );
            break;
        }
    }

    println!("\n=== Multi-Step Training Complete ===");
    println!("Best validation loss: {:.6}", best_val_loss);
    println!("Total epochs: {}", history.len());

    Ok(history)
}
