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

    /// Physics-informed ground penetration penalty weight (0.0 disables)
    pub physics_penetration_weight: f32,

    /// Physics-informed energy-gain penalty weight (0.0 disables)
    pub physics_energy_weight: f32,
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
            physics_penetration_weight: 0.0,
            physics_energy_weight: 0.0,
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
            physics_penetration_weight: 0.0,
            physics_energy_weight: 0.0,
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
            physics_penetration_weight: 0.0,
            physics_energy_weight: 0.0,
        }
    }

    /// Stage 7.3: Direct K=10 multi-step training (no curriculum)
    pub fn stage7_direct_k10() -> Self {
        let mut config = TrainingConfig::quick_collision();
        config.batch_size = 32;  // Reduced for K=10 memory requirements
        config.learning_rate = 3e-4;  // Conservative LR for stability
        config.max_epochs = 60;  // Sufficient epochs for K=10 convergence
        config.patience = 15;  // Allow for training fluctuations

        Self {
            base_config: config,
            rollout_steps: 10,
            use_weighted_loss: true,
            weight_factor: 1.5,  // Emphasize later steps
            physics_penetration_weight: 0.0,
            physics_energy_weight: 0.0,
        }
    }

    /// Stage 9: Physics-Informed Direct K=10 multi-step training (PINN)
    pub fn stage9_pinn_k10() -> Self {
        let mut cfg = Self::stage7_direct_k10();
        cfg.physics_penetration_weight = 2.0;
        cfg.physics_energy_weight = 0.02;
        cfg
    }

    /// Stage 5.4: 5-step rollout training (legacy)
    pub fn five_step() -> Self {
        Self {
            base_config: TrainingConfig::extended_training(),
            rollout_steps: 5,
            use_weighted_loss: true,
            weight_factor: 1.5,
            physics_penetration_weight: 0.0,
            physics_energy_weight: 0.0,
        }
    }

    /// Stage 5.4: 10-step rollout training (legacy)
    pub fn ten_step() -> Self {
        Self {
            base_config: TrainingConfig::long_training(),
            rollout_steps: 10,
            use_weighted_loss: true,
            weight_factor: 1.5,
            physics_penetration_weight: 0.0,
            physics_energy_weight: 0.0,
        }
    }

    /// Curriculum learning: start with short rollouts
    pub fn curriculum_start() -> Self {
        Self {
            base_config: TrainingConfig::extended_training(),
            rollout_steps: 3,
            use_weighted_loss: false,
            weight_factor: 1.0,
            physics_penetration_weight: 0.0,
            physics_energy_weight: 0.0,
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
            physics_penetration_weight: 0.0,
            physics_energy_weight: 0.0,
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

    // Create mini-batches for training
    let batch_size = config.base_config.batch_size;
    anyhow::ensure!(batch_size > 0, "Batch size must be positive");
    let num_train_batches = n_train.div_ceil(batch_size);
    
    println!("\nCreating mini-batches...");
    println!("  Batch size: {}", batch_size);
    println!("  Train batches per epoch: {}", num_train_batches);

    // Training loop
    let physics_loss = if config.physics_penetration_weight > 0.0 || config.physics_energy_weight > 0.0 {
        println!(
            "  Physics-Informed Loss: pen_weight={}, energy_weight={}",
            config.physics_penetration_weight, config.physics_energy_weight
        );
        Some(crate::PhysicsLossConfig {
            penetration_weight: config.physics_penetration_weight,
            energy_weight: config.physics_energy_weight,
            ground_z: 0.0,
            gravity_mag: 9.81,
            position_mean: scales.position_mean,
            velocity_mean: scales.velocity_mean,
        })
    } else {
        None
    };

    println!("\nStarting mini-batch multi-step training...");
    let mut history = Vec::new();
    let mut best_val_loss = f32::INFINITY;
    let mut epochs_without_improvement = 0;

    for epoch in 0..config.base_config.max_epochs {
        // Training phase - iterate over mini-batches
        let mut total_train_loss = 0.0;
        
        for batch_idx in 0..num_train_batches {
            let start_idx = batch_idx * batch_size;
            let end_idx = (start_idx + batch_size).min(n_train);
            
            let batch_initial = train_initial.clone().slice([start_idx..end_idx, 0..13]);
            let batch_sequences = train_sequences.clone().slice([start_idx..end_idx, 0..config.rollout_steps, 0..13]);
            
            let batch_loss = trainer.train_multistep_batch_with_physics(
                batch_initial,
                batch_sequences,
                config.rollout_steps,
                scales.position,
                scales.velocity,
                step_weights.clone(),
                physics_loss,
            );
            
            total_train_loss += batch_loss * (end_idx - start_idx) as f32;
        }
        
        let train_loss = total_train_loss / n_train as f32;

        // Validation phase - use full validation set (it's small enough)
        let val_loss = trainer.val_multistep_batch_with_physics(
            val_initial.clone(),
            val_sequences.clone(),
            config.rollout_steps,
            scales.position,
            scales.velocity,
            step_weights.clone(),
            physics_loss,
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


/// Curriculum learning schedule for Stage 7.2
#[derive(Debug, Clone)]
pub struct CurriculumPhase {
    pub rollout_steps: usize,
    pub epochs: usize,
    pub learning_rate: f64,
    pub batch_size: usize,
}

impl CurriculumPhase {
    /// Stage 7.2: Full curriculum (90 epochs total)
    pub fn stage7_curriculum() -> Vec<Self> {
        vec![
            Self {
                rollout_steps: 3,
                epochs: 20,
                learning_rate: 5e-4,
                batch_size: 64,
            },
            Self {
                rollout_steps: 5,
                epochs: 30,
                learning_rate: 3e-4,
                batch_size: 64,
            },
            Self {
                rollout_steps: 7,
                epochs: 40,
                learning_rate: 2e-4,
                batch_size: 48,
            },
        ]
    }

    /// Stage 7.2: Fast curriculum (60 epochs total)
    pub fn stage7_curriculum_fast() -> Vec<Self> {
        vec![
            Self {
                rollout_steps: 3,
                epochs: 15,
                learning_rate: 5e-4,
                batch_size: 64,
            },
            Self {
                rollout_steps: 5,
                epochs: 20,
                learning_rate: 3e-4,
                batch_size: 64,
            },
            Self {
                rollout_steps: 7,
                epochs: 25,
                learning_rate: 2e-4,
                batch_size: 48,
            },
        ]
    }
}

/// Train ResNet with curriculum learning (progressive rollout lengths)
///
/// Trains model progressively on K=3→5→7 rollouts for better generalization.
///
/// # Arguments
/// - `train_parquet`: Training data path
/// - `val_parquet`: Validation data path
/// - `stats_path`: Normalization stats for denormalization
/// - `device`: Training device
/// - `base_config`: Base training configuration (will be modified per phase)
/// - `curriculum`: Curriculum schedule (phases with rollout lengths and epochs)
/// - `model_save_path`: Where to save best model
///
/// # Returns
/// - Cumulative training history across all phases
pub fn train_multistep_curriculum(
    train_parquet: impl AsRef<Path>,
    val_parquet: impl AsRef<Path>,
    stats_path: impl AsRef<Path>,
    device: Device,
    base_config: TrainingConfig,
    curriculum: Vec<CurriculumPhase>,
    model_save_path: Option<impl AsRef<Path>>,
) -> Result<Vec<TrainingMetrics>> {
    println!("=== Curriculum Learning: Progressive Multi-Step Training ===");
    println!("Phases: {} total", curriculum.len());
    for (idx, phase) in curriculum.iter().enumerate() {
        println!(
            "  Phase {}: K={} steps, {} epochs, LR={:.0e}",
            idx + 1,
            phase.rollout_steps,
            phase.epochs,
            phase.learning_rate
        );
    }

    // Load normalization stats (shared across phases)
    let norm_stats =
        NormalizationStats::load_json(&stats_path).context("Failed to load normalization stats")?;
    let scales = RolloutScales::from_normalization_stats(&norm_stats)?;

    // Initialize trainer once
    println!("\nInitializing ResNet model and optimizer...");
    let mut trainer = PhysicsResNetTrainer::new(base_config.clone(), device.clone());
    trainer.init_optimizer();
    println!("  Model parameters: {}", model::PhysicsResNet::num_params());

    let mut cumulative_history = Vec::new();
    let mut global_best_val_loss = f32::INFINITY;
    let mut cumulative_epoch = 0;

    // Iterate through curriculum phases
    for (phase_idx, phase) in curriculum.iter().enumerate() {
        println!(
            "\n{}\n  PHASE {}/{}: K={} Rollout Training\n{}",
            "=".repeat(60),
            phase_idx + 1,
            curriculum.len(),
            phase.rollout_steps,
            "=".repeat(60)
        );

        // Load rollout data for this phase
        println!("Loading K={} rollout sequences...", phase.rollout_steps);
        let (train_initial, train_sequences, _) =
            load_rollout_data(&train_parquet, &device, phase.rollout_steps)?;
        let (val_initial, val_sequences, _) =
            load_rollout_data(&val_parquet, &device, phase.rollout_steps)?;

        let n_train = train_initial.shape().dims::<2>()[0];
        let n_val = val_initial.shape().dims::<2>()[0];

        println!("  Train sequences: {}", n_train);
        println!("  Val sequences: {}", n_val);

        // Update trainer config for this phase
        trainer.config.learning_rate = phase.learning_rate;
        trainer.config.batch_size = phase.batch_size;
        trainer.config.max_epochs = phase.epochs;
        
        // Reinitialize optimizer with new learning rate
        trainer.init_optimizer();

        // Prepare exponential weights for this rollout length
        let step_weights = Some(crate::exponential_weights(phase.rollout_steps, 1.5));

        let batch_size = phase.batch_size;
        anyhow::ensure!(batch_size > 0, "Batch size must be positive");
        let num_train_batches = n_train.div_ceil(batch_size);

        println!("\nPhase {} Configuration:", phase_idx + 1);
        println!("  Rollout Steps: {}", phase.rollout_steps);
        println!("  Learning Rate: {:.0e}", phase.learning_rate);
        println!("  Batch Size: {}", batch_size);
        println!("  Batches/Epoch: {}", num_train_batches);
        println!("  Phase Epochs: {}", phase.epochs);

        println!("\nStarting Phase {} training...", phase_idx + 1);

        let mut phase_best_val_loss = f32::INFINITY;
        let mut epochs_without_improvement = 0;
        let patience = 15; // Fixed patience for all phases

        // Training loop for this phase
        for epoch in 0..phase.epochs {
            cumulative_epoch += 1;

            // Training phase - mini-batches
            let mut total_train_loss = 0.0;
            for batch_idx in 0..num_train_batches {
                let start_idx = batch_idx * batch_size;
                let end_idx = (start_idx + batch_size).min(n_train);

                let batch_initial =
                    train_initial.clone().slice([start_idx..end_idx, 0..13]);
                let batch_sequences = train_sequences
                    .clone()
                    .slice([start_idx..end_idx, 0..phase.rollout_steps, 0..13]);

                let batch_loss = trainer.train_multistep_batch(
                    batch_initial,
                    batch_sequences,
                    phase.rollout_steps,
                    scales.position,
                    scales.velocity,
                    step_weights.clone(),
                );

                total_train_loss += batch_loss * (end_idx - start_idx) as f32;
            }

            let train_loss = total_train_loss / n_train as f32;

            // Validation phase
            let val_loss = trainer.val_multistep_batch(
                val_initial.clone(),
                val_sequences.clone(),
                phase.rollout_steps,
                scales.position,
                scales.velocity,
                step_weights.clone(),
            );

            // Log progress
            println!(
                "Phase {} Epoch {:3} (Global {:3}) | Train: {:.6} | Val: {:.6}",
                phase_idx + 1,
                epoch + 1,
                cumulative_epoch,
                train_loss,
                val_loss
            );

            // Check for improvement (phase-local best)
            let is_phase_best = val_loss < phase_best_val_loss;
            let is_global_best = val_loss < global_best_val_loss;

            if is_phase_best {
                phase_best_val_loss = val_loss;
                epochs_without_improvement = 0;

                if is_global_best {
                    global_best_val_loss = val_loss;
                    // Save globally best model
                    if let Some(save_path) = model_save_path.as_ref() {
                        trainer.save_model(save_path).context("Failed to save model")?;
                        println!(
                            "  ✓ Saved new GLOBAL best model (val_loss: {:.6})",
                            val_loss
                        );
                    }
                } else {
                    println!("  ✓ Phase best (val_loss: {:.6})", val_loss);
                }
            } else {
                epochs_without_improvement += 1;
            }

            // Record metrics
            let metrics = TrainingMetrics {
                epoch: cumulative_epoch,
                train_loss,
                val_loss: Some(val_loss),
            };
            cumulative_history.push(metrics);

            // Early stopping (per phase)
            if epochs_without_improvement >= patience {
                println!(
                    "\n⚠️  Phase {} early stopping: {} epochs without improvement",
                    phase_idx + 1,
                    patience
                );
                break;
            }
        }

        println!(
            "\nPhase {} Complete | Best Val Loss: {:.6}",
            phase_idx + 1,
            phase_best_val_loss
        );
    }

    println!("\n{}", "=".repeat(60));
    println!("=== Curriculum Training Complete ===");
    println!("{}", "=".repeat(60));
    println!("Total Phases: {}", curriculum.len());
    println!("Total Epochs: {}", cumulative_epoch);
    println!("Global Best Val Loss: {:.6}", global_best_val_loss);
    println!(
        "Final Model: K={} (Phase {})",
        curriculum.last().unwrap().rollout_steps,
        curriculum.len()
    );

    Ok(cumulative_history)
}
