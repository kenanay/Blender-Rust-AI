//! Full training for physics ResNet (no early smoke test exit)

use crate::{
    create_batches, load_tensors_from_parquet, PhysicsResNetTrainer, TrainingConfig,
    TrainingMetrics,
};
use anyhow::{Context, Result};
use burn::tensor::Device;
use std::path::Path;

/// Run full training for the physics ResNet model
///
/// Unlike smoke_test_resnet, this doesn't exit early when loss thresholds are met.
/// Trains for the full max_epochs or until early stopping triggers.
///
/// # Arguments
/// - `train_parquet`: Path to training data (Parquet)
/// - `val_parquet`: Path to validation data (Parquet)
/// - `device`: Device to train on
/// - `config`: Training configuration
/// - `model_save_path`: Optional path to save the best model
///
/// # Returns
/// - Training history (metrics per epoch)
pub fn train_resnet_full(
    train_parquet: impl AsRef<Path>,
    val_parquet: impl AsRef<Path>,
    device: Device,
    config: TrainingConfig,
    model_save_path: Option<impl AsRef<Path>>,
) -> Result<Vec<TrainingMetrics>> {
    println!("=== Physics ResNet Full Training ===");

    // Print configuration
    println!("Configuration:");
    println!("  Learning Rate: {}", config.learning_rate);
    println!("  Batch Size: {}", config.batch_size);
    println!("  Max Epochs: {}", config.max_epochs);
    println!("  Patience: {}", config.patience);
    println!("  Weight Decay: {}", config.weight_decay);

    // Load data
    println!("\nLoading data...");
    let (train_features, train_targets) = load_tensors_from_parquet(&train_parquet, &device)
        .context("Failed to load training data")?;
    let (val_features, val_targets) = load_tensors_from_parquet(&val_parquet, &device)
        .context("Failed to load validation data")?;

    let n_train = train_features.shape().dims::<2>()[0];
    let n_val = val_features.shape().dims::<2>()[0];

    println!("  Train samples: {}", n_train);
    println!("  Val samples: {}", n_val);

    // Create batches
    let train_batches = create_batches(train_features, train_targets, config.batch_size);
    let val_batches = create_batches(val_features, val_targets, config.batch_size);

    // Initialize trainer
    println!("\nInitializing ResNet model and optimizer...");
    let mut trainer = PhysicsResNetTrainer::new(config, device);
    trainer.init_optimizer();

    println!("  Model parameters: {:?}", model::PhysicsResNet::num_params());

    // Training loop
    println!("\nStarting training...");
    let mut history = Vec::new();
    let mut best_model_saved = false;

    let max_epochs = trainer.config.max_epochs;
    for epoch in 0..max_epochs {
        // Training phase
        let mut train_losses = Vec::new();
        for (features, targets) in &train_batches {
            let loss = trainer.train_batch(features.clone(), targets.clone());
            train_losses.push(loss);
        }
        let train_loss = train_losses.iter().sum::<f32>() / train_losses.len() as f32;

        // Validation phase
        let mut val_losses = Vec::new();
        for (features, targets) in &val_batches {
            let loss = trainer.val_batch(features.clone(), targets.clone());
            val_losses.push(loss);
        }
        let val_loss = val_losses.iter().sum::<f32>() / val_losses.len() as f32;

        // Check for improvement
        let is_best = trainer.update_early_stopping(val_loss);

        // Record metrics
        let metrics = TrainingMetrics {
            epoch: epoch + 1,
            train_loss,
            val_loss: Some(val_loss),
        };
        history.push(metrics);

        // Print progress
        let star = if is_best { " 🌟" } else { "" };
        
        // Print every epoch for first 10, then every 10 epochs
        if epoch < 10 || (epoch + 1) % 10 == 0 {
            println!(
                "Epoch {:3} | Train Loss: {:.6} | Val Loss: {:.6}{}",
                epoch + 1,
                train_loss,
                val_loss,
                star
            );
        }

        // Save best model
        if is_best {
            if let Some(ref path) = model_save_path {
                trainer
                    .save_model(path)
                    .context("Failed to save best model")?;
                best_model_saved = true;
            }
        }

        // Early stopping check
        if trainer.should_stop() {
            println!("\n⚠️  Early stopping triggered (patience exhausted)");
            println!("    No improvement for {} epochs", trainer.config.patience);
            break;
        }
    }

    // Final evaluation
    println!("\n=== Final Evaluation ===");
    let mut all_metrics = Vec::new();
    for (features, targets) in &val_batches {
        let metrics = trainer.evaluate_batch(features.clone(), targets.clone());
        all_metrics.push(metrics);
    }

    // Average metrics
    let n = all_metrics.len() as f32;
    let avg_pos_rmse = all_metrics.iter().map(|m| m.pos_rmse).sum::<f32>() / n;
    let avg_pos_mae = all_metrics.iter().map(|m| m.pos_mae).sum::<f32>() / n;
    let avg_vel_rmse = all_metrics.iter().map(|m| m.vel_rmse).sum::<f32>() / n;
    let avg_vel_mae = all_metrics.iter().map(|m| m.vel_mae).sum::<f32>() / n;

    println!("Physics Metrics:");
    println!("  Position RMSE: {:.6} m", avg_pos_rmse);
    println!("  Position MAE:  {:.6} m", avg_pos_mae);
    println!("  Velocity RMSE: {:.6} m/s", avg_vel_rmse);
    println!("  Velocity MAE:  {:.6} m/s", avg_vel_mae);

    // Finalize
    if best_model_saved {
        if let Some(ref path) = model_save_path {
            println!(
                "\n✅ Best model saved to: {}",
                path.as_ref().display()
            );
            println!("   Best val loss: {:.6}", trainer.best_val_loss);
        }
    }

    Ok(history)
}
