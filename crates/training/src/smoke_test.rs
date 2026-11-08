//! Smoke test: Overfit on small dataset to verify model capacity

use crate::{
    data_loader::{create_batches, load_tensors_from_parquet},
    PhysicsTrainer, TrainingConfig, TrainingMetrics,
};
use anyhow::{Context, Result};
use burn::tensor::Device;
use polars::prelude::*;
use std::path::Path;

/// Run smoke test training
///
/// # Arguments
/// - `train_path`: Path to the experiment's `train.parquet`
/// - `val_path`: Path to the experiment's `validation.parquet`
/// - `device`: Device to train on
/// - `config`: Training configuration
/// - `model_save_path`: Optional path to save the best model
///
/// # Returns
/// - Training history
pub fn run_smoke_test(
    train_path: impl AsRef<Path>,
    val_path: impl AsRef<Path>,
    device: Device,
    config: TrainingConfig,
    model_save_path: Option<impl AsRef<Path>>,
) -> Result<Vec<TrainingMetrics>> {
    let model_save_path = model_save_path.map(|p| p.as_ref().to_path_buf());
    println!("=== Physics MLP Smoke Test ===\n");
    println!("Configuration:");
    println!("  Learning Rate: {}", config.learning_rate);
    println!("  Batch Size: {}", config.batch_size);
    println!("  Max Epochs: {}", config.max_epochs);
    println!("  Patience: {}", config.patience);
    println!("  Weight Decay: {}", config.weight_decay);
    println!();

    // Load data
    println!("Loading data...");
    let (train_features, train_targets) =
        load_tensors_from_parquet(&train_path, &device).context("Failed to load training data")?;
    let (val_features, val_targets) =
        load_tensors_from_parquet(&val_path, &device).context("Failed to load validation data")?;

    let train_samples = train_features.shape().dims::<2>()[0];
    let val_samples = val_features.shape().dims::<2>()[0];

    println!("  Train samples: {}", train_samples);
    println!("  Val samples: {}", val_samples);
    println!();

    // Create trainer
    println!("Initializing model and optimizer...");
    let mut trainer = PhysicsTrainer::new(config.clone(), device);
    trainer.init_optimizer();
    println!("  Model parameters: 5,446");
    println!();

    // Training loop
    println!("Starting training...\n");
    let mut history = Vec::new();

    for epoch in 1..=config.max_epochs {
        // Training phase
        let train_batches = create_batches(
            train_features.clone(),
            train_targets.clone(),
            config.batch_size,
        );
        let mut train_loss_sum = 0.0;

        for (features_batch, targets_batch) in train_batches {
            let loss = trainer.train_batch(features_batch, targets_batch);
            train_loss_sum += loss;
        }

        let train_loss =
            train_loss_sum / ((train_samples as f32) / (config.batch_size as f32)).ceil();

        // Validation phase
        let val_batches =
            create_batches(val_features.clone(), val_targets.clone(), config.batch_size);
        let mut val_loss_sum = 0.0;

        for (features_batch, targets_batch) in val_batches {
            let loss = trainer.val_batch(features_batch, targets_batch);
            val_loss_sum += loss;
        }

        let val_loss = val_loss_sum / ((val_samples as f32) / (config.batch_size as f32)).ceil();

        // Update early stopping
        let is_best = trainer.update_early_stopping(val_loss);
        let best_marker = if is_best { " 🌟" } else { "" };

        // Save best model
        if is_best {
            if let Some(ref save_path) = model_save_path {
                trainer
                    .save_model(save_path)
                    .context("Failed to save model")?;
            }
        }

        // Record metrics
        let metrics = TrainingMetrics {
            epoch,
            train_loss,
            val_loss: Some(val_loss),
        };
        history.push(metrics.clone());

        // Print progress
        println!("{}{}", metrics, best_marker);

        // Check early stopping
        if trainer.should_stop() {
            println!("\nEarly stopping at epoch {}", epoch);
            break;
        }

        // Success check for smoke test
        if train_loss < 0.001 && val_loss < 0.01 {
            println!("\n✅ Smoke test PASSED!");
            println!("   Train loss < 0.001: {:.6}", train_loss);
            println!("   Val loss < 0.01: {:.6}", val_loss);
            break;
        }
    }

    println!("\n=== Final Evaluation ===\n");

    // Evaluate on full validation set
    let val_metrics = trainer.evaluate_batch(val_features, val_targets);
    println!("{}", val_metrics);

    // Print best model info
    if let Some(ref save_path) = model_save_path {
        println!("\n✅ Best model saved to: {}", save_path.display());
        println!("   Best val loss: {:.6}", trainer.best_val_loss);
    }

    Ok(history)
}

/// Persist per-epoch training and validation losses for experiment traceability.
pub fn save_training_history_to_csv(
    history: &[TrainingMetrics],
    output_path: impl AsRef<Path>,
) -> Result<()> {
    if history.is_empty() {
        anyhow::bail!("Cannot save an empty training history");
    }

    let mut dataframe = df! {
        "epoch" => history.iter().map(|metrics| metrics.epoch as i64).collect::<Vec<_>>(),
        "train_loss" => history.iter().map(|metrics| metrics.train_loss as f64).collect::<Vec<_>>(),
        "validation_loss" => history.iter().map(|metrics| metrics.val_loss.map(|value| value as f64)).collect::<Vec<_>>(),
    }
    .map_err(|error| anyhow::anyhow!("Training history DataFrame error: {error}"))?;

    let mut file = std::fs::File::create(output_path.as_ref())
        .context("Failed to create training history CSV")?;
    CsvWriter::new(&mut file)
        .finish(&mut dataframe)
        .map_err(|error| anyhow::anyhow!("Training history CSV write error: {error}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    #[ignore] // Only run when smoke test data exists
    fn test_smoke_test_run() {
        let Some(run_dir) = std::env::var_os("RUN_DIR").map(std::path::PathBuf::from) else {
            println!("Skipping: RUN_DIR is not set");
            return;
        };
        let train_path = run_dir.join("train.parquet");
        let val_path = run_dir.join("validation.parquet");

        // Check if files exist
        if !fs::metadata(&train_path).is_ok() || !fs::metadata(&val_path).is_ok() {
            println!("Skipping: Smoke test data not found");
            return;
        }

        let device = Device::default();
        device.seed(42);
        let device = device.autodiff();
        let config = TrainingConfig::smoke_test();

        let result = run_smoke_test(&train_path, &val_path, device, config, None::<&str>);
        assert!(result.is_ok(), "Smoke test failed: {:?}", result.err());

        let history = result.unwrap();
        assert!(!history.is_empty(), "No training history recorded");

        // Check that loss decreased
        let first_loss = history.first().unwrap().train_loss;
        let last_loss = history.last().unwrap().train_loss;
        assert!(
            last_loss < first_loss,
            "Loss did not decrease: {} -> {}",
            first_loss,
            last_loss
        );
    }
}
