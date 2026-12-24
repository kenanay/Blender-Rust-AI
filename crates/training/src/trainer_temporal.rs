//! Stage 9 Temporal Physics Network (GRU + ResBlock) multi-step trainer.

use crate::{
    load_rollout_data, AxisScales, MultiStepConfig, PhysicsLossConfig, RolloutScales,
    TrainingConfig, TrainingMetrics,
};
use anyhow::{Context, Result};
use burn::{
    module::Module,
    optim::{AdamWConfig, GradientsParams, ModuleOptimizer},
    tensor::{Device, Tensor},
};
use burn_store::{BurnpackStore, ModuleSnapshot};
use dataset::NormalizationStats;
use model::PhysicsTemporalNet;
use std::path::Path;

/// Trainer for `PhysicsTemporalNet` (GRU + Residual Decoder).
pub struct PhysicsTemporalTrainer {
    model: PhysicsTemporalNet,
    optimizer: Option<ModuleOptimizer>,
    pub config: TrainingConfig,
    device: Device,
}

impl PhysicsTemporalTrainer {
    pub fn new(config: TrainingConfig, device: Device) -> Self {
        let model = PhysicsTemporalNet::new(&device);
        Self {
            model,
            optimizer: None,
            config,
            device,
        }
    }

    pub fn init_optimizer(&mut self) {
        let device_autodiff = self.device.clone().autodiff();
        self.model = self.model.clone().fork(&device_autodiff);
        let optimizer_config =
            AdamWConfig::new().with_weight_decay(self.config.weight_decay as f32);
        self.optimizer = Some(optimizer_config.init());
    }

    pub fn train_multistep_batch(
        &mut self,
        initial_state: Tensor<2>,
        target_sequence: Tensor<3>,
        num_steps: usize,
        position_scale: impl Into<AxisScales>,
        velocity_scale: impl Into<AxisScales>,
        step_weights: Option<Vec<f32>>,
        physics: Option<PhysicsLossConfig>,
    ) -> f32 {
        let optimizer = self
            .optimizer
            .as_mut()
            .expect("Optimizer not initialized. Call init_optimizer() first.");

        let initial_state = initial_state
            .to_device(&self.model.devices()[0])
            .require_grad();
        let target_sequence = target_sequence.to_device(&self.model.devices()[0]);

        let model = &self.model;
        let forward_fn = |state: Tensor<2>| model.forward(state);
        let weights = step_weights.unwrap_or_else(|| vec![1.0; num_steps]);

        let loss = if let Some(phys) = physics {
            crate::physics_informed_multistep_loss(
                forward_fn,
                initial_state,
                target_sequence,
                num_steps,
                position_scale,
                velocity_scale,
                weights,
                phys,
            )
        } else {
            crate::weighted_multistep_loss(
                forward_fn,
                initial_state,
                target_sequence,
                num_steps,
                position_scale,
                velocity_scale,
                weights,
            )
        };

        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &self.model);
        self.model = optimizer.step(self.config.learning_rate, self.model.clone(), grads);
        loss.into_scalar::<f32>()
    }

    pub fn val_multistep_batch(
        &self,
        initial_state: Tensor<2>,
        target_sequence: Tensor<3>,
        num_steps: usize,
        position_scale: impl Into<AxisScales>,
        velocity_scale: impl Into<AxisScales>,
        step_weights: Option<Vec<f32>>,
        physics: Option<PhysicsLossConfig>,
    ) -> f32 {
        let model_valid = self.model.valid();
        let forward_fn = |state: Tensor<2>| model_valid.forward(state);
        let weights = step_weights.unwrap_or_else(|| vec![1.0; num_steps]);

        let loss = if let Some(phys) = physics {
            crate::physics_informed_multistep_loss(
                forward_fn,
                initial_state,
                target_sequence,
                num_steps,
                position_scale,
                velocity_scale,
                weights,
                phys,
            )
        } else {
            crate::weighted_multistep_loss(
                forward_fn,
                initial_state,
                target_sequence,
                num_steps,
                position_scale,
                velocity_scale,
                weights,
            )
        };

        loss.into_scalar::<f32>()
    }

    pub fn save_model(&self, path: impl AsRef<Path>) -> Result<()> {
        let model_valid = self.model.valid();
        let mut store = BurnpackStore::from_file(path.as_ref()).overwrite(true);
        model_valid
            .save_into(&mut store)
            .context("Failed to save Temporal GRU model")?;
        Ok(())
    }
}

/// Train `PhysicsTemporalNet` (GRU + ResBlock) with K-step multi-step rollout loss.
pub fn train_multistep_temporal(
    train_parquet: impl AsRef<Path>,
    val_parquet: impl AsRef<Path>,
    stats_path: impl AsRef<Path>,
    model_output_path: impl AsRef<Path>,
    config: MultiStepConfig,
    device: Device,
) -> Result<Vec<TrainingMetrics>> {
    println!("=== Stage 9: Multi-Step Temporal (GRU) Training ===");
    println!("Configuration:");
    println!("  Rollout Steps: {}", config.rollout_steps);
    println!("  Weighted Loss: {}", config.use_weighted_loss);
    println!("  Learning Rate: {}", config.base_config.learning_rate);
    println!("  Max Epochs: {}", config.base_config.max_epochs);
    println!("  Patience: {}", config.base_config.patience);

    let (train_initial, train_sequences, _) =
        load_rollout_data(&train_parquet, &device, config.rollout_steps)
            .context("Failed to load training sequences")?;
    let (val_initial, val_sequences, _) =
        load_rollout_data(&val_parquet, &device, config.rollout_steps)
            .context("Failed to load validation sequences")?;

    let n_train = train_initial.shape().dims::<2>()[0];
    let n_val = val_initial.shape().dims::<2>()[0];
    anyhow::ensure!(n_train > 0, "Training sequences are empty");
    anyhow::ensure!(n_val > 0, "Validation sequences are empty");
    println!("  Train sequences: {n_train}, Val sequences: {n_val}");

    let norm_stats = NormalizationStats::load_json(&stats_path)?;
    let scales = RolloutScales::from_normalization_stats(&norm_stats)?;

    let mut trainer = PhysicsTemporalTrainer::new(config.base_config.clone(), device);
    trainer.init_optimizer();

    let step_weights = if config.use_weighted_loss {
        Some(crate::exponential_weights(
            config.rollout_steps,
            config.weight_factor,
        ))
    } else {
        None
    };

    let physics_loss =
        if config.physics_penetration_weight > 0.0 || config.physics_energy_weight > 0.0 {
            Some(PhysicsLossConfig {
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

    let batch_size = config.base_config.batch_size;
    anyhow::ensure!(batch_size > 0, "Batch size must be positive");
    let num_train_batches = n_train.div_ceil(batch_size);

    let mut history = Vec::new();
    let mut best_val_loss = f32::INFINITY;
    let mut epochs_without_improvement = 0;

    for epoch in 0..config.base_config.max_epochs {
        let mut total_train_loss = 0.0;
        for batch_idx in 0..num_train_batches {
            let start = batch_idx * batch_size;
            let end = (start + batch_size).min(n_train);
            let batch_init = train_initial.clone().slice([start..end, 0..13]);
            let batch_seq =
                train_sequences
                    .clone()
                    .slice([start..end, 0..config.rollout_steps, 0..13]);

            let batch_loss = trainer.train_multistep_batch(
                batch_init,
                batch_seq,
                config.rollout_steps,
                scales.position,
                scales.velocity,
                step_weights.clone(),
                physics_loss,
            );
            total_train_loss += batch_loss * (end - start) as f32;
        }

        let train_loss = total_train_loss / n_train as f32;
        let val_loss = trainer.val_multistep_batch(
            val_initial.clone(),
            val_sequences.clone(),
            config.rollout_steps,
            scales.position,
            scales.velocity,
            step_weights.clone(),
            physics_loss,
        );

        println!(
            "Epoch {:3} | Train Loss: {:.6} | Val Loss: {:.6}",
            epoch + 1,
            train_loss,
            val_loss
        );

        history.push(TrainingMetrics {
            epoch: epoch + 1,
            train_loss,
            val_loss: Some(val_loss),
        });

        if val_loss < best_val_loss {
            best_val_loss = val_loss;
            epochs_without_improvement = 0;
            trainer.save_model(&model_output_path)?;
            println!("  ✓ Saved new best Temporal GRU model (val_loss: {:.6})", val_loss);
        } else {
            epochs_without_improvement += 1;
        }

        if epochs_without_improvement >= config.base_config.patience {
            println!(
                "\n⚠️  Early stopping: {} epochs without improvement",
                config.base_config.patience
            );
            break;
        }
    }

    println!("\n=== Temporal GRU Training Complete ===");
    println!("Best validation loss: {:.6}", best_val_loss);
    Ok(history)
}
