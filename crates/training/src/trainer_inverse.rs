//! Stage 10 Inverse Physics trainer & evaluator.
//!
//! Trains `InversePhysicsNet` to infer `[restitution, friction, gravity_mag]`
//! solely from observed kinematic trajectories `[pos_xyz, vel_xyz]`.

use crate::{load_rollout_windows_with_stride, RolloutScales, TrainingMetrics};
use anyhow::{Context, Result};
use burn::{
    module::Module,
    optim::{AdamWConfig, GradientsParams, ModuleOptimizer},
    tensor::{Device, Tensor},
};
use burn_store::{BurnpackStore, ModuleSnapshot};
use dataset::NormalizationStats;
use model::InversePhysicsNet;
use serde::Serialize;
use std::collections::BTreeSet;
use std::path::Path;

const GRAVITY_TARGET_SCALE: f32 = 10.0;

#[derive(Debug, Clone, Serialize)]
pub struct InverseParamMetrics {
    pub mae: f64,
    pub rmse: f64,
    pub r2: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct InverseSamplePrediction {
    pub simulation_id: String,
    pub true_restitution: f32,
    pub pred_restitution: f32,
    pub true_friction: f32,
    pub pred_friction: f32,
    pub true_gravity: f32,
    pub pred_gravity: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct InverseEvaluationReport {
    pub num_simulations: usize,
    pub seq_len: usize,
    pub restitution: InverseParamMetrics,
    pub friction: InverseParamMetrics,
    pub gravity: InverseParamMetrics,
    pub samples: Vec<InverseSamplePrediction>,
}

fn extract_kinematics_and_targets(
    parquet_path: impl AsRef<Path>,
    scales: RolloutScales,
    seq_len: usize,
    stride: usize,
    device: &Device,
) -> Result<(Tensor<3>, Tensor<2>, Vec<String>)> {
    let (initial_states, trajectories, windows) =
        load_rollout_windows_with_stride(parquet_path, device, seq_len, stride)?;

    let n = windows.len();
    anyhow::ensure!(n > 0, "No windows found for inverse physics (seq_len={seq_len})");

    // Observable kinematics ONLY: [pos_xyz, vel_xyz] -> [N, seq_len, 6]
    let kinematics = trajectories.slice([0..n, 0..seq_len, 0..6]);

    // Extract physical ground-truth targets from initial_states:
    // index 8 = grav_z, index 10 = friction, index 11 = restitution
    let init_vec = initial_states
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("Failed to read initial states: {e}"))?;

    let mut targets_flat = Vec::with_capacity(n * 3);
    let mut sim_ids = Vec::with_capacity(n);
    for (i, w) in windows.iter().enumerate() {
        let off = i * 13;
        let grav_z = init_vec[off + 8] * scales.feature_std[8] + scales.feature_mean[8];
        let friction = init_vec[off + 10] * scales.feature_std[10] + scales.feature_mean[10];
        let restitution = init_vec[off + 11] * scales.feature_std[11] + scales.feature_mean[11];
        targets_flat.push(restitution);
        targets_flat.push(friction);
        targets_flat.push((-grav_z) / GRAVITY_TARGET_SCALE);
        sim_ids.push(w.simulation_id.clone());
    }

    let targets = Tensor::<1>::from_floats(targets_flat.as_slice(), device).reshape([n, 3]);
    Ok((kinematics, targets, sim_ids))
}

fn compute_param_metrics(truth: &[f64], pred: &[f64]) -> InverseParamMetrics {
    let n = truth.len().max(1) as f64;
    let mae = truth
        .iter()
        .zip(pred)
        .map(|(t, p)| (t - p).abs())
        .sum::<f64>()
        / n;
    let mse = truth
        .iter()
        .zip(pred)
        .map(|(t, p)| (t - p).powi(2))
        .sum::<f64>()
        / n;
    let mean_t = truth.iter().sum::<f64>() / n;
    let ss_tot = truth.iter().map(|t| (t - mean_t).powi(2)).sum::<f64>();
    let ss_res = truth
        .iter()
        .zip(pred)
        .map(|(t, p)| (t - p).powi(2))
        .sum::<f64>();
    let r2 = if ss_tot > 1e-12 {
        1.0 - (ss_res / ss_tot)
    } else {
        0.0
    };
    InverseParamMetrics {
        mae,
        rmse: mse.sqrt(),
        r2,
    }
}

/// Train and evaluate `InversePhysicsNet` on a prepared run directory.
pub fn train_and_evaluate_inverse_physics(
    train_parquet: impl AsRef<Path>,
    val_parquet: impl AsRef<Path>,
    test_parquet: impl AsRef<Path>,
    stats_path: impl AsRef<Path>,
    model_output_path: impl AsRef<Path>,
    report_output_path: impl AsRef<Path>,
    seq_len: usize,
    max_epochs: usize,
    device: Device,
) -> Result<(Vec<TrainingMetrics>, InverseEvaluationReport)> {
    println!("=== Stage 10: Inverse Physics (GRU Trajectory Encoder) ===");
    println!("  Sequence length: {seq_len} frames ({:.2}s @ 60 FPS)", seq_len as f32 / 60.0);
    println!("  Targets: [restitution, friction, gravity_mag]\n");

    let norm_stats = NormalizationStats::load_json(&stats_path)?;
    let scales = RolloutScales::from_normalization_stats(&norm_stats)?;

    let device_ad = device.clone().autodiff();
    let (train_x, train_y, _) =
        extract_kinematics_and_targets(&train_parquet, scales, seq_len, 4, &device_ad)?;
    let (val_x, val_y, _) =
        extract_kinematics_and_targets(&val_parquet, scales, seq_len, 4, &device)?;
    let (test_x, test_y, test_sims) =
        extract_kinematics_and_targets(&test_parquet, scales, seq_len, 4, &device)?;

    let n_train = train_x.shape().dims::<3>()[0];
    let n_val = val_x.shape().dims::<3>()[0];
    println!("  Train windows: {n_train}, Val windows: {n_val}");

    let mut model = InversePhysicsNet::new(&device_ad);
    let mut optimizer: ModuleOptimizer = AdamWConfig::new().with_weight_decay(1e-4).init();

    let batch_size = 32_usize;
    let lr = 3e-3_f64;
    let patience = 20_usize;
    let num_batches = n_train.div_ceil(batch_size);

    let mut history = Vec::new();
    let mut best_val_loss = f32::INFINITY;
    let mut no_improve = 0_usize;

    for epoch in 0..max_epochs {
        let mut total_train = 0.0_f32;
        for b in 0..num_batches {
            let start = b * batch_size;
            let end = (start + batch_size).min(n_train);
            let bx = train_x
                .clone()
                .slice([start..end, 0..seq_len, 0..6])
                .to_device(&device_ad)
                .require_grad();
            let by = train_y
                .clone()
                .slice([start..end, 0..3])
                .to_device(&device_ad);

            let preds = model.forward_sequence(bx);
            let loss = (preds - by).powf_scalar(2.0).mean();
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optimizer.step(lr, model.clone(), grads);
            total_train += loss.into_scalar::<f32>() * (end - start) as f32;
        }
        let train_loss = total_train / n_train as f32;

        let model_valid = model.valid();
        let val_preds = model_valid.forward_sequence(val_x.clone());
        let val_loss = (val_preds - val_y.clone())
            .powf_scalar(2.0)
            .mean()
            .into_scalar::<f32>();

        if (epoch + 1) % 5 == 0 || epoch == 0 || val_loss < best_val_loss {
            println!(
                "Epoch {:3} | Train MSE: {:.6} | Val MSE: {:.6}",
                epoch + 1,
                train_loss,
                val_loss
            );
        }

        history.push(TrainingMetrics {
            epoch: epoch + 1,
            train_loss,
            val_loss: Some(val_loss),
        });

        if val_loss < best_val_loss {
            best_val_loss = val_loss;
            no_improve = 0;
            let mut store = BurnpackStore::from_file(model_output_path.as_ref()).overwrite(true);
            model_valid
                .save_into(&mut store)
                .context("Failed to save InversePhysicsNet")?;
        } else {
            no_improve += 1;
            if no_improve >= patience {
                println!("Early stopping at epoch {}", epoch + 1);
                break;
            }
        }
    }

    // Load best saved model for held-out test evaluation
    let mut best_model = InversePhysicsNet::new(&device);
    let mut store = BurnpackStore::from_file(model_output_path.as_ref());
    best_model
        .load_from(&mut store)
        .context("Failed to reload best InversePhysicsNet")?;

    let test_preds = best_model
        .valid()
        .forward_sequence(test_x)
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let test_truth = test_y
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    // Average predictions per unique test simulation
    let unique_sims: Vec<String> = test_sims
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let mut samples = Vec::with_capacity(unique_sims.len());
    let (mut t_r, mut p_r) = (Vec::new(), Vec::new());
    let (mut t_f, mut p_f) = (Vec::new(), Vec::new());
    let (mut t_g, mut p_g) = (Vec::new(), Vec::new());

    for sim_id in unique_sims {
        let mut count = 0.0_f32;
        let (mut sr, mut sf, mut sg) = (0.0_f32, 0.0_f32, 0.0_f32);
        let (mut tr, mut tf, mut tg) = (0.0_f32, 0.0_f32, 0.0_f32);
        for (idx, s) in test_sims.iter().enumerate() {
            if s == &sim_id {
                let off = idx * 3;
                sr += test_preds[off];
                sf += test_preds[off + 1];
                sg += test_preds[off + 2] * GRAVITY_TARGET_SCALE;
                tr = test_truth[off];
                tf = test_truth[off + 1];
                tg = test_truth[off + 2] * GRAVITY_TARGET_SCALE;
                count += 1.0;
            }
        }
        let pr = sr / count;
        let pf = sf / count;
        let pg = sg / count;
        t_r.push(tr as f64);
        p_r.push(pr as f64);
        t_f.push(tf as f64);
        p_f.push(pf as f64);
        t_g.push(tg as f64);
        p_g.push(pg as f64);
        samples.push(InverseSamplePrediction {
            simulation_id: sim_id,
            true_restitution: tr,
            pred_restitution: pr,
            true_friction: tf,
            pred_friction: pf,
            true_gravity: tg,
            pred_gravity: pg,
        });
    }

    let report = InverseEvaluationReport {
        num_simulations: samples.len(),
        seq_len,
        restitution: compute_param_metrics(&t_r, &p_r),
        friction: compute_param_metrics(&t_f, &p_f),
        gravity: compute_param_metrics(&t_g, &p_g),
        samples,
    };

    std::fs::write(
        report_output_path.as_ref(),
        serde_json::to_string_pretty(&report)?,
    )?;

    println!("\n=== Held-Out Test Set Inverse Physics Results ({} simulations) ===", report.num_simulations);
    println!(
        "  Restitution : MAE = {:.4}, RMSE = {:.4}, R² = {:.4}",
        report.restitution.mae, report.restitution.rmse, report.restitution.r2
    );
    println!(
        "  Friction    : MAE = {:.4}, RMSE = {:.4}, R² = {:.4}",
        report.friction.mae, report.friction.rmse, report.friction.r2
    );
    println!(
        "  Gravity |g| : MAE = {:.4} m/s², RMSE = {:.4} m/s², R² = {:.4}",
        report.gravity.mae, report.gravity.rmse, report.gravity.r2
    );

    Ok((history, report))
}
