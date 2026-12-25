//! Stage 11 Armature Secondary Motion trainer & evaluator.

use crate::TrainingMetrics;
use anyhow::{Context, Result};
use burn::{
    module::Module,
    optim::{AdamWConfig, GradientsParams, ModuleOptimizer},
    tensor::{Device, Tensor},
};
use burn_store::{BurnpackStore, ModuleSnapshot};
use model::SecondaryMotionNet;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
struct SecondaryFrameRecord {
    clip_id: String,
    frame: usize,
    root_pos: [f32; 3],
    root_vel: [f32; 3],
    root_yaw: f32,
    stiffness: f32,
    damping: f32,
    mid_angles: [f32; 2],
    tip_angles: [f32; 2],
}

#[derive(Debug, Clone, Serialize)]
pub struct BoneAngleMetrics {
    pub mae_deg: f64,
    pub rmse_deg: f64,
    pub r2: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SecondaryClipPreview {
    pub clip_id: String,
    pub stiffness: f32,
    pub damping: f32,
    pub root_pos: Vec<[f32; 3]>,
    pub true_angles: Vec<[f32; 4]>,
    pub pred_angles: Vec<[f32; 4]>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SecondaryEvaluationReport {
    pub num_test_clips: usize,
    pub seq_len: usize,
    pub mid_bone: BoneAngleMetrics,
    pub tip_bone: BoneAngleMetrics,
    pub overall_mae_deg: f64,
    pub overall_r2: f64,
    pub preview_clips: Vec<SecondaryClipPreview>,
}

fn frame_features(rec: &SecondaryFrameRecord) -> [f32; 9] {
    [
        rec.root_pos[0],
        rec.root_pos[1],
        rec.root_pos[2],
        rec.root_vel[0] * 0.25,
        rec.root_vel[1] * 0.25,
        rec.root_vel[2] * 0.25,
        rec.root_yaw,
        rec.stiffness / 50.0,
        rec.damping / 10.0,
    ]
}

fn build_windows(
    clips: &[&Vec<SecondaryFrameRecord>],
    seq_len: usize,
    stride: usize,
    device: &Device,
) -> Result<(Tensor<3>, Tensor<2>)> {
    let mut x_flat = Vec::new();
    let mut y_flat = Vec::new();
    let mut count = 0_usize;

    for clip in clips {
        if clip.len() < seq_len {
            continue;
        }
        let mut end = seq_len;
        while end <= clip.len() {
            let start = end - seq_len;
            for rec in &clip[start..end] {
                x_flat.extend_from_slice(&frame_features(rec));
            }
            let last = &clip[end - 1];
            y_flat.extend_from_slice(&[
                last.mid_angles[0],
                last.mid_angles[1],
                last.tip_angles[0],
                last.tip_angles[1],
            ]);
            count += 1;
            end += stride;
        }
    }

    anyhow::ensure!(count > 0, "No secondary-motion windows built");
    let x = Tensor::<1>::from_floats(x_flat.as_slice(), device).reshape([count, seq_len, 9]);
    let y = Tensor::<1>::from_floats(y_flat.as_slice(), device).reshape([count, 4]);
    Ok((x, y))
}

fn angle_metrics(truth_rad: &[f64], pred_rad: &[f64]) -> BoneAngleMetrics {
    let rad_to_deg = 180.0 / std::f64::consts::PI;
    let n = truth_rad.len().max(1) as f64;
    let mae_deg = truth_rad
        .iter()
        .zip(pred_rad)
        .map(|(t, p)| (t - p).abs() * rad_to_deg)
        .sum::<f64>()
        / n;
    let mse_deg = truth_rad
        .iter()
        .zip(pred_rad)
        .map(|(t, p)| ((t - p) * rad_to_deg).powi(2))
        .sum::<f64>()
        / n;
    let mean_t = truth_rad.iter().sum::<f64>() / n;
    let ss_tot = truth_rad.iter().map(|t| (t - mean_t).powi(2)).sum::<f64>();
    let ss_res = truth_rad
        .iter()
        .zip(pred_rad)
        .map(|(t, p)| (t - p).powi(2))
        .sum::<f64>();
    let r2 = if ss_tot > 1e-12 {
        1.0 - ss_res / ss_tot
    } else {
        0.0
    };
    BoneAngleMetrics {
        mae_deg,
        rmse_deg: mse_deg.sqrt(),
        r2,
    }
}

/// Train and evaluate Stage 11 `SecondaryMotionNet` on a Blender armature JSONL dataset.
pub fn train_and_evaluate_secondary_motion(
    jsonl_path: impl AsRef<Path>,
    model_output_path: impl AsRef<Path>,
    report_output_path: impl AsRef<Path>,
    seq_len: usize,
    max_epochs: usize,
    device: Device,
) -> Result<(Vec<TrainingMetrics>, SecondaryEvaluationReport)> {
    println!("=== Stage 11: Armature Secondary Motion (GRU Spring-Bone) ===");
    let file = File::open(jsonl_path.as_ref())
        .with_context(|| format!("Failed to open {}", jsonl_path.as_ref().display()))?;
    let mut clips_map: BTreeMap<String, Vec<SecondaryFrameRecord>> = BTreeMap::new();
    for line in BufReader::new(file).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let rec: SecondaryFrameRecord = serde_json::from_str(&line)?;
        clips_map.entry(rec.clip_id.clone()).or_default().push(rec);
    }
    for frames in clips_map.values_mut() {
        frames.sort_by_key(|r| r.frame);
    }

    let all_clips: Vec<&Vec<SecondaryFrameRecord>> = clips_map.values().collect();
    let total_clips = all_clips.len();
    anyhow::ensure!(total_clips >= 10, "Need at least 10 clips, found {total_clips}");

    let n_train_clips = (total_clips * 70) / 100;
    let n_val_clips = (total_clips * 20) / 100;
    let train_clips = &all_clips[..n_train_clips];
    let val_clips = &all_clips[n_train_clips..n_train_clips + n_val_clips];
    let test_clips = &all_clips[n_train_clips + n_val_clips..];
    println!(
        "  Clips split: {} train / {} val / {} test (seq_len={seq_len})",
        train_clips.len(),
        val_clips.len(),
        test_clips.len()
    );

    let device_ad = device.clone().autodiff();
    let (train_x, train_y) = build_windows(train_clips, seq_len, 2, &device_ad)?;
    let (val_x, val_y) = build_windows(val_clips, seq_len, 2, &device)?;
    let n_train = train_x.shape().dims::<3>()[0];
    let n_val = val_x.shape().dims::<3>()[0];
    println!("  Windows: {n_train} train, {n_val} val");

    let mut model = SecondaryMotionNet::new(&device_ad);
    let mut optimizer: ModuleOptimizer = AdamWConfig::new().with_weight_decay(1e-4).init();

    let batch_size = 64_usize;
    let lr = 3e-3_f64;
    let patience = 12_usize;
    let num_batches = n_train.div_ceil(batch_size);

    let mut history = Vec::new();
    let mut best_val = f32::INFINITY;
    let mut no_improve = 0_usize;

    for epoch in 0..max_epochs {
        let mut total_train = 0.0_f32;
        for b in 0..num_batches {
            let start = b * batch_size;
            let end = (start + batch_size).min(n_train);
            let bx = train_x
                .clone()
                .slice([start..end, 0..seq_len, 0..9])
                .require_grad();
            let by = train_y.clone().slice([start..end, 0..4]);

            let pred = model.forward_sequence(bx);
            let loss = (pred - by).powf_scalar(2.0).mean();
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optimizer.step(lr, model.clone(), grads);
            total_train += loss.into_scalar::<f32>() * (end - start) as f32;
        }
        let train_loss = total_train / n_train as f32;

        let model_valid = model.valid();
        let val_pred = model_valid.forward_sequence(val_x.clone());
        let val_loss = (val_pred - val_y.clone())
            .powf_scalar(2.0)
            .mean()
            .into_scalar::<f32>();

        if (epoch + 1) % 5 == 0 || epoch == 0 || val_loss < best_val {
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

        if val_loss < best_val {
            best_val = val_loss;
            no_improve = 0;
            if let Some(parent) = model_output_path.as_ref().parent() {
                std::fs::create_dir_all(parent)?;
            }
            let mut store = BurnpackStore::from_file(model_output_path.as_ref()).overwrite(true);
            model_valid.save_into(&mut store)?;
        } else {
            no_improve += 1;
            if no_improve >= patience {
                println!("Early stopping at epoch {}", epoch + 1);
                break;
            }
        }
    }

    // Reload best model and evaluate on all held-out test clips
    let mut best_model = SecondaryMotionNet::new(&device);
    let mut store = BurnpackStore::from_file(model_output_path.as_ref());
    best_model.load_from(&mut store)?;
    let valid_model = best_model.valid();

    let mut mid_t = Vec::new();
    let mut mid_p = Vec::new();
    let mut tip_t = Vec::new();
    let mut tip_p = Vec::new();
    let mut preview_clips = Vec::new();

    for (idx, clip) in test_clips.iter().enumerate() {
        let (cx, cy) = build_windows(&[*clip], seq_len, 1, &device)?;
        let preds = valid_model
            .forward_sequence(cx)
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let truth = cy
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        let steps = truth.len() / 4;
        let mut root_pos = Vec::with_capacity(steps);
        let mut true_angles = Vec::with_capacity(steps);
        let mut pred_angles = Vec::with_capacity(steps);

        for s in 0..steps {
            let off = s * 4;
            mid_t.push(truth[off] as f64);
            mid_t.push(truth[off + 1] as f64);
            mid_p.push(preds[off] as f64);
            mid_p.push(preds[off + 1] as f64);
            tip_t.push(truth[off + 2] as f64);
            tip_t.push(truth[off + 3] as f64);
            tip_p.push(preds[off + 2] as f64);
            tip_p.push(preds[off + 3] as f64);

            if idx < 3 {
                root_pos.push(clip[seq_len - 1 + s].root_pos);
                true_angles.push([truth[off], truth[off + 1], truth[off + 2], truth[off + 3]]);
                pred_angles.push([preds[off], preds[off + 1], preds[off + 2], preds[off + 3]]);
            }
        }

        if idx < 3 {
            preview_clips.push(SecondaryClipPreview {
                clip_id: clip[0].clip_id.clone(),
                stiffness: clip[0].stiffness,
                damping: clip[0].damping,
                root_pos,
                true_angles,
                pred_angles,
            });
        }
    }

    let mid_bone = angle_metrics(&mid_t, &mid_p);
    let tip_bone = angle_metrics(&tip_t, &tip_p);
    let all_t: Vec<f64> = mid_t.iter().chain(tip_t.iter()).copied().collect();
    let all_p: Vec<f64> = mid_p.iter().chain(tip_p.iter()).copied().collect();
    let overall = angle_metrics(&all_t, &all_p);

    let report = SecondaryEvaluationReport {
        num_test_clips: test_clips.len(),
        seq_len,
        mid_bone: mid_bone.clone(),
        tip_bone: tip_bone.clone(),
        overall_mae_deg: overall.mae_deg,
        overall_r2: overall.r2,
        preview_clips,
    };

    std::fs::write(
        report_output_path.as_ref(),
        serde_json::to_string_pretty(&report)?,
    )?;

    println!(
        "\n=== Held-Out Test Set Secondary Motion Results ({} clips) ===",
        report.num_test_clips
    );
    println!(
        "  Mid Bone : MAE = {:.2}°, RMSE = {:.2}°, R² = {:.4}",
        mid_bone.mae_deg, mid_bone.rmse_deg, mid_bone.r2
    );
    println!(
        "  Tip Bone : MAE = {:.2}°, RMSE = {:.2}°, R² = {:.4}",
        tip_bone.mae_deg, tip_bone.rmse_deg, tip_bone.r2
    );
    println!(
        "  Overall  : MAE = {:.2}°, R² = {:.4}",
        overall.mae_deg, overall.r2
    );

    Ok((history, report))
}
