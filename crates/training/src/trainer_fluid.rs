//! Stage 14 Fluid Particle GNN (GNS) trainer & rollout evaluator.

use crate::TrainingMetrics;
use anyhow::{Context, Result};
use burn::{
    module::Module,
    optim::{AdamWConfig, GradientsParams, ModuleOptimizer},
    tensor::{Device, Tensor},
};
use burn_store::{BurnpackStore, ModuleSnapshot};
use model::FluidParticleGNN;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
struct FluidFrameJson {
    sim_id: String,
    frame: usize,
    viscosity: f32,
    pos: Vec<[f32; 3]>,
    vel: Vec<[f32; 3]>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FluidPreviewFrame {
    pub true_pos: Vec<[f32; 3]>,
    pub pred_pos: Vec<[f32; 3]>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FluidPreviewScene {
    pub sim_id: String,
    pub viscosity: f32,
    pub frames: Vec<FluidPreviewFrame>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FluidEvaluationReport {
    pub num_test_scenes: usize,
    pub num_particles: usize,
    pub interaction_radius_m: f32,
    pub step1_pos_rmse_cm: f64,
    pub rollout10_pos_rmse_cm: f64,
    pub preview_scenes: Vec<FluidPreviewScene>,
}

fn particle_features(pos: &[[f32; 3]], vel: &[[f32; 3]], viscosity: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(pos.len() * FluidParticleGNN::NODE_DIM);
    for i in 0..pos.len() {
        let p = pos[i];
        let v = vel[i];
        let dx_wall = (1.0 - p[0].abs()).max(0.0);
        let dy_wall = (0.6 - p[1].abs()).max(0.0);
        let dz_floor = (p[2] - 0.08).max(0.0);
        out.extend_from_slice(&[
            p[0], p[1], p[2],
            v[0], v[1], v[2],
            dx_wall, dy_wall, dz_floor,
            viscosity,
        ]);
    }
    out
}

fn build_fluid_pairs(
    scenes: &[&Vec<FluidFrameJson>],
    num_particles: usize,
    device: &Device,
) -> Result<(Tensor<3>, Tensor<3>)> {
    let mut x_flat = Vec::new();
    let mut y_flat = Vec::new();
    let mut count = 0_usize;

    for scene in scenes {
        for w in scene.windows(2) {
            if w[0].pos.len() != num_particles || w[1].pos.len() != num_particles {
                continue;
            }
            x_flat.extend_from_slice(&particle_features(&w[0].pos, &w[0].vel, w[0].viscosity));
            for i in 0..num_particles {
                for k in 0..3 {
                    y_flat.push(w[1].pos[i][k] - w[0].pos[i][k]);
                }
                for k in 0..3 {
                    y_flat.push(w[1].vel[i][k] - w[0].vel[i][k]);
                }
            }
            count += 1;
        }
    }

    anyhow::ensure!(count > 0, "No fluid transition pairs found");
    let x = Tensor::<1>::from_floats(x_flat.as_slice(), device)
        .reshape([count, num_particles, FluidParticleGNN::NODE_DIM]);
    let y = Tensor::<1>::from_floats(y_flat.as_slice(), device)
        .reshape([count, num_particles, FluidParticleGNN::OUT_DIM]);
    Ok((x, y))
}

/// Train and evaluate Stage 14 `FluidParticleGNN` on a 3D SPH Fluid JSONL dataset.
pub fn train_and_evaluate_fluid_particles(
    jsonl_path: impl AsRef<Path>,
    model_output_path: impl AsRef<Path>,
    report_output_path: impl AsRef<Path>,
    max_epochs: usize,
    device: Device,
) -> Result<(Vec<TrainingMetrics>, FluidEvaluationReport)> {
    println!("=== Stage 14: Fluid Particle GNN (GNS Soft-Radius Message Passing) ===");
    let file = File::open(jsonl_path.as_ref())
        .with_context(|| format!("Failed to open {}", jsonl_path.as_ref().display()))?;
    let mut scenes_map: BTreeMap<String, Vec<FluidFrameJson>> = BTreeMap::new();
    for line in BufReader::new(file).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let rec: FluidFrameJson = serde_json::from_str(&line)?;
        scenes_map.entry(rec.sim_id.clone()).or_default().push(rec);
    }
    for frames in scenes_map.values_mut() {
        frames.sort_by_key(|r| r.frame);
    }

    let all_scenes: Vec<&Vec<FluidFrameJson>> = scenes_map.values().collect();
    let total = all_scenes.len();
    anyhow::ensure!(total >= 10, "Need at least 10 fluid scenes, found {total}");

    let num_particles = all_scenes[0][0].pos.len();
    let n_train_s = (total * 70) / 100;
    let n_val_s = (total * 20) / 100;
    let train_scenes = &all_scenes[..n_train_s];
    let val_scenes = &all_scenes[n_train_s..n_train_s + n_val_s];
    let test_scenes = &all_scenes[n_train_s + n_val_s..];
    println!(
        "  Particles: {} | split: {} train / {} val / {} test",
        num_particles,
        train_scenes.len(),
        val_scenes.len(),
        test_scenes.len()
    );

    let device_ad = device.clone().autodiff();
    let (train_x, train_y) = build_fluid_pairs(train_scenes, num_particles, &device_ad)?;
    let (val_x, val_y) = build_fluid_pairs(val_scenes, num_particles, &device)?;
    let n_train = train_x.shape().dims::<3>()[0];
    let n_val = val_x.shape().dims::<3>()[0];
    println!("  Transitions: {n_train} train, {n_val} val");

    let w_arr: [f32; 6] = [100.0, 100.0, 100.0, 1.0, 1.0, 1.0];
    let lw_ad = Tensor::<1>::from_floats(w_arr.as_slice(), &device_ad).reshape([1, 1, 6]);
    let lw = Tensor::<1>::from_floats(w_arr.as_slice(), &device).reshape([1, 1, 6]);

    let mut model = FluidParticleGNN::new(&device_ad);
    let mut optimizer: ModuleOptimizer = AdamWConfig::new().with_weight_decay(1e-4).init();

    let batch_size = 32_usize;
    let lr = 2e-3_f64;
    let patience = 10_usize;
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
                .slice([start..end, 0..num_particles, 0..FluidParticleGNN::NODE_DIM])
                .require_grad();
            let by = train_y
                .clone()
                .slice([start..end, 0..num_particles, 0..FluidParticleGNN::OUT_DIM]);

            let pred = model.forward(bx);
            let loss = ((pred - by).powf_scalar(2.0) * lw_ad.clone()).mean();
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optimizer.step(lr, model.clone(), grads);
            total_train += loss.into_scalar::<f32>() * (end - start) as f32;
        }
        let train_loss = total_train / n_train as f32;

        let model_valid = model.valid();
        let val_pred = model_valid.forward(val_x.clone());
        let val_loss = ((val_pred - val_y.clone()).powf_scalar(2.0) * lw.clone())
            .mean()
            .into_scalar::<f32>();

        if (epoch + 1) % 5 == 0 || epoch == 0 || val_loss < best_val {
            println!(
                "Epoch {:3} | Train Loss: {:.6} | Val Loss: {:.6}",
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

    // Reload best model and evaluate 1-step & 10-step fluid rollout
    let mut best_model = FluidParticleGNN::new(&device);
    let mut store = BurnpackStore::from_file(model_output_path.as_ref());
    best_model.load_from(&mut store)?;
    let valid_model = best_model.valid();

    let mut s1_sq = 0.0_f64;
    let mut s1_n = 0_usize;
    let mut r10_sq = 0.0_f64;
    let mut r10_n = 0_usize;
    let mut preview_scenes = Vec::new();

    for (scene_idx, scene) in test_scenes.iter().enumerate() {
        let (sx, _) = build_fluid_pairs(&[*scene], num_particles, &device)?;
        let deltas = valid_model
            .forward(sx)
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        for (t, w) in scene.windows(2).enumerate() {
            for p in 0..num_particles {
                let off = (t * num_particles + p) * 6;
                for k in 0..3 {
                    let pred_p = w[0].pos[p][k] + deltas[off + k];
                    s1_sq += ((pred_p - w[1].pos[p][k]) as f64).powi(2);
                    s1_n += 1;
                }
            }
        }

        let rollout_len = scene.len().saturating_sub(1).min(35);
        let mut cur_pos = scene[0].pos.clone();
        let mut cur_vel = scene[0].vel.clone();
        let visc = scene[0].viscosity;
        let mut preview_frames = Vec::new();

        for step in 1..=rollout_len {
            let feats = particle_features(&cur_pos, &cur_vel, visc);
            let inp = Tensor::<1>::from_floats(feats.as_slice(), &device)
                .reshape([1, num_particles, FluidParticleGNN::NODE_DIM]);
            let d = valid_model
                .forward(inp)
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| anyhow::anyhow!("{e}"))?;

            for p in 0..num_particles {
                let off = p * 6;
                for k in 0..3 {
                    cur_pos[p][k] += d[off + k];
                    cur_vel[p][k] += d[off + 3 + k];
                }
                // Tank boundary constraints
                if cur_pos[p][0] < -1.0 { cur_pos[p][0] = -1.0; cur_vel[p][0] = cur_vel[p][0].abs() * 0.4; }
                if cur_pos[p][0] > 1.0 { cur_pos[p][0] = 1.0; cur_vel[p][0] = -cur_vel[p][0].abs() * 0.4; }
                if cur_pos[p][1] < -0.6 { cur_pos[p][1] = -0.6; cur_vel[p][1] = cur_vel[p][1].abs() * 0.4; }
                if cur_pos[p][1] > 0.6 { cur_pos[p][1] = 0.6; cur_vel[p][1] = -cur_vel[p][1].abs() * 0.4; }
                if cur_pos[p][2] < 0.08 { cur_pos[p][2] = 0.08; cur_vel[p][2] = cur_vel[p][2].abs() * 0.35; }
            }

            if step == 10 {
                for p in 0..num_particles {
                    for k in 0..3 {
                        r10_sq += ((cur_pos[p][k] - scene[step].pos[p][k]) as f64).powi(2);
                        r10_n += 1;
                    }
                }
            }

            if scene_idx < 3 {
                preview_frames.push(FluidPreviewFrame {
                    true_pos: scene[step].pos.clone(),
                    pred_pos: cur_pos.clone(),
                });
            }
        }

        if scene_idx < 3 {
            preview_scenes.push(FluidPreviewScene {
                sim_id: scene[0].sim_id.clone(),
                viscosity: visc,
                frames: preview_frames,
            });
        }
    }

    let report = FluidEvaluationReport {
        num_test_scenes: test_scenes.len(),
        num_particles,
        interaction_radius_m: FluidParticleGNN::INTERACTION_RADIUS,
        step1_pos_rmse_cm: (s1_sq / s1_n.max(1) as f64).sqrt() * 100.0,
        rollout10_pos_rmse_cm: (r10_sq / r10_n.max(1) as f64).sqrt() * 100.0,
        preview_scenes,
    };

    std::fs::write(
        report_output_path.as_ref(),
        serde_json::to_string_pretty(&report)?,
    )?;

    println!(
        "\n=== Held-Out Test Set Fluid Particle GNN Results ({} scenes × {} particles) ===",
        report.num_test_scenes, report.num_particles
    );
    println!("  1-step  Particle RMSE : {:.3} cm", report.step1_pos_rmse_cm);
    println!("  10-step Particle RMSE : {:.3} cm", report.rollout10_pos_rmse_cm);

    Ok((history, report))
}
