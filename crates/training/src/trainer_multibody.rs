//! Stage 12 Multi-Body 6-DoF Graph Neural Network trainer & rollout evaluator.

use crate::TrainingMetrics;
use anyhow::{Context, Result};
use burn::{
    module::Module,
    optim::{AdamWConfig, GradientsParams, ModuleOptimizer},
    tensor::{Device, Tensor},
};
use burn_store::{BurnpackStore, ModuleSnapshot};
use model::MultiBodyGNN;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

const NUM_BODIES: usize = 3;
const STATE_DIM: usize = 13;

#[derive(Debug, Clone, Deserialize)]
struct BodyStateJson {
    pos: [f32; 3],
    vel: [f32; 3],
    quat: [f32; 4],
    ang_vel: [f32; 3],
}

#[derive(Debug, Clone, Deserialize)]
struct MultiBodyFrameJson {
    sim_id: String,
    frame: usize,
    bodies: Vec<BodyStateJson>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MultiBodyPreviewFrame {
    pub true_pos: [[f32; 3]; NUM_BODIES],
    pub true_quat: [[f32; 4]; NUM_BODIES],
    pub pred_pos: [[f32; 3]; NUM_BODIES],
    pub pred_quat: [[f32; 4]; NUM_BODIES],
}

#[derive(Debug, Clone, Serialize)]
pub struct MultiBodyPreviewScene {
    pub sim_id: String,
    pub rollout_steps: usize,
    pub frames: Vec<MultiBodyPreviewFrame>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MultiBodyEvaluationReport {
    pub num_test_scenes: usize,
    pub num_bodies: usize,
    pub step1_pos_rmse_m: f64,
    pub step1_rot_err_deg: f64,
    pub rollout10_pos_rmse_m: f64,
    pub rollout10_rot_err_deg: f64,
    pub preview_scenes: Vec<MultiBodyPreviewScene>,
}

fn body_to_vec(b: &BodyStateJson) -> [f32; STATE_DIM] {
    [
        b.pos[0], b.pos[1], b.pos[2],
        b.vel[0], b.vel[1], b.vel[2],
        b.quat[0], b.quat[1], b.quat[2], b.quat[3],
        b.ang_vel[0], b.ang_vel[1], b.ang_vel[2],
    ]
}

fn normalize_quat(q: [f32; 4]) -> [f32; 4] {
    let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if norm < 1e-6 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let sign = if q[0] < 0.0 { -1.0 } else { 1.0 };
    [
        sign * q[0] / norm,
        sign * q[1] / norm,
        sign * q[2] / norm,
        sign * q[3] / norm,
    ]
}

fn geodesic_angle_deg(q1: [f32; 4], q2: [f32; 4]) -> f64 {
    let dot = (q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3])
        .abs()
        .clamp(0.0, 1.0) as f64;
    2.0 * dot.acos() * (180.0 / std::f64::consts::PI)
}

fn build_pairs(
    scenes: &[&Vec<MultiBodyFrameJson>],
    device: &Device,
) -> Result<(Tensor<3>, Tensor<3>)> {
    let mut x_flat = Vec::new();
    let mut y_flat = Vec::new();
    let mut count = 0_usize;

    for scene in scenes {
        for w in scene.windows(2) {
            if w[0].bodies.len() != NUM_BODIES || w[1].bodies.len() != NUM_BODIES {
                continue;
            }
            for b in 0..NUM_BODIES {
                let s0 = body_to_vec(&w[0].bodies[b]);
                let s1 = body_to_vec(&w[1].bodies[b]);
                x_flat.extend_from_slice(&s0);
                for k in 0..STATE_DIM {
                    y_flat.push(s1[k] - s0[k]);
                }
            }
            count += 1;
        }
    }

    anyhow::ensure!(count > 0, "No multi-body state pairs found");
    let x = Tensor::<1>::from_floats(x_flat.as_slice(), device)
        .reshape([count, NUM_BODIES, STATE_DIM]);
    let y = Tensor::<1>::from_floats(y_flat.as_slice(), device)
        .reshape([count, NUM_BODIES, STATE_DIM]);
    Ok((x, y))
}

/// Train and evaluate Stage 12 `MultiBodyGNN` on a Blender 6-DoF multi-body JSONL dataset.
pub fn train_and_evaluate_multibody_6dof(
    jsonl_path: impl AsRef<Path>,
    model_output_path: impl AsRef<Path>,
    report_output_path: impl AsRef<Path>,
    max_epochs: usize,
    device: Device,
) -> Result<(Vec<TrainingMetrics>, MultiBodyEvaluationReport)> {
    println!("=== Stage 12: Multi-Body 6-DoF Graph Neural Network ===");
    let file = File::open(jsonl_path.as_ref())
        .with_context(|| format!("Failed to open {}", jsonl_path.as_ref().display()))?;
    let mut scenes_map: BTreeMap<String, Vec<MultiBodyFrameJson>> = BTreeMap::new();
    for line in BufReader::new(file).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let rec: MultiBodyFrameJson = serde_json::from_str(&line)?;
        scenes_map.entry(rec.sim_id.clone()).or_default().push(rec);
    }
    for frames in scenes_map.values_mut() {
        frames.sort_by_key(|r| r.frame);
    }

    let all_scenes: Vec<&Vec<MultiBodyFrameJson>> = scenes_map.values().collect();
    let total = all_scenes.len();
    anyhow::ensure!(total >= 10, "Need at least 10 scenes, found {total}");

    let n_train_s = (total * 70) / 100;
    let n_val_s = (total * 20) / 100;
    let train_scenes = &all_scenes[..n_train_s];
    let val_scenes = &all_scenes[n_train_s..n_train_s + n_val_s];
    let test_scenes = &all_scenes[n_train_s + n_val_s..];
    println!(
        "  Scenes split: {} train / {} val / {} test ({} bodies/scene)",
        train_scenes.len(),
        val_scenes.len(),
        test_scenes.len(),
        NUM_BODIES
    );

    let device_ad = device.clone().autodiff();
    let (train_x, train_y) = build_pairs(train_scenes, &device_ad)?;
    let (val_x, val_y) = build_pairs(val_scenes, &device)?;
    let n_train = train_x.shape().dims::<3>()[0];
    let n_val = val_x.shape().dims::<3>()[0];
    println!("  Transitions: {n_train} train, {n_val} val");

    // Weight pos(3)=10, vel(3)=1, quat(4)=10, ang_vel(3)=0.5 so position & rotation get sharp supervision
    let weights_arr: [f32; STATE_DIM] = [10.0, 10.0, 10.0, 1.0, 1.0, 1.0, 10.0, 10.0, 10.0, 10.0, 0.5, 0.5, 0.5];
    let loss_weights_ad = Tensor::<1>::from_floats(weights_arr.as_slice(), &device_ad)
        .reshape([1, 1, STATE_DIM]);
    let loss_weights = Tensor::<1>::from_floats(weights_arr.as_slice(), &device)
        .reshape([1, 1, STATE_DIM]);

    let mut model = MultiBodyGNN::new(&device_ad);
    let mut optimizer: ModuleOptimizer = AdamWConfig::new().with_weight_decay(1e-4).init();

    let batch_size = 64_usize;
    let lr = 2e-3_f64;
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
                .slice([start..end, 0..NUM_BODIES, 0..STATE_DIM])
                .require_grad();
            let by = train_y
                .clone()
                .slice([start..end, 0..NUM_BODIES, 0..STATE_DIM]);

            let pred = model.forward(bx);
            let loss = ((pred - by).powf_scalar(2.0) * loss_weights_ad.clone()).mean();
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optimizer.step(lr, model.clone(), grads);
            total_train += loss.into_scalar::<f32>() * (end - start) as f32;
        }
        let train_loss = total_train / n_train as f32;

        let model_valid = model.valid();
        let val_pred = model_valid.forward(val_x.clone());
        let val_loss = ((val_pred - val_y.clone()).powf_scalar(2.0) * loss_weights.clone())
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

    // Reload best model and evaluate 1-step & 10-step autoregressive 6-DoF rollouts on held-out scenes
    let mut best_model = MultiBodyGNN::new(&device);
    let mut store = BurnpackStore::from_file(model_output_path.as_ref());
    best_model.load_from(&mut store)?;
    let valid_model = best_model.valid();

    let mut s1_pos_sq = 0.0_f64;
    let mut s1_pos_n = 0_usize;
    let mut s1_rot_sum = 0.0_f64;
    let mut s1_rot_n = 0_usize;

    let mut r10_pos_sq = 0.0_f64;
    let mut r10_pos_n = 0_usize;
    let mut r10_rot_sum = 0.0_f64;
    let mut r10_rot_n = 0_usize;

    let mut preview_scenes = Vec::new();

    for (scene_idx, scene) in test_scenes.iter().enumerate() {
        // 1-step evaluation across all transitions in scene
        let (sx, _) = build_pairs(&[*scene], &device)?;
        let deltas = valid_model
            .forward(sx)
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        for (t, w) in scene.windows(2).enumerate() {
            for b in 0..NUM_BODIES {
                let s0 = body_to_vec(&w[0].bodies[b]);
                let s1 = body_to_vec(&w[1].bodies[b]);
                let off = (t * NUM_BODIES + b) * STATE_DIM;
                for k in 0..3 {
                    let pred_p = s0[k] + deltas[off + k];
                    s1_pos_sq += ((pred_p - s1[k]) as f64).powi(2);
                    s1_pos_n += 1;
                }
                let pred_q = normalize_quat([
                    s0[6] + deltas[off + 6],
                    s0[7] + deltas[off + 7],
                    s0[8] + deltas[off + 8],
                    s0[9] + deltas[off + 9],
                ]);
                let true_q = [s1[6], s1[7], s1[8], s1[9]];
                s1_rot_sum += geodesic_angle_deg(true_q, pred_q);
                s1_rot_n += 1;
            }
        }

        // Autoregressive rollout from frame 0 (up to 40 frames for preview, metrics @ step 10)
        let rollout_len = scene.len().saturating_sub(1).min(40);
        let mut cur_state: [[f32; STATE_DIM]; NUM_BODIES] = [
            body_to_vec(&scene[0].bodies[0]),
            body_to_vec(&scene[0].bodies[1]),
            body_to_vec(&scene[0].bodies[2]),
        ];

        let mut preview_frames = Vec::new();
        for step in 1..=rollout_len {
            let mut flat = Vec::with_capacity(NUM_BODIES * STATE_DIM);
            for b in 0..NUM_BODIES {
                flat.extend_from_slice(&cur_state[b]);
            }
            let inp = Tensor::<1>::from_floats(flat.as_slice(), &device)
                .reshape([1, NUM_BODIES, STATE_DIM]);
            let d = valid_model
                .forward(inp)
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| anyhow::anyhow!("{e}"))?;

            for b in 0..NUM_BODIES {
                let off = b * STATE_DIM;
                for k in 0..STATE_DIM {
                    cur_state[b][k] += d[off + k];
                }
                // Ground plane floor constraint for 0.4m cube center (z >= 0.20m)
                if cur_state[b][2] < 0.20 {
                    cur_state[b][2] = 0.20;
                    if cur_state[b][5] < 0.0 {
                        cur_state[b][5] *= -0.45;
                    }
                }
                let qn = normalize_quat([
                    cur_state[b][6],
                    cur_state[b][7],
                    cur_state[b][8],
                    cur_state[b][9],
                ]);
                cur_state[b][6..10].copy_from_slice(&qn);
            }

            let gt = &scene[step];
            if step == 10 {
                for b in 0..NUM_BODIES {
                    for k in 0..3 {
                        r10_pos_sq += ((cur_state[b][k] - gt.bodies[b].pos[k]) as f64).powi(2);
                        r10_pos_n += 1;
                    }
                    let pred_q = [cur_state[b][6], cur_state[b][7], cur_state[b][8], cur_state[b][9]];
                    r10_rot_sum += geodesic_angle_deg(gt.bodies[b].quat, pred_q);
                    r10_rot_n += 1;
                }
            }

            if scene_idx < 3 {
                preview_frames.push(MultiBodyPreviewFrame {
                    true_pos: [gt.bodies[0].pos, gt.bodies[1].pos, gt.bodies[2].pos],
                    true_quat: [gt.bodies[0].quat, gt.bodies[1].quat, gt.bodies[2].quat],
                    pred_pos: [
                        [cur_state[0][0], cur_state[0][1], cur_state[0][2]],
                        [cur_state[1][0], cur_state[1][1], cur_state[1][2]],
                        [cur_state[2][0], cur_state[2][1], cur_state[2][2]],
                    ],
                    pred_quat: [
                        [cur_state[0][6], cur_state[0][7], cur_state[0][8], cur_state[0][9]],
                        [cur_state[1][6], cur_state[1][7], cur_state[1][8], cur_state[1][9]],
                        [cur_state[2][6], cur_state[2][7], cur_state[2][8], cur_state[2][9]],
                    ],
                });
            }
        }

        if scene_idx < 3 {
            preview_scenes.push(MultiBodyPreviewScene {
                sim_id: scene[0].sim_id.clone(),
                rollout_steps: rollout_len,
                frames: preview_frames,
            });
        }
    }

    let report = MultiBodyEvaluationReport {
        num_test_scenes: test_scenes.len(),
        num_bodies: NUM_BODIES,
        step1_pos_rmse_m: (s1_pos_sq / s1_pos_n.max(1) as f64).sqrt(),
        step1_rot_err_deg: s1_rot_sum / s1_rot_n.max(1) as f64,
        rollout10_pos_rmse_m: (r10_pos_sq / r10_pos_n.max(1) as f64).sqrt(),
        rollout10_rot_err_deg: r10_rot_sum / r10_rot_n.max(1) as f64,
        preview_scenes,
    };

    std::fs::write(
        report_output_path.as_ref(),
        serde_json::to_string_pretty(&report)?,
    )?;

    println!(
        "\n=== Held-Out Test Set Multi-Body 6-DoF GNN Results ({} scenes × 3 cubes) ===",
        report.num_test_scenes
    );
    println!(
        "  1-step  : Pos RMSE = {:.4} m, Geodesic Rot Error = {:.2}°",
        report.step1_pos_rmse_m, report.step1_rot_err_deg
    );
    println!(
        "  10-step : Pos RMSE = {:.4} m, Geodesic Rot Error = {:.2}°",
        report.rollout10_pos_rmse_m, report.rollout10_rot_err_deg
    );

    Ok((history, report))
}
