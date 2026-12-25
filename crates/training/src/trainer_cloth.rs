//! Stage 13 Cloth MeshGraphNets trainer & rollout evaluator.

use crate::TrainingMetrics;
use anyhow::{Context, Result};
use burn::{
    module::Module,
    optim::{AdamWConfig, GradientsParams, ModuleOptimizer},
    tensor::{Device, Tensor},
};
use burn_store::{BurnpackStore, ModuleSnapshot};
use model::ClothMeshGNN;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
struct ClothFrameJson {
    sim_id: String,
    frame: usize,
    edges: Vec<[usize; 2]>,
    pinned: Vec<usize>,
    wind: [f32; 3],
    pos: Vec<[f32; 3]>,
    vel: Vec<[f32; 3]>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClothPreviewFrame {
    pub true_pos: Vec<[f32; 3]>,
    pub pred_pos: Vec<[f32; 3]>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClothPreviewClip {
    pub sim_id: String,
    pub wind: [f32; 3],
    pub frames: Vec<ClothPreviewFrame>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClothEvaluationReport {
    pub num_test_clips: usize,
    pub num_vertices: usize,
    pub num_edges: usize,
    pub edges: Vec<[usize; 2]>,
    pub pinned: Vec<usize>,
    pub step1_pos_rmse_cm: f64,
    pub rollout10_pos_rmse_cm: f64,
    pub preview_clips: Vec<ClothPreviewClip>,
}

fn frame_to_node_features(frame: &ClothFrameJson, pinned_set: &HashSet<usize>) -> Vec<f32> {
    let mut out = Vec::with_capacity(frame.pos.len() * ClothMeshGNN::NODE_DIM);
    for i in 0..frame.pos.len() {
        let p = frame.pos[i];
        let v = frame.vel[i];
        let pin = if pinned_set.contains(&i) { 1.0_f32 } else { 0.0_f32 };
        out.extend_from_slice(&[
            p[0], p[1], p[2],
            v[0], v[1], v[2],
            pin,
            frame.wind[0], frame.wind[1], frame.wind[2],
        ]);
    }
    out
}

fn build_cloth_pairs(
    clips: &[&Vec<ClothFrameJson>],
    num_verts: usize,
    pinned_set: &HashSet<usize>,
    device: &Device,
) -> Result<(Tensor<3>, Tensor<3>)> {
    let mut x_flat = Vec::new();
    let mut y_flat = Vec::new();
    let mut count = 0_usize;

    for clip in clips {
        for w in clip.windows(2) {
            if w[0].pos.len() != num_verts || w[1].pos.len() != num_verts {
                continue;
            }
            x_flat.extend_from_slice(&frame_to_node_features(&w[0], pinned_set));
            for i in 0..num_verts {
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

    anyhow::ensure!(count > 0, "No cloth transition pairs found");
    let x = Tensor::<1>::from_floats(x_flat.as_slice(), device)
        .reshape([count, num_verts, ClothMeshGNN::NODE_DIM]);
    let y = Tensor::<1>::from_floats(y_flat.as_slice(), device)
        .reshape([count, num_verts, ClothMeshGNN::OUT_DIM]);
    Ok((x, y))
}

/// Train and evaluate Stage 13 `ClothMeshGNN` on a Blender Cloth+Wind JSONL dataset.
pub fn train_and_evaluate_cloth_mesh(
    jsonl_path: impl AsRef<Path>,
    model_output_path: impl AsRef<Path>,
    report_output_path: impl AsRef<Path>,
    max_epochs: usize,
    device: Device,
) -> Result<(Vec<TrainingMetrics>, ClothEvaluationReport)> {
    println!("=== Stage 13: Cloth MeshGraphNets (Deformable Mesh GNN) ===");
    let file = File::open(jsonl_path.as_ref())
        .with_context(|| format!("Failed to open {}", jsonl_path.as_ref().display()))?;
    let mut clips_map: BTreeMap<String, Vec<ClothFrameJson>> = BTreeMap::new();
    for line in BufReader::new(file).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let rec: ClothFrameJson = serde_json::from_str(&line)?;
        clips_map.entry(rec.sim_id.clone()).or_default().push(rec);
    }
    for frames in clips_map.values_mut() {
        frames.sort_by_key(|r| r.frame);
    }

    let all_clips: Vec<&Vec<ClothFrameJson>> = clips_map.values().collect();
    let total = all_clips.len();
    anyhow::ensure!(total >= 10, "Need at least 10 cloth clips, found {total}");

    let first_frame = &all_clips[0][0];
    let num_verts = first_frame.pos.len();
    let edges = first_frame.edges.clone();
    let pinned = first_frame.pinned.clone();
    let pinned_set: HashSet<usize> = pinned.iter().copied().collect();

    let n_train_c = (total * 70) / 100;
    let n_val_c = (total * 20) / 100;
    let train_clips = &all_clips[..n_train_c];
    let val_clips = &all_clips[n_train_c..n_train_c + n_val_c];
    let test_clips = &all_clips[n_train_c + n_val_c..];
    println!(
        "  Cloth mesh: {} vertices, {} edges, {} pinned | split: {} train / {} val / {} test",
        num_verts,
        edges.len(),
        pinned.len(),
        train_clips.len(),
        val_clips.len(),
        test_clips.len()
    );

    let device_ad = device.clone().autodiff();
    let (train_x, train_y) = build_cloth_pairs(train_clips, num_verts, &pinned_set, &device_ad)?;
    let (val_x, val_y) = build_cloth_pairs(val_clips, num_verts, &pinned_set, &device)?;
    let n_train = train_x.shape().dims::<3>()[0];
    let n_val = val_x.shape().dims::<3>()[0];
    println!("  Transitions: {n_train} train, {n_val} val");

    // Emphasize vertex position deltas (100x) alongside velocity deltas (1x)
    let w_arr: [f32; 6] = [100.0, 100.0, 100.0, 1.0, 1.0, 1.0];
    let lw_ad = Tensor::<1>::from_floats(w_arr.as_slice(), &device_ad).reshape([1, 1, 6]);
    let lw = Tensor::<1>::from_floats(w_arr.as_slice(), &device).reshape([1, 1, 6]);

    let mut model = ClothMeshGNN::new(&device_ad);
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
                .slice([start..end, 0..num_verts, 0..ClothMeshGNN::NODE_DIM])
                .require_grad();
            let by = train_y
                .clone()
                .slice([start..end, 0..num_verts, 0..ClothMeshGNN::OUT_DIM]);

            let pred = model.forward(bx, &edges);
            let loss = ((pred - by).powf_scalar(2.0) * lw_ad.clone()).mean();
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optimizer.step(lr, model.clone(), grads);
            total_train += loss.into_scalar::<f32>() * (end - start) as f32;
        }
        let train_loss = total_train / n_train as f32;

        let model_valid = model.valid();
        let val_pred = model_valid.forward(val_x.clone(), &edges);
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

    // Reload best model and evaluate 1-step & 10-step deformable cloth rollout
    let mut best_model = ClothMeshGNN::new(&device);
    let mut store = BurnpackStore::from_file(model_output_path.as_ref());
    best_model.load_from(&mut store)?;
    let valid_model = best_model.valid();

    let mut s1_sq = 0.0_f64;
    let mut s1_n = 0_usize;
    let mut r10_sq = 0.0_f64;
    let mut r10_n = 0_usize;
    let mut preview_clips = Vec::new();

    for (clip_idx, clip) in test_clips.iter().enumerate() {
        // 1-step vertex RMSE
        let (cx, _) = build_cloth_pairs(&[*clip], num_verts, &pinned_set, &device)?;
        let deltas = valid_model
            .forward(cx, &edges)
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        for (t, w) in clip.windows(2).enumerate() {
            for v in 0..num_verts {
                if pinned_set.contains(&v) {
                    continue;
                }
                let off = (t * num_verts + v) * 6;
                for k in 0..3 {
                    let pred_p = w[0].pos[v][k] + deltas[off + k];
                    s1_sq += ((pred_p - w[1].pos[v][k]) as f64).powi(2);
                    s1_n += 1;
                }
            }
        }

        // Autoregressive rollout (up to 35 frames for preview, metric at step 10)
        let rollout_len = clip.len().saturating_sub(1).min(35);
        let mut cur_pos = clip[0].pos.clone();
        let mut cur_vel = clip[0].vel.clone();
        let wind = clip[0].wind;
        let mut preview_frames = Vec::new();

        for step in 1..=rollout_len {
            let mut feats = Vec::with_capacity(num_verts * ClothMeshGNN::NODE_DIM);
            for v in 0..num_verts {
                let pin = if pinned_set.contains(&v) { 1.0_f32 } else { 0.0_f32 };
                feats.extend_from_slice(&[
                    cur_pos[v][0], cur_pos[v][1], cur_pos[v][2],
                    cur_vel[v][0], cur_vel[v][1], cur_vel[v][2],
                    pin,
                    wind[0], wind[1], wind[2],
                ]);
            }
            let inp = Tensor::<1>::from_floats(feats.as_slice(), &device)
                .reshape([1, num_verts, ClothMeshGNN::NODE_DIM]);
            let d = valid_model
                .forward(inp, &edges)
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| anyhow::anyhow!("{e}"))?;

            for v in 0..num_verts {
                if pinned_set.contains(&v) {
                    cur_pos[v] = clip[step].pos[v];
                    cur_vel[v] = [0.0, 0.0, 0.0];
                } else {
                    let off = v * 6;
                    for k in 0..3 {
                        cur_pos[v][k] += d[off + k];
                        cur_vel[v][k] += d[off + 3 + k];
                    }
                }
            }

            if step == 10 {
                for v in 0..num_verts {
                    if pinned_set.contains(&v) {
                        continue;
                    }
                    for k in 0..3 {
                        r10_sq += ((cur_pos[v][k] - clip[step].pos[v][k]) as f64).powi(2);
                        r10_n += 1;
                    }
                }
            }

            if clip_idx < 3 {
                preview_frames.push(ClothPreviewFrame {
                    true_pos: clip[step].pos.clone(),
                    pred_pos: cur_pos.clone(),
                });
            }
        }

        if clip_idx < 3 {
            preview_clips.push(ClothPreviewClip {
                sim_id: clip[0].sim_id.clone(),
                wind,
                frames: preview_frames,
            });
        }
    }

    let report = ClothEvaluationReport {
        num_test_clips: test_clips.len(),
        num_vertices: num_verts,
        num_edges: edges.len(),
        edges,
        pinned,
        step1_pos_rmse_cm: (s1_sq / s1_n.max(1) as f64).sqrt() * 100.0,
        rollout10_pos_rmse_cm: (r10_sq / r10_n.max(1) as f64).sqrt() * 100.0,
        preview_clips,
    };

    std::fs::write(
        report_output_path.as_ref(),
        serde_json::to_string_pretty(&report)?,
    )?;

    println!(
        "\n=== Held-Out Test Set Cloth MeshGraphNets Results ({} clips × {} verts) ===",
        report.num_test_clips, report.num_vertices
    );
    println!("  1-step  Vertex RMSE : {:.3} cm", report.step1_pos_rmse_cm);
    println!("  10-step Vertex RMSE : {:.3} cm", report.rollout10_pos_rmse_cm);

    Ok((history, report))
}
