//! Data preparation for smoke test

use anyhow::Result;
use dataset::{jsonl_to_parquet, split_by_simulation, extract_features, compute_statistics, normalize_features, SplitRatio, MODEL_INPUT_FEATURES};
use polars::prelude::*;
use std::path::PathBuf;

pub fn prepare_smoke_data() -> Result<()> {
    println!("=== Preparing Smoke Test Data ===\n");
    
    let jsonl_path = PathBuf::from("/Volumes/KENANAY/physics-ai-data/raw/smoke-v1/smoke.jsonl");
    let output_dir = PathBuf::from("output/smoke_test");
    std::fs::create_dir_all(&output_dir)?;
    
    // Step 1: JSONL → Parquet
    println!("Step 1: Converting JSONL to Parquet...");
    let raw_parquet = output_dir.join("raw.parquet");
    jsonl_to_parquet(&jsonl_path, &raw_parquet)?;
    println!("  ✓ {}", raw_parquet.display());
    
    // Step 2: Read raw parquet
    println!("\nStep 2: Loading raw data...");
    let file = std::fs::File::open(&raw_parquet)?;
    let df = ParquetReader::new(file).finish().map_err(|e| anyhow::anyhow!("Failed to read: {}", e))?;
    println!("  ✓ {} records", df.height());
    
    // Step 3: Split by simulation
    println!("\nStep 3: Splitting by simulation...");
    let split = split_by_simulation(
        &df,
        SplitRatio { train: 0.7, val: 0.2, test: 0.1 },
        42,
    )?;
    println!("  ✓ Train: {} sims, {} records", split.train_sim_ids.len(), split.train.height());
    println!("  ✓ Val:   {} sims, {} records", split.val_sim_ids.len(), split.val.height());
    println!("  ✓ Test:  {} sims, {} records", split.test_sim_ids.len(), split.test.height());
    
    // Step 4: Extract features and normalize
    println!("\nStep 4: Extracting and normalizing features...");
    
    // Train
    let (train_inputs, train_targets) = extract_features(&split.train)?;
    let stats = compute_statistics(&train_inputs, &MODEL_INPUT_FEATURES)?;
    let train_norm = normalize_features(&train_inputs, &stats, &MODEL_INPUT_FEATURES)?;
    
    // Keep simulation_id and frame for rollout evaluation
    // extract_features creates shifted data, so height differs. Slice to match.
    let actual_height = train_norm.height();
    let train_sim_id = split.train.column("simulation_id")?.head(Some(actual_height)).clone();
    let train_frame = split.train.column("frame")?.head(Some(actual_height)).clone();
    
    let mut train_cols = vec![train_sim_id.with_name("sim_id".into()), train_frame.with_name("frame_num".into())];
    train_cols.extend(train_norm.columns().to_vec());
    for col in train_targets.columns() {
        train_cols.push(col.clone());
    }
    let train_final = DataFrame::new(actual_height, train_cols)?;
    
    let train_path = output_dir.join("train_features.parquet");
    let mut file = std::fs::File::create(&train_path)?;
    ParquetWriter::new(&mut file).finish(&mut train_final.clone())?;
    println!("  ✓ Train: {} ({} samples)", train_path.display(), train_final.height());
    
    // Val
    let (val_inputs, val_targets) = extract_features(&split.val)?;
    let val_norm = normalize_features(&val_inputs, &stats, &MODEL_INPUT_FEATURES)?;
    
    let actual_height = val_norm.height();
    let val_sim_id = split.val.column("simulation_id")?.head(Some(actual_height)).clone();
    let val_frame = split.val.column("frame")?.head(Some(actual_height)).clone();
    
    let mut val_cols = vec![val_sim_id.with_name("sim_id".into()), val_frame.with_name("frame_num".into())];
    val_cols.extend(val_norm.columns().to_vec());
    for col in val_targets.columns() {
        val_cols.push(col.clone());
    }
    let val_final = DataFrame::new(actual_height, val_cols)?;
    
    let val_path = output_dir.join("val_features.parquet");
    let mut file = std::fs::File::create(&val_path)?;
    ParquetWriter::new(&mut file).finish(&mut val_final.clone())?;
    println!("  ✓ Val:   {} ({} samples)", val_path.display(), val_final.height());
    
    // Test
    let (test_inputs, test_targets) = extract_features(&split.test)?;
    let test_norm = normalize_features(&test_inputs, &stats, &MODEL_INPUT_FEATURES)?;
    
    let actual_height = test_norm.height();
    let test_sim_id = split.test.column("simulation_id")?.head(Some(actual_height)).clone();
    let test_frame = split.test.column("frame")?.head(Some(actual_height)).clone();
    
    let mut test_cols = vec![test_sim_id.with_name("sim_id".into()), test_frame.with_name("frame_num".into())];
    test_cols.extend(test_norm.columns().to_vec());
    for col in test_targets.columns() {
        test_cols.push(col.clone());
    }
    let test_final = DataFrame::new(actual_height, test_cols)?;
    
    let test_path = output_dir.join("test_features.parquet");
    let mut file = std::fs::File::create(&test_path)?;
    ParquetWriter::new(&mut file).finish(&mut test_final.clone())?;
    println!("  ✓ Test:  {} ({} samples)", test_path.display(), test_final.height());
    
    println!("\n✅ Smoke test data ready!");
    println!("\nNext: cargo run --bin physics-ai-cli smoke-test");
    
    Ok(())
}
