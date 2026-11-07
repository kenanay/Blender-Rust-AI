#!/usr/bin/env rust-script
//! Script to prepare smoke test data (JSONL → Parquet)
//!
//! ```cargo
//! [dependencies]
//! dataset = { path = "../crates/dataset" }
//! anyhow = "1.0"
//! ```

use anyhow::Result;
use dataset::{convert_jsonl_to_parquet, split_parquet_by_simulation, compute_features, normalize_features};
use std::path::PathBuf;

fn main() -> Result<()> {
    println!("=== Preparing Smoke Test Data ===\n");
    
    // Input JSONL
    let jsonl_path = PathBuf::from("/Volumes/KENANAY/physics-ai-data/raw/smoke-v1/smoke.jsonl");
    
    // Output directory
    let output_dir = PathBuf::from("output/smoke_test");
    std::fs::create_dir_all(&output_dir)?;
    
    // Step 1: Convert JSONL to Parquet
    println!("Step 1: Converting JSONL to Parquet...");
    let raw_parquet = output_dir.join("raw.parquet");
    convert_jsonl_to_parquet(&jsonl_path, &raw_parquet)?;
    println!("  ✓ Created: {}", raw_parquet.display());
    
    // Step 2: Split by simulation
    println!("\nStep 2: Splitting by simulation...");
    let (train_path, val_path, test_path) = split_parquet_by_simulation(&raw_parquet, &output_dir, 0.7, 0.2, 42)?;
    println!("  ✓ Train: {}", train_path.display());
    println!("  ✓ Val:   {}", val_path.display());
    println!("  ✓ Test:  {}", test_path.display());
    
    // Step 3: Compute features
    println!("\nStep 3: Computing features...");
    let train_features = output_dir.join("train_raw_features.parquet");
    let val_features = output_dir.join("val_raw_features.parquet");
    let test_features = output_dir.join("test_raw_features.parquet");
    
    compute_features(&train_path, &train_features)?;
    compute_features(&val_path, &val_features)?;
    compute_features(&test_path, &test_features)?;
    println!("  ✓ Features computed");
    
    // Step 4: Normalize
    println!("\nStep 4: Normalizing...");
    let train_final = output_dir.join("train_features.parquet");
    let val_final = output_dir.join("val_features.parquet");
    let test_final = output_dir.join("test_features.parquet");
    
    normalize_features(&train_features, &val_features, &test_features, &train_final, &val_final, &test_final)?;
    println!("  ✓ Train: {}", train_final.display());
    println!("  ✓ Val:   {}", val_final.display());
    println!("  ✓ Test:  {}", test_final.display());
    
    println!("\n✅ Smoke test data ready!");
    println!("\nRun: cargo run --bin physics-ai-cli smoke-test");
    
    Ok(())
}
