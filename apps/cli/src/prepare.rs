//! Data preparation for smoke test

use crate::experiment::{
    create_run_dir, publish_latest_run, ExperimentManifest, DEFAULT_SPLIT_SEED,
};
use anyhow::{Context, Result};
use dataset::{
    compute_statistics, extract_features_with_metadata, jsonl_to_parquet, normalize_features,
    split_by_simulation, SplitRatio, MODEL_INPUT_FEATURES, MODEL_TARGET_FEATURES,
};
use ingest::JsonlReader;
use polars::prelude::*;
use std::path::{Path, PathBuf};
use std::time::SystemTime;
use validation::validate_all;

pub fn prepare_smoke_data(
    explicit_jsonl_path: Option<&Path>,
    explicit_run_dir: Option<&Path>,
) -> Result<PathBuf> {
    println!("=== Preparing Smoke Test Data ===\n");

    let jsonl_path = resolve_jsonl_path(explicit_jsonl_path)?;
    println!("Input JSONL: {}", jsonl_path.display());

    // Invalid physics data must never enter the training pipeline.
    println!("Step 0: Validating source data...");
    let records = JsonlReader::new(&jsonl_path)
        .read_all()
        .context("Failed to read JSONL for validation")?;
    let report = validate_all(&records);
    if !report.is_valid() {
        report.print_summary();
        anyhow::bail!("Source validation failed; no experiment artifacts were created");
    }
    println!("  ✓ {} records validated", records.len());

    let output_dir = create_run_dir(explicit_run_dir)?;
    println!("Experiment directory: {}", output_dir.display());

    // Step 1: JSONL → Parquet
    println!("Step 1: Converting JSONL to Parquet...");
    let raw_parquet = output_dir.join("raw.parquet");
    jsonl_to_parquet(&jsonl_path, &raw_parquet)?;
    println!("  ✓ {}", raw_parquet.display());

    // Step 2: Read raw parquet
    println!("\nStep 2: Loading raw data...");
    let file = std::fs::File::open(&raw_parquet)?;
    let df = ParquetReader::new(file)
        .finish()
        .map_err(|e| anyhow::anyhow!("Failed to read: {}", e))?;
    println!("  ✓ {} records", df.height());

    // Step 3: Split by simulation
    println!("\nStep 3: Splitting by simulation...");
    let split_ratio = SplitRatio::standard();
    let split = split_by_simulation(&df, split_ratio, DEFAULT_SPLIT_SEED)?;
    println!(
        "  ✓ Train: {} sims, {} records",
        split.train_sim_ids.len(),
        split.train.height()
    );
    println!(
        "  ✓ Val:   {} sims, {} records",
        split.val_sim_ids.len(),
        split.val.height()
    );
    println!(
        "  ✓ Test:  {} sims, {} records",
        split.test_sim_ids.len(),
        split.test.height()
    );

    // Step 4: Extract features and normalize
    println!("\nStep 4: Extracting and normalizing features...");

    // Train
    let (train_metadata, train_inputs, train_targets) =
        extract_features_with_metadata(&split.train)?;
    let stats = compute_statistics(&train_inputs, &MODEL_INPUT_FEATURES)?;
    let train_norm = normalize_features(&train_inputs, &stats, &MODEL_INPUT_FEATURES)?;
    let stats_path = output_dir.join("normalization_stats.json");
    stats.save_json(&stats_path)?;
    println!("  ✓ Normalization stats: {}", stats_path.display());

    let train_final = assemble_dataset(&train_metadata, &train_norm, &train_targets)?;

    let train_path = output_dir.join("train.parquet");
    let mut file = std::fs::File::create(&train_path)?;
    ParquetWriter::new(&mut file).finish(&mut train_final.clone())?;
    println!(
        "  ✓ Train: {} ({} samples)",
        train_path.display(),
        train_final.height()
    );

    // Val
    let (val_metadata, val_inputs, val_targets) = extract_features_with_metadata(&split.val)?;
    let val_norm = normalize_features(&val_inputs, &stats, &MODEL_INPUT_FEATURES)?;
    let val_final = assemble_dataset(&val_metadata, &val_norm, &val_targets)?;

    let val_path = output_dir.join("validation.parquet");
    let mut file = std::fs::File::create(&val_path)?;
    ParquetWriter::new(&mut file).finish(&mut val_final.clone())?;
    println!(
        "  ✓ Val:   {} ({} samples)",
        val_path.display(),
        val_final.height()
    );

    // Test
    let (test_metadata, test_inputs, test_targets) = extract_features_with_metadata(&split.test)?;
    let test_norm = normalize_features(&test_inputs, &stats, &MODEL_INPUT_FEATURES)?;
    let test_final = assemble_dataset(&test_metadata, &test_norm, &test_targets)?;

    let test_path = output_dir.join("test.parquet");
    let mut file = std::fs::File::create(&test_path)?;
    ParquetWriter::new(&mut file).finish(&mut test_final.clone())?;
    println!(
        "  ✓ Test:  {} ({} samples)",
        test_path.display(),
        test_final.height()
    );

    let mut manifest = ExperimentManifest::new(
        &output_dir,
        &jsonl_path,
        [split_ratio.train, split_ratio.val, split_ratio.test],
        &MODEL_INPUT_FEATURES,
        &MODEL_TARGET_FEATURES,
        split.train_sim_ids,
        split.val_sim_ids,
        split.test_sim_ids,
    )?;
    manifest.record_artifact("raw_data", &output_dir, &raw_parquet)?;
    manifest.record_artifact("normalization_stats", &output_dir, &stats_path)?;
    manifest.record_artifact("train_data", &output_dir, &train_path)?;
    manifest.record_artifact("validation_data", &output_dir, &val_path)?;
    manifest.record_artifact("test_data", &output_dir, &test_path)?;
    manifest.save(&output_dir)?;
    publish_latest_run(&output_dir)?;

    println!("\n✅ Experiment data ready: {}", output_dir.display());
    println!(
        "\nNext: cargo run --bin physics-ai-cli -- smoke-test {}",
        output_dir.display()
    );

    Ok(output_dir)
}

fn assemble_dataset(
    metadata: &DataFrame,
    normalized_inputs: &DataFrame,
    targets: &DataFrame,
) -> Result<DataFrame> {
    let height = normalized_inputs.height();
    if metadata.height() != height || targets.height() != height {
        anyhow::bail!(
            "Metadata/features/targets are misaligned: {}/{}/{} rows",
            metadata.height(),
            height,
            targets.height()
        );
    }

    let mut columns = vec![
        metadata
            .column("simulation_id")?
            .clone()
            .with_name("sim_id".into()),
        metadata.column("object_id")?.clone(),
        metadata
            .column("frame")?
            .clone()
            .with_name("frame_num".into()),
    ];
    columns.extend(normalized_inputs.columns().iter().cloned());
    columns.extend(targets.columns().iter().cloned());
    Ok(DataFrame::new(height, columns)?)
}

fn resolve_jsonl_path(explicit_path: Option<&Path>) -> Result<PathBuf> {
    if let Some(path) = explicit_path {
        if path.is_file() {
            return Ok(path.to_path_buf());
        }
        anyhow::bail!("JSONL file not found: {}", path.display());
    }

    if let Some(path) = std::env::var_os("SMOKE_JSONL").map(PathBuf::from) {
        if path.is_file() {
            return Ok(path);
        }
        anyhow::bail!("SMOKE_JSONL file not found: {}", path.display());
    }

    let data_root = std::env::var_os("DATA_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/Volumes/KENANAY/physics-ai-data"));
    let smoke_dir = data_root.join("raw/smoke-v1");

    if let Some(run_id) = std::env::var_os("RUN_ID") {
        let path = smoke_dir.join(format!("smoke_{}.jsonl", run_id.to_string_lossy()));
        if path.is_file() {
            return Ok(path);
        }
        anyhow::bail!("RUN_ID JSONL file not found: {}", path.display());
    }

    let mut candidates = std::fs::read_dir(&smoke_dir)
        .with_context(|| format!("Cannot read smoke data directory: {}", smoke_dir.display()))?
        .filter_map(|entry| entry.ok())
        .filter(|entry| {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            entry.path().is_file() && name.starts_with("smoke_") && name.ends_with(".jsonl")
        })
        .map(|entry| {
            let modified = entry
                .metadata()
                .and_then(|metadata| metadata.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            (modified, entry.path())
        })
        .collect::<Vec<_>>();
    candidates.sort_by_key(|(modified, _)| *modified);

    candidates.pop().map(|(_, path)| path).ok_or_else(|| {
        anyhow::anyhow!(
            "No smoke_*.jsonl file found in {}. Pass a path to `prepare` or set SMOKE_JSONL.",
            smoke_dir.display()
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_source_creates_no_experiment_artifacts() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let input = directory.path().join("invalid.jsonl");
        let run_dir = directory.path().join("must-not-exist");
        let invalid_record = r#"{"schema_version":"1.3.0","simulation_id":"sim-1","object_id":"ball-1","frame":0,"time_s":0.0,"dt_s":0.016,"position_m":[0.0,0.0,2.0],"velocity_m_s":[0.0,0.0,0.0],"gravity_m_s2":[0.0,0.0,-9.81],"mass_kg":-1.0,"friction":0.0,"restitution":0.8,"coordinate_system":"Z_UP","source":"analytic"}"#;
        std::fs::write(&input, format!("{invalid_record}\n"))?;

        let result = prepare_smoke_data(Some(&input), Some(&run_dir));
        let error = result.expect_err("invalid physics must be rejected");
        assert!(error.to_string().contains("Source validation failed"));
        assert!(!run_dir.exists());
        Ok(())
    }
}
