//! Data loading from Parquet files to Burn tensors

use anyhow::{Context, Result};
use burn::tensor::{Device, Tensor};
use dataset::{MODEL_INPUT_FEATURES, MODEL_TARGET_FEATURES};
use polars::prelude::*;
use std::path::Path;

/// Load features and targets from a Parquet file
///
/// # Arguments
/// - `path`: Path to an experiment Parquet file (e.g., `train.parquet`)
/// - `device`: Burn device to place tensors on
///
/// # Returns
/// - `(features, targets)`: Tuple of [N, 13] and [N, 6] tensors
pub fn load_tensors_from_parquet(
    path: impl AsRef<Path>,
    device: &Device,
) -> Result<(Tensor<2>, Tensor<2>)> {
    let path = path.as_ref();

    // Read Parquet file - use ParquetReader directly
    let file = std::fs::File::open(path)
        .with_context(|| format!("Failed to open file: {}", path.display()))?;

    let df = ParquetReader::new(file)
        .finish()
        .map_err(|e| anyhow::anyhow!("Failed to read Parquet {}: {}", path.display(), e))?;

    let num_rows = df.height();
    if num_rows == 0 {
        anyhow::bail!("Parquet file contains no samples: {}", path.display());
    }

    // Burn reshape uses row-major order. Build each sample as
    // [feature_0, feature_1, ...] instead of concatenating whole columns.
    let features_data = dataframe_to_row_major(&df, &MODEL_INPUT_FEATURES, "feature")?;
    let targets_data = dataframe_to_row_major(&df, &MODEL_TARGET_FEATURES, "target")?;

    // Create tensors [num_rows, num_features/targets]
    let features = Tensor::<1>::from_floats(features_data.as_slice(), device)
        .reshape([num_rows, MODEL_INPUT_FEATURES.len()]);

    let targets = Tensor::<1>::from_floats(targets_data.as_slice(), device)
        .reshape([num_rows, MODEL_TARGET_FEATURES.len()]);

    Ok((features, targets))
}

fn dataframe_to_row_major(df: &DataFrame, column_names: &[&str], kind: &str) -> Result<Vec<f32>> {
    let columns = column_names
        .iter()
        .map(|name| {
            df.column(name)
                .map_err(|error| anyhow::anyhow!("Missing {kind} column '{name}': {error}"))?
                .f64()
                .map_err(|error| anyhow::anyhow!("{kind} column '{name}' must be Float64: {error}"))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut data = Vec::with_capacity(df.height() * columns.len());
    for row_idx in 0..df.height() {
        for (column, name) in columns.iter().zip(column_names) {
            let value = column.get(row_idx).ok_or_else(|| {
                anyhow::anyhow!("Null value in {kind} column '{name}' at row {row_idx}")
            })?;
            if !value.is_finite() {
                anyhow::bail!(
                    "Non-finite value in {kind} column '{name}' at row {row_idx}: {value}"
                );
            }
            data.push(value as f32);
        }
    }

    Ok(data)
}

/// Create batches from tensors
///
/// # Arguments
/// - `features`: [N, 13] input tensor
/// - `targets`: [N, 6] target tensor
/// - `batch_size`: Size of each batch
///
/// # Returns
/// - Vector of (features_batch, targets_batch) tuples
pub fn create_batches(
    features: Tensor<2>,
    targets: Tensor<2>,
    batch_size: usize,
) -> Vec<(Tensor<2>, Tensor<2>)> {
    assert!(batch_size > 0, "batch_size must be greater than zero");
    let num_samples = features.shape().dims::<2>()[0];
    let num_batches = num_samples.div_ceil(batch_size);

    let mut batches = Vec::new();

    for i in 0..num_batches {
        let start = i * batch_size;
        let end = (start + batch_size).min(num_samples);

        let features_batch = features.clone().slice([start..end, 0..13]);
        let targets_batch = targets.clone().slice([start..end, 0..6]);

        batches.push((features_batch, targets_batch));
    }

    batches
}

#[cfg(test)]
mod tests {
    use super::*;
    use polars::prelude::ParquetWriter;
    use std::fs;
    use tempfile::NamedTempFile;

    #[test]
    fn test_create_batches() {
        let device = Device::default();

        // Create dummy data: 100 samples
        let features_data: Vec<f32> = (0..100 * 13).map(|i| i as f32 * 0.1).collect();
        let targets_data: Vec<f32> = (0..100 * 6).map(|i| i as f32 * 0.01).collect();

        let features =
            Tensor::<1>::from_floats(features_data.as_slice(), &device).reshape([100, 13]);
        let targets = Tensor::<1>::from_floats(targets_data.as_slice(), &device).reshape([100, 6]);

        // Create batches of size 32
        let batches = create_batches(features, targets, 32);

        // Should have 4 batches (32, 32, 32, 4)
        assert_eq!(batches.len(), 4);

        // First 3 batches should be full
        for (feat_batch, tgt_batch) in batches.iter().take(3) {
            assert_eq!(feat_batch.shape().dims::<2>()[0], 32);
            assert_eq!(feat_batch.shape().dims::<2>()[1], 13);
            assert_eq!(tgt_batch.shape().dims::<2>()[0], 32);
            assert_eq!(tgt_batch.shape().dims::<2>()[1], 6);
        }

        // Last batch should have 4 samples
        let (feat_batch, _tgt_batch) = &batches[3];
        assert_eq!(feat_batch.shape().dims::<2>()[0], 4);
    }

    #[test]
    fn test_parquet_loader_preserves_row_order() -> Result<()> {
        let mut columns = Vec::new();
        for (column_idx, name) in MODEL_INPUT_FEATURES.iter().enumerate() {
            columns.push(
                Series::new(
                    (*name).into(),
                    [column_idx as f64 + 1.0, column_idx as f64 + 101.0],
                )
                .into(),
            );
        }
        for (column_idx, name) in MODEL_TARGET_FEATURES.iter().enumerate() {
            columns.push(
                Series::new(
                    (*name).into(),
                    [column_idx as f64 + 201.0, column_idx as f64 + 301.0],
                )
                .into(),
            );
        }

        let mut df = DataFrame::new(2, columns)?;
        let file = NamedTempFile::new()?;
        ParquetWriter::new(file.reopen()?).finish(&mut df)?;

        let device = Device::default();
        let (features, targets) = load_tensors_from_parquet(file.path(), &device)?;
        let feature_values = features.to_data().try_to_vec::<f32>().unwrap();
        let target_values = targets.to_data().try_to_vec::<f32>().unwrap();

        assert_eq!(
            &feature_values[0..13],
            &(1..=13).map(|v| v as f32).collect::<Vec<_>>()
        );
        assert_eq!(feature_values[13], 101.0);
        assert_eq!(
            &target_values[0..6],
            &[201.0, 202.0, 203.0, 204.0, 205.0, 206.0]
        );
        assert_eq!(target_values[6], 301.0);

        Ok(())
    }

    #[test]
    #[ignore] // Only run when smoke test data exists
    fn test_load_from_actual_parquet() {
        let device = Device::default();
        let Some(run_dir) = std::env::var_os("RUN_DIR").map(std::path::PathBuf::from) else {
            println!("Skipping: RUN_DIR is not set");
            return;
        };
        let train_path = run_dir.join("train.parquet");

        if !fs::metadata(&train_path).is_ok() {
            println!("Skipping: {} not found", train_path.display());
            return;
        }

        let result = load_tensors_from_parquet(&train_path, &device);
        assert!(result.is_ok(), "Failed to load Parquet: {:?}", result.err());

        let (features, targets) = result.unwrap();

        // Check shapes
        let feat_shape = features.shape().dims::<2>();
        let tgt_shape = targets.shape().dims::<2>();

        assert_eq!(feat_shape[1], 13, "Expected 13 features");
        assert_eq!(tgt_shape[1], 6, "Expected 6 targets");
        assert_eq!(
            feat_shape[0], tgt_shape[0],
            "Features and targets must have same batch size"
        );

        println!("Loaded {} samples", feat_shape[0]);
    }
}
