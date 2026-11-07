//! Data loading from Parquet files to Burn tensors

use anyhow::{Context, Result};
use burn::tensor::{Device, Tensor};
use polars::prelude::*;
use std::path::Path;

/// Load features and targets from a Parquet file
///
/// # Arguments
/// - `path`: Path to the Parquet file (e.g., "train_features.parquet")
/// - `device`: Burn device to place tensors on
///
/// # Returns
/// - `(features, targets)`: Tuple of [N, 13] and [N, 6] tensors
pub fn load_tensors_from_parquet(path: impl AsRef<Path>, device: &Device) -> Result<(Tensor<2>, Tensor<2>)> {
    let path = path.as_ref();
    
    // Read Parquet file - use ParquetReader directly
    let file = std::fs::File::open(path)
        .with_context(|| format!("Failed to open file: {}", path.display()))?;
    
    let df = ParquetReader::new(file)
        .finish()
        .map_err(|e| anyhow::anyhow!("Failed to read Parquet {}: {}", path.display(), e))?;
    
    // Feature columns (13)
    let feature_cols = [
        "pos_x", "pos_y", "pos_z",
        "vel_x", "vel_y", "vel_z",
        "grav_x", "grav_y", "grav_z",
        "mass_kg", "friction", "restitution", "dt_s",
    ];
    
    // Target columns (6)
    let target_cols = [
        "delta_pos_x", "delta_pos_y", "delta_pos_z",
        "delta_vel_x", "delta_vel_y", "delta_vel_z",
    ];
    
    // Extract features
    let mut features_data = Vec::new();
    let num_rows = df.height();
    
    for col_name in &feature_cols {
        let series = df.column(col_name)
            .map_err(|e| anyhow::anyhow!("Feature column '{}' not found: {}", col_name, e))?;
        let values = series.f64()
            .map_err(|e| anyhow::anyhow!("Failed to cast '{}' to f64: {}", col_name, e))?;
        
        for i in 0..num_rows {
            features_data.push(values.get(i).unwrap_or(0.0) as f32);
        }
    }
    
    // Extract targets
    let mut targets_data = Vec::new();
    
    for col_name in &target_cols {
        let series = df.column(col_name)
            .map_err(|e| anyhow::anyhow!("Target column '{}' not found: {}", col_name, e))?;
        let values = series.f64()
            .map_err(|e| anyhow::anyhow!("Failed to cast '{}' to f64: {}", col_name, e))?;
        
        for i in 0..num_rows {
            targets_data.push(values.get(i).unwrap_or(0.0) as f32);
        }
    }
    
    // Create tensors [num_rows, num_features/targets]
    let features = Tensor::<1>::from_floats(features_data.as_slice(), device)
        .reshape([num_rows, feature_cols.len()]);
    
    let targets = Tensor::<1>::from_floats(targets_data.as_slice(), device)
        .reshape([num_rows, target_cols.len()]);
    
    Ok((features, targets))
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
pub fn create_batches(features: Tensor<2>, targets: Tensor<2>, batch_size: usize) -> Vec<(Tensor<2>, Tensor<2>)> {
    let num_samples = features.shape().dims::<2>()[0];
    let num_batches = (num_samples + batch_size - 1) / batch_size;
    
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
    use std::fs;
    
    #[test]
    fn test_create_batches() {
        let device = Device::default();
        
        // Create dummy data: 100 samples
        let features_data: Vec<f32> = (0..100 * 13).map(|i| i as f32 * 0.1).collect();
        let targets_data: Vec<f32> = (0..100 * 6).map(|i| i as f32 * 0.01).collect();
        
        let features = Tensor::<1>::from_floats(features_data.as_slice(), &device)
            .reshape([100, 13]);
        let targets = Tensor::<1>::from_floats(targets_data.as_slice(), &device)
            .reshape([100, 6]);
        
        // Create batches of size 32
        let batches = create_batches(features, targets, 32);
        
        // Should have 4 batches (32, 32, 32, 4)
        assert_eq!(batches.len(), 4);
        
        // First 3 batches should be full
        for i in 0..3 {
            let (feat_batch, tgt_batch) = &batches[i];
            assert_eq!(feat_batch.shape().dims::<2>()[0], 32);
            assert_eq!(feat_batch.shape().dims::<2>()[1], 13);
            assert_eq!(tgt_batch.shape().dims::<2>()[0], 32);
            assert_eq!(tgt_batch.shape().dims::<2>()[1], 6);
        }
        
        // Last batch should have 4 samples
        let (feat_batch, tgt_batch) = &batches[3];
        assert_eq!(feat_batch.shape().dims::<2>()[0], 4);
    }
    
    #[test]
    #[ignore] // Only run when smoke test data exists
    fn test_load_from_actual_parquet() {
        let device = Device::default();
        
        // Try to load train features
        let train_path = "output/smoke_test/train_features.parquet";
        
        if !fs::metadata(train_path).is_ok() {
            println!("Skipping: {} not found", train_path);
            return;
        }
        
        let result = load_tensors_from_parquet(train_path, &device);
        assert!(result.is_ok(), "Failed to load Parquet: {:?}", result.err());
        
        let (features, targets) = result.unwrap();
        
        // Check shapes
        let feat_shape = features.shape().dims::<2>();
        let tgt_shape = targets.shape().dims::<2>();
        
        assert_eq!(feat_shape[1], 13, "Expected 13 features");
        assert_eq!(tgt_shape[1], 6, "Expected 6 targets");
        assert_eq!(feat_shape[0], tgt_shape[0], "Features and targets must have same batch size");
        
        println!("Loaded {} samples", feat_shape[0]);
    }
}
