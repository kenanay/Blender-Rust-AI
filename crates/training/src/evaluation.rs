//! Model evaluation and metrics computation

use crate::PhysicsTrainer;
use anyhow::{Context, Result};
use burn::tensor::Tensor;
use dataset::{
    denormalize_features, NormalizationStats, MODEL_INPUT_FEATURES, MODEL_TARGET_FEATURES,
};
use polars::prelude::*;
use std::path::Path;

/// Evaluation metrics for physics predictions
#[derive(Debug, Clone)]
pub struct EvaluationMetrics {
    /// Mean Squared Error
    pub mse: f32,
    /// Root Mean Squared Error
    pub rmse: f32,
    /// Mean Absolute Error
    pub mae: f32,
    /// Position-only RMSE (first 3 outputs)
    pub position_rmse: f32,
    /// Velocity-only RMSE (last 3 outputs)
    pub velocity_rmse: f32,
    /// Number of samples evaluated
    pub num_samples: usize,
}

impl std::fmt::Display for EvaluationMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "Evaluation Metrics:")?;
        writeln!(f, "  Samples: {}", self.num_samples)?;
        writeln!(f, "  MSE: {:.6}", self.mse)?;
        writeln!(f, "  RMSE: {:.6}", self.rmse)?;
        writeln!(f, "  MAE: {:.6}", self.mae)?;
        writeln!(f, "  Position RMSE: {:.6} m", self.position_rmse)?;
        writeln!(f, "  Velocity RMSE: {:.6} m/s", self.velocity_rmse)?;
        Ok(())
    }
}

impl EvaluationMetrics {
    /// Compute metrics from predictions and targets
    pub fn from_tensors(predictions: Tensor<2>, targets: Tensor<2>) -> Self {
        let num_samples = predictions.shape().dims::<2>()[0];

        // Overall metrics
        let diff = predictions.clone() - targets.clone();
        let squared_diff = diff.clone().powf_scalar(2.0);
        let abs_diff = diff.abs();

        let mse = squared_diff.clone().mean().into_scalar::<f32>();
        let rmse = mse.sqrt();
        let mae = abs_diff.mean().into_scalar::<f32>();

        // Position RMSE (columns 0-2)
        let pos_pred = predictions.clone().slice([0..num_samples, 0..3]);
        let pos_target = targets.clone().slice([0..num_samples, 0..3]);
        let pos_diff = pos_pred - pos_target;
        let pos_mse = pos_diff.powf_scalar(2.0).mean().into_scalar::<f32>();
        let position_rmse = pos_mse.sqrt();

        // Velocity RMSE (columns 3-5)
        let vel_pred = predictions.slice([0..num_samples, 3..6]);
        let vel_target = targets.slice([0..num_samples, 3..6]);
        let vel_diff = vel_pred - vel_target;
        let vel_mse = vel_diff.powf_scalar(2.0).mean().into_scalar::<f32>();
        let velocity_rmse = vel_mse.sqrt();

        Self {
            mse,
            rmse,
            mae,
            position_rmse,
            velocity_rmse,
            num_samples,
        }
    }
}

/// Evaluate model on a dataset and compute metrics
pub fn evaluate_model(
    trainer: &PhysicsTrainer,
    features: Tensor<2>,
    targets: Tensor<2>,
) -> EvaluationMetrics {
    let predictions = trainer.predict(features.clone());
    EvaluationMetrics::from_tensors(predictions, targets)
}

/// Evaluate the exact constant-acceleration physics used by the analytic generator.
pub fn evaluate_analytic_baseline_from_parquet(
    path: impl AsRef<Path>,
    stats: &NormalizationStats,
) -> Result<EvaluationMetrics> {
    let df = ParquetReader::new(std::fs::File::open(path.as_ref())?)
        .finish()
        .map_err(|error| anyhow::anyhow!("Polars error: {error}"))?;
    if df.height() == 0 {
        anyhow::bail!("Cannot evaluate analytic baseline on an empty dataset");
    }

    let normalized = df.select(MODEL_INPUT_FEATURES)?;
    let physical = denormalize_features(&normalized, stats, &MODEL_INPUT_FEATURES)?;
    let targets = df.select(MODEL_TARGET_FEATURES)?;

    let value = |frame: &DataFrame, name: &str, row: usize| -> Result<f64> {
        frame
            .column(name)?
            .f64()?
            .get(row)
            .ok_or_else(|| anyhow::anyhow!("Null value in '{name}' at row {row}"))
    };

    let mut squared_sum = 0.0_f64;
    let mut absolute_sum = 0.0_f64;
    let mut position_squared_sum = 0.0_f64;
    let mut velocity_squared_sum = 0.0_f64;

    for row in 0..df.height() {
        let dt = value(&physical, "dt_s", row)?;
        let velocity = [
            value(&physical, "vel_x", row)?,
            value(&physical, "vel_y", row)?,
            value(&physical, "vel_z", row)?,
        ];
        let gravity = [
            value(&physical, "grav_x", row)?,
            value(&physical, "grav_y", row)?,
            value(&physical, "grav_z", row)?,
        ];

        let predictions = [
            velocity[0] * dt + 0.5 * gravity[0] * dt * dt,
            velocity[1] * dt + 0.5 * gravity[1] * dt * dt,
            velocity[2] * dt + 0.5 * gravity[2] * dt * dt,
            gravity[0] * dt,
            gravity[1] * dt,
            gravity[2] * dt,
        ];

        for (index, target_name) in MODEL_TARGET_FEATURES.iter().enumerate() {
            let error = predictions[index] - value(&targets, target_name, row)?;
            let squared = error * error;
            squared_sum += squared;
            absolute_sum += error.abs();
            if index < 3 {
                position_squared_sum += squared;
            } else {
                velocity_squared_sum += squared;
            }
        }
    }

    let samples = df.height() as f64;
    let mse = squared_sum / (samples * 6.0);
    Ok(EvaluationMetrics {
        mse: mse as f32,
        rmse: mse.sqrt() as f32,
        mae: (absolute_sum / (samples * 6.0)) as f32,
        position_rmse: (position_squared_sum / (samples * 3.0)).sqrt() as f32,
        velocity_rmse: (velocity_squared_sum / (samples * 3.0)).sqrt() as f32,
        num_samples: df.height(),
    })
}

/// Load features and targets from parquet file
///
/// Returns (features, targets) as DataFrames
pub fn load_dataframes_from_parquet(path: impl AsRef<Path>) -> Result<(DataFrame, DataFrame)> {
    let df = ParquetReader::new(std::fs::File::open(path.as_ref())?)
        .finish()
        .map_err(|e| anyhow::anyhow!("Polars error: {}", e))?;

    let features = df
        .select(MODEL_INPUT_FEATURES)
        .map_err(|e| anyhow::anyhow!("Feature selection error: {}", e))?;

    let targets = df
        .select(MODEL_TARGET_FEATURES)
        .map_err(|e| anyhow::anyhow!("Target selection error: {}", e))?;

    Ok((features, targets))
}

/// Save evaluation metrics to CSV
pub fn save_metrics_to_csv(
    metrics: &EvaluationMetrics,
    split_name: &str,
    output_path: impl AsRef<Path>,
) -> Result<()> {
    let df = df! {
        "split" => [split_name],
        "num_samples" => [metrics.num_samples as i64],
        "mse" => [metrics.mse as f64],
        "rmse" => [metrics.rmse as f64],
        "mae" => [metrics.mae as f64],
        "position_rmse" => [metrics.position_rmse as f64],
        "velocity_rmse" => [metrics.velocity_rmse as f64],
    }
    .map_err(|e| anyhow::anyhow!("DataFrame creation error: {}", e))?;

    let mut file =
        std::fs::File::create(output_path.as_ref()).context("Failed to create metrics CSV")?;

    CsvWriter::new(&mut file)
        .finish(&mut df.clone())
        .map_err(|e| anyhow::anyhow!("CSV write error: {}", e))?;

    Ok(())
}

/// Save predictions to parquet for analysis
pub fn save_predictions_to_parquet(
    features: DataFrame,
    targets: DataFrame,
    predictions_tensor: Tensor<2>,
    output_path: impl AsRef<Path>,
) -> Result<()> {
    // Convert predictions tensor to vectors
    let shape = predictions_tensor.shape().dims::<2>();
    let num_samples = shape[0];

    // Extract predictions as flat vector
    let pred_data = predictions_tensor
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("Failed to convert predictions to vec: {:?}", e))?;

    // Split into columns
    let mut pred_x = Vec::with_capacity(num_samples);
    let mut pred_y = Vec::with_capacity(num_samples);
    let mut pred_z = Vec::with_capacity(num_samples);
    let mut pred_vx = Vec::with_capacity(num_samples);
    let mut pred_vy = Vec::with_capacity(num_samples);
    let mut pred_vz = Vec::with_capacity(num_samples);

    for i in 0..num_samples {
        pred_x.push(pred_data[i * 6] as f64);
        pred_y.push(pred_data[i * 6 + 1] as f64);
        pred_z.push(pred_data[i * 6 + 2] as f64);
        pred_vx.push(pred_data[i * 6 + 3] as f64);
        pred_vy.push(pred_data[i * 6 + 4] as f64);
        pred_vz.push(pred_data[i * 6 + 5] as f64);
    }

    // Create predictions DataFrame
    let pred_df = df! {
        "pred_delta_x" => pred_x,
        "pred_delta_y" => pred_y,
        "pred_delta_z" => pred_z,
        "pred_delta_vx" => pred_vx,
        "pred_delta_vy" => pred_vy,
        "pred_delta_vz" => pred_vz,
    }
    .map_err(|e| anyhow::anyhow!("Create predictions df: {}", e))?;

    // Horizontally concatenate all DataFrames
    let result_df = features
        .hstack(targets.columns())
        .map_err(|e| anyhow::anyhow!("Stack targets: {}", e))?
        .hstack(pred_df.columns())
        .map_err(|e| anyhow::anyhow!("Stack predictions: {}", e))?;

    // Save to parquet
    let file = std::fs::File::create(output_path.as_ref())
        .context("Failed to create predictions parquet")?;

    ParquetWriter::new(file)
        .finish(&mut result_df.clone())
        .map_err(|e| anyhow::anyhow!("Parquet write error: {}", e))?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_evaluation_metrics() {
        use burn::tensor::Device;

        let device = Device::default();

        // Create sample predictions and targets
        let predictions = Tensor::<2>::from_floats(
            [
                [1.0, 2.0, 3.0, 0.1, 0.2, 0.3],
                [1.1, 2.1, 3.1, 0.15, 0.25, 0.35],
            ],
            &device,
        );

        let targets = Tensor::<2>::from_floats(
            [
                [1.0, 2.0, 3.0, 0.1, 0.2, 0.3],
                [1.0, 2.0, 3.0, 0.1, 0.2, 0.3],
            ],
            &device,
        );

        let metrics = EvaluationMetrics::from_tensors(predictions, targets);

        assert_eq!(metrics.num_samples, 2);
        assert!(metrics.mse >= 0.0);
        assert!(metrics.rmse >= 0.0);
        assert!(metrics.mae >= 0.0);
    }

    #[test]
    fn test_perfect_prediction_metrics() {
        use burn::tensor::Device;

        let device = Device::default();

        let predictions = Tensor::<2>::from_floats([[1.0, 2.0, 3.0, 0.1, 0.2, 0.3]], &device);

        let targets = predictions.clone();

        let metrics = EvaluationMetrics::from_tensors(predictions, targets);

        assert!(metrics.mse < 1e-6);
        assert!(metrics.rmse < 1e-6);
        assert!(metrics.mae < 1e-6);
        assert!(metrics.position_rmse < 1e-6);
        assert!(metrics.velocity_rmse < 1e-6);
    }

    #[test]
    fn test_analytic_baseline_matches_constant_acceleration() -> Result<()> {
        let dt = 0.1_f64;
        let gravity = -9.81_f64;
        let mut df = df! {
            "pos_x" => [0.0], "pos_y" => [0.0], "pos_z" => [2.0],
            "vel_x" => [2.0], "vel_y" => [0.0], "vel_z" => [1.0],
            "grav_x" => [0.0], "grav_y" => [0.0], "grav_z" => [gravity],
            "mass_kg" => [1.0], "friction" => [0.0], "restitution" => [0.0],
            "dt_s" => [dt],
            "delta_pos_x" => [2.0 * dt],
            "delta_pos_y" => [0.0],
            "delta_pos_z" => [dt + 0.5 * gravity * dt * dt],
            "delta_vel_x" => [0.0], "delta_vel_y" => [0.0],
            "delta_vel_z" => [gravity * dt],
        }?;
        let mut stats = NormalizationStats::new();
        for feature in MODEL_INPUT_FEATURES {
            stats.add_stat(feature, 0.0, 1.0);
        }
        let file = tempfile::NamedTempFile::new()?;
        ParquetWriter::new(file.reopen()?).finish(&mut df)?;

        let metrics = evaluate_analytic_baseline_from_parquet(file.path(), &stats)?;
        assert!(metrics.rmse < 1e-6, "baseline RMSE: {}", metrics.rmse);
        Ok(())
    }
}

/// Evaluate a generic model on given features and targets
pub fn evaluate_model_generic(
    model: &crate::PhysicsModel,
    features: Tensor<2>,
    targets: Tensor<2>,
) -> EvaluationMetrics {
    let predictions = model.forward(features.clone());
    EvaluationMetrics::from_tensors(predictions, targets)
}
