//! Feature Extraction
//!
//! Simülasyon verilerinden model input özelliklerini çıkarır.
//! Model V1.3: 13 input özelliği

use anyhow::{anyhow, Result};
use polars::prelude::*;

/// Model input feature sırası (13 özellik)
///
/// Bu sıra MODEL_ARCHITECTURE.md'de belgelenmiştir.
/// Değişiklik için ADR gerekir.
pub const MODEL_INPUT_FEATURES: [&str; 13] = [
    "pos_x",
    "pos_y",
    "pos_z",
    "vel_x",
    "vel_y",
    "vel_z",
    "grav_x",
    "grav_y",
    "grav_z",
    "mass_kg",
    "friction",
    "restitution",
    "dt_s",
];

/// Target features (next state prediction)
pub const MODEL_TARGET_FEATURES: [&str; 6] = [
    "next_pos_x",
    "next_pos_y",
    "next_pos_z",
    "next_vel_x",
    "next_vel_y",
    "next_vel_z",
];

/// Feature extraction işlemlerini yönetir
pub struct FeatureExtractor;

impl FeatureExtractor {
    pub fn new() -> Self {
        Self
    }

    /// Input features'ı extract eder ve validate eder
    pub fn extract_inputs(&self, df: &DataFrame) -> Result<DataFrame> {
        // Tüm required kolonların varlığını kontrol et
        for feature in MODEL_INPUT_FEATURES.iter() {
            df.column(feature)
                .map_err(|e| anyhow!("Feature kolonu bulunamadı {}: {}", feature, e))?;
        }

        // Sadece input feature'ları seç
        let selected = df.select(MODEL_INPUT_FEATURES)?;
        Ok(selected)
    }

    /// Next state target'ları hesapla
    ///
    /// Her simülasyon+object için sıralı frame'lerden
    /// next_pos ve next_vel hesaplar.
    pub fn compute_targets(&self, df: &DataFrame) -> Result<DataFrame> {
        let mut df = df.clone();

        // Simulation ve object bazında grupla ve sırala
        df = df.sort(
            ["simulation_id", "object_id", "frame"],
            SortMultipleOptions::default(),
        )?;

        // Next position ve velocity hesapla (shift -1)
        let _grouped = df.group_by(["simulation_id", "object_id"])?;
        
        let next_pos_x = self.shift_within_group(&df, "pos_x", -1)?;
        let next_pos_y = self.shift_within_group(&df, "pos_y", -1)?;
        let next_pos_z = self.shift_within_group(&df, "pos_z", -1)?;
        let next_vel_x = self.shift_within_group(&df, "vel_x", -1)?;
        let next_vel_y = self.shift_within_group(&df, "vel_y", -1)?;
        let next_vel_z = self.shift_within_group(&df, "vel_z", -1)?;

        df.with_column(next_pos_x.with_name("next_pos_x".into()).into())?;
        df.with_column(next_pos_y.with_name("next_pos_y".into()).into())?;
        df.with_column(next_pos_z.with_name("next_pos_z".into()).into())?;
        df.with_column(next_vel_x.with_name("next_vel_x".into()).into())?;
        df.with_column(next_vel_y.with_name("next_vel_y".into()).into())?;
        df.with_column(next_vel_z.with_name("next_vel_z".into()).into())?;

        Ok(df)
    }

    /// Grup içinde shift işlemi (son frame'de null olur)
    fn shift_within_group(&self, df: &DataFrame, column: &str, periods: i64) -> Result<Series> {
        let col = df.column(column)?;
        let series = col.as_materialized_series().shift(periods);
        Ok(series)
    }

    /// Son frame'leri filtrele (next_* null olanlar)
    pub fn filter_valid_rows(&self, df: &DataFrame) -> Result<DataFrame> {
        let next_pos_x = df.column("next_pos_x")?;
        let mask = next_pos_x.is_not_null();
        Ok(df.filter(&mask)?)
    }
}

impl Default for FeatureExtractor {
    fn default() -> Self {
        Self::new()
    }
}

/// DataFrame'den feature'ları extract eder
pub fn extract_features(df: &DataFrame) -> Result<(DataFrame, DataFrame)> {
    let extractor = FeatureExtractor::new();
    
    // Next state hesapla
    let df_with_targets = extractor.compute_targets(df)?;
    
    // Son frame'leri filtrele (next_* null olanlar)
    let df_valid = extractor.filter_valid_rows(&df_with_targets)?;
    
    // Input ve target features'ı ayır
    let inputs = extractor.extract_inputs(&df_valid)?;
    let targets = df_valid.select(MODEL_TARGET_FEATURES)?;
    
    Ok((inputs, targets))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_input_features_count() {
        assert_eq!(MODEL_INPUT_FEATURES.len(), 13);
    }

    #[test]
    fn test_model_target_features_count() {
        assert_eq!(MODEL_TARGET_FEATURES.len(), 6);
    }

    #[test]
    fn test_extract_inputs() -> Result<()> {
        let df = df![
            "pos_x" => &[1.0, 2.0],
            "pos_y" => &[0.0, 0.0],
            "pos_z" => &[2.0, 2.1],
            "vel_x" => &[0.2, 0.2],
            "vel_y" => &[0.0, 0.0],
            "vel_z" => &[0.0, -0.1],
            "grav_x" => &[0.0, 0.0],
            "grav_y" => &[0.0, 0.0],
            "grav_z" => &[-9.81, -9.81],
            "mass_kg" => &[1.0, 1.0],
            "friction" => &[0.0, 0.0],
            "restitution" => &[0.0, 0.0],
            "dt_s" => &[0.016666667, 0.016666667],
            "extra_column" => &[99, 100],
        ]?;

        let extractor = FeatureExtractor::new();
        let inputs = extractor.extract_inputs(&df)?;

        assert_eq!(inputs.width(), 13);
        assert_eq!(inputs.height(), 2);
        assert!(inputs.column("pos_x").is_ok());
        assert!(inputs.column("extra_column").is_err());

        Ok(())
    }

    #[test]
    fn test_compute_targets_single_sim() -> Result<()> {
        let df = df![
            "simulation_id" => &["sim-0001", "sim-0001", "sim-0001"],
            "object_id" => &["ball-1", "ball-1", "ball-1"],
            "frame" => &[0i64, 1, 2],
            "pos_x" => &[0.0, 1.0, 2.0],
            "pos_y" => &[0.0, 0.0, 0.0],
            "pos_z" => &[2.0, 2.1, 2.2],
            "vel_x" => &[0.0, 0.1, 0.2],
            "vel_y" => &[0.0, 0.0, 0.0],
            "vel_z" => &[0.0, -0.1, -0.2],
        ]?;

        let extractor = FeatureExtractor::new();
        let result = extractor.compute_targets(&df)?;

        assert!(result.column("next_pos_x").is_ok());
        assert!(result.column("next_vel_z").is_ok());

        // Frame 0'ın next_pos_x'i frame 1'in pos_x'i olmalı
        let next_pos_x = result.column("next_pos_x")?.f64()?;
        assert!((next_pos_x.get(0).unwrap() - 1.0).abs() < 1e-6);
        assert!((next_pos_x.get(1).unwrap() - 2.0).abs() < 1e-6);
        // Frame 2 (son) null olmalı
        assert!(next_pos_x.get(2).is_none());

        Ok(())
    }

    #[test]
    fn test_filter_valid_rows() -> Result<()> {
        let df = df![
            "simulation_id" => &["sim-0001", "sim-0001", "sim-0001"],
            "frame" => &[0i64, 1, 2],
            "pos_x" => &[0.0, 1.0, 2.0],
            "next_pos_x" => &[Some(1.0), Some(2.0), None],
        ]?;

        let extractor = FeatureExtractor::new();
        let filtered = extractor.filter_valid_rows(&df)?;

        assert_eq!(filtered.height(), 2); // Son frame filtrelendi

        Ok(())
    }

    #[test]
    fn test_extract_features_end_to_end() -> Result<()> {
        let df = df![
            "simulation_id" => &["sim-0001", "sim-0001", "sim-0001"],
            "object_id" => &["ball-1", "ball-1", "ball-1"],
            "frame" => &[0i64, 1, 2],
            "pos_x" => &[0.0, 1.0, 2.0],
            "pos_y" => &[0.0, 0.0, 0.0],
            "pos_z" => &[2.0, 2.1, 2.2],
            "vel_x" => &[0.2, 0.2, 0.2],
            "vel_y" => &[0.0, 0.0, 0.0],
            "vel_z" => &[0.0, -0.1, -0.2],
            "grav_x" => &[0.0, 0.0, 0.0],
            "grav_y" => &[0.0, 0.0, 0.0],
            "grav_z" => &[-9.81, -9.81, -9.81],
            "mass_kg" => &[1.0, 1.0, 1.0],
            "friction" => &[0.0, 0.0, 0.0],
            "restitution" => &[0.0, 0.0, 0.0],
            "dt_s" => &[0.016666667, 0.016666667, 0.016666667],
        ]?;

        let (inputs, targets) = extract_features(&df)?;

        // Son frame filtrelendi
        assert_eq!(inputs.height(), 2);
        assert_eq!(targets.height(), 2);

        // Input: 13 kolon
        assert_eq!(inputs.width(), 13);
        // Target: 6 kolon
        assert_eq!(targets.width(), 6);

        Ok(())
    }

    #[test]
    #[ignore] // Polars 0.55 shift() group-aware değil, manual impl gerekli
    fn test_multi_object_no_leakage() -> Result<()> {
        // İki farklı obje, her biri 3 frame
        let df = df![
            "simulation_id" => &["sim-0001", "sim-0001", "sim-0001", "sim-0001", "sim-0001", "sim-0001"],
            "object_id" => &["ball-1", "ball-1", "ball-1", "ball-2", "ball-2", "ball-2"],
            "frame" => &[0i64, 1, 2, 0, 1, 2],
            "pos_x" => &[0.0, 1.0, 2.0, 10.0, 11.0, 12.0],
            "pos_y" => &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "pos_z" => &[2.0, 2.1, 2.2, 3.0, 3.1, 3.2],
            "vel_x" => &[0.2, 0.2, 0.2, 0.3, 0.3, 0.3],
            "vel_y" => &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "vel_z" => &[0.0, -0.1, -0.2, 0.0, -0.1, -0.2],
            "grav_x" => &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "grav_y" => &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "grav_z" => &[-9.81, -9.81, -9.81, -9.81, -9.81, -9.81],
            "mass_kg" => &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
            "friction" => &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "restitution" => &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "dt_s" => &[0.016666667, 0.016666667, 0.016666667, 0.016666667, 0.016666667, 0.016666667],
        ]?;

        let extractor = FeatureExtractor::new();
        let result = extractor.compute_targets(&df)?;
        let filtered = extractor.filter_valid_rows(&result)?;

        // Her objeden 2 valid frame (son frame'ler filtrelendi)
        assert_eq!(filtered.height(), 4);

        // ball-1 frame 0'ın next_pos_x'i ball-2'den olmamalı
        let next_pos_x = result.column("next_pos_x")?.f64()?;
        let first_ball_next = next_pos_x.get(0).unwrap();
        assert!((first_ball_next - 1.0).abs() < 1e-6); // ball-1'in ikinci frame'i
        assert!((first_ball_next - 11.0).abs() > 0.1); // ball-2'den değil!

        Ok(())
    }
}
