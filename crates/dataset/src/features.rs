//! Feature Extraction - STAGE 3.1 FIXED
//!
//! Simülasyon verilerinden model input özelliklerini çıkarır.
//! Model V1.3: 13 input özelliği
//!
//! **KRİTİK DÜZELTMEİ:**
//! - Group-aware shift: Farklı simülasyonlar arası veri karışması YOK
//! - Residual targets: Delta değerleri (next - current)
//! - MODEL_ARCHITECTURE.md uyumlu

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

/// Target features (RESIDUAL/DELTA prediction)
///
/// Model predicts CHANGES (deltas), not absolute values.
/// This follows MODEL_ARCHITECTURE.md specification:
/// y_t = [p_{t+1} - p_t, v_{t+1} - v_t]
pub const MODEL_TARGET_FEATURES: [&str; 6] = [
    "delta_pos_x",
    "delta_pos_y",
    "delta_pos_z",
    "delta_vel_x",
    "delta_vel_y",
    "delta_vel_z",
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

    /// Residual target'ları hesapla (GROUP-AWARE + FRAME CONTINUITY CHECK)
    ///
    /// Her simülasyon+object için sıralı frame'lerden
    /// delta_pos ve delta_vel hesaplar.
    ///
    /// **KRİTİK DÜZELTMEİ (Stage 3.1):**
    /// 1. Shift işlemi (simulation_id, object_id) grupları içinde yapılır
    /// 2. Farklı simülasyonlar arası veri karışması OLMAZ
    /// 3. Delta = next_value - current_value (residual learning)
    /// 4. Her grubun son frame'i null olur (doğru davranış)
    /// 5. **Frame continuity:** next_frame = current_frame + 1 kontrolü
    ///
    /// **ÖNCE (YANLIŞ):**
    /// ```text
    /// df.column("pos_x").shift(-1)  // Tüm DataFrame'e shift!
    /// Sim A frame 119 → Sim B frame 0 ile eşleşir ❌
    /// ```
    ///
    /// **ŞIMDI (DOĞRU):**
    /// ```text
    /// col("pos_x").shift(-1).over([sim_id, obj_id])  // Grup bazında!
    /// Sim A frame 119 → null (doğru) ✅
    /// Frame 0 → Frame 2 (Frame 1 eksik) → null (geçersiz) ✅
    /// ```
    pub fn compute_targets(&self, df: &DataFrame) -> Result<DataFrame> {
        // Önce sırala (önemli: grup içi sıralama)
        let df = df.sort(
            ["simulation_id", "object_id", "frame"],
            SortMultipleOptions::default(),
        )?;

        // LazyFrame ile group-aware shift + delta hesaplama + frame continuity
        let result = df
            .clone()
            .lazy()
            .with_columns([
                // Next state (shifted within groups)
                col("pos_x")
                    .shift(lit(-1))
                    .over([col("simulation_id"), col("object_id")])?
                    .alias("next_pos_x"),
                col("pos_y")
                    .shift(lit(-1))
                    .over([col("simulation_id"), col("object_id")])?
                    .alias("next_pos_y"),
                col("pos_z")
                    .shift(lit(-1))
                    .over([col("simulation_id"), col("object_id")])?
                    .alias("next_pos_z"),
                col("vel_x")
                    .shift(lit(-1))
                    .over([col("simulation_id"), col("object_id")])?
                    .alias("next_vel_x"),
                col("vel_y")
                    .shift(lit(-1))
                    .over([col("simulation_id"), col("object_id")])?
                    .alias("next_vel_y"),
                col("vel_z")
                    .shift(lit(-1))
                    .over([col("simulation_id"), col("object_id")])?
                    .alias("next_vel_z"),
                // Next frame (for continuity check)
                col("frame")
                    .shift(lit(-1))
                    .over([col("simulation_id"), col("object_id")])?
                    .alias("next_frame"),
            ])
            .with_columns([
                // Delta = next - current (residual learning)
                (col("next_pos_x") - col("pos_x")).alias("delta_pos_x"),
                (col("next_pos_y") - col("pos_y")).alias("delta_pos_y"),
                (col("next_pos_z") - col("pos_z")).alias("delta_pos_z"),
                (col("next_vel_x") - col("vel_x")).alias("delta_vel_x"),
                (col("next_vel_y") - col("vel_y")).alias("delta_vel_y"),
                (col("next_vel_z") - col("vel_z")).alias("delta_vel_z"),
                // Frame continuity check: next_frame == current_frame + 1
                (col("next_frame").eq(col("frame") + lit(1))).alias("frame_continuous"),
            ])
            .collect()?;

        Ok(result)
    }

    /// Son frame'leri VE eksik frame'leri filtrele
    ///
    /// İki koşul:
    /// 1. delta_pos_x null değil (son frame değil)
    /// 2. frame_continuous = true (ardışık frame)
    ///
    /// **ÖRNEKİN:**
    /// - Frame 0 → Frame 1: ✅ Geçerli transition
    /// - Frame 1 → Frame 3: ❌ Frame 2 eksik, filtrelenir
    /// - Frame 119 → null: ❌ Son frame, filtrelenir
    pub fn filter_valid_rows(&self, df: &DataFrame) -> Result<DataFrame> {
        let delta_pos_x = df.column("delta_pos_x")?;
        let frame_continuous = df.column("frame_continuous")?;

        // Hem delta null değil HEM frame ardışık
        let delta_valid = delta_pos_x.is_not_null();
        let frame_valid = frame_continuous.bool()?.clone();

        let mask = delta_valid & frame_valid;
        Ok(df.filter(&mask)?)
    }
}

impl Default for FeatureExtractor {
    fn default() -> Self {
        Self::new()
    }
}

/// DataFrame'den sıralı metadata, input feature ve target feature'ları çıkarır.
///
/// Metadata aynı sıralama ve filtreleme adımlarından geçtiği için eğitim
/// örnekleriyle birebir hizalıdır.
pub fn extract_features_with_metadata(df: &DataFrame) -> Result<(DataFrame, DataFrame, DataFrame)> {
    let extractor = FeatureExtractor::new();

    // Residual targets hesapla (group-aware)
    let df_with_targets = extractor.compute_targets(df)?;

    // Son frame'leri filtrele (delta_* null olanlar)
    let df_valid = extractor.filter_valid_rows(&df_with_targets)?;

    // Metadata, input ve target features'ı aynı geçerli satırlardan ayır
    let metadata = df_valid.select(["simulation_id", "object_id", "frame"])?;
    let inputs = extractor.extract_inputs(&df_valid)?;
    let targets = df_valid.select(MODEL_TARGET_FEATURES)?;

    Ok((metadata, inputs, targets))
}

/// DataFrame'den input ve target feature'ları çıkarır.
pub fn extract_features(df: &DataFrame) -> Result<(DataFrame, DataFrame)> {
    let (_, inputs, targets) = extract_features_with_metadata(df)?;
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
    fn test_target_features_are_deltas() {
        // Residual learning: target'lar delta_ ile başlamalı
        for feature in MODEL_TARGET_FEATURES.iter() {
            assert!(
                feature.starts_with("delta_"),
                "Target feature '{}' should be a delta (residual)",
                feature
            );
        }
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
    fn test_compute_targets_single_sim_produces_deltas() -> Result<()> {
        let df = df![
            "simulation_id" => &["sim-0001", "sim-0001", "sim-0001"],
            "object_id" => &["ball-1", "ball-1", "ball-1"],
            "frame" => &[0i64, 1, 2],
            "pos_x" => &[0.0, 1.0, 2.0],
            "pos_y" => &[0.0, 0.0, 0.0],
            "pos_z" => &[2.0, 2.1, 2.2],
            "vel_x" => &[0.1, 0.1, 0.1],
            "vel_y" => &[0.0, 0.0, 0.0],
            "vel_z" => &[0.0, -0.05, -0.1],
        ]?;

        let extractor = FeatureExtractor::new();
        let result = extractor.compute_targets(&df)?;

        // Delta kolonları var mı?
        assert!(result.column("delta_pos_x").is_ok());
        assert!(result.column("delta_vel_z").is_ok());

        // Frame 0: delta_pos_x = pos_x[1] - pos_x[0] = 1.0 - 0.0 = 1.0
        let delta_pos_x = result.column("delta_pos_x")?.f64()?;
        assert!((delta_pos_x.get(0).unwrap() - 1.0).abs() < 1e-6);

        // Frame 1: delta_pos_x = pos_x[2] - pos_x[1] = 2.0 - 1.0 = 1.0
        assert!((delta_pos_x.get(1).unwrap() - 1.0).abs() < 1e-6);

        // Frame 2: Son frame, delta null olmalı
        assert!(delta_pos_x.get(2).is_none());

        Ok(())
    }

    #[test]
    fn test_filter_valid_rows() -> Result<()> {
        let df = df![
            "simulation_id" => &["sim-0001", "sim-0001", "sim-0001"],
            "frame" => &[0i64, 1, 2],
            "pos_x" => &[0.0, 1.0, 2.0],
            "delta_pos_x" => &[Some(1.0), Some(1.0), None],
            "frame_continuous" => &[true, true, false],
        ]?;

        let extractor = FeatureExtractor::new();
        let filtered = extractor.filter_valid_rows(&df)?;

        // Son frame filtrelendi
        assert_eq!(filtered.height(), 2);

        Ok(())
    }

    #[test]
    fn test_missing_frame_detection() -> Result<()> {
        // Frame 0, 1, 3 (Frame 2 eksik!)
        let df = df![
            "simulation_id" => &["sim-0001", "sim-0001", "sim-0001"],
            "object_id" => &["ball-1", "ball-1", "ball-1"],
            "frame" => &[0i64, 1, 3],  // Frame 2 missing!
            "pos_x" => &[0.0, 1.0, 3.0],
            "pos_y" => &[0.0, 0.0, 0.0],
            "pos_z" => &[2.0, 2.1, 2.3],
            "vel_x" => &[0.1, 0.1, 0.1],
            "vel_y" => &[0.0, 0.0, 0.0],
            "vel_z" => &[0.0, -0.1, -0.3],
            "grav_x" => &[0.0, 0.0, 0.0],
            "grav_y" => &[0.0, 0.0, 0.0],
            "grav_z" => &[-9.81, -9.81, -9.81],
            "mass_kg" => &[1.0, 1.0, 1.0],
            "friction" => &[0.0, 0.0, 0.0],
            "restitution" => &[0.0, 0.0, 0.0],
            "dt_s" => &[0.016666667, 0.016666667, 0.016666667],
        ]?;

        let (inputs, targets) = extract_features(&df)?;

        // Frame 0 → 1: ✅ Geçerli (frame_continuous = true)
        // Frame 1 → 3: ❌ Geçersiz (frame_continuous = false, Frame 2 eksik)
        // Frame 3 → null: ❌ Son frame

        // Sadece 1 geçerli transition olmalı (Frame 0 → 1)
        assert_eq!(
            inputs.height(),
            1,
            "Expected 1 valid transition (0→1), got {}",
            inputs.height()
        );
        assert_eq!(targets.height(), 1);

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
        // Target: 6 kolon (delta_*)
        assert_eq!(targets.width(), 6);

        // Targets are deltas, not absolutes
        assert!(targets.column("delta_pos_x").is_ok());
        assert!(targets.column("next_pos_x").is_err()); // Old name shouldn't exist

        Ok(())
    }

    #[test]
    fn test_metadata_stays_aligned_after_sort_and_filter() -> Result<()> {
        let df = df![
            "simulation_id" => &["sim-b", "sim-a", "sim-a", "sim-a"],
            "object_id" => &["ball", "ball", "ball", "ball"],
            "frame" => &[0i64, 2, 0, 1],
            "pos_x" => &[10.0, 2.0, 0.0, 1.0],
            "pos_y" => &[0.0, 0.0, 0.0, 0.0],
            "pos_z" => &[2.0, 2.0, 2.0, 2.0],
            "vel_x" => &[0.0, 0.0, 0.0, 0.0],
            "vel_y" => &[0.0, 0.0, 0.0, 0.0],
            "vel_z" => &[0.0, 0.0, 0.0, 0.0],
            "grav_x" => &[0.0, 0.0, 0.0, 0.0],
            "grav_y" => &[0.0, 0.0, 0.0, 0.0],
            "grav_z" => &[-9.81, -9.81, -9.81, -9.81],
            "mass_kg" => &[1.0, 1.0, 1.0, 1.0],
            "friction" => &[0.0, 0.0, 0.0, 0.0],
            "restitution" => &[0.0, 0.0, 0.0, 0.0],
            "dt_s" => &[0.1, 0.1, 0.1, 0.1],
        ]?;

        let (metadata, inputs, targets) = extract_features_with_metadata(&df)?;
        assert_eq!(metadata.height(), 2);
        assert_eq!(inputs.height(), metadata.height());
        assert_eq!(targets.height(), metadata.height());
        assert_eq!(metadata.column("frame")?.i64()?.get(0), Some(0));
        assert_eq!(metadata.column("frame")?.i64()?.get(1), Some(1));
        assert_eq!(inputs.column("pos_x")?.f64()?.get(0), Some(0.0));
        assert_eq!(inputs.column("pos_x")?.f64()?.get(1), Some(1.0));

        Ok(())
    }

    #[test]
    fn test_multi_object_no_leakage() -> Result<()> {
        // İki farklı obje, her biri 3 frame
        // KRİTİK TEST: ball-1'in son frame'i ball-2'nin ilk frame'i ile eşleşMEMELİ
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

        // KRİTİK KONTROL: ball-1 frame 0'ın delta_pos_x'i
        // ball-1 frame 1'in pos_x - frame 0'ın pos_x olmalı
        // = 1.0 - 0.0 = 1.0
        let delta_pos_x = result.column("delta_pos_x")?.f64()?;
        let first_ball_delta = delta_pos_x.get(0).unwrap();
        assert!(
            (first_ball_delta - 1.0).abs() < 1e-6,
            "ball-1 frame 0 delta should be 1.0, got {}",
            first_ball_delta
        );

        // ball-1'in son frame'i (frame 2) ball-2'den ALMAMIŞ olmalı
        // Eski bug: ball-1 frame 2'nin next = ball-2 frame 0 = 10.0
        // delta = 10.0 - 2.0 = 8.0 (YANLIŞ!)
        // Yeni: ball-1 frame 2'nin next = null
        // delta = null (DOĞRU!)
        let ball1_last_delta = delta_pos_x.get(2);
        assert!(
            ball1_last_delta.is_none(),
            "ball-1 last frame delta should be null (no cross-object leak!)"
        );

        // ball-2 frame 0'ın delta_pos_x'i
        // ball-2 frame 1 - frame 0 = 11.0 - 10.0 = 1.0
        let ball2_first_delta = delta_pos_x.get(3).unwrap();
        assert!(
            (ball2_first_delta - 1.0).abs() < 1e-6,
            "ball-2 frame 0 delta should be 1.0, got {}",
            ball2_first_delta
        );

        Ok(())
    }
}
