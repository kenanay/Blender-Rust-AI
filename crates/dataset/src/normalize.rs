//! Feature Normalization
//!
//! Train istatistiklerini kullanarak feature'ları normalize eder.
//! Val/Test için aynı train istatistikleri kullanılır (data leakage önleme).

use anyhow::{anyhow, Result};
use polars::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

/// Feature normalization istatistikleri
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NormalizationStats {
    /// Feature name -> (mean, std_dev)
    pub stats: HashMap<String, (f64, f64)>,
}

impl NormalizationStats {
    pub fn new() -> Self {
        Self {
            stats: HashMap::new(),
        }
    }

    /// Bir feature için istatistik ekle
    pub fn add_stat(&mut self, feature: &str, mean: f64, std_dev: f64) {
        self.stats.insert(feature.to_string(), (mean, std_dev));
    }

    /// Bir feature için istatistik al
    pub fn get_stat(&self, feature: &str) -> Option<(f64, f64)> {
        self.stats.get(feature).copied()
    }

    /// Tüm feature'lar için istatistik var mı kontrol et
    pub fn has_all_features(&self, features: &[&str]) -> bool {
        features.iter().all(|f| self.stats.contains_key(*f))
    }

    /// İstatistikleri tekrar üretilebilir rollout/evaluation için JSON'a kaydet.
    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<()> {
        let file = std::fs::File::create(path.as_ref())?;
        serde_json::to_writer_pretty(file, self)?;
        Ok(())
    }

    /// Daha önce train split'inden hesaplanmış istatistikleri yükle.
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self> {
        let file = std::fs::File::open(path.as_ref())?;
        Ok(serde_json::from_reader(file)?)
    }
}

impl Default for NormalizationStats {
    fn default() -> Self {
        Self::new()
    }
}

/// Train DataFrame'den normalization istatistikleri hesapla
///
/// Her feature için mean ve std_dev hesaplar.
/// Std_dev sıfırsa (constant feature) 1.0 kullanılır.
pub fn compute_statistics(df: &DataFrame, features: &[&str]) -> Result<NormalizationStats> {
    let mut stats = NormalizationStats::new();

    for feature in features {
        let col = df
            .column(feature)
            .map_err(|e| anyhow!("Feature kolonu bulunamadı {}: {}", feature, e))?;

        let series = col.as_materialized_series();

        let mean = series
            .mean()
            .ok_or_else(|| anyhow!("Mean hesaplanamadı: {}", feature))?;

        let std = series
            .std(1) // ddof=1 (sample std)
            .ok_or_else(|| anyhow!("Std hesaplanamadı: {}", feature))?;

        // Std sıfırsa (constant feature) 1.0 kullan
        let std = if std.abs() < 1e-10 { 1.0 } else { std };

        stats.add_stat(feature, mean, std);
    }

    Ok(stats)
}

/// DataFrame'i normalize et
///
/// Her feature için: (x - mean) / std
pub fn normalize_features(
    df: &DataFrame,
    stats: &NormalizationStats,
    features: &[&str],
) -> Result<DataFrame> {
    let mut normalized_cols = Vec::new();

    for feature in features {
        let (mean, std) = stats
            .get_stat(feature)
            .ok_or_else(|| anyhow!("İstatistik bulunamadı: {}", feature))?;

        let col = df
            .column(feature)
            .map_err(|e| anyhow!("Feature kolonu bulunamadı {}: {}", feature, e))?;

        let series = col.as_materialized_series();

        // (x - mean) / std
        let normalized = (series.clone() - mean) / std;
        normalized_cols.push(normalized.with_name((*feature).into()).into());
    }

    let height = df.height();
    Ok(DataFrame::new(height, normalized_cols)?)
}

/// DataFrame'i denormalize et (tahminler için)
///
/// Her feature için: x * std + mean
pub fn denormalize_features(
    df: &DataFrame,
    stats: &NormalizationStats,
    features: &[&str],
) -> Result<DataFrame> {
    let mut denormalized_cols = Vec::new();

    for feature in features {
        let (mean, std) = stats
            .get_stat(feature)
            .ok_or_else(|| anyhow!("İstatistik bulunamadı: {}", feature))?;

        let col = df
            .column(feature)
            .map_err(|e| anyhow!("Feature kolonu bulunamadı {}: {}", feature, e))?;

        let series = col.as_materialized_series();

        // x * std + mean
        let denormalized = (series.clone() * std) + mean;
        denormalized_cols.push(denormalized.with_name((*feature).into()).into());
    }

    let height = df.height();
    Ok(DataFrame::new(height, denormalized_cols)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalization_stats_add_get() {
        let mut stats = NormalizationStats::new();
        stats.add_stat("pos_x", 1.5, 0.5);

        let (mean, std) = stats.get_stat("pos_x").unwrap();
        assert!((mean - 1.5).abs() < 1e-6);
        assert!((std - 0.5).abs() < 1e-6);

        assert!(stats.get_stat("nonexistent").is_none());
    }

    #[test]
    fn test_has_all_features() {
        let mut stats = NormalizationStats::new();
        stats.add_stat("pos_x", 1.0, 0.5);
        stats.add_stat("pos_y", 2.0, 0.7);

        assert!(stats.has_all_features(&["pos_x", "pos_y"]));
        assert!(!stats.has_all_features(&["pos_x", "pos_y", "pos_z"]));
    }

    #[test]
    fn test_stats_json_round_trip() -> Result<()> {
        let mut stats = NormalizationStats::new();
        stats.add_stat("pos_x", 1.5, 0.25);
        let file = tempfile::NamedTempFile::new()?;
        stats.save_json(file.path())?;

        let loaded = NormalizationStats::load_json(file.path())?;
        assert_eq!(loaded.get_stat("pos_x"), Some((1.5, 0.25)));
        Ok(())
    }

    #[test]
    fn test_compute_statistics() -> Result<()> {
        let df = df![
            "pos_x" => &[0.0, 1.0, 2.0, 3.0, 4.0],
            "pos_y" => &[10.0, 10.0, 10.0, 10.0, 10.0], // constant
            "pos_z" => &[1.0, 2.0, 3.0, 4.0, 5.0],
        ]?;

        let stats = compute_statistics(&df, &["pos_x", "pos_y", "pos_z"])?;

        // pos_x: mean=2.0
        let (mean, _) = stats.get_stat("pos_x").unwrap();
        assert!((mean - 2.0).abs() < 1e-6);

        // pos_y: constant, std should be 1.0
        let (mean, std) = stats.get_stat("pos_y").unwrap();
        assert!((mean - 10.0).abs() < 1e-6);
        assert!((std - 1.0).abs() < 1e-6); // fallback to 1.0

        Ok(())
    }

    #[test]
    fn test_normalize_features() -> Result<()> {
        let df = df![
            "pos_x" => &[0.0, 1.0, 2.0, 3.0, 4.0],
            "pos_y" => &[10.0, 11.0, 12.0, 13.0, 14.0],
        ]?;

        let stats = compute_statistics(&df, &["pos_x", "pos_y"])?;
        let normalized = normalize_features(&df, &stats, &["pos_x", "pos_y"])?;

        // Normalized mean should be ~0
        let norm_mean = normalized
            .column("pos_x")?
            .as_materialized_series()
            .mean()
            .unwrap();
        assert!(norm_mean.abs() < 1e-10);

        // Normalized std should be ~1
        let norm_std = normalized
            .column("pos_x")?
            .as_materialized_series()
            .std(1)
            .unwrap();
        assert!((norm_std - 1.0).abs() < 1e-6);

        Ok(())
    }

    #[test]
    fn test_denormalize_features() -> Result<()> {
        let df = df![
            "pos_x" => &[0.0, 1.0, 2.0, 3.0, 4.0],
            "pos_y" => &[10.0, 11.0, 12.0, 13.0, 14.0],
        ]?;

        let stats = compute_statistics(&df, &["pos_x", "pos_y"])?;
        let normalized = normalize_features(&df, &stats, &["pos_x", "pos_y"])?;
        let denormalized = denormalize_features(&normalized, &stats, &["pos_x", "pos_y"])?;

        // Denormalized değerler orijinale eşit olmalı
        let orig_pos_x = df.column("pos_x")?.f64()?;
        let denorm_pos_x = denormalized.column("pos_x")?.f64()?;

        for i in 0..5 {
            let diff = (orig_pos_x.get(i).unwrap() - denorm_pos_x.get(i).unwrap()).abs();
            assert!(diff < 1e-6);
        }

        Ok(())
    }

    #[test]
    fn test_normalize_zero_variance() -> Result<()> {
        let df = df![
            "constant" => &[5.0, 5.0, 5.0, 5.0, 5.0],
        ]?;

        let stats = compute_statistics(&df, &["constant"])?;
        let (mean, std) = stats.get_stat("constant").unwrap();

        assert!((mean - 5.0).abs() < 1e-6);
        assert!((std - 1.0).abs() < 1e-6); // fallback to 1.0

        let normalized = normalize_features(&df, &stats, &["constant"])?;

        // (5 - 5) / 1 = 0
        let vals = normalized.column("constant")?.f64()?;
        for i in 0..5 {
            assert!(vals.get(i).unwrap().abs() < 1e-6);
        }

        Ok(())
    }
}
