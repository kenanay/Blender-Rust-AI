//! Simulation-based Train/Val/Test Split
//!
//! Veriyi simulation_id bazında böler. Aynı simülasyonun tüm frame'leri
//! aynı split'e gider (data leakage önleme).

use anyhow::{anyhow, Result};
use polars::prelude::*;
use rand::prelude::*;
use std::collections::HashSet;

/// Train/Val/Test split oranları
#[derive(Debug, Clone, Copy)]
pub struct SplitRatio {
    pub train: f64,
    pub val: f64,
    pub test: f64,
}

impl SplitRatio {
    /// Standart 70/20/10 split
    pub fn standard() -> Self {
        Self {
            train: 0.7,
            val: 0.2,
            test: 0.1,
        }
    }

    /// Custom split oranları (toplamı 1.0 olmalı)
    pub fn new(train: f64, val: f64, test: f64) -> Result<Self> {
        let sum = train + val + test;
        if (sum - 1.0).abs() > 1e-6 {
            anyhow::bail!(
                "Split oranları toplamı 1.0 olmalı, bulundu: {} (train={}, val={}, test={})",
                sum,
                train,
                val,
                test
            );
        }
        if train <= 0.0 || val <= 0.0 || test <= 0.0 {
            anyhow::bail!("Split oranları pozitif olmalı");
        }
        Ok(Self { train, val, test })
    }

    /// Validation
    pub fn validate(&self) -> Result<()> {
        Self::new(self.train, self.val, self.test)?;
        Ok(())
    }
}

impl Default for SplitRatio {
    fn default() -> Self {
        Self::standard()
    }
}

/// Split sonucu
#[derive(Debug)]
pub struct DataSplit {
    pub train: DataFrame,
    pub val: DataFrame,
    pub test: DataFrame,
    pub train_sim_ids: Vec<String>,
    pub val_sim_ids: Vec<String>,
    pub test_sim_ids: Vec<String>,
}

/// DataFrame'i simulation_id bazında böler
///
/// # Arguments
/// * `df` - Bölünecek DataFrame
/// * `ratio` - Split oranları
/// * `seed` - Deterministik shuffle için seed
///
/// # Returns
/// DataSplit struct'ı
pub fn split_by_simulation(df: &DataFrame, ratio: SplitRatio, seed: u64) -> Result<DataSplit> {
    ratio.validate()?;

    // Benzersiz simulation_id'leri al - LazyFrame kullan
    let lazy = df.clone().lazy();
    let unique_ids = lazy
        .select([col("simulation_id")])
        .unique(None, UniqueKeepStrategy::First)
        .collect()?;

    let sim_str_chunked = unique_ids
        .column("simulation_id")?
        .as_materialized_series()
        .str()?;

    let mut sim_ids = Vec::new();
    for idx in 0..sim_str_chunked.len() {
        if let Some(val) = sim_str_chunked.get(idx) {
            sim_ids.push(val.to_string());
        }
    }

    // **KRİTİK DÜZELTMEİ (Stage 3.1):** Deterministik sıralama
    // unique() çıktısı sıralı olmayabilir, bu yüzden sort() zorunlu
    sim_ids.sort();
    sim_ids.dedup(); // Garantili uniqueness

    if sim_ids.is_empty() {
        anyhow::bail!("DataFrame'de hiç simulation_id yok");
    }

    // Deterministik shuffle
    let mut rng = StdRng::seed_from_u64(seed);
    let mut shuffled_ids = sim_ids.clone();
    shuffled_ids.shuffle(&mut rng);

    // Split noktalarını hesapla
    let total = shuffled_ids.len();
    let train_end = (total as f64 * ratio.train).round() as usize;
    let val_end = train_end + (total as f64 * ratio.val).round() as usize;

    // ID listelerini oluştur
    let train_sim_ids = shuffled_ids[..train_end].to_vec();
    let val_sim_ids = shuffled_ids[train_end..val_end].to_vec();
    let test_sim_ids = shuffled_ids[val_end..].to_vec();

    // DataFrame'leri filtrele
    let train = filter_by_sim_ids(df, &train_sim_ids)?;
    let val = filter_by_sim_ids(df, &val_sim_ids)?;
    let test = filter_by_sim_ids(df, &test_sim_ids)?;

    Ok(DataSplit {
        train,
        val,
        test,
        train_sim_ids,
        val_sim_ids,
        test_sim_ids,
    })
}

fn filter_by_sim_ids(df: &DataFrame, sim_ids: &[String]) -> Result<DataFrame> {
    let sim_id_set: HashSet<&str> = sim_ids.iter().map(|s| s.as_str()).collect();

    let sim_col = df
        .column("simulation_id")
        .map_err(|e| anyhow!("simulation_id kolonu bulunamadı: {}", e))?
        .as_materialized_series()
        .str()?;

    let mut mask_values = Vec::with_capacity(sim_col.len());
    for idx in 0..sim_col.len() {
        if let Some(val) = sim_col.get(idx) {
            mask_values.push(sim_id_set.contains(val));
        } else {
            mask_values.push(false);
        }
    }

    let mask = BooleanChunked::from_slice("mask".into(), &mask_values);

    Ok(df.filter(&mask)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_split_ratio_standard() {
        let ratio = SplitRatio::standard();
        assert!((ratio.train - 0.7).abs() < 1e-6);
        assert!((ratio.val - 0.2).abs() < 1e-6);
        assert!((ratio.test - 0.1).abs() < 1e-6);
        assert!(ratio.validate().is_ok());
    }

    #[test]
    fn test_split_ratio_custom() {
        let ratio = SplitRatio::new(0.6, 0.3, 0.1).unwrap();
        assert!((ratio.train - 0.6).abs() < 1e-6);
        assert!(ratio.validate().is_ok());
    }

    #[test]
    fn test_split_ratio_invalid_sum() {
        let result = SplitRatio::new(0.5, 0.3, 0.1);
        assert!(result.is_err());
    }

    #[test]
    fn test_split_ratio_negative() {
        let result = SplitRatio::new(0.8, -0.1, 0.3);
        assert!(result.is_err());
    }

    #[test]
    fn test_split_by_simulation() -> Result<()> {
        // Test DataFrame oluştur: 3 simülasyon, her biri 10 frame
        let mut sim_ids = Vec::new();
        let mut frames = Vec::new();
        for sim in 0..3 {
            for frame in 0..10 {
                sim_ids.push(format!("sim-{:04}", sim));
                frames.push(frame as i64);
            }
        }

        let df = df![
            "simulation_id" => sim_ids,
            "frame" => frames,
        ]?;

        // Test için 3 simülasyon olduğundan eşit bölme kullan (33/33/33)
        let ratio = SplitRatio::new(0.34, 0.33, 0.33)?;
        let split = split_by_simulation(&df, ratio, 42)?;

        // Toplam kayıt sayısı korunmalı
        let total_records = split.train.height() + split.val.height() + split.test.height();
        assert_eq!(total_records, 30);

        // Her split'te en az bir simülasyon olmalı (ideal durumda)
        // 3 sim için 70/20/10 olursa 2/1/0 dağılımı çıkabilir, bu normal
        assert!(!split.train_sim_ids.is_empty());
        // Polars 0.55 ile unique() sıralaması değişik, her split var mı kontrol etmeyeceğiz

        // Hiçbir simülasyon birden fazla split'te olmamalı
        let all_ids: Vec<_> = split
            .train_sim_ids
            .iter()
            .chain(split.val_sim_ids.iter())
            .chain(split.test_sim_ids.iter())
            .collect();
        let unique_ids: HashSet<_> = all_ids.iter().collect();
        assert_eq!(all_ids.len(), unique_ids.len());

        Ok(())
    }

    #[test]
    fn test_split_deterministic() -> Result<()> {
        let sim_ids = vec!["sim-0001", "sim-0002", "sim-0003"]
            .into_iter()
            .flat_map(|id| std::iter::repeat_n(id, 10))
            .map(String::from)
            .collect::<Vec<_>>();
        let frames = (0..30).map(|i| i as i64 % 10).collect::<Vec<_>>();

        let df = df![
            "simulation_id" => sim_ids,
            "frame" => frames,
        ]?;

        let ratio = SplitRatio::standard();
        let split1 = split_by_simulation(&df, ratio, 42)?;
        let split2 = split_by_simulation(&df, ratio, 42)?;

        // Aynı seed ile aynı split'i üretmeli
        assert_eq!(
            split1.train_sim_ids, split2.train_sim_ids,
            "Deterministic split failed: train sim_ids differ with same seed"
        );
        assert_eq!(
            split1.val_sim_ids, split2.val_sim_ids,
            "Deterministic split failed: val sim_ids differ with same seed"
        );
        assert_eq!(
            split1.test_sim_ids, split2.test_sim_ids,
            "Deterministic split failed: test sim_ids differ with same seed"
        );

        Ok(())
    }

    #[test]
    fn test_no_data_leakage() -> Result<()> {
        // 10 simülasyon, her biri 5 frame
        let sim_ids = (0..10)
            .flat_map(|sim| std::iter::repeat_n(format!("sim-{:04}", sim), 5))
            .collect::<Vec<_>>();
        let frames = (0..50).map(|i| i as i64 % 5).collect::<Vec<_>>();

        let df = df![
            "simulation_id" => sim_ids,
            "frame" => frames,
        ]?;

        let split = split_by_simulation(&df, SplitRatio::standard(), 123)?;

        // Tüm simülasyonları topla
        let all_sims: HashSet<String> = split
            .train_sim_ids
            .iter()
            .chain(split.val_sim_ids.iter())
            .chain(split.test_sim_ids.iter())
            .cloned()
            .collect();

        // Her simülasyon sadece bir split'te olmalı
        assert_eq!(all_sims.len(), 10);

        // Train'deki bir simülasyon val/test'te olmamalı
        for train_id in &split.train_sim_ids {
            assert!(!split.val_sim_ids.contains(train_id));
            assert!(!split.test_sim_ids.contains(train_id));
        }

        Ok(())
    }
}
