//! # Dataset Module - JSONL to Parquet Pipeline
//!
//! Bu modül JSONL formatındaki simülasyon verilerini Polars kullanarak
//! Parquet formatına dönüştürür, train/val/test split yapar ve feature
//! extraction işlemlerini gerçekleştirir.
//!
//! ## Özellikler
//! - JSONL → DataFrame → Parquet dönüşümü
//! - Simulation-based split (70/20/10) - data leakage önleme
//! - Feature extraction (13 input özelliği)
//! - Normalizasyon (yalnızca train istatistikleriyle)
//! - Parquet metadata ve sürüm bilgisi

mod convert;
mod features;
mod normalize;
mod split;

pub use convert::{jsonl_to_parquet, ParquetConverter};
pub use features::{
    extract_features, extract_features_with_metadata, FeatureExtractor, MODEL_INPUT_FEATURES,
    MODEL_TARGET_FEATURES,
};
pub use normalize::{
    compute_statistics, denormalize_features, normalize_features, NormalizationStats,
};
pub use split::{split_by_simulation, DataSplit, SplitRatio};
