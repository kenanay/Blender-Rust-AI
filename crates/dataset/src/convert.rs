//! JSONL → Parquet Dönüştürücü
//!
//! SimulationRecord'ları JSONL'den okuyup Polars DataFrame'e çevirir
//! ve Parquet formatında yazar.

use anyhow::{Context, Result};
use polars::prelude::*;
use schema::SimulationRecord;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// JSONL dosyasını Parquet'e dönüştürür
pub fn jsonl_to_parquet(jsonl_path: &Path, parquet_path: &Path) -> Result<usize> {
    let converter = ParquetConverter::new();
    converter.convert(jsonl_path, parquet_path)
}

/// Parquet dönüştürme işlemlerini yöneten struct
pub struct ParquetConverter {
    // İleride compression, batch size gibi ayarlar eklenebilir
}

impl ParquetConverter {
    pub fn new() -> Self {
        Self {}
    }

    /// JSONL dosyasını okuyup Parquet'e yazar
    pub fn convert(&self, jsonl_path: &Path, parquet_path: &Path) -> Result<usize> {
        // 1. JSONL'den kayıtları oku
        let records = self.read_jsonl(jsonl_path)?;
        let record_count = records.len();

        // 2. DataFrame'e dönüştür
        let df = self.records_to_dataframe(&records)?;

        // 3. Parquet'e yaz
        self.write_parquet(&df, parquet_path)?;

        Ok(record_count)
    }

    fn read_jsonl(&self, path: &Path) -> Result<Vec<SimulationRecord>> {
        let file = File::open(path)
            .with_context(|| format!("JSONL dosyası açılamadı: {}", path.display()))?;
        let reader = BufReader::new(file);
        let mut records = Vec::new();

        for (line_num, line) in reader.lines().enumerate() {
            let line = line.with_context(|| format!("Satır {} okunamadı", line_num + 1))?;
            let record: SimulationRecord = serde_json::from_str(&line)
                .with_context(|| format!("Satır {} parse edilemedi", line_num + 1))?;
            records.push(record);
        }

        Ok(records)
    }

    fn records_to_dataframe(&self, records: &[SimulationRecord]) -> Result<DataFrame> {
        // Vektörleri column-wise organize et
        let schema_versions: Vec<String> =
            records.iter().map(|r| r.schema_version.clone()).collect();
        let simulation_ids: Vec<String> = records.iter().map(|r| r.simulation_id.clone()).collect();
        let object_ids: Vec<String> = records.iter().map(|r| r.object_id.clone()).collect();
        let frames: Vec<i64> = records.iter().map(|r| r.frame as i64).collect();
        let times: Vec<f64> = records.iter().map(|r| r.time_s).collect();
        let dts: Vec<f64> = records.iter().map(|r| r.dt_s).collect();

        // 3D vektörleri ayrı kolonlara ayır
        let pos_x: Vec<f64> = records.iter().map(|r| r.position_m[0]).collect();
        let pos_y: Vec<f64> = records.iter().map(|r| r.position_m[1]).collect();
        let pos_z: Vec<f64> = records.iter().map(|r| r.position_m[2]).collect();

        let vel_x: Vec<f64> = records.iter().map(|r| r.velocity_m_s[0]).collect();
        let vel_y: Vec<f64> = records.iter().map(|r| r.velocity_m_s[1]).collect();
        let vel_z: Vec<f64> = records.iter().map(|r| r.velocity_m_s[2]).collect();

        let grav_x: Vec<f64> = records.iter().map(|r| r.gravity_m_s2[0]).collect();
        let grav_y: Vec<f64> = records.iter().map(|r| r.gravity_m_s2[1]).collect();
        let grav_z: Vec<f64> = records.iter().map(|r| r.gravity_m_s2[2]).collect();

        let masses: Vec<f64> = records.iter().map(|r| r.mass_kg).collect();
        let frictions: Vec<f64> = records.iter().map(|r| r.friction).collect();
        let restitutions: Vec<f64> = records.iter().map(|r| r.restitution).collect();

        let coord_systems: Vec<String> = records
            .iter()
            .map(|r| match r.coordinate_system {
                schema::CoordinateSystem::ZUp => "Z_UP".to_string(),
            })
            .collect();
        let sources: Vec<String> = records
            .iter()
            .map(|r| match r.source {
                schema::DataSource::Analytic => "analytic".to_string(),
                schema::DataSource::BlenderSolver => "blender_solver".to_string(),
                schema::DataSource::BlenderRigidbody => "blender_rigidbody".to_string(),
            })
            .collect();

        // DataFrame oluştur
        let df = df![
            "schema_version" => schema_versions,
            "simulation_id" => simulation_ids,
            "object_id" => object_ids,
            "frame" => frames,
            "time_s" => times,
            "dt_s" => dts,
            "pos_x" => pos_x,
            "pos_y" => pos_y,
            "pos_z" => pos_z,
            "vel_x" => vel_x,
            "vel_y" => vel_y,
            "vel_z" => vel_z,
            "grav_x" => grav_x,
            "grav_y" => grav_y,
            "grav_z" => grav_z,
            "mass_kg" => masses,
            "friction" => frictions,
            "restitution" => restitutions,
            "coordinate_system" => coord_systems,
            "source" => sources,
        ]?;

        Ok(df)
    }

    fn write_parquet(&self, df: &DataFrame, path: &Path) -> Result<()> {
        // Parent directory oluştur
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let file = File::create(path)
            .with_context(|| format!("Parquet dosyası oluşturulamadı: {}", path.display()))?;

        // Parquet writer ayarları
        ParquetWriter::new(file)
            .with_compression(ParquetCompression::Snappy)
            .finish(&mut df.clone())?;

        Ok(())
    }
}

impl Default for ParquetConverter {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use schema::SimulationRecord;
    use std::io::Write;
    use tempfile::NamedTempFile;

    fn create_test_record(sim_id: &str, frame: i64) -> SimulationRecord {
        SimulationRecord {
            schema_version: "1.3.0".to_string(),
            simulation_id: sim_id.to_string(),
            object_id: "ball-1".to_string(),
            frame: frame as u32,
            time_s: frame as f64 * 0.016666667,
            dt_s: 0.016666667,
            position_m: [0.0, 0.0, 2.0 + frame as f64 * 0.1],
            velocity_m_s: [0.2, 0.0, frame as f64 * 0.01],
            gravity_m_s2: [0.0, 0.0, -9.81],
            mass_kg: 1.0,
            friction: 0.0,
            restitution: 0.0,
            coordinate_system: schema::CoordinateSystem::ZUp,
            source: schema::DataSource::Analytic,
        }
    }

    #[test]
    fn test_jsonl_to_parquet_conversion() -> Result<()> {
        // Geçici JSONL dosyası oluştur
        let mut jsonl_file = NamedTempFile::new()?;
        for i in 0..10 {
            let record = create_test_record("sim-0001", i);
            writeln!(jsonl_file, "{}", serde_json::to_string(&record)?)?;
        }
        jsonl_file.flush()?;

        // Geçici Parquet dosyası
        let parquet_file = NamedTempFile::new()?;
        let parquet_path = parquet_file.path();

        // Dönüştür
        let count = jsonl_to_parquet(jsonl_file.path(), parquet_path)?;
        assert_eq!(count, 10);

        // Parquet'i geri oku ve doğrula
        let df = ParquetReader::new(File::open(parquet_path)?).finish()?;
        assert_eq!(df.height(), 10);
        assert_eq!(df.width(), 20); // 20 kolon

        Ok(())
    }

    #[test]
    fn test_records_to_dataframe() -> Result<()> {
        let records = vec![
            create_test_record("sim-0001", 0),
            create_test_record("sim-0001", 1),
            create_test_record("sim-0002", 0),
        ];

        let converter = ParquetConverter::new();
        let df = converter.records_to_dataframe(&records)?;

        assert_eq!(df.height(), 3);
        assert_eq!(df.width(), 20);

        // Kolon isimlerini kontrol et
        let columns: Vec<String> = df
            .get_column_names()
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert!(columns.contains(&"simulation_id".to_string()));
        assert!(columns.contains(&"pos_x".to_string()));
        assert!(columns.contains(&"vel_z".to_string()));
        assert!(columns.contains(&"grav_y".to_string()));

        Ok(())
    }
}
