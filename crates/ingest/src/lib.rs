use anyhow::{Context, Result};
use schema::SimulationRecord;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// JSONL dosyasından simülasyon kayıtlarını okur
pub struct JsonlReader {
    path: String,
}

impl JsonlReader {
    pub fn new<P: AsRef<Path>>(path: P) -> Self {
        Self {
            path: path.as_ref().to_string_lossy().to_string(),
        }
    }

    /// Tüm kayıtları okur ve doğrulama yapar
    pub fn read_all(&self) -> Result<Vec<SimulationRecord>> {
        let file =
            File::open(&self.path).with_context(|| format!("Dosya açılamadı: {}", self.path))?;

        let reader = BufReader::new(file);
        let mut records = Vec::new();

        for (line_num, line) in reader.lines().enumerate() {
            let line =
                line.with_context(|| format!("Satır {} okunamadı: {}", line_num + 1, self.path))?;

            // Boş satırları atla
            if line.trim().is_empty() {
                continue;
            }

            let record: SimulationRecord = serde_json::from_str(&line).with_context(|| {
                format!(
                    "JSON parse hatası - Dosya: {}, Satır: {}\nİçerik: {}",
                    self.path,
                    line_num + 1,
                    &line[..line.len().min(100)]
                )
            })?;

            records.push(record);
        }

        Ok(records)
    }

    /// Kayıtları iterator olarak okur (bellek tasarrufu için)
    pub fn iter_records(&self) -> Result<RecordIterator> {
        let file =
            File::open(&self.path).with_context(|| format!("Dosya açılamadı: {}", self.path))?;

        Ok(RecordIterator {
            reader: BufReader::new(file),
            line_num: 0,
            path: self.path.clone(),
        })
    }
}

/// Kayıtları teker teker okumak için iterator
pub struct RecordIterator {
    reader: BufReader<File>,
    line_num: usize,
    path: String,
}

impl Iterator for RecordIterator {
    type Item = Result<SimulationRecord>;

    fn next(&mut self) -> Option<Self::Item> {
        let mut line = String::new();

        loop {
            line.clear();
            self.line_num += 1;

            match self.reader.read_line(&mut line) {
                Ok(0) => return None, // EOF
                Ok(_) => {
                    // Boş satırları atla
                    if line.trim().is_empty() {
                        continue;
                    }

                    let result = serde_json::from_str(&line).with_context(|| {
                        format!(
                            "JSON parse hatası - Dosya: {}, Satır: {}\nİçerik: {}",
                            self.path,
                            self.line_num,
                            &line[..line.len().min(100)]
                        )
                    });

                    return Some(result);
                }
                Err(e) => {
                    return Some(Err(anyhow::anyhow!(
                        "Satır {} okunamadı: {}: {}",
                        self.line_num,
                        self.path,
                        e
                    )));
                }
            }
        }
    }
}

/// İstatistik raporu
#[derive(Debug)]
pub struct IngestStats {
    pub total_records: usize,
    pub unique_simulations: usize,
    pub unique_objects: usize,
    pub max_frame: u32,
    pub time_range: (f64, f64),
}

/// Kayıtlardan temel istatistikleri hesaplar
pub fn calculate_stats(records: &[SimulationRecord]) -> IngestStats {
    use std::collections::HashSet;

    if records.is_empty() {
        return IngestStats {
            total_records: 0,
            unique_simulations: 0,
            unique_objects: 0,
            max_frame: 0,
            time_range: (0.0, 0.0),
        };
    }

    let mut sim_ids = HashSet::new();
    let mut obj_ids = HashSet::new();
    let mut max_frame = 0u32;
    let mut min_time = f64::MAX;
    let mut max_time = f64::MIN;

    for record in records {
        sim_ids.insert(record.simulation_id.clone());
        obj_ids.insert(record.object_id.clone());
        max_frame = max_frame.max(record.frame);
        min_time = min_time.min(record.time_s);
        max_time = max_time.max(record.time_s);
    }

    IngestStats {
        total_records: records.len(),
        unique_simulations: sim_ids.len(),
        unique_objects: obj_ids.len(),
        max_frame,
        time_range: (min_time, max_time),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    fn create_test_jsonl() -> NamedTempFile {
        let mut file = NamedTempFile::new().unwrap();

        writeln!(
            file,
            r#"{{"schema_version":"1.3.0","simulation_id":"sim-0001","object_id":"ball-1","frame":0,"time_s":0.0,"dt_s":0.016666667,"position_m":[0.0,0.0,2.0],"velocity_m_s":[0.2,0.0,0.0],"gravity_m_s2":[0.0,0.0,-9.81],"mass_kg":1.0,"friction":0.0,"restitution":0.8,"coordinate_system":"Z_UP","source":"analytic"}}"#
        ).unwrap();

        writeln!(
            file,
            r#"{{"schema_version":"1.3.0","simulation_id":"sim-0001","object_id":"ball-1","frame":1,"time_s":0.016666667,"dt_s":0.016666667,"position_m":[0.00333,0.0,1.9986],"velocity_m_s":[0.2,0.0,-0.1635],"gravity_m_s2":[0.0,0.0,-9.81],"mass_kg":1.0,"friction":0.0,"restitution":0.8,"coordinate_system":"Z_UP","source":"analytic"}}"#
        ).unwrap();

        file.flush().unwrap();
        file
    }

    #[test]
    fn test_read_all() {
        let file = create_test_jsonl();
        let reader = JsonlReader::new(file.path());
        let records = reader.read_all().unwrap();

        assert_eq!(records.len(), 2);
        assert_eq!(records[0].frame, 0);
        assert_eq!(records[1].frame, 1);
    }

    #[test]
    fn test_iter_records() {
        let file = create_test_jsonl();
        let reader = JsonlReader::new(file.path());
        let mut count = 0;

        for result in reader.iter_records().unwrap() {
            assert!(result.is_ok());
            count += 1;
        }

        assert_eq!(count, 2);
    }

    #[test]
    fn test_calculate_stats() {
        let file = create_test_jsonl();
        let reader = JsonlReader::new(file.path());
        let records = reader.read_all().unwrap();
        let stats = calculate_stats(&records);

        assert_eq!(stats.total_records, 2);
        assert_eq!(stats.unique_simulations, 1);
        assert_eq!(stats.unique_objects, 1);
        assert_eq!(stats.max_frame, 1);
    }

    #[test]
    fn test_calculate_stats_empty_input() {
        let stats = calculate_stats(&[]);
        assert_eq!(stats.total_records, 0);
        assert_eq!(stats.time_range, (0.0, 0.0));
    }
}
