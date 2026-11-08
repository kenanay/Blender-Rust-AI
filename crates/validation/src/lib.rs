use schema::SimulationRecord;
use std::collections::HashMap;

pub mod collision_detection;

/// Doğrulama hatası türleri
#[derive(Debug, Clone)]
pub enum ValidationError {
    /// Şema doğrulama hatası
    SchemaError(String),
    /// Fiziksel kısıt ihlali
    PhysicalConstraintViolation(String),
    /// Simülasyon tutarlılık hatası
    SimulationConsistency(String),
}

impl std::fmt::Display for ValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SchemaError(msg) => write!(f, "Şema Hatası: {}", msg),
            Self::PhysicalConstraintViolation(msg) => write!(f, "Fiziksel Kısıt İhlali: {}", msg),
            Self::SimulationConsistency(msg) => write!(f, "Simülasyon Tutarlılık Hatası: {}", msg),
        }
    }
}

impl std::error::Error for ValidationError {}

/// Tek bir kaydı doğrular
pub fn validate_record(record: &SimulationRecord) -> Result<(), ValidationError> {
    // Önce yapısal doğrulama
    record
        .validate_structure()
        .map_err(ValidationError::SchemaError)?;

    // Fiziksel kısıtlar
    validate_physical_constraints(record)?;

    Ok(())
}

/// Fiziksel kısıtları kontrol eder
fn validate_physical_constraints(record: &SimulationRecord) -> Result<(), ValidationError> {
    // Kütle çok küçük olmamalı (nümerik kararsızlık)
    if record.mass_kg < 1e-6 {
        return Err(ValidationError::PhysicalConstraintViolation(format!(
            "Kütle çok küçük: {} kg (minimum: 1e-6)",
            record.mass_kg
        )));
    }

    // Kütle çok büyük olmamalı (makul limit)
    if record.mass_kg > 1e6 {
        return Err(ValidationError::PhysicalConstraintViolation(format!(
            "Kütle çok büyük: {} kg (maksimum: 1e6)",
            record.mass_kg
        )));
    }

    // Hız makul bir aralıkta olmalı (örn: ışık hızının altında)
    let velocity_magnitude = (record.velocity_m_s[0].powi(2)
        + record.velocity_m_s[1].powi(2)
        + record.velocity_m_s[2].powi(2))
    .sqrt();

    if velocity_magnitude > 1e6 {
        return Err(ValidationError::PhysicalConstraintViolation(format!(
            "Hız çok yüksek: {:.2} m/s (maksimum: 1e6)",
            velocity_magnitude
        )));
    }

    // Yerçekimi makul bir aralıkta olmalı
    let gravity_magnitude = (record.gravity_m_s2[0].powi(2)
        + record.gravity_m_s2[1].powi(2)
        + record.gravity_m_s2[2].powi(2))
    .sqrt();

    if gravity_magnitude > 100.0 {
        return Err(ValidationError::PhysicalConstraintViolation(format!(
            "Yerçekimi çok yüksek: {:.2} m/s² (maksimum: 100)",
            gravity_magnitude
        )));
    }

    Ok(())
}

/// Simülasyon tutarlılığını kontrol eder
/// ÖNEMLİ: Kayıtlar (simulation_id, object_id) ile gruplandırılır
pub fn validate_simulation_consistency(
    records: &[SimulationRecord],
) -> Result<(), Vec<ValidationError>> {
    let mut errors = Vec::new();

    // (simulation_id, object_id) çiftine göre grupla
    let mut by_sim_object: HashMap<(String, String), Vec<&SimulationRecord>> = HashMap::new();

    for record in records {
        by_sim_object
            .entry((record.simulation_id.clone(), record.object_id.clone()))
            .or_default()
            .push(record);
    }

    // Her (simülasyon, nesne) çiftini kontrol et
    for ((sim_id, obj_id), sim_records) in by_sim_object.iter_mut() {
        // Frame numarasına göre sırala
        sim_records.sort_by_key(|r| r.frame);

        // Mükerrer frame kontrolü
        let mut seen_frames = std::collections::HashSet::new();
        for record in sim_records.iter() {
            if !seen_frames.insert(record.frame) {
                errors.push(ValidationError::SimulationConsistency(format!(
                    "Simülasyon {} nesne {}: Mükerrer frame {}",
                    sim_id, obj_id, record.frame
                )));
            }
        }

        // Ardışık frame ve zaman kontrolü
        for window in sim_records.windows(2) {
            let prev = window[0];
            let curr = window[1];

            // Zaman geri gitmemeli
            if curr.time_s < prev.time_s {
                errors.push(ValidationError::SimulationConsistency(format!(
                    "Simülasyon {} nesne {}: Zaman geri gidiyor - frame {} ({:.6}s) -> frame {} ({:.6}s)",
                    sim_id, obj_id, prev.frame, prev.time_s, curr.frame, curr.time_s
                )));
            }

            // Frame numaraları ardışık olmalı
            if curr.frame != prev.frame + 1 {
                errors.push(ValidationError::SimulationConsistency(format!(
                    "Simülasyon {} nesne {}: Frame atlama - {} -> {}",
                    sim_id, obj_id, prev.frame, curr.frame
                )));
            }

            // Zaman adımı tutarlı olmalı (küçük tolerans ile)
            let actual_dt = curr.time_s - prev.time_s;
            let expected_dt = curr.dt_s;
            let tolerance = expected_dt * 0.01; // %1 tolerans

            if (actual_dt - expected_dt).abs() > tolerance {
                errors.push(ValidationError::SimulationConsistency(format!(
                    "Simülasyon {} nesne {}: Tutarsız zaman adımı - frame {}-{}: beklenen {:.6}s, gerçek {:.6}s",
                    sim_id, obj_id, prev.frame, curr.frame, expected_dt, actual_dt
                )));
            }

            // Fiziksel özellikler değişmemeli
            if (prev.mass_kg - curr.mass_kg).abs() > 1e-9 {
                errors.push(ValidationError::SimulationConsistency(format!(
                    "Simülasyon {} nesne {}: Kütle değişti ({} kg -> {} kg)",
                    sim_id, obj_id, prev.mass_kg, curr.mass_kg
                )));
            }
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Doğrulama raporu
#[derive(Debug)]
pub struct ValidationReport {
    pub total_records: usize,
    pub valid_records: usize,
    pub record_errors: Vec<(usize, ValidationError)>, // Kayıt bazlı hatalar
    pub consistency_errors: Vec<ValidationError>,     // Simülasyon tutarlılık hataları
}

impl ValidationReport {
    pub fn is_valid(&self) -> bool {
        self.record_errors.is_empty() && self.consistency_errors.is_empty()
    }

    pub fn total_errors(&self) -> usize {
        self.record_errors.len() + self.consistency_errors.len()
    }

    pub fn print_summary(&self) {
        println!("=== Doğrulama Raporu ===");
        println!("Toplam kayıt: {}", self.total_records);
        println!("Geçerli kayıt: {}", self.valid_records);
        println!("Kayıt bazlı hata: {}", self.record_errors.len());
        println!("Tutarlılık hatası: {}", self.consistency_errors.len());
        println!("Toplam hata: {}", self.total_errors());

        if !self.record_errors.is_empty() {
            println!("\n📋 Kayıt Bazlı Hatalar:");
            for (idx, error) in &self.record_errors {
                println!("  [Kayıt {}] {}", idx, error);
            }
        }

        if !self.consistency_errors.is_empty() {
            println!("\n🔗 Simülasyon Tutarlılık Hataları:");
            for error in &self.consistency_errors {
                println!("  {}", error);
            }
        }
    }
}

/// Tüm kayıtları doğrular ve rapor oluşturur
pub fn validate_all(records: &[SimulationRecord]) -> ValidationReport {
    let mut record_errors = Vec::new();
    let mut failed_records = std::collections::HashSet::new();

    // Her kaydı ayrı ayrı doğrula
    for (idx, record) in records.iter().enumerate() {
        if let Err(e) = validate_record(record) {
            record_errors.push((idx, e));
            failed_records.insert(idx);
        }
    }

    // Simülasyon tutarlılığını kontrol et
    let consistency_errors = if records.is_empty() {
        vec![ValidationError::SimulationConsistency(
            "Veri kümesi boş; en az bir kayıt gerekli".to_owned(),
        )]
    } else {
        match validate_simulation_consistency(records) {
            Ok(()) => Vec::new(),
            Err(errors) => errors,
        }
    };

    let valid_records = records.len() - failed_records.len();

    ValidationReport {
        total_records: records.len(),
        valid_records,
        record_errors,
        consistency_errors,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use schema::{CoordinateSystem, DataSource, SCHEMA_VERSION};

    fn create_valid_record(sim_id: &str, frame: u32, time_s: f64) -> SimulationRecord {
        SimulationRecord {
            schema_version: SCHEMA_VERSION.to_string(),
            simulation_id: sim_id.to_string(),
            object_id: "ball-1".to_string(),
            frame,
            time_s,
            dt_s: 0.016666667,
            position_m: [0.0, 0.0, 2.0],
            velocity_m_s: [0.2, 0.0, 0.0],
            gravity_m_s2: [0.0, 0.0, -9.81],
            mass_kg: 1.0,
            friction: 0.0,
            restitution: 0.8,
            coordinate_system: CoordinateSystem::ZUp,
            source: DataSource::Analytic,
        }
    }

    #[test]
    fn test_empty_dataset_is_invalid() {
        let report = validate_all(&[]);
        assert!(!report.is_valid());
        assert_eq!(report.total_errors(), 1);
    }

    #[test]
    fn test_valid_record() {
        let record = create_valid_record("sim-001", 0, 0.0);
        assert!(validate_record(&record).is_ok());
    }

    #[test]
    fn test_mass_too_small() {
        let mut record = create_valid_record("sim-001", 0, 0.0);
        record.mass_kg = 1e-7;
        assert!(matches!(
            validate_record(&record),
            Err(ValidationError::PhysicalConstraintViolation(_))
        ));
    }

    #[test]
    fn test_velocity_too_high() {
        let mut record = create_valid_record("sim-001", 0, 0.0);
        record.velocity_m_s = [1e7, 0.0, 0.0];
        assert!(matches!(
            validate_record(&record),
            Err(ValidationError::PhysicalConstraintViolation(_))
        ));
    }

    #[test]
    fn test_time_consistency() {
        let records = vec![
            create_valid_record("sim-001", 0, 0.0),
            create_valid_record("sim-001", 1, 0.016666667),
            create_valid_record("sim-001", 2, 0.033333334),
        ];

        assert!(validate_simulation_consistency(&records).is_ok());
    }

    #[test]
    fn test_time_goes_backward() {
        let records = vec![
            create_valid_record("sim-001", 0, 0.0),
            create_valid_record("sim-001", 1, 0.016666667),
            create_valid_record("sim-001", 2, 0.010), // Geri gidiyor!
        ];

        assert!(validate_simulation_consistency(&records).is_err());
    }

    #[test]
    fn test_frame_skip() {
        let records = vec![
            create_valid_record("sim-001", 0, 0.0),
            create_valid_record("sim-001", 2, 0.033333334), // Frame 1 atlandı
        ];

        assert!(validate_simulation_consistency(&records).is_err());
    }

    #[test]
    fn test_multi_object_no_confusion() {
        // Aynı simülasyonda iki nesne, frame'ler karışmamalı
        let mut record1 = create_valid_record("sim-001", 0, 0.0);
        record1.object_id = "ball-1".to_string();

        let mut record2 = create_valid_record("sim-001", 0, 0.0);
        record2.object_id = "ball-2".to_string();

        let mut record3 = create_valid_record("sim-001", 1, 0.016666667);
        record3.object_id = "ball-1".to_string();

        let records = vec![record1, record2, record3];

        // İki nesne aynı frame'de olabilir, hata olmamalı
        assert!(validate_simulation_consistency(&records).is_ok());
    }

    #[test]
    fn test_duplicate_frame_same_object() {
        // Aynı nesne için mükerrer frame
        let record1 = create_valid_record("sim-001", 0, 0.0);
        let record2 = create_valid_record("sim-001", 0, 0.0);

        let records = vec![record1, record2];

        assert!(validate_simulation_consistency(&records).is_err());
    }
}
