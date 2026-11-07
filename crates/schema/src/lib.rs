use serde::{Deserialize, Serialize};

/// Simülasyon veri şema versiyonu
pub const SCHEMA_VERSION: &str = "1.3.0";

/// Koordinat sistemi türleri
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum CoordinateSystem {
    #[serde(rename = "Z_UP")]
    ZUp,
}

/// Veri kaynağı türleri
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum DataSource {
    Analytic,
    BlenderSolver,
}

/// Tek bir simülasyon zaman adımı kaydı
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulationRecord {
    /// Şema versiyonu (1.3.0)
    pub schema_version: String,
    
    /// Simülasyon kimliği (örn: "sim-0001")
    pub simulation_id: String,
    
    /// Nesne kimliği (örn: "ball-1")
    pub object_id: String,
    
    /// Kare numarası (0, 1, 2, ...)
    pub frame: u32,
    
    /// Zaman (saniye)
    pub time_s: f64,
    
    /// Zaman adımı (saniye)
    pub dt_s: f64,
    
    /// Konum vektörü [x, y, z] metre cinsinden
    pub position_m: [f64; 3],
    
    /// Hız vektörü [vx, vy, vz] m/s cinsinden
    pub velocity_m_s: [f64; 3],
    
    /// Yerçekimi vektörü [gx, gy, gz] m/s² cinsinden
    pub gravity_m_s2: [f64; 3],
    
    /// Kütle (kg)
    pub mass_kg: f64,
    
    /// Sürtünme katsayısı
    pub friction: f64,
    
    /// Esneklik katsayısı (0.0 - 1.0)
    pub restitution: f64,
    
    /// Koordinat sistemi
    pub coordinate_system: CoordinateSystem,
    
    /// Veri kaynağı
    pub source: DataSource,
}

impl SimulationRecord {
    /// Kaydın temel yapısal doğrulamasını yapar
    pub fn validate_structure(&self) -> Result<(), String> {
        // Şema versiyonu kontrolü
        if self.schema_version != SCHEMA_VERSION {
            return Err(format!(
                "Desteklenmeyen şema versiyonu: {}. Beklenen: {}",
                self.schema_version, SCHEMA_VERSION
            ));
        }
        
        // Kimlikler boş olmamalı
        if self.simulation_id.is_empty() {
            return Err("simulation_id boş olamaz".to_string());
        }
        
        if self.object_id.is_empty() {
            return Err("object_id boş olamaz".to_string());
        }
        
        // Zaman adımı pozitif olmalı
        if self.dt_s <= 0.0 {
            return Err(format!("dt_s pozitif olmalı, değer: {}", self.dt_s));
        }
        
        // Kütle pozitif olmalı
        if self.mass_kg <= 0.0 {
            return Err(format!("mass_kg pozitif olmalı, değer: {}", self.mass_kg));
        }
        
        // Sürtünme negatif olamaz
        if self.friction < 0.0 {
            return Err(format!("friction negatif olamaz, değer: {}", self.friction));
        }
        
        // Esneklik 0-1 arasında olmalı
        if !(0.0..=1.0).contains(&self.restitution) {
            return Err(format!(
                "restitution 0.0 ile 1.0 arası olmalı, değer: {}",
                self.restitution
            ));
        }
        
        // Tüm sayılar sonlu olmalı
        self.validate_finite_values()?;
        
        Ok(())
    }
    
    /// Tüm sayısal değerlerin sonlu olduğunu kontrol eder
    fn validate_finite_values(&self) -> Result<(), String> {
        if !self.time_s.is_finite() {
            return Err(format!("time_s sonlu olmalı: {}", self.time_s));
        }
        
        if !self.dt_s.is_finite() {
            return Err(format!("dt_s sonlu olmalı: {}", self.dt_s));
        }
        
        if !self.mass_kg.is_finite() {
            return Err(format!("mass_kg sonlu olmalı: {}", self.mass_kg));
        }
        
        if !self.friction.is_finite() {
            return Err(format!("friction sonlu olmalı: {}", self.friction));
        }
        
        if !self.restitution.is_finite() {
            return Err(format!("restitution sonlu olmalı: {}", self.restitution));
        }
        
        for (i, &val) in self.position_m.iter().enumerate() {
            if !val.is_finite() {
                return Err(format!("position_m[{}] sonlu olmalı: {}", i, val));
            }
        }
        
        for (i, &val) in self.velocity_m_s.iter().enumerate() {
            if !val.is_finite() {
                return Err(format!("velocity_m_s[{}] sonlu olmalı: {}", i, val));
            }
        }
        
        for (i, &val) in self.gravity_m_s2.iter().enumerate() {
            if !val.is_finite() {
                return Err(format!("gravity_m_s2[{}] sonlu olmalı: {}", i, val));
            }
        }
        
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_valid_record() -> SimulationRecord {
        SimulationRecord {
            schema_version: SCHEMA_VERSION.to_string(),
            simulation_id: "sim-0001".to_string(),
            object_id: "ball-1".to_string(),
            frame: 0,
            time_s: 0.0,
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
    fn test_valid_record() {
        let record = create_valid_record();
        assert!(record.validate_structure().is_ok());
    }

    #[test]
    fn test_invalid_schema_version() {
        let mut record = create_valid_record();
        record.schema_version = "2.0.0".to_string();
        assert!(record.validate_structure().is_err());
    }

    #[test]
    fn test_empty_simulation_id() {
        let mut record = create_valid_record();
        record.simulation_id = "".to_string();
        assert!(record.validate_structure().is_err());
    }

    #[test]
    fn test_negative_mass() {
        let mut record = create_valid_record();
        record.mass_kg = -1.0;
        assert!(record.validate_structure().is_err());
    }

    #[test]
    fn test_invalid_restitution() {
        let mut record = create_valid_record();
        record.restitution = 1.5;
        assert!(record.validate_structure().is_err());
    }

    #[test]
    fn test_nan_value() {
        let mut record = create_valid_record();
        record.position_m[0] = f64::NAN;
        assert!(record.validate_structure().is_err());
    }

    #[test]
    fn test_infinity_value() {
        let mut record = create_valid_record();
        record.velocity_m_s[1] = f64::INFINITY;
        assert!(record.validate_structure().is_err());
    }

    #[test]
    fn test_serialization() {
        let record = create_valid_record();
        let json = serde_json::to_string(&record).unwrap();
        let deserialized: SimulationRecord = serde_json::from_str(&json).unwrap();
        
        assert_eq!(record.simulation_id, deserialized.simulation_id);
        assert_eq!(record.frame, deserialized.frame);
        assert_eq!(record.mass_kg, deserialized.mass_kg);
    }
}
