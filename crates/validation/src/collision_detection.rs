//! Collision detection from trajectory data
//!
//! Detects collision events by analyzing velocity discontinuities in trajectory data.
//! Does not require schema changes - works with existing SimulationRecord data.

use schema::SimulationRecord;

/// Detected collision event
#[derive(Debug, Clone, PartialEq)]
pub struct CollisionEvent {
    /// Frame number where collision occurred
    pub frame: u32,
    
    /// Time in seconds
    pub time_s: f64,
    
    /// Position at collision (m)
    pub position: [f64; 3],
    
    /// Velocity before collision (m/s)
    pub velocity_before: [f64; 3],
    
    /// Velocity after collision (m/s)
    pub velocity_after: [f64; 3],
    
    /// Magnitude of velocity change (m/s)
    pub velocity_change: f64,
    
    /// Effective restitution coefficient (|vz_after| / |vz_before|)
    pub restitution_effective: f64,
}

/// Collision detection parameters
#[derive(Debug, Clone)]
pub struct CollisionDetectionParams {
    /// Minimum vertical velocity change to count as collision (m/s)
    pub velocity_threshold: f64,
    
    /// Maximum height to consider for ground collision (m)
    pub ground_level: f64,
    
    /// Minimum downward velocity before collision (m/s)
    pub min_velocity_before: f64,
    
    /// Minimum upward velocity after collision (m/s)
    pub min_velocity_after: f64,
}

impl Default for CollisionDetectionParams {
    fn default() -> Self {
        Self {
            velocity_threshold: 5.0,   // 5 m/s change
            ground_level: 0.2,          // 20cm above ground
            min_velocity_before: -1.0,  // At least 1 m/s downward
            min_velocity_after: 1.0,    // At least 1 m/s upward
        }
    }
}

/// Detect collision events from a sequence of physics records
///
/// Identifies bounces by finding velocity reversals near the ground.
/// Requires at least 3 consecutive frames.
///
/// # Arguments
/// - `records`: Sequence of physics records (must be sorted by frame)
/// - `params`: Detection parameters
///
/// # Returns
/// - Vector of detected collision events
///
/// # Example
/// ```
/// use validation::collision_detection::{detect_collisions, CollisionDetectionParams};
/// use schema::SimulationRecord;
///
/// let records = vec![/* ... */];
/// let params = CollisionDetectionParams::default();
/// let collisions = detect_collisions(&records, &params);
/// println!("Found {} collisions", collisions.len());
/// ```
pub fn detect_collisions(
    records: &[SimulationRecord],
    params: &CollisionDetectionParams,
) -> Vec<CollisionEvent> {
    if records.len() < 3 {
        return Vec::new();
    }
    
    let mut collisions = Vec::new();
    
    for i in 1..records.len() - 1 {
        let prev = &records[i - 1];
        let curr = &records[i];
        let next = &records[i + 1];
        
        // Extract vertical components
        let z_pos = curr.position_m[2];
        let vz_before = prev.velocity_m_s[2];
        let vz_after = next.velocity_m_s[2];
        
        // Check for bounce: velocity reversal near ground
        if z_pos < params.ground_level
            && vz_before < params.min_velocity_before
            && vz_after > params.min_velocity_after
        {
            let delta_vz = (vz_after - vz_before).abs();
            
            if delta_vz >= params.velocity_threshold {
                // Calculate effective restitution
                let restitution = if vz_before != 0.0 {
                    (vz_after / vz_before).abs()
                } else {
                    0.0
                };
                
                let event = CollisionEvent {
                    frame: curr.frame,
                    time_s: curr.time_s,
                    position: curr.position_m,
                    velocity_before: prev.velocity_m_s,
                    velocity_after: next.velocity_m_s,
                    velocity_change: delta_vz,
                    restitution_effective: restitution,
                };
                
                collisions.push(event);
            }
        }
    }
    
    collisions
}

/// Check if object is penetrating ground
///
/// # Arguments
/// - `position`: Position vector [x, y, z]
/// - `ground_level`: Ground level (default: 0.0)
///
/// # Returns
/// - `true` if z < ground_level (penetration)
pub fn is_ground_penetration(position: [f64; 3], ground_level: f64) -> bool {
    position[2] < ground_level
}

/// Check if object is at rest
///
/// # Arguments
/// - `velocity`: Velocity vector [vx, vy, vz]
/// - `position`: Position vector [x, y, z]
/// - `velocity_threshold`: Maximum velocity magnitude to count as rest (m/s)
/// - `height_threshold`: Maximum height to count as rest (m)
///
/// # Returns
/// - `true` if object is nearly stationary and near ground
pub fn is_at_rest(
    velocity: [f64; 3],
    position: [f64; 3],
    velocity_threshold: f64,
    height_threshold: f64,
) -> bool {
    let v_mag = (velocity[0].powi(2) + velocity[1].powi(2) + velocity[2].powi(2)).sqrt();
    v_mag < velocity_threshold && position[2] < height_threshold
}

/// Calculate mechanical energy (kinetic + potential)
///
/// # Arguments
/// - `mass`: Mass in kg
/// - `velocity`: Velocity vector [vx, vy, vz] (m/s)
/// - `height`: Height above ground (m)
/// - `gravity`: Gravitational acceleration (default: 9.81 m/s²)
///
/// # Returns
/// - Total mechanical energy in Joules
pub fn calculate_energy(mass: f64, velocity: [f64; 3], height: f64, gravity: f64) -> f64 {
    let v_mag = (velocity[0].powi(2) + velocity[1].powi(2) + velocity[2].powi(2)).sqrt();
    let kinetic = 0.5 * mass * v_mag.powi(2);
    let potential = mass * gravity * height;
    kinetic + potential
}

#[cfg(test)]
mod tests {
    use super::*;
    use schema::{CoordinateSystem, DataSource, SCHEMA_VERSION};
    
    fn create_test_record(frame: u32, time_s: f64, z: f64, vz: f64) -> SimulationRecord {
        SimulationRecord {
            schema_version: SCHEMA_VERSION.to_string(),
            simulation_id: "test-sim".to_string(),
            object_id: "ball-1".to_string(),
            frame,
            time_s,
            dt_s: 0.016666667,
            position_m: [0.0, 0.0, z],
            velocity_m_s: [0.0, 0.0, vz],
            gravity_m_s2: [0.0, 0.0, -9.81],
            mass_kg: 1.0,
            friction: 0.5,
            restitution: 0.7,
            coordinate_system: CoordinateSystem::ZUp,
            source: DataSource::Analytic,
        }
    }
    
    #[test]
    fn test_detect_simple_bounce() {
        let records = vec![
            create_test_record(0, 0.0, 0.5, -5.0),   // Before collision
            create_test_record(1, 0.016, 0.15, -8.0), // At collision
            create_test_record(2, 0.033, 0.3, 3.0),   // After collision
        ];
        
        let params = CollisionDetectionParams::default();
        let collisions = detect_collisions(&records, &params);
        
        assert_eq!(collisions.len(), 1, "Should detect one collision");
        assert_eq!(collisions[0].frame, 1);
        // velocity_change = |vz_after - vz_before| = |3.0 - (-5.0)| = 8.0
        // (not from middle frame, from prev and next)
        println!("Detected velocity_change: {}", collisions[0].velocity_change);
        assert!(collisions[0].velocity_change >= 5.0, "Should exceed threshold");
        assert!(collisions[0].restitution_effective > 0.3);
    }
    
    #[test]
    fn test_no_collision_above_ground() {
        let records = vec![
            create_test_record(0, 0.0, 2.0, -5.0),
            create_test_record(1, 0.016, 1.9, -5.2),
            create_test_record(2, 0.033, 1.8, -5.4),
        ];
        
        let params = CollisionDetectionParams::default();
        let collisions = detect_collisions(&records, &params);
        
        assert_eq!(collisions.len(), 0);
    }
    
    #[test]
    fn test_ground_penetration() {
        assert!(is_ground_penetration([0.0, 0.0, -0.1], 0.0));
        assert!(!is_ground_penetration([0.0, 0.0, 0.1], 0.0));
    }
    
    #[test]
    fn test_at_rest() {
        assert!(is_at_rest([0.1, 0.1, 0.0], [0.0, 0.0, 0.2], 0.5, 1.0));
        assert!(!is_at_rest([2.0, 0.0, 0.0], [0.0, 0.0, 0.2], 0.5, 1.0));
        assert!(!is_at_rest([0.1, 0.1, 0.0], [0.0, 0.0, 2.0], 0.5, 1.0));
    }
    
    #[test]
    fn test_energy_calculation() {
        // Object at 5m height, zero velocity
        let energy = calculate_energy(1.0, [0.0, 0.0, 0.0], 5.0, 9.81);
        assert!((energy - 49.05).abs() < 0.01); // ~49J potential
        
        // Object at ground with 10 m/s velocity
        let energy = calculate_energy(1.0, [0.0, 0.0, 10.0], 0.0, 9.81);
        assert!((energy - 50.0).abs() < 0.01); // 50J kinetic
    }
}
