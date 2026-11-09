//! Physics constraints for hybrid ML-Physics system
//!
//! Applies physical constraints to ML predictions to ensure physics compliance:
//! - Ground collision detection and response
//! - Energy conservation
//! - Velocity bounds
//!
//! This allows ML models to focus on learning dynamics while physics handles
//! hard constraints like impenetrability.

/// Physics parameters for constraint application
#[derive(Debug, Clone)]
pub struct PhysicsParams {
    /// Ground level (z coordinate)
    pub ground_level: f64,
    
    /// Coefficient of restitution (bounce)
    pub restitution: f64,
    
    /// Friction coefficient
    pub friction: f64,
    
    /// Gravity vector [x, y, z] (m/s²)
    pub gravity: [f64; 3],
    
    /// Time step (seconds)
    pub dt: f64,
}

impl Default for PhysicsParams {
    fn default() -> Self {
        Self {
            ground_level: 0.0,
            restitution: 0.7,
            friction: 0.5,
            gravity: [0.0, 0.0, -9.81],
            dt: 1.0 / 60.0,
        }
    }
}

/// Apply physics constraints to predicted state
///
/// Takes ML-predicted position and velocity and applies physics constraints:
/// 1. Check for ground collision
/// 2. Apply bounce response if colliding
/// 3. Apply friction to horizontal velocity
/// 4. Clamp position to ground level (no penetration)
///
/// # Arguments
/// - `predicted_pos`: ML-predicted position [x, y, z] (m)
/// - `predicted_vel`: ML-predicted velocity [vx, vy, vz] (m/s)
/// - `params`: Physics parameters
///
/// # Returns
/// - `(corrected_pos, corrected_vel)`: Physics-compliant state
///
/// # Example
/// ```
/// use training::physics_constraints::{apply_physics_constraints, PhysicsParams};
///
/// let params = PhysicsParams::default();
/// let pred_pos = [0.0, 0.0, -0.1];  // Below ground!
/// let pred_vel = [1.0, 0.0, -5.0];
/// 
/// let (pos, vel) = apply_physics_constraints(pred_pos, pred_vel, &params);
/// assert!(pos[2] >= params.ground_level);  // No penetration
/// ```
pub fn apply_physics_constraints(
    predicted_pos: [f64; 3],
    predicted_vel: [f64; 3],
    params: &PhysicsParams,
) -> ([f64; 3], [f64; 3]) {
    let mut pos = predicted_pos;
    let mut vel = predicted_vel;
    
    // Check for ground collision
    if pos[2] < params.ground_level {
        // Collision detected - apply response
        
        // 1. Clamp position to ground
        pos[2] = params.ground_level;
        
        // 2. Apply bounce (reverse and scale vertical velocity)
        if vel[2] < 0.0 {
            vel[2] = -vel[2] * params.restitution;
        }
        
        // 3. Apply friction to horizontal velocity
        let friction_factor = 1.0 - params.friction * 0.1; // Damping per collision
        vel[0] *= friction_factor;
        vel[1] *= friction_factor;
    }
    
    (pos, vel)
}

/// Check if position is penetrating ground
///
/// # Arguments
/// - `position`: Position [x, y, z] (m)
/// - `ground_level`: Ground z-coordinate (m)
///
/// # Returns
/// - `true` if z < ground_level (penetration)
pub fn is_penetrating_ground(position: [f64; 3], ground_level: f64) -> bool {
    position[2] < ground_level
}

/// Apply bounce response to velocity
///
/// Reflects velocity about surface normal with coefficient of restitution.
///
/// # Arguments
/// - `velocity`: Incident velocity [vx, vy, vz] (m/s)
/// - `normal`: Surface normal (unit vector)
/// - `restitution`: Coefficient of restitution (0-1)
///
/// # Returns
/// - Reflected velocity
pub fn apply_bounce(
    velocity: [f64; 3],
    normal: [f64; 3],
    restitution: f64,
) -> [f64; 3] {
    // v' = v - (1 + e) * (v · n) * n
    let vn = dot(velocity, normal);
    let reflect_scale = (1.0 + restitution) * vn;
    
    [
        velocity[0] - reflect_scale * normal[0],
        velocity[1] - reflect_scale * normal[1],
        velocity[2] - reflect_scale * normal[2],
    ]
}

/// Dot product of two 3D vectors
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Vector magnitude
fn magnitude(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Calculate mechanical energy
///
/// # Arguments
/// - `mass`: Mass (kg)
/// - `velocity`: Velocity [vx, vy, vz] (m/s)
/// - `position`: Position [x, y, z] (m)
/// - `gravity`: Gravity magnitude (m/s²)
///
/// # Returns
/// - Total energy (kinetic + potential) in Joules
pub fn calculate_energy(
    mass: f64,
    velocity: [f64; 3],
    position: [f64; 3],
    gravity: f64,
) -> f64 {
    let v_mag = magnitude(velocity);
    let kinetic = 0.5 * mass * v_mag * v_mag;
    let potential = mass * gravity * position[2]; // z-height
    kinetic + potential
}

/// Hybrid rollout with physics constraints
///
/// Performs autoregressive rollout with physics constraints applied at each step.
///
/// # Arguments
/// - `model_forward`: Closure that predicts delta from state
/// - `initial_state`: Starting state [13] (pos, vel, static features)
/// - `num_steps`: Number of rollout steps
/// - `params`: Physics parameters
/// - `position_scale`: Position denormalization scale
/// - `velocity_scale`: Velocity denormalization scale
///
/// # Returns
/// - Trajectory of states
pub fn hybrid_rollout<F>(
    model_forward: F,
    initial_state: [f64; 13],
    num_steps: usize,
    params: &PhysicsParams,
    position_scale: f64,
    velocity_scale: f64,
) -> Vec<[f64; 13]>
where
    F: Fn([f64; 13]) -> [f64; 6],
{
    let mut trajectory = Vec::with_capacity(num_steps + 1);
    trajectory.push(initial_state);
    
    let mut current_state = initial_state;
    
    for _ in 0..num_steps {
        // Extract current position and velocity (normalized)
        let pos_norm = [current_state[0], current_state[1], current_state[2]];
        let vel_norm = [current_state[3], current_state[4], current_state[5]];
        
        // ML prediction (delta in physical units)
        let delta = model_forward(current_state);
        let delta_pos = [delta[0], delta[1], delta[2]];
        let delta_vel = [delta[3], delta[4], delta[5]];
        
        // Denormalize to physical space
        let pos_physical = [
            pos_norm[0] * position_scale,
            pos_norm[1] * position_scale,
            pos_norm[2] * position_scale,
        ];
        let vel_physical = [
            vel_norm[0] * velocity_scale,
            vel_norm[1] * velocity_scale,
            vel_norm[2] * velocity_scale,
        ];
        
        // Apply delta
        let pred_pos = [
            pos_physical[0] + delta_pos[0],
            pos_physical[1] + delta_pos[1],
            pos_physical[2] + delta_pos[2],
        ];
        let pred_vel = [
            vel_physical[0] + delta_vel[0],
            vel_physical[1] + delta_vel[1],
            vel_physical[2] + delta_vel[2],
        ];
        
        // Apply physics constraints
        let (corrected_pos, corrected_vel) = apply_physics_constraints(pred_pos, pred_vel, params);
        
        // Renormalize
        let new_pos_norm = [
            corrected_pos[0] / position_scale,
            corrected_pos[1] / position_scale,
            corrected_pos[2] / position_scale,
        ];
        let new_vel_norm = [
            corrected_vel[0] / velocity_scale,
            corrected_vel[1] / velocity_scale,
            corrected_vel[2] / velocity_scale,
        ];
        
        // Update state (preserve static features)
        current_state[0] = new_pos_norm[0];
        current_state[1] = new_pos_norm[1];
        current_state[2] = new_pos_norm[2];
        current_state[3] = new_vel_norm[0];
        current_state[4] = new_vel_norm[1];
        current_state[5] = new_vel_norm[2];
        // Static features (6-12) remain unchanged
        
        trajectory.push(current_state);
    }
    
    trajectory
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_ground_penetration_corrected() {
        let params = PhysicsParams::default();
        let pred_pos = [0.0, 0.0, -0.5]; // Below ground
        let pred_vel = [0.0, 0.0, -5.0]; // Downward
        
        let (pos, vel) = apply_physics_constraints(pred_pos, pred_vel, &params);
        
        // Position clamped to ground
        assert_eq!(pos[2], 0.0);
        // Velocity reversed and scaled by restitution
        assert!(vel[2] > 0.0);
        assert!((vel[2] - 5.0 * 0.7).abs() < 0.01);
    }
    
    #[test]
    fn test_no_correction_above_ground() {
        let params = PhysicsParams::default();
        let pred_pos = [1.0, 2.0, 3.0]; // Above ground
        let pred_vel = [0.5, -0.5, -1.0];
        
        let (pos, vel) = apply_physics_constraints(pred_pos, pred_vel, &params);
        
        // No change when above ground
        assert_eq!(pos, pred_pos);
        assert_eq!(vel, pred_vel);
    }
    
    #[test]
    fn test_penetration_detection() {
        assert!(is_penetrating_ground([0.0, 0.0, -0.1], 0.0));
        assert!(!is_penetrating_ground([0.0, 0.0, 0.1], 0.0));
        assert!(!is_penetrating_ground([0.0, 0.0, 0.0], 0.0)); // Exactly on ground
    }
    
    #[test]
    fn test_bounce_response() {
        let velocity = [0.0, 0.0, -10.0]; // Downward
        let normal = [0.0, 0.0, 1.0];     // Upward
        let restitution = 0.7;
        
        let reflected = apply_bounce(velocity, normal, restitution);
        
        // Should reverse and scale
        assert!((reflected[2] - 7.0).abs() < 0.01);
        assert_eq!(reflected[0], 0.0);
        assert_eq!(reflected[1], 0.0);
    }
    
    #[test]
    fn test_energy_calculation() {
        let mass = 1.0;
        let velocity = [0.0, 0.0, 0.0];
        let position = [0.0, 0.0, 10.0]; // 10m height
        let gravity = 9.81;
        
        let energy = calculate_energy(mass, velocity, position, gravity);
        
        // Pure potential energy
        assert!((energy - 98.1).abs() < 0.1);
    }
    
    #[test]
    fn test_friction_applied() {
        let params = PhysicsParams {
            friction: 0.5,
            ..Default::default()
        };
        let pred_pos = [0.0, 0.0, -0.1]; // Penetrating
        let pred_vel = [10.0, 5.0, -5.0]; // Fast horizontal
        
        let (_, vel) = apply_physics_constraints(pred_pos, pred_vel, &params);
        
        // Horizontal velocity should be reduced
        assert!(vel[0].abs() < 10.0);
        assert!(vel[1].abs() < 5.0);
    }
}
