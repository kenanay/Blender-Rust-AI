//! Learning rate schedulers

use std::f64::consts::PI;

/// Learning rate scheduler trait
pub trait LRScheduler {
    /// Get learning rate for the given epoch
    fn get_lr(&self, epoch: usize) -> f64;
}

/// Constant learning rate (no scheduling)
#[derive(Debug, Clone)]
pub struct ConstantLR {
    lr: f64,
}

impl ConstantLR {
    pub fn new(lr: f64) -> Self {
        Self { lr }
    }
}

impl LRScheduler for ConstantLR {
    fn get_lr(&self, _epoch: usize) -> f64 {
        self.lr
    }
}

/// Cosine annealing learning rate schedule
///
/// LR decreases from initial_lr to min_lr following a cosine curve
#[derive(Debug, Clone)]
pub struct CosineAnnealingLR {
    initial_lr: f64,
    min_lr: f64,
    max_epochs: usize,
}

impl CosineAnnealingLR {
    /// Create a new cosine annealing scheduler
    ///
    /// # Arguments
    /// - `initial_lr`: Starting learning rate
    /// - `min_lr`: Minimum learning rate (typically 1e-6 to 1e-5)
    /// - `max_epochs`: Total number of training epochs
    pub fn new(initial_lr: f64, min_lr: f64, max_epochs: usize) -> Self {
        Self {
            initial_lr,
            min_lr,
            max_epochs,
        }
    }
}

impl LRScheduler for CosineAnnealingLR {
    fn get_lr(&self, epoch: usize) -> f64 {
        if epoch >= self.max_epochs {
            return self.min_lr;
        }

        let progress = epoch as f64 / self.max_epochs as f64;
        let cosine_decay = 0.5 * (1.0 + (progress * PI).cos());
        self.min_lr + (self.initial_lr - self.min_lr) * cosine_decay
    }
}

/// Step decay learning rate schedule
///
/// LR decreases by a factor every `step_size` epochs
#[derive(Debug, Clone)]
pub struct StepLR {
    initial_lr: f64,
    step_size: usize,
    gamma: f64,
}

impl StepLR {
    /// Create a new step decay scheduler
    ///
    /// # Arguments
    /// - `initial_lr`: Starting learning rate
    /// - `step_size`: Number of epochs between each decay
    /// - `gamma`: Multiplicative factor (e.g., 0.1 = decay by 10x)
    pub fn new(initial_lr: f64, step_size: usize, gamma: f64) -> Self {
        Self {
            initial_lr,
            step_size,
            gamma,
        }
    }
}

impl LRScheduler for StepLR {
    fn get_lr(&self, epoch: usize) -> f64 {
        let num_steps = epoch / self.step_size;
        self.initial_lr * self.gamma.powi(num_steps as i32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constant_lr() {
        let scheduler = ConstantLR::new(1e-3);
        assert_eq!(scheduler.get_lr(0), 1e-3);
        assert_eq!(scheduler.get_lr(100), 1e-3);
        assert_eq!(scheduler.get_lr(1000), 1e-3);
    }

    #[test]
    fn test_cosine_annealing() {
        let scheduler = CosineAnnealingLR::new(1e-3, 1e-6, 100);

        // At epoch 0, should be initial_lr
        let lr0 = scheduler.get_lr(0);
        assert!((lr0 - 1e-3).abs() < 1e-9);

        // At epoch 50 (halfway), should be between initial and min
        let lr50 = scheduler.get_lr(50);
        assert!(lr50 > 1e-6 && lr50 < 1e-3);

        // At epoch 100+, should be min_lr
        let lr100 = scheduler.get_lr(100);
        assert!((lr100 - 1e-6).abs() < 1e-9);
    }

    #[test]
    fn test_step_lr() {
        let scheduler = StepLR::new(1e-3, 50, 0.1);

        // Before first step
        assert_eq!(scheduler.get_lr(0), 1e-3);
        assert_eq!(scheduler.get_lr(49), 1e-3);

        // After first step
        let lr50 = scheduler.get_lr(50);
        assert!((lr50 - 1e-4).abs() < 1e-9);

        // After second step
        let lr100 = scheduler.get_lr(100);
        assert!((lr100 - 1e-5).abs() < 1e-9);
    }

    #[test]
    fn test_cosine_decreases_smoothly() {
        let scheduler = CosineAnnealingLR::new(1e-3, 1e-6, 100);

        let mut prev_lr = 1e-3;
        for epoch in 1..100 {
            let lr = scheduler.get_lr(epoch);
            // Should decrease monotonically
            assert!(lr <= prev_lr, "LR should decrease at epoch {}", epoch);
            prev_lr = lr;
        }
    }
}
