//! Training and evaluation metrics

use std::fmt;

/// Per-epoch training metrics
#[derive(Debug, Clone)]
pub struct TrainingMetrics {
    /// Epoch number
    pub epoch: usize,
    
    /// Training loss (MSE)
    pub train_loss: f32,
    
    /// Validation loss (MSE), if available
    pub val_loss: Option<f32>,
}

impl fmt::Display for TrainingMetrics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Epoch {:3} | Train Loss: {:.6}",
            self.epoch, self.train_loss
        )?;
        
        if let Some(val_loss) = self.val_loss {
            write!(f, " | Val Loss: {:.6}", val_loss)?;
        }
        
        Ok(())
    }
}

/// Physics-specific metrics for model evaluation
#[derive(Debug, Clone, Default)]
pub struct PhysicsMetrics {
    /// Root Mean Squared Error for position (m)
    pub pos_rmse: f32,
    
    /// Root Mean Squared Error for velocity (m/s)
    pub vel_rmse: f32,
    
    /// Mean Absolute Error for position (m)
    pub pos_mae: f32,
    
    /// Mean Absolute Error for velocity (m/s)
    pub vel_mae: f32,
}

impl PhysicsMetrics {
    /// Compute metrics from predictions and targets
    ///
    /// # Arguments
    /// - `predictions`: [batch, 6] tensor (delta_pos_xyz, delta_vel_xyz)
    /// - `targets`: [batch, 6] tensor (ground truth deltas)
    ///
    /// # Returns
    /// Physics metrics computed from the batch
    pub fn from_tensors(predictions: &burn::tensor::Tensor<2>, targets: &burn::tensor::Tensor<2>) -> Self {
        use burn::tensor::Tensor;
        
        // Split predictions and targets: [batch, 6] -> [batch, 3] each
        let batch_size = predictions.shape().dims::<2>()[0];
        let pred_pos = predictions.clone().slice([0..batch_size, 0..3]);
        let pred_vel = predictions.clone().slice([0..batch_size, 3..6]);
        let tgt_pos = targets.clone().slice([0..batch_size, 0..3]);
        let tgt_vel = targets.clone().slice([0..batch_size, 3..6]);
        
        // Position errors
        let pos_error = pred_pos - tgt_pos;
        let pos_squared = pos_error.clone().powf_scalar(2.0);
        let pos_rmse: f32 = pos_squared.mean().sqrt().try_into_scalar().unwrap();
        let pos_mae: f32 = pos_error.abs().mean().try_into_scalar().unwrap();
        
        // Velocity errors
        let vel_error = pred_vel - tgt_vel;
        let vel_squared = vel_error.clone().powf_scalar(2.0);
        let vel_rmse: f32 = vel_squared.mean().sqrt().try_into_scalar().unwrap();
        let vel_mae: f32 = vel_error.abs().mean().try_into_scalar().unwrap();
        
        Self {
            pos_rmse,
            vel_rmse,
            pos_mae,
            vel_mae,
        }
    }
}

impl fmt::Display for PhysicsMetrics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Physics Metrics:")?;
        writeln!(f, "  Position RMSE: {:.6} m", self.pos_rmse)?;
        writeln!(f, "  Position MAE:  {:.6} m", self.pos_mae)?;
        writeln!(f, "  Velocity RMSE: {:.6} m/s", self.vel_rmse)?;
        writeln!(f, "  Velocity MAE:  {:.6} m/s", self.vel_mae)?;
        Ok(())
    }
}
