//! Generic model wrapper for supporting multiple architectures

use crate::PhysicsMetrics;
use anyhow::{Context, Result};
use burn::{
    module::Module,
    tensor::{Device, Tensor},
};
use burn_store::{BurnpackStore, ModuleSnapshot};
use model::{PhysicsMLP, PhysicsResNet, PhysicsTemporalNet};
use std::path::Path;

/// Model architecture enum
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArchitecture {
    MLP,
    ResNet,
    Temporal,
    Ensemble,
}

impl ModelArchitecture {
    /// Parse from string
    pub fn from_str(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "mlp" => Ok(Self::MLP),
            "resnet" => Ok(Self::ResNet),
            "temporal" | "gru" => Ok(Self::Temporal),
            "ensemble" => Ok(Self::Ensemble),
            // Backward compatibility with old format
            "physicsmlp:13-64-64-6" => Ok(Self::MLP),
            _ => anyhow::bail!("Unknown model architecture: {}", s),
        }
    }

    /// Convert to string
    pub fn to_str(&self) -> &'static str {
        match self {
            Self::MLP => "mlp",
            Self::ResNet => "resnet",
            Self::Temporal => "temporal",
            Self::Ensemble => "ensemble",
        }
    }
}

/// Generic model wrapper supporting multiple architectures
pub enum PhysicsModel {
    MLP(PhysicsMLP),
    ResNet(PhysicsResNet),
    Temporal(PhysicsTemporalNet),
    Ensemble(Vec<PhysicsModel>),
}

impl PhysicsModel {
    /// Create a new model of the specified architecture
    pub fn new(architecture: ModelArchitecture, device: &Device) -> Self {
        match architecture {
            ModelArchitecture::MLP => Self::MLP(PhysicsMLP::new(device)),
            ModelArchitecture::ResNet => Self::ResNet(PhysicsResNet::new(device)),
            ModelArchitecture::Temporal => Self::Temporal(PhysicsTemporalNet::new(device)),
            ModelArchitecture::Ensemble => Self::Ensemble(Vec::new()),
        }
    }

    /// Create an ensemble from one or more loaded models.
    pub fn ensemble(models: Vec<PhysicsModel>) -> Result<Self> {
        if models.is_empty() {
            anyhow::bail!("Ensemble requires at least one model");
        }
        Ok(Self::Ensemble(models))
    }

    /// Get the architecture type
    pub fn architecture(&self) -> ModelArchitecture {
        match self {
            Self::MLP(_) => ModelArchitecture::MLP,
            Self::ResNet(_) => ModelArchitecture::ResNet,
            Self::Temporal(_) => ModelArchitecture::Temporal,
            Self::Ensemble(_) => ModelArchitecture::Ensemble,
        }
    }

    /// Forward pass (inference mode)
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        match self {
            Self::MLP(model) => {
                let model_valid = model.valid();
                model_valid.forward(x)
            }
            Self::ResNet(model) => {
                let model_valid = model.valid();
                model_valid.forward(x)
            }
            Self::Temporal(model) => {
                let model_valid = model.valid();
                model_valid.forward(x)
            }
            Self::Ensemble(models) => {
                assert!(
                    !models.is_empty(),
                    "Ensemble must contain at least one model"
                );
                let mut iter = models.iter();
                let first = iter.next().unwrap().forward(x.clone());
                let sum = iter.fold(first, |acc, m| acc + m.forward(x.clone()));
                sum / (models.len() as f32)
            }
        }
    }

    /// Load model from file
    pub fn load(
        architecture: ModelArchitecture,
        path: impl AsRef<Path>,
        device: &Device,
    ) -> Result<Self> {
        let mut model = Self::new(architecture, device);
        model.load_from_file(path)?;
        Ok(model)
    }

    /// Load model weights from file
    fn load_from_file(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let mut store = BurnpackStore::from_file(path.as_ref());

        match self {
            Self::MLP(model) => {
                model
                    .load_from(&mut store)
                    .context("Failed to load MLP model")?;
            }
            Self::ResNet(model) => {
                model
                    .load_from(&mut store)
                    .context("Failed to load ResNet model")?;
            }
            Self::Temporal(model) => {
                model
                    .load_from(&mut store)
                    .context("Failed to load Temporal GRU model")?;
            }
            Self::Ensemble(_) => {
                anyhow::bail!(
                    "Ensemble cannot be loaded from a single file; use PhysicsModel::ensemble"
                );
            }
        }

        Ok(())
    }

    /// Evaluate model and compute physics metrics
    pub fn evaluate_batch(&self, features: Tensor<2>, targets: Tensor<2>) -> PhysicsMetrics {
        let predictions = self.forward(features);
        PhysicsMetrics::from_tensors(&predictions, &targets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_architecture_from_str() {
        assert_eq!(
            ModelArchitecture::from_str("mlp").unwrap(),
            ModelArchitecture::MLP
        );
        assert_eq!(
            ModelArchitecture::from_str("MLP").unwrap(),
            ModelArchitecture::MLP
        );
        assert_eq!(
            ModelArchitecture::from_str("resnet").unwrap(),
            ModelArchitecture::ResNet
        );
        assert_eq!(
            ModelArchitecture::from_str("ResNet").unwrap(),
            ModelArchitecture::ResNet
        );
        assert!(ModelArchitecture::from_str("unknown").is_err());
    }

    #[test]
    fn test_architecture_to_str() {
        assert_eq!(ModelArchitecture::MLP.to_str(), "mlp");
        assert_eq!(ModelArchitecture::ResNet.to_str(), "resnet");
    }

    #[test]
    fn test_model_creation() {
        let device = Device::default();

        let mlp = PhysicsModel::new(ModelArchitecture::MLP, &device);
        assert_eq!(mlp.architecture(), ModelArchitecture::MLP);

        let resnet = PhysicsModel::new(ModelArchitecture::ResNet, &device);
        assert_eq!(resnet.architecture(), ModelArchitecture::ResNet);
    }

    #[test]
    fn test_forward_pass_shape() {
        let device = Device::default();

        // Test MLP
        let mlp = PhysicsModel::new(ModelArchitecture::MLP, &device);
        let input = Tensor::<2>::zeros([4, 13], &device);
        let output = mlp.forward(input);
        let shape = output.shape();
        let dims = shape.dims::<2>();
        assert_eq!(dims[0], 4);
        assert_eq!(dims[1], 6);

        // Test ResNet
        let resnet = PhysicsModel::new(ModelArchitecture::ResNet, &device);
        let input = Tensor::<2>::zeros([4, 13], &device);
        let output = resnet.forward(input);
        let shape = output.shape();
        let dims = shape.dims::<2>();
        assert_eq!(dims[0], 4);
        assert_eq!(dims[1], 6);
    }

    #[test]
    fn test_ensemble_rejects_empty_and_averages_predictions() {
        let device = Device::default();
        assert!(PhysicsModel::ensemble(Vec::new()).is_err());

        let m1 = PhysicsModel::new(ModelArchitecture::MLP, &device);
        let m2 = PhysicsModel::new(ModelArchitecture::ResNet, &device);
        let input = Tensor::<2>::zeros([2, 13], &device);

        let p1 = m1
            .forward(input.clone())
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        let p2 = m2
            .forward(input.clone())
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();

        let ensemble = PhysicsModel::ensemble(vec![m1, m2]).unwrap();
        assert_eq!(ensemble.architecture(), ModelArchitecture::Ensemble);
        let pe = ensemble
            .forward(input)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();

        assert_eq!(pe.len(), 12);
        for i in 0..pe.len() {
            let expected = 0.5 * (p1[i] + p2[i]);
            assert!(
                (pe[i] - expected).abs() < 1e-5,
                "index {i}: got {}, expected {expected}",
                pe[i]
            );
        }
    }
}
