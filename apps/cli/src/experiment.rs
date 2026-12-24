//! Experiment directory and manifest management.

use anyhow::{Context, Result};
use dataset::{MODEL_INPUT_FEATURES, MODEL_TARGET_FEATURES};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const MANIFEST_FILE: &str = "manifest.json";
pub const DEFAULT_SPLIT_SEED: u64 = 42;
pub const DEFAULT_MODEL_SEED: u64 = 42;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactRecord {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingConfigRecord {
    pub learning_rate: f64,
    pub batch_size: usize,
    pub max_epochs: usize,
    pub patience: usize,
    pub weight_decay: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentManifest {
    pub manifest_version: u32,
    pub experiment_id: String,
    pub created_unix_s: u64,
    pub updated_unix_s: u64,
    pub status: String,
    pub application_version: String,
    pub git_commit: Option<String>,
    pub git_worktree_dirty: Option<bool>,
    pub model_architecture: String,
    pub input_jsonl: ArtifactRecord,
    pub split_seed: u64,
    pub model_seed: u64,
    pub split_ratio: [f64; 3],
    pub feature_order: Vec<String>,
    pub target_order: Vec<String>,
    pub train_simulation_ids: Vec<String>,
    pub validation_simulation_ids: Vec<String>,
    pub test_simulation_ids: Vec<String>,
    pub training_config: Option<TrainingConfigRecord>,
    pub artifacts: BTreeMap<String, ArtifactRecord>,
}

impl ExperimentManifest {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        run_dir: &Path,
        input_jsonl: &Path,
        split_ratio: [f64; 3],
        feature_order: &[&str],
        target_order: &[&str],
        train_simulation_ids: Vec<String>,
        validation_simulation_ids: Vec<String>,
        test_simulation_ids: Vec<String>,
    ) -> Result<Self> {
        let now = unix_time_s()?;
        let experiment_id = run_dir
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| anyhow::anyhow!("Invalid experiment directory: {}", run_dir.display()))?
            .to_owned();

        let (git_commit, git_worktree_dirty) = git_revision();
        Ok(Self {
            manifest_version: 1,
            experiment_id,
            created_unix_s: now,
            updated_unix_s: now,
            status: "prepared".to_owned(),
            application_version: env!("CARGO_PKG_VERSION").to_owned(),
            git_commit,
            git_worktree_dirty,
            model_architecture: "PhysicsMLP:13-64-64-6".to_owned(),
            input_jsonl: external_artifact_record(input_jsonl)?,
            split_seed: DEFAULT_SPLIT_SEED,
            model_seed: DEFAULT_MODEL_SEED,
            split_ratio,
            feature_order: feature_order
                .iter()
                .map(|value| (*value).to_owned())
                .collect(),
            target_order: target_order
                .iter()
                .map(|value| (*value).to_owned())
                .collect(),
            train_simulation_ids,
            validation_simulation_ids,
            test_simulation_ids,
            training_config: None,
            artifacts: BTreeMap::new(),
        })
    }

    pub fn load(run_dir: &Path) -> Result<Self> {
        let path = run_dir.join(MANIFEST_FILE);
        let file = std::fs::File::open(&path)
            .with_context(|| format!("Experiment manifest not found: {}", path.display()))?;
        serde_json::from_reader(file)
            .with_context(|| format!("Invalid experiment manifest: {}", path.display()))
    }

    pub fn save(&mut self, run_dir: &Path) -> Result<()> {
        self.updated_unix_s = unix_time_s()?;
        let path = run_dir.join(MANIFEST_FILE);
        let temporary_path = run_dir.join("manifest.json.tmp");
        let file = std::fs::File::create(&temporary_path)?;
        serde_json::to_writer_pretty(file, self)?;
        std::fs::rename(&temporary_path, &path)?;
        Ok(())
    }

    pub fn record_artifact(&mut self, name: &str, run_dir: &Path, path: &Path) -> Result<()> {
        self.artifacts
            .insert(name.to_owned(), artifact_record(run_dir, path)?);
        Ok(())
    }

    pub fn verify_artifact(&self, name: &str, run_dir: &Path) -> Result<PathBuf> {
        let record = self
            .artifacts
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("Manifest has no '{name}' artifact"))?;
        let relative_path = Path::new(&record.path);
        if relative_path.is_absolute()
            || relative_path
                .components()
                .any(|component| !matches!(component, std::path::Component::Normal(_)))
        {
            anyhow::bail!(
                "Unsafe artifact path in manifest for '{name}': {}",
                record.path
            );
        }
        let path = run_dir.join(relative_path);
        let current = artifact_record(run_dir, &path)?;
        if current.sha256 != record.sha256 || current.bytes != record.bytes {
            anyhow::bail!(
                "Artifact mismatch for '{name}': {}. Refusing to mix experiment files.",
                path.display()
            );
        }
        Ok(path)
    }

    pub fn verify_contract(&self) -> Result<()> {
        let expected_inputs = MODEL_INPUT_FEATURES.map(str::to_owned).to_vec();
        let expected_targets = MODEL_TARGET_FEATURES.map(str::to_owned).to_vec();
        if self.feature_order != expected_inputs || self.target_order != expected_targets {
            anyhow::bail!("Experiment feature contract does not match this application version");
        }
        // Accept both old format "PhysicsMLP:13-64-64-6" and new format "mlp"/"resnet"/"temporal"
        let valid_architectures = ["PhysicsMLP:13-64-64-6", "mlp", "resnet", "temporal"];
        if !valid_architectures.contains(&self.model_architecture.as_str()) {
            anyhow::bail!(
                "Unsupported model architecture in manifest: {}",
                self.model_architecture
            );
        }
        Ok(())
    }
}

pub fn create_run_dir(explicit: Option<&Path>) -> Result<PathBuf> {
    let run_dir = if let Some(path) = explicit {
        path.to_path_buf()
    } else if let Some(path) = std::env::var_os("RUN_DIR") {
        PathBuf::from(path)
    } else {
        let root = std::env::var_os("RUN_ROOT")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("output/runs"));
        let run_id = std::env::var("RUN_ID")
            .unwrap_or_else(|_| format!("run_{}_{}", unix_time_ms(), std::process::id()));
        root.join(run_id)
    };

    if run_dir.exists() && run_dir.read_dir()?.next().is_some() {
        anyhow::bail!(
            "Experiment directory is not empty: {}. Use a new run directory.",
            run_dir.display()
        );
    }
    std::fs::create_dir_all(&run_dir)?;
    Ok(run_dir)
}

pub fn publish_latest_run(run_dir: &Path) -> Result<()> {
    write_latest_run(run_dir)
}

pub fn resolve_existing_run_dir(explicit: Option<&Path>) -> Result<PathBuf> {
    let run_dir = if let Some(path) = explicit {
        path.to_path_buf()
    } else if let Some(path) = std::env::var_os("RUN_DIR") {
        PathBuf::from(path)
    } else {
        let pointer = PathBuf::from("output/runs/latest_run.txt");
        let value = std::fs::read_to_string(&pointer).with_context(|| {
            format!(
                "No run directory supplied and latest-run pointer is missing: {}",
                pointer.display()
            )
        })?;
        PathBuf::from(value.trim())
    };

    if !run_dir.join(MANIFEST_FILE).is_file() {
        anyhow::bail!("Not an experiment directory: {}", run_dir.display());
    }
    Ok(run_dir)
}

pub fn run_dir_from_model(model_path: &Path) -> Result<PathBuf> {
    model_path
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| anyhow::anyhow!("Model path has no experiment directory"))
}

fn write_latest_run(run_dir: &Path) -> Result<()> {
    let pointer_dir = PathBuf::from("output/runs");
    std::fs::create_dir_all(&pointer_dir)?;
    let absolute = if run_dir.is_absolute() {
        run_dir.to_path_buf()
    } else {
        std::env::current_dir()?.join(run_dir)
    };
    std::fs::write(
        pointer_dir.join("latest_run.txt"),
        absolute.display().to_string(),
    )?;
    Ok(())
}

fn artifact_record(base_dir: &Path, path: &Path) -> Result<ArtifactRecord> {
    let metadata = std::fs::metadata(path)
        .with_context(|| format!("Artifact not found: {}", path.display()))?;
    let stored_path = path
        .strip_prefix(base_dir)
        .unwrap_or(path)
        .to_string_lossy()
        .into_owned();
    Ok(ArtifactRecord {
        path: stored_path,
        sha256: sha256_file(path)?,
        bytes: metadata.len(),
    })
}

fn external_artifact_record(path: &Path) -> Result<ArtifactRecord> {
    let absolute_path = std::fs::canonicalize(path)
        .with_context(|| format!("Cannot resolve source artifact: {}", path.display()))?;
    let metadata = std::fs::metadata(&absolute_path)
        .with_context(|| format!("Artifact not found: {}", path.display()))?;
    Ok(ArtifactRecord {
        path: absolute_path.to_string_lossy().into_owned(),
        sha256: sha256_file(&absolute_path)?,
        bytes: metadata.len(),
    })
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

fn unix_time_s() -> Result<u64> {
    Ok(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs())
}

fn unix_time_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or_default()
}

fn git_revision() -> (Option<String>, Option<bool>) {
    let commit = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .map(|value| value.trim().to_owned());
    let dirty = std::process::Command::new("git")
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| !output.stdout.is_empty());
    (commit, dirty)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_detects_artifact_changes() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let input = directory.path().join("input.jsonl");
        std::fs::write(&input, "{}\n")?;
        let artifact = directory.path().join("train.parquet");
        std::fs::write(&artifact, "first")?;

        let mut manifest = ExperimentManifest::new(
            directory.path(),
            &input,
            [0.7, 0.2, 0.1],
            &["x"],
            &["dx"],
            vec!["train".into()],
            vec!["val".into()],
            vec!["test".into()],
        )?;
        manifest.record_artifact("train", directory.path(), &artifact)?;
        assert!(manifest.verify_artifact("train", directory.path()).is_ok());

        std::fs::write(&artifact, "changed")?;
        assert!(manifest.verify_artifact("train", directory.path()).is_err());
        Ok(())
    }
}
