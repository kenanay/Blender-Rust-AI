use anyhow::{Context, Result};
use ingest::{calculate_stats, JsonlReader};
use std::collections::BTreeSet;
use std::env;
use std::io::Write;
use std::path::Path;
use validation::validate_all;

mod experiment;
mod prepare;

fn main() -> Result<()> {
    // Komut satırı argümanlarını al
    let args: Vec<String> = env::args().collect();

    if args.len() < 2 {
        print_usage();
        std::process::exit(1);
    }

    let command = &args[1];

    match command.as_str() {
        "validate" => {
            if args.len() < 3 {
                eprintln!("Hata: JSONL dosya yolu gerekli");
                eprintln!("Kullanım: {} validate <jsonl_dosyası>", args[0]);
                std::process::exit(1);
            }
            validate_command(&args[2])
        }
        "stats" => {
            if args.len() < 3 {
                eprintln!("Hata: JSONL dosya yolu gerekli");
                eprintln!("Kullanım: {} stats <jsonl_dosyası>", args[0]);
                std::process::exit(1);
            }
            stats_command(&args[2])
        }
        "prepare" => {
            prepare::prepare_smoke_data(args.get(2).map(Path::new), args.get(3).map(Path::new))
                .map(|_| ())
        }
        "smoke-test" => smoke_test_command(args.get(2).map(Path::new)),
        "train-resnet" => train_resnet_command(args.get(2).map(Path::new)),
        "train-extended" => train_extended_command(args.get(2).map(Path::new)),
        "train-long" => train_long_command(args.get(2).map(Path::new)),
        "train-quick" => train_quick_command(args.get(2).map(Path::new)),
        "train-multistep" => train_multistep_command(args.get(2).map(Path::new)),
        "train-curriculum" => {
            let fast = args.get(3).map(|s| s.as_str() == "--fast").unwrap_or(false);
            train_curriculum_command(args.get(2).map(Path::new), fast)
        }
        "train-k10" => train_k10_command(args.get(2).map(Path::new)),
        "train-pinn" => train_pinn_command(args.get(2).map(Path::new)),
        "train-temporal" => train_temporal_command(args.get(2).map(Path::new)),
        "train-inverse" => train_inverse_command(args.get(2).map(Path::new)),
        "train-secondary" => {
            if args.len() < 4 {
                anyhow::bail!(
                    "Kullanım: {} train-secondary <secondary_jsonl> <output_run_dir>",
                    args[0]
                );
            }
            train_secondary_command(Path::new(&args[2]), Path::new(&args[3]))
        }
        "train-multibody" => {
            if args.len() < 4 {
                anyhow::bail!(
                    "Kullanım: {} train-multibody <multibody_jsonl> <output_run_dir>",
                    args[0]
                );
            }
            train_multibody_command(Path::new(&args[2]), Path::new(&args[3]))
        }
        "train-cloth" => {
            if args.len() < 4 {
                anyhow::bail!(
                    "Kullanım: {} train-cloth <cloth_jsonl> <output_run_dir>",
                    args[0]
                );
            }
            train_cloth_command(Path::new(&args[2]), Path::new(&args[3]))
        }
        "train-fluid" => {
            if args.len() < 4 {
                anyhow::bail!(
                    "Kullanım: {} train-fluid <fluid_jsonl> <output_run_dir>",
                    args[0]
                );
            }
            train_fluid_command(Path::new(&args[2]), Path::new(&args[3]))
        }
        "evaluate" => {
            if args.len() < 3 {
                eprintln!("Hata: Model yolu gerekli");
                eprintln!("Kullanım: {} evaluate <model_path>", args[0]);
                std::process::exit(1);
            }
            evaluate_command(&args[2])
        }
        "rollout" => {
            if args.len() < 4 {
                eprintln!("Hata: Model yolu ve adım sayısı gerekli");
                eprintln!(
                    "Kullanım: {} rollout <model_path> <steps> [--hybrid] [--stride N]",
                    args[0]
                );
                eprintln!(
                    "Örnek: {} rollout output/runs/<run_id>/best_model.bin 30",
                    args[0]
                );
                eprintln!("  --hybrid: Enable physics constraints (Stage 6.4)");
                std::process::exit(1);
            }
            let steps: usize = args[3].parse().unwrap_or_else(|_| {
                eprintln!("Hata: Geçersiz adım sayısı: {}", args[3]);
                std::process::exit(1);
            });
            let (hybrid, stride) = parse_rollout_options(&args[4..])?;
            rollout_command(&args[2], steps, hybrid, stride).map(|_| ())
        }
        "rollout-suite" => {
            if args.len() < 3 {
                anyhow::bail!(
                    "Kullanım: {} rollout-suite <model_path> [--hybrid] [--stride N]",
                    args[0]
                );
            }
            let (hybrid, stride) = parse_rollout_options(&args[3..])?;
            rollout_suite_command(&args[2], hybrid, stride)
        }
        "rollout-ensemble" => {
            if args.len() < 5 {
                anyhow::bail!(
                    "Kullanım: {} rollout-ensemble <steps> <model1> <model2> [model3...] [--hybrid] [--stride N]",
                    args[0]
                );
            }
            let steps: usize = args[2].parse().with_context(|| {
                format!("Geçersiz adım sayısı: {}", args[2])
            })?;
            let (model_paths, option_args): (Vec<String>, Vec<String>) = {
                let mut models = Vec::new();
                let mut opts = Vec::new();
                let mut idx = 3;
                while idx < args.len() {
                    if args[idx].starts_with("--") {
                        opts.extend_from_slice(&args[idx..]);
                        break;
                    }
                    models.push(args[idx].clone());
                    idx += 1;
                }
                (models, opts)
            };
            if model_paths.len() < 2 {
                anyhow::bail!("Ensemble için en az 2 model yolu gerekli");
            }
            let (hybrid, stride) = parse_rollout_options(&option_args)?;
            rollout_ensemble_command(&model_paths, steps, hybrid, stride)
        }
        "export-trajectory" => {
            if args.len() < 6 {
                anyhow::bail!(
                    "Kullanım: {} export-trajectory <output_json> <steps> <baseline_model> <ensemble_m1> <ensemble_m2> [ensemble_m3...]",
                    args[0]
                );
            }
            let output_json = Path::new(&args[2]);
            let steps: usize = args[3].parse().with_context(|| {
                format!("Geçersiz adım sayısı: {}", args[3])
            })?;
            let baseline_model = &args[4];
            let ensemble_models = &args[5..];
            export_trajectory_command(output_json, steps, baseline_model, ensemble_models)
        }
        "help" | "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        _ => {
            eprintln!("Bilinmeyen komut: {}", command);
            print_usage();
            std::process::exit(1);
        }
    }
}

fn print_usage() {
    println!("Blender-Rust-AI Veri İşleme CLI");
    println!();
    println!("KULLANIM:");
    println!("  physics-ai-cli <KOMUT> [SEÇENEKLER]");
    println!();
    println!("KOMUTLAR:");
    println!("  validate <jsonl_dosyası>  JSONL dosyasını doğrular");
    println!("  stats <jsonl_dosyası>     JSONL dosyası istatistiklerini gösterir");
    println!("  prepare [jsonl] [run_dir] Deney verilerini doğrular ve hazırlar");
    println!("  smoke-test [run_dir]      Deney modelini smoke test ile eğitir (MLP)");
    println!("  train-resnet [run_dir]    Deney modelini ResNet ile eğitir (default config)");
    println!("  train-extended [run_dir]  ResNet extended training (500 epochs)");
    println!("  train-long [run_dir]      ResNet long training (1000 epochs + cosine LR)");
    println!("  train-multistep [run_dir] Multi-step training for drift reduction (5-step)");
    println!("  train-curriculum [run_dir] [--fast]  Curriculum learning (K=3→5→7)");
    println!("  train-k10 [run_dir]       Direct K=10 multi-step training (Stage 7.3)");
    println!("  train-pinn [run_dir]      Physics-Informed K=10 training (Stage 9 PINN)");
    println!("  train-temporal [run_dir]  Stage 9 Temporal GRU K=10 training");
    println!("  train-inverse [run_dir]   Stage 10 Inverse Physics (infer restitution/friction/gravity)");
    println!("  train-secondary <jsonl> <out_dir>  Stage 11 Armature Secondary Motion (GRU)");
    println!("  train-multibody <jsonl> <out_dir>  Stage 12 Multi-Body 6-DoF GNN");
    println!("  train-cloth <jsonl> <out_dir>      Stage 13 Cloth MeshGraphNets (GNN)");
    println!("  train-fluid <jsonl> <out_dir>      Stage 14 Fluid Particle GNN (GNS)");
    println!("  evaluate <model_path>     Eğitilmiş modeli test setinde değerlendirir");
    println!("  rollout <model> <steps> [options]  Sliding-window rollout evaluation");
    println!("  rollout-suite <model> [options]    Run 10/30/60-step evaluations");
    println!("  rollout-ensemble <steps> <m1> <m2> [...] [options]  Ensemble rollout");
    println!("  export-trajectory <out.json> <steps> <base> <m1> <m2> [...]  Export 3D trajectories");
    println!("    options: --hybrid --stride N");
    println!("  help                      Bu yardım mesajını gösterir");
    println!();
    println!("ÖRNEKLER:");
    println!("  physics-ai-cli validate /path/to/smoke_<run_id>.jsonl");
    println!("  physics-ai-cli stats /path/to/smoke_<run_id>.jsonl");
    println!("  physics-ai-cli prepare /path/to/smoke_<run_id>.jsonl");
    println!("  physics-ai-cli smoke-test output/runs/<run_id>");
}

fn validate_command(path: &str) -> Result<()> {
    println!("📂 Dosya okunuyor: {}", path);

    let path = Path::new(path);
    if !path.exists() {
        anyhow::bail!("Dosya bulunamadı: {}", path.display());
    }

    // Dosyayı oku
    let reader = JsonlReader::new(path);
    let records = reader.read_all().context("JSONL dosyası okunamadı")?;

    println!("✅ {} kayıt okundu", records.len());

    // Doğrula
    println!("\n🔍 Kayıtlar doğrulanıyor...");
    let report = validate_all(&records);

    println!();
    report.print_summary();

    if report.is_valid() {
        println!("\n✅ Tüm doğrulama testleri başarılı!");
        Ok(())
    } else {
        anyhow::bail!("Doğrulama hataları bulundu");
    }
}

fn stats_command(path: &str) -> Result<()> {
    println!("📂 Dosya okunuyor: {}", path);

    let path = Path::new(path);
    if !path.exists() {
        anyhow::bail!("Dosya bulunamadı: {}", path.display());
    }

    // Dosyayı oku
    let reader = JsonlReader::new(path);
    let records = reader.read_all().context("JSONL dosyası okunamadı")?;

    // İstatistikleri hesapla
    let stats = calculate_stats(&records);

    println!("\n=== İstatistikler ===");
    println!("Toplam kayıt sayısı:       {}", stats.total_records);
    println!("Benzersiz simülasyon:      {}", stats.unique_simulations);
    println!("Benzersiz nesne:           {}", stats.unique_objects);
    println!("Maksimum frame:            {}", stats.max_frame);
    println!(
        "Zaman aralığı:             {:.6}s - {:.6}s",
        stats.time_range.0, stats.time_range.1
    );
    println!(
        "Toplam simülasyon süresi:  {:.6}s",
        stats.time_range.1 - stats.time_range.0
    );

    // İlk ve son kaydı göster
    if let Some(first) = records.first() {
        println!("\n=== İlk Kayıt ===");
        println!("{}", serde_json::to_string_pretty(first)?);
    }

    if let Some(last) = records.last() {
        if records.len() > 1 {
            println!("\n=== Son Kayıt ===");
            println!("{}", serde_json::to_string_pretty(last)?);
        }
    }

    Ok(())
}

fn smoke_test_command(explicit_run_dir: Option<&Path>) -> Result<()> {
    use burn::tensor::Device;
    use experiment::{resolve_existing_run_dir, ExperimentManifest, TrainingConfigRecord};
    use training::{run_smoke_test, save_training_history_to_csv, TrainingConfig};

    println!("🔥 Starting ML Smoke Test\n");

    let run_dir = resolve_existing_run_dir(explicit_run_dir)?;
    let mut manifest = ExperimentManifest::load(&run_dir)?;
    manifest.verify_contract()?;
    if manifest.artifacts.contains_key("model") {
        anyhow::bail!(
            "Experiment '{}' is already trained. Create a new run directory instead of overwriting its model.",
            manifest.experiment_id
        );
    }
    let train_path = manifest.verify_artifact("train_data", &run_dir)?;
    let val_path = manifest.verify_artifact("validation_data", &run_dir)?;
    manifest.verify_artifact("normalization_stats", &run_dir)?;
    let model_path = run_dir.join("best_model.bin");
    let history_path = run_dir.join("training_history.csv");
    println!("Experiment: {}", manifest.experiment_id);

    // Use CPU with autodiff enabled
    let device = Device::default();
    device.seed(manifest.model_seed);
    let device = device.autodiff();
    let config = TrainingConfig::smoke_test();

    let history = run_smoke_test(
        &train_path,
        &val_path,
        device,
        config.clone(),
        Some(&model_path),
    )
    .context("Smoke test failed")?;
    save_training_history_to_csv(&history, &history_path)?;

    manifest.training_config = Some(TrainingConfigRecord {
        learning_rate: config.learning_rate,
        batch_size: config.batch_size,
        max_epochs: config.max_epochs,
        patience: config.patience,
        weight_decay: config.weight_decay,
    });
    manifest.status = "trained".to_owned();
    manifest.record_artifact("model", &run_dir, &model_path)?;
    manifest.record_artifact("training_history", &run_dir, &history_path)?;
    manifest.save(&run_dir)?;

    println!("\n=== Training History ===");
    println!("Epochs completed: {}", history.len());

    if let (Some(first), Some(last)) = (history.first(), history.last()) {
        println!("Initial train loss: {:.6}", first.train_loss);
        println!("Final train loss:   {:.6}", last.train_loss);

        if let Some(val_loss) = last.val_loss {
            println!("Final val loss:     {:.6}", val_loss);
        }

        let improvement = (first.train_loss - last.train_loss) / first.train_loss * 100.0;
        println!("Loss improvement:   {:.1}%", improvement);
    }

    println!("\n✅ Training complete!");
    println!("\n📊 To evaluate the model, run:");
    println!(
        "   cargo run --bin physics-ai-cli -- evaluate {}",
        model_path.display()
    );

    Ok(())
}

fn train_resnet_command(explicit_run_dir: Option<&Path>) -> Result<()> {
    use burn::tensor::Device;
    use experiment::{resolve_existing_run_dir, ExperimentManifest, TrainingConfigRecord};
    use training::{run_smoke_test_resnet, save_training_history_to_csv, TrainingConfig};

    println!("🔥 Starting ResNet Training\n");

    let run_dir = resolve_existing_run_dir(explicit_run_dir)?;
    let mut manifest = ExperimentManifest::load(&run_dir)?;
    manifest.verify_contract()?;
    if manifest.artifacts.contains_key("model") {
        anyhow::bail!(
            "Experiment '{}' is already trained. Create a new run directory instead of overwriting its model.",
            manifest.experiment_id
        );
    }
    let train_path = manifest.verify_artifact("train_data", &run_dir)?;
    let val_path = manifest.verify_artifact("validation_data", &run_dir)?;
    manifest.verify_artifact("normalization_stats", &run_dir)?;
    let model_path = run_dir.join("best_model.bin");
    let history_path = run_dir.join("training_history.csv");
    println!("Experiment: {}", manifest.experiment_id);

    // Use CPU with autodiff enabled
    let device = Device::default();
    device.seed(manifest.model_seed);
    let device = device.autodiff();
    let config = TrainingConfig::smoke_test();

    let history = run_smoke_test_resnet(
        &train_path,
        &val_path,
        device,
        config.clone(),
        Some(&model_path),
    )
    .context("ResNet training failed")?;
    save_training_history_to_csv(&history, &history_path)?;

    manifest.training_config = Some(TrainingConfigRecord {
        learning_rate: config.learning_rate,
        batch_size: config.batch_size,
        max_epochs: config.max_epochs,
        patience: config.patience,
        weight_decay: config.weight_decay,
    });
    manifest.model_architecture = "resnet".to_owned();
    manifest.status = "trained".to_owned();
    manifest.record_artifact("model", &run_dir, &model_path)?;
    manifest.record_artifact("training_history", &run_dir, &history_path)?;
    manifest.save(&run_dir)?;

    println!("\n=== Training History ===");
    println!("Epochs completed: {}", history.len());

    if let (Some(first), Some(last)) = (history.first(), history.last()) {
        println!("Initial train loss: {:.6}", first.train_loss);
        println!("Final train loss:   {:.6}", last.train_loss);

        if let Some(val_loss) = last.val_loss {
            println!("Final val loss:     {:.6}", val_loss);
        }

        let improvement = (first.train_loss - last.train_loss) / first.train_loss * 100.0;
        println!("Loss improvement:   {:.1}%", improvement);
    }

    println!("\n✅ Training complete!");
    println!("\n📊 To evaluate the model, run:");
    println!(
        "   cargo run --bin physics-ai-cli -- evaluate {}",
        model_path.display()
    );

    Ok(())
}

fn train_extended_command(explicit_run_dir: Option<&Path>) -> Result<()> {
    use burn::tensor::Device;
    use experiment::{resolve_existing_run_dir, ExperimentManifest, TrainingConfigRecord};
    use training::{save_training_history_to_csv, train_resnet_full, TrainingConfig};

    println!("🔥 Starting ResNet Extended Training (500 epochs)\n");

    let run_dir = resolve_existing_run_dir(explicit_run_dir)?;
    let mut manifest = ExperimentManifest::load(&run_dir)?;
    manifest.verify_contract()?;
    if manifest.artifacts.contains_key("model") {
        anyhow::bail!(
            "Experiment '{}' is already trained. Create a new run directory instead of overwriting its model.",
            manifest.experiment_id
        );
    }
    let train_path = manifest.verify_artifact("train_data", &run_dir)?;
    let val_path = manifest.verify_artifact("validation_data", &run_dir)?;
    manifest.verify_artifact("normalization_stats", &run_dir)?;
    let model_path = run_dir.join("best_model.bin");
    let history_path = run_dir.join("training_history.csv");
    println!("Experiment: {}", manifest.experiment_id);

    // Use CPU with autodiff enabled
    let device = Device::default();
    device.seed(manifest.model_seed);
    let device = device.autodiff();
    let config = TrainingConfig::extended_training();

    let history = train_resnet_full(
        &train_path,
        &val_path,
        device,
        config.clone(),
        Some(&model_path),
    )
    .context("ResNet extended training failed")?;
    save_training_history_to_csv(&history, &history_path)?;

    manifest.training_config = Some(TrainingConfigRecord {
        learning_rate: config.learning_rate,
        batch_size: config.batch_size,
        max_epochs: config.max_epochs,
        patience: config.patience,
        weight_decay: config.weight_decay,
    });
    manifest.model_architecture = "resnet".to_owned();
    manifest.status = "trained".to_owned();
    manifest.record_artifact("model", &run_dir, &model_path)?;
    manifest.record_artifact("training_history", &run_dir, &history_path)?;
    manifest.save(&run_dir)?;

    println!("\n=== Training History ===");
    println!("Epochs completed: {}", history.len());

    if let (Some(first), Some(last)) = (history.first(), history.last()) {
        println!("Initial train loss: {:.6}", first.train_loss);
        println!("Final train loss:   {:.6}", last.train_loss);

        if let Some(val_loss) = last.val_loss {
            println!("Final val loss:     {:.6}", val_loss);
        }

        let improvement = (first.train_loss - last.train_loss) / first.train_loss * 100.0;
        println!("Loss improvement:   {:.1}%", improvement);
    }

    println!("\n✅ Training complete!");
    println!("\n📊 To evaluate the model, run:");
    println!(
        "   cargo run --bin physics-ai-cli -- evaluate {}",
        model_path.display()
    );

    Ok(())
}

fn train_long_command(explicit_run_dir: Option<&Path>) -> Result<()> {
    use burn::tensor::Device;
    use experiment::{resolve_existing_run_dir, ExperimentManifest, TrainingConfigRecord};
    use training::{save_training_history_to_csv, train_resnet_full, TrainingConfig};

    println!("🔥 Starting ResNet Long Training (1000 epochs)\n");

    let run_dir = resolve_existing_run_dir(explicit_run_dir)?;
    let mut manifest = ExperimentManifest::load(&run_dir)?;
    manifest.verify_contract()?;
    if manifest.artifacts.contains_key("model") {
        anyhow::bail!(
            "Experiment '{}' is already trained. Create a new run directory instead of overwriting its model.",
            manifest.experiment_id
        );
    }
    let train_path = manifest.verify_artifact("train_data", &run_dir)?;
    let val_path = manifest.verify_artifact("validation_data", &run_dir)?;
    manifest.verify_artifact("normalization_stats", &run_dir)?;
    let model_path = run_dir.join("best_model.bin");
    let history_path = run_dir.join("training_history.csv");
    println!("Experiment: {}", manifest.experiment_id);

    // Use CPU with autodiff enabled
    let device = Device::default();
    device.seed(manifest.model_seed);
    let device = device.autodiff();
    let config = TrainingConfig::long_training();

    let history = train_resnet_full(
        &train_path,
        &val_path,
        device,
        config.clone(),
        Some(&model_path),
    )
    .context("ResNet long training failed")?;
    save_training_history_to_csv(&history, &history_path)?;

    manifest.training_config = Some(TrainingConfigRecord {
        learning_rate: config.learning_rate,
        batch_size: config.batch_size,
        max_epochs: config.max_epochs,
        patience: config.patience,
        weight_decay: config.weight_decay,
    });
    manifest.model_architecture = "resnet".to_owned();
    manifest.status = "trained".to_owned();
    manifest.record_artifact("model", &run_dir, &model_path)?;
    manifest.record_artifact("training_history", &run_dir, &history_path)?;
    manifest.save(&run_dir)?;

    println!("\n=== Training History ===");
    println!("Epochs completed: {}", history.len());

    if let (Some(first), Some(last)) = (history.first(), history.last()) {
        println!("Initial train loss: {:.6}", first.train_loss);
        println!("Final train loss:   {:.6}", last.train_loss);

        if let Some(val_loss) = last.val_loss {
            println!("Final val loss:     {:.6}", val_loss);
        }

        let improvement = (first.train_loss - last.train_loss) / first.train_loss * 100.0;
        println!("Loss improvement:   {:.1}%", improvement);
    }

    println!("\n✅ Training complete!");
    println!("\n📊 To evaluate the model, run:");
    println!(
        "   cargo run --bin physics-ai-cli -- evaluate {}",
        model_path.display()
    );

    Ok(())
}

fn train_quick_command(explicit_run_dir: Option<&Path>) -> Result<()> {
    use burn::tensor::Device;
    use experiment::{resolve_existing_run_dir, ExperimentManifest, TrainingConfigRecord};
    use training::{save_training_history_to_csv, train_resnet_full, TrainingConfig};

    println!("🔥 Starting ResNet Quick Training (20 epochs)\n");

    let run_dir = resolve_existing_run_dir(explicit_run_dir)?;
    let mut manifest = ExperimentManifest::load(&run_dir)?;
    manifest.verify_contract()?;
    if manifest.artifacts.contains_key("model") {
        anyhow::bail!(
            "Experiment '{}' is already trained. Create a new run directory instead of overwriting its model.",
            manifest.experiment_id
        );
    }
    let train_path = manifest.verify_artifact("train_data", &run_dir)?;
    let val_path = manifest.verify_artifact("validation_data", &run_dir)?;
    manifest.verify_artifact("normalization_stats", &run_dir)?;
    let model_path = run_dir.join("best_model.bin");
    let history_path = run_dir.join("training_history.csv");
    println!("Experiment: {}", manifest.experiment_id);

    // Use CPU with autodiff enabled
    let device = Device::default();
    device.seed(manifest.model_seed);
    let device = device.autodiff();
    let config = TrainingConfig::quick_collision();

    let history = train_resnet_full(
        &train_path,
        &val_path,
        device,
        config.clone(),
        Some(&model_path),
    )
    .context("ResNet quick training failed")?;
    save_training_history_to_csv(&history, &history_path)?;

    manifest.training_config = Some(TrainingConfigRecord {
        learning_rate: config.learning_rate,
        batch_size: config.batch_size,
        max_epochs: config.max_epochs,
        patience: config.patience,
        weight_decay: config.weight_decay,
    });
    manifest.model_architecture = "resnet".to_owned();
    manifest.status = "trained".to_owned();
    manifest.record_artifact("model", &run_dir, &model_path)?;
    manifest.record_artifact("training_history", &run_dir, &history_path)?;
    manifest.save(&run_dir)?;

    println!("\n=== Training History ===");
    println!("Epochs completed: {}", history.len());

    if let (Some(first), Some(last)) = (history.first(), history.last()) {
        println!("Initial train loss: {:.6}", first.train_loss);
        println!("Final train loss:   {:.6}", last.train_loss);

        if let Some(val_loss) = last.val_loss {
            println!("Final val loss:     {:.6}", val_loss);
        }

        let improvement = (first.train_loss - last.train_loss) / first.train_loss * 100.0;
        println!("Loss improvement:   {:.1}%", improvement);
    }

    println!("\n✅ Training complete!");
    println!("\n📊 To evaluate the model, run:");
    println!(
        "   cargo run --bin physics-ai-cli -- evaluate {}",
        model_path.display()
    );

    Ok(())
}

fn train_multistep_command(explicit_run_dir: Option<&Path>) -> Result<()> {
    use burn::tensor::Device;
    use experiment::{resolve_existing_run_dir, ExperimentManifest, TrainingConfigRecord};
    use training::{save_training_history_to_csv, train_multistep_resnet, MultiStepConfig};

    println!("🔥 Starting Multi-Step ResNet Training (Drift Reduction)\n");

    let run_dir = resolve_existing_run_dir(explicit_run_dir)?;
    let mut manifest = ExperimentManifest::load(&run_dir)?;
    manifest.verify_contract()?;

    if manifest.artifacts.contains_key("model") {
        anyhow::bail!(
            "Experiment '{}' is already trained. Create a new run directory instead of overwriting its model.",
            manifest.experiment_id
        );
    }

    let train_path = manifest.verify_artifact("train_data", &run_dir)?;
    let val_path = manifest.verify_artifact("validation_data", &run_dir)?;
    let stats_path = manifest.verify_artifact("normalization_stats", &run_dir)?;
    let model_path = run_dir.join("best_model.bin");
    let history_path = run_dir.join("training_history.csv");

    println!("Experiment: {}", manifest.experiment_id);

    // Use CPU with autodiff enabled
    let device = Device::default();
    device.seed(manifest.model_seed);
    let device = device.autodiff();

    // Stage 7.1: Use optimized 5-step config with mini-batching
    let config = MultiStepConfig::stage7_five_step();

    println!("\n=== Multi-Step Training Configuration ===");
    println!("Rollout Steps: {}", config.rollout_steps);
    println!("Weighted Loss: {}", config.use_weighted_loss);
    println!("Weight Factor: {}", config.weight_factor);
    println!("Learning Rate: {}", config.base_config.learning_rate);
    println!("Max Epochs: {}", config.base_config.max_epochs);
    println!("Patience: {}", config.base_config.patience);

    let history = train_multistep_resnet(
        &train_path,
        &val_path,
        &stats_path,
        device,
        config.clone(),
        Some(&model_path),
    )
    .context("Multi-step ResNet training failed")?;

    save_training_history_to_csv(&history, &history_path)?;

    manifest.training_config = Some(TrainingConfigRecord {
        learning_rate: config.base_config.learning_rate,
        batch_size: config.base_config.batch_size,
        max_epochs: config.base_config.max_epochs,
        patience: config.base_config.patience,
        weight_decay: config.base_config.weight_decay,
    });
    manifest.model_architecture = "resnet".to_owned();
    manifest.status = "trained".to_owned();
    manifest.record_artifact("model", &run_dir, &model_path)?;
    manifest.record_artifact("training_history", &run_dir, &history_path)?;
    manifest.save(&run_dir)?;

    println!("\n=== Training History ===");
    println!("Epochs completed: {}", history.len());

    if let (Some(first), Some(last)) = (history.first(), history.last()) {
        println!("Initial train loss: {:.6}", first.train_loss);
        println!("Final train loss:   {:.6}", last.train_loss);

        if let Some(val_loss) = last.val_loss {
            println!("Final val loss:     {:.6}", val_loss);
        }

        let improvement = (first.train_loss - last.train_loss) / first.train_loss * 100.0;
        println!("Loss improvement:   {:.1}%", improvement);
    }

    println!("\n✅ Multi-step training complete!");
    println!("\n📊 To evaluate the model with rollout, run:");
    println!(
        "   cargo run --bin physics-ai-cli -- rollout {} 10",
        model_path.display()
    );
    println!("\nThis should show significantly reduced drift compared to 1-step training!");

    Ok(())
}

fn train_curriculum_command(explicit_run_dir: Option<&Path>, fast_mode: bool) -> Result<()> {
    use burn::tensor::Device;
    use experiment::{resolve_existing_run_dir, ExperimentManifest, TrainingConfigRecord};
    use training::{
        save_training_history_to_csv, train_multistep_curriculum, CurriculumPhase, TrainingConfig,
    };

    println!("🎓 Starting Curriculum Learning: Progressive Multi-Step Training\n");

    let run_dir = resolve_existing_run_dir(explicit_run_dir)?;
    let mut manifest = ExperimentManifest::load(&run_dir)?;
    manifest.verify_contract()?;

    if manifest.artifacts.contains_key("model") {
        anyhow::bail!(
            "Experiment '{}' is already trained. Create a new run directory instead of overwriting its model.",
            manifest.experiment_id
        );
    }

    let train_path = manifest.verify_artifact("train_data", &run_dir)?;
    let val_path = manifest.verify_artifact("validation_data", &run_dir)?;
    let stats_path = manifest.verify_artifact("normalization_stats", &run_dir)?;
    let model_path = run_dir.join("best_model.bin");
    let history_path = run_dir.join("training_history.csv");

    println!("Experiment: {}", manifest.experiment_id);

    // Use CPU with autodiff enabled
    let device = Device::default();
    device.seed(manifest.model_seed);
    let device = device.autodiff();

    // Select curriculum schedule
    let curriculum = if fast_mode {
        println!("Mode: FAST (60 epochs total)");
        CurriculumPhase::stage7_curriculum_fast()
    } else {
        println!("Mode: FULL (90 epochs total)");
        CurriculumPhase::stage7_curriculum()
    };

    println!("\n=== Curriculum Schedule ===");
    for (idx, phase) in curriculum.iter().enumerate() {
        println!(
            "Phase {}: K={} steps, {} epochs, LR={:.0e}, Batch={}",
            idx + 1,
            phase.rollout_steps,
            phase.epochs,
            phase.learning_rate,
            phase.batch_size
        );
    }

    // Base config (will be modified per phase)
    let base_config = TrainingConfig::quick_collision();

    let history = train_multistep_curriculum(
        &train_path,
        &val_path,
        &stats_path,
        device,
        base_config.clone(),
        curriculum.clone(),
        Some(&model_path),
    )
    .context("Curriculum training failed")?;

    save_training_history_to_csv(&history, &history_path)?;

    // Record final phase config in manifest
    let final_phase = curriculum.last().unwrap();
    manifest.training_config = Some(TrainingConfigRecord {
        learning_rate: final_phase.learning_rate,
        batch_size: final_phase.batch_size,
        max_epochs: curriculum.iter().map(|p| p.epochs).sum(),
        patience: 15, // Fixed across phases
        weight_decay: base_config.weight_decay,
    });
    manifest.model_architecture = "resnet".to_owned();
    manifest.status = "trained".to_owned();
    manifest.record_artifact("model", &run_dir, &model_path)?;
    manifest.record_artifact("training_history", &run_dir, &history_path)?;
    manifest.save(&run_dir)?;

    println!("\n=== Training Summary ===");
    println!("Total epochs: {}", history.len());
    println!("Curriculum phases: {}", curriculum.len());

    if let (Some(first), Some(last)) = (history.first(), history.last()) {
        println!("Initial train loss: {:.6}", first.train_loss);
        println!("Final train loss:   {:.6}", last.train_loss);

        if let Some(val_loss) = last.val_loss {
            println!("Final val loss:     {:.6}", val_loss);
        }

        let improvement = (first.train_loss - last.train_loss) / first.train_loss * 100.0;
        println!("Loss improvement:   {:.1}%", improvement);
    }

    println!("\n✅ Curriculum training complete!");
    println!("\n📊 To evaluate with rollout:");
    println!(
        "   cargo run --bin physics-ai-cli -- rollout {} 10",
        model_path.display()
    );
    println!(
        "   cargo run --bin physics-ai-cli -- rollout {} 10 --hybrid",
        model_path.display()
    );
    println!("\nExpected: Drift <6x @ 10-step (target achieved!)");

    Ok(())
}

fn train_k10_command(explicit_run_dir: Option<&Path>) -> Result<()> {
    train_k10_with_config(explicit_run_dir, training::MultiStepConfig::stage7_direct_k10(), false)
}

fn train_pinn_command(explicit_run_dir: Option<&Path>) -> Result<()> {
    train_k10_with_config(explicit_run_dir, training::MultiStepConfig::stage9_pinn_k10(), true)
}

fn train_temporal_command(explicit_run_dir: Option<&Path>) -> Result<()> {
    use burn::tensor::Device;
    use experiment::{resolve_existing_run_dir, ExperimentManifest, TrainingConfigRecord};
    use training::{save_training_history_to_csv, train_multistep_temporal, MultiStepConfig};

    println!("🧠 Stage 9: Temporal GRU (PhysicsTemporalNet) K=10 Training\n");

    let run_dir = resolve_existing_run_dir(explicit_run_dir)?;
    let mut manifest = ExperimentManifest::load(&run_dir)?;
    manifest.verify_contract()?;

    if manifest.artifacts.contains_key("model") {
        anyhow::bail!(
            "Experiment '{}' is already trained. Create a new run directory instead.",
            manifest.experiment_id
        );
    }

    let train_path = manifest.verify_artifact("train_data", &run_dir)?;
    let val_path = manifest.verify_artifact("validation_data", &run_dir)?;
    let stats_path = manifest.verify_artifact("normalization_stats", &run_dir)?;
    let model_path = run_dir.join("best_model.bin");
    let history_path = run_dir.join("training_history.csv");

    let device = Device::default();
    device.seed(manifest.model_seed);
    let device = device.autodiff();

    let mut config = MultiStepConfig::stage9_pinn_k10();
    config.base_config.max_epochs = 45;
    config.base_config.patience = 12;

    let history = train_multistep_temporal(
        &train_path,
        &val_path,
        &stats_path,
        &model_path,
        config.clone(),
        device,
    )?;

    save_training_history_to_csv(&history, &history_path)?;
    manifest.model_architecture = "temporal".to_owned();
    manifest.training_config = Some(TrainingConfigRecord {
        learning_rate: config.base_config.learning_rate,
        batch_size: config.base_config.batch_size,
        max_epochs: config.base_config.max_epochs,
        patience: config.base_config.patience,
        weight_decay: config.base_config.weight_decay,
    });
    manifest.record_artifact("model", &run_dir, &model_path)?;
    manifest.record_artifact("training_history", &run_dir, &history_path)?;
    manifest.status = "trained".to_owned();
    manifest.save(&run_dir)?;
    println!("✅ Temporal GRU training complete: {}", model_path.display());
    Ok(())
}

fn train_inverse_command(explicit_run_dir: Option<&Path>) -> Result<()> {
    use burn::tensor::Device;
    use experiment::{resolve_existing_run_dir, ExperimentManifest};
    use training::{save_training_history_to_csv, train_and_evaluate_inverse_physics};

    let run_dir = resolve_existing_run_dir(explicit_run_dir)?;
    let mut manifest = ExperimentManifest::load(&run_dir)?;
    manifest.verify_contract()?;

    let train_path = manifest.verify_artifact("train_data", &run_dir)?;
    let val_path = manifest.verify_artifact("validation_data", &run_dir)?;
    let test_path = manifest.verify_artifact("test_data", &run_dir)?;
    let stats_path = manifest.verify_artifact("normalization_stats", &run_dir)?;
    let model_path = run_dir.join("inverse_model.bin");
    let history_path = run_dir.join("inverse_training_history.csv");
    let report_path = run_dir.join("inverse_test_report.json");

    let device = Device::default();
    device.seed(manifest.model_seed);

    let (history, _report) = train_and_evaluate_inverse_physics(
        &train_path,
        &val_path,
        &test_path,
        &stats_path,
        &model_path,
        &report_path,
        60,
        60,
        device,
    )?;

    save_training_history_to_csv(&history, &history_path)?;
    manifest.record_artifact("inverse_model", &run_dir, &model_path)?;
    manifest.record_artifact("inverse_training_history", &run_dir, &history_path)?;
    manifest.record_artifact("inverse_test_report", &run_dir, &report_path)?;
    manifest.status = "inverse_evaluated".to_owned();
    manifest.save(&run_dir)?;
    println!("✅ Inverse Physics report saved to: {}", report_path.display());
    Ok(())
}

fn train_secondary_command(jsonl_path: &Path, out_dir: &Path) -> Result<()> {
    use burn::tensor::Device;
    use training::{save_training_history_to_csv, train_and_evaluate_secondary_motion};

    std::fs::create_dir_all(out_dir)?;
    let model_path = out_dir.join("secondary_model.bin");
    let history_path = out_dir.join("secondary_training_history.csv");
    let report_path = out_dir.join("secondary_test_report.json");

    let device = Device::default();
    device.seed(42);

    let (history, _report) = train_and_evaluate_secondary_motion(
        jsonl_path,
        &model_path,
        &report_path,
        20,
        45,
        device,
    )?;

    save_training_history_to_csv(&history, &history_path)?;
    println!(
        "✅ Stage 11 Secondary Motion complete: {} & {}",
        model_path.display(),
        report_path.display()
    );
    Ok(())
}

fn train_multibody_command(jsonl_path: &Path, out_dir: &Path) -> Result<()> {
    use burn::tensor::Device;
    use training::{save_training_history_to_csv, train_and_evaluate_multibody_6dof};

    std::fs::create_dir_all(out_dir)?;
    let model_path = out_dir.join("multibody_model.bin");
    let history_path = out_dir.join("multibody_training_history.csv");
    let report_path = out_dir.join("multibody_test_report.json");

    let device = Device::default();
    device.seed(42);

    let (history, _report) = train_and_evaluate_multibody_6dof(
        jsonl_path,
        &model_path,
        &report_path,
        45,
        device,
    )?;

    save_training_history_to_csv(&history, &history_path)?;
    println!(
        "✅ Stage 12 Multi-Body 6-DoF GNN complete: {} & {}",
        model_path.display(),
        report_path.display()
    );
    Ok(())
}

fn train_cloth_command(jsonl_path: &Path, out_dir: &Path) -> Result<()> {
    use burn::tensor::Device;
    use training::{save_training_history_to_csv, train_and_evaluate_cloth_mesh};

    std::fs::create_dir_all(out_dir)?;
    let model_path = out_dir.join("cloth_model.bin");
    let history_path = out_dir.join("cloth_training_history.csv");
    let report_path = out_dir.join("cloth_test_report.json");

    let device = Device::default();
    device.seed(42);

    let (history, _report) = train_and_evaluate_cloth_mesh(
        jsonl_path,
        &model_path,
        &report_path,
        35,
        device,
    )?;

    save_training_history_to_csv(&history, &history_path)?;
    println!(
        "✅ Stage 13 Cloth MeshGraphNets complete: {} & {}",
        model_path.display(),
        report_path.display()
    );
    Ok(())
}

fn train_fluid_command(jsonl_path: &Path, out_dir: &Path) -> Result<()> {
    use burn::tensor::Device;
    use training::{save_training_history_to_csv, train_and_evaluate_fluid_particles};

    std::fs::create_dir_all(out_dir)?;
    let model_path = out_dir.join("fluid_model.bin");
    let history_path = out_dir.join("fluid_training_history.csv");
    let report_path = out_dir.join("fluid_test_report.json");

    let device = Device::default();
    device.seed(42);

    let (history, _report) = train_and_evaluate_fluid_particles(
        jsonl_path,
        &model_path,
        &report_path,
        30,
        device,
    )?;

    save_training_history_to_csv(&history, &history_path)?;
    println!(
        "✅ Stage 14 Fluid Particle GNN complete: {} & {}",
        model_path.display(),
        report_path.display()
    );
    Ok(())
}

fn train_k10_with_config(
    explicit_run_dir: Option<&Path>,
    config: training::MultiStepConfig,
    is_pinn: bool,
) -> Result<()> {
    use burn::tensor::Device;
    use experiment::{resolve_existing_run_dir, ExperimentManifest, TrainingConfigRecord};
    use training::{save_training_history_to_csv, train_multistep_resnet};

    if is_pinn {
        println!("⚛️  Stage 9: Physics-Informed Direct K=10 Multi-Step Training (PINN)\n");
        println!("Strategy: K=10 rollout + differentiable ground penetration & energy penalties\n");
    } else {
        println!("🎯 Stage 7.3: Direct K=10 Multi-Step Training\n");
        println!("Strategy: Direct exposure to 10-step rollouts (no curriculum)");
        println!("Goal: <6x drift @ 10-step rollout\n");
    }

    let run_dir = resolve_existing_run_dir(explicit_run_dir)?;
    let mut manifest = ExperimentManifest::load(&run_dir)?;
    manifest.verify_contract()?;

    if manifest.artifacts.contains_key("model") {
        anyhow::bail!(
            "Experiment '{}' is already trained. Create a new run directory instead.",
            manifest.experiment_id
        );
    }

    let train_path = manifest.verify_artifact("train_data", &run_dir)?;
    let val_path = manifest.verify_artifact("validation_data", &run_dir)?;
    let stats_path = manifest.verify_artifact("normalization_stats", &run_dir)?;
    let model_path = run_dir.join("best_model.bin");
    let history_path = run_dir.join("training_history.csv");

    println!("Experiment: {}", manifest.experiment_id);

    // Use CPU with autodiff
    let device = Device::default();
    device.seed(manifest.model_seed);
    let device = device.autodiff();

    println!("\n=== K=10 Training Configuration ===");
    println!("Rollout steps:    {}", config.rollout_steps);
    println!("Batch size:       {}", config.base_config.batch_size);
    println!("Learning rate:    {:.0e}", config.base_config.learning_rate);
    println!("Max epochs:       {}", config.base_config.max_epochs);
    println!("Patience:         {}", config.base_config.patience);
    println!("Weighted loss:    {}", config.use_weighted_loss);
    println!("Weight factor:    {:.1}", config.weight_factor);

    println!("\n🚀 Starting K={} direct training...\n", config.rollout_steps);

    let history = train_multistep_resnet(
        &train_path,
        &val_path,
        &stats_path,
        device,
        config.clone(),
        Some(&model_path),
    )
    .context("K=10 direct training failed")?;

    save_training_history_to_csv(&history, &history_path)?;

    // Update manifest
    manifest.training_config = Some(TrainingConfigRecord {
        learning_rate: config.base_config.learning_rate,
        batch_size: config.base_config.batch_size,
        max_epochs: config.base_config.max_epochs,
        patience: config.base_config.patience,
        weight_decay: config.base_config.weight_decay,
    });
    manifest.model_architecture = "resnet".to_owned();
    manifest.status = "trained".to_owned();
    manifest.record_artifact("model", &run_dir, &model_path)?;
    manifest.record_artifact("training_history", &run_dir, &history_path)?;
    manifest.save(&run_dir)?;

    println!("\n=== Training Summary ===");
    println!("Total epochs: {}", history.len());
    println!("Rollout steps: K={}", config.rollout_steps);

    if let (Some(first), Some(last)) = (history.first(), history.last()) {
        println!("Initial train loss: {:.6}", first.train_loss);
        println!("Final train loss:   {:.6}", last.train_loss);

        if let Some(val_loss) = last.val_loss {
            println!("Final val loss:     {:.6}", val_loss);
        }

        let improvement = (first.train_loss - last.train_loss) / first.train_loss * 100.0;
        println!("Loss improvement:   {:.1}%", improvement);
    }

    println!("\n✅ K=10 direct training complete!\n");
    println!("📊 To evaluate rollout performance:");
    println!(
        "   cargo run --bin physics-ai-cli -- rollout {} 10",
        model_path.display()
    );
    println!(
        "   cargo run --bin physics-ai-cli -- rollout {} 10 --hybrid",
        model_path.display()
    );
    println!(
        "   cargo run --bin physics-ai-cli -- rollout {} 30 --hybrid",
        model_path.display()
    );
    println!("\n🎯 Expected: Drift <6x @ 10-step (Stage 7.3 target)");

    Ok(())
}

fn evaluate_command(model_path: &str) -> Result<()> {
    use burn::tensor::Device;
    use experiment::{run_dir_from_model, ExperimentManifest};
    use training::{
        evaluate_analytic_baseline_from_parquet, evaluate_model_generic, load_tensors_from_parquet,
        save_metrics_to_csv, ModelArchitecture, PhysicsModel,
    };

    println!("📊 Model Evaluation\n");

    let requested_model = Path::new(model_path);
    let run_dir = run_dir_from_model(requested_model)?;
    let mut manifest = ExperimentManifest::load(&run_dir)?;
    manifest.verify_contract()?;
    let verified_model = manifest.verify_artifact("model", &run_dir)?;
    ensure_requested_model(requested_model, &verified_model)?;
    let stats_path = manifest.verify_artifact("normalization_stats", &run_dir)?;
    let train_path = manifest.verify_artifact("train_data", &run_dir)?;
    let validation_path = manifest.verify_artifact("validation_data", &run_dir)?;
    let test_path = manifest.verify_artifact("test_data", &run_dir)?;

    println!("Experiment: {}", manifest.experiment_id);
    println!("Model architecture: {}", manifest.model_architecture);
    println!("Loading model from: {}", verified_model.display());

    // Parse architecture and load model
    let device = Device::default();
    let architecture =
        ModelArchitecture::from_str(&manifest.model_architecture).with_context(|| {
            format!(
                "Invalid model architecture: {}",
                manifest.model_architecture
            )
        })?;

    let model = PhysicsModel::load(architecture, &verified_model, &device)
        .context("Failed to load model")?;

    println!("✅ Model loaded successfully\n");

    // Evaluate on all splits
    println!("=== Evaluating on All Splits ===\n");

    let splits = [
        ("train", train_path),
        ("validation", validation_path),
        ("test", test_path.clone()),
    ];

    for (split_name, split_path) in splits {
        println!("--- {} Set ---", split_name.to_uppercase());

        // Load data
        let (features, targets) = load_tensors_from_parquet(&split_path, &device)
            .with_context(|| format!("Failed to load {} data", split_name))?;

        // Compute metrics
        let metrics = evaluate_model_generic(&model, features, targets);
        println!("{}", metrics);

        // Save metrics to CSV
        let metrics_path = run_dir.join(format!("{}_metrics.csv", split_name));
        save_metrics_to_csv(&metrics, split_name, &metrics_path)
            .context("Failed to save metrics")?;
        manifest.record_artifact(&format!("{split_name}_metrics"), &run_dir, &metrics_path)?;

        println!("💾 Metrics saved to: {}\n", metrics_path.display());
    }

    println!("--- ANALYTIC PHYSICS BASELINE / TEST SET ---");
    let normalization_stats = dataset::NormalizationStats::load_json(&stats_path)?;
    let baseline = evaluate_analytic_baseline_from_parquet(&test_path, &normalization_stats)?;
    println!("{}", baseline);
    let baseline_path = run_dir.join("analytic_baseline_metrics.csv");
    save_metrics_to_csv(&baseline, "analytic_baseline_test", &baseline_path)?;
    manifest.record_artifact("analytic_baseline_metrics", &run_dir, &baseline_path)?;
    manifest.status = "evaluated".to_owned();
    manifest.save(&run_dir)?;

    println!("✅ Evaluation complete!");

    Ok(())
}

#[derive(Debug)]
struct RolloutCommandSummary {
    mode: &'static str,
    steps: usize,
    stride: usize,
    window_count: usize,
    simulation_count: usize,
    object_trajectory_count: usize,
    global_position_rmse: f32,
    drift_factor: f32,
    position: training::DistributionSummary,
    velocity: training::DistributionSummary,
    compliance: training::PhysicsComplianceMetrics,
}

fn rollout_command(
    model_path: &str,
    num_steps: usize,
    hybrid: bool,
    stride: usize,
) -> Result<RolloutCommandSummary> {
    use burn::tensor::Device;
    use experiment::{run_dir_from_model, ExperimentManifest};
    use training::{
        autoregressive_rollout_generic, autoregressive_rollout_generic_hybrid,
        evaluate_physics_compliance, load_rollout_windows_with_stride,
        save_rollout_metrics_to_csv, save_rollout_summary_to_csv,
        save_rollout_window_metrics_to_csv, ModelArchitecture, PhysicsModel, RolloutScales,
    };

    println!("🔄 Multi-Step Rollout Evaluation\n");
    println!("Rollout length: {} steps", num_steps);
    println!("Window stride: {} frame(s)", stride);
    if hybrid {
        println!("Mode: HYBRID (ML + Physics Constraints) ✨");
    } else {
        println!("Mode: Pure ML");
    }

    let requested_model = Path::new(model_path);
    let run_dir = run_dir_from_model(requested_model)?;
    let mut manifest = ExperimentManifest::load(&run_dir)?;
    manifest.verify_contract()?;
    let verified_model = manifest.verify_artifact("model", &run_dir)?;
    ensure_requested_model(requested_model, &verified_model)?;
    let test_path = manifest.verify_artifact("test_data", &run_dir)?;
    let stats_path = manifest.verify_artifact("normalization_stats", &run_dir)?;

    println!("Experiment: {}", manifest.experiment_id);
    println!("Model architecture: {}", manifest.model_architecture);
    println!("Loading model from: {}", verified_model.display());

    // Parse architecture and load model
    let device = Device::default();
    let architecture =
        ModelArchitecture::from_str(&manifest.model_architecture).with_context(|| {
            format!(
                "Invalid model architecture: {}",
                manifest.model_architecture
            )
        })?;

    let model = PhysicsModel::load(architecture, &verified_model, &device)
        .context("Failed to load model")?;

    println!("✅ Model loaded successfully\n");

    // Load rollout data
    println!("Loading sequential data for rollout...");
    let (initial_states, ground_truth_trajs, windows) =
        load_rollout_windows_with_stride(&test_path, &device, num_steps, stride)
            .context("Failed to load rollout data")?;

    let simulation_count = windows
        .iter()
        .map(|window| window.simulation_id.as_str())
        .collect::<BTreeSet<_>>()
        .len();
    let object_trajectory_count = windows
        .iter()
        .map(|window| (window.simulation_id.as_str(), window.object_id.as_str()))
        .collect::<BTreeSet<_>>()
        .len();
    println!("  Windows found: {}", windows.len());
    println!("  Simulations: {}", simulation_count);
    println!("  Object trajectories: {}", object_trajectory_count);
    println!("  Rollout length: {} steps\n", num_steps);

    // Run rollout
    println!("Running autoregressive rollout...");
    let normalization_stats = dataset::NormalizationStats::load_json(&stats_path)
        .context("Failed to load normalization statistics")?;
    let scales = RolloutScales::from_normalization_stats(&normalization_stats)?;
    let initial_for_compliance = initial_states.clone();
    let (predicted_trajectory, metrics) = if hybrid {
        autoregressive_rollout_generic_hybrid(
            &model,
            initial_states,
            ground_truth_trajs,
            num_steps,
            scales,
            0.0,
        )
    } else {
        autoregressive_rollout_generic(
            &model,
            initial_states,
            ground_truth_trajs,
            num_steps,
            scales,
        )
    }
    .context("Rollout failed")?;
    let compliance = evaluate_physics_compliance(
        initial_for_compliance,
        predicted_trajectory,
        scales,
        0.0,
    )?;

    println!("\n{}", metrics);
    println!("Physics Compliance:");
    println!(
        "  Ground penetrations: {} / {} states (max {:.6} m)",
        compliance.penetration_count,
        compliance.evaluated_states,
        compliance.max_penetration_depth_m
    );
    println!(
        "  Energy-increase windows: {} / {}",
        compliance.energy_increase_windows,
        windows.len()
    );
    println!(
        "  Mean |relative energy drift|: {:.3}%",
        compliance.mean_absolute_relative_energy_drift * 100.0
    );

    // Save metrics
    let mode = if hybrid { "hybrid" } else { "ml" };
    let prefix = if hybrid {
        format!("rollout_hybrid_{num_steps}")
    } else {
        format!("rollout_{num_steps}")
    };
    let metrics_path = run_dir.join(format!("{prefix}_steps.csv"));
    let windows_path = run_dir.join(format!("{prefix}_windows.csv"));
    let summary_path = run_dir.join(format!("{prefix}_summary.csv"));
    let compliance_path = run_dir.join(format!("{prefix}_physics_compliance.csv"));

    save_rollout_metrics_to_csv(&metrics, num_steps, &metrics_path)
        .context("Failed to save metrics")?;
    save_rollout_window_metrics_to_csv(&metrics, &windows, &windows_path)
        .context("Failed to save window metrics")?;
    save_rollout_summary_to_csv(&metrics, &windows, stride, &summary_path)
        .context("Failed to save rollout summary")?;
    let mut compliance_file = std::fs::File::create(&compliance_path)?;
    writeln!(
        compliance_file,
        "mode,rollout_steps,stride,windows,evaluated_states,penetration_count,max_penetration_depth_m,energy_increase_windows,mean_absolute_relative_energy_drift,mean_signed_relative_energy_change"
    )?;
    writeln!(
        compliance_file,
        "{mode},{num_steps},{stride},{},{},{},{:.9},{},{:.9},{:.9}",
        windows.len(),
        compliance.evaluated_states,
        compliance.penetration_count,
        compliance.max_penetration_depth_m,
        compliance.energy_increase_windows,
        compliance.mean_absolute_relative_energy_drift,
        compliance.mean_signed_relative_energy_change,
    )?;
    compliance_file.sync_all()?;

    manifest.record_artifact(&format!("{prefix}_step_metrics"), &run_dir, &metrics_path)?;
    manifest.record_artifact(&format!("{prefix}_window_metrics"), &run_dir, &windows_path)?;
    manifest.record_artifact(&format!("{prefix}_summary"), &run_dir, &summary_path)?;
    manifest.record_artifact(
        &format!("{prefix}_physics_compliance"),
        &run_dir,
        &compliance_path,
    )?;
    manifest.status = "rollout_evaluated".to_owned();
    manifest.save(&run_dir)?;

    println!("\n💾 Rollout metrics saved to: {}", metrics_path.display());
    println!("💾 Window metrics saved to: {}", windows_path.display());
    println!(
        "💾 Distribution summary saved to: {}",
        summary_path.display()
    );
    println!(
        "💾 Physics compliance saved to: {}",
        compliance_path.display()
    );

    // Compare with 1-step baseline
    let drift_factor = if !metrics.position_rmse_per_step.is_empty() {
        let step1_rmse = metrics.position_rmse_per_step[0];
        let final_rmse = metrics.final_position_rmse;
        let drift_factor = if step1_rmse > 0.0 {
            final_rmse / step1_rmse
        } else {
            f32::INFINITY
        };

        println!("\n📊 Error Accumulation Analysis:");
        println!("  1-step position RMSE:   {:.6} m", step1_rmse);
        println!("  {}-step position RMSE:  {:.6} m", num_steps, final_rmse);
        println!("  Drift factor:           {:.2}x", drift_factor);

        if drift_factor < 2.0 {
            println!("  ✅ Good: Error grows sub-linearly (drift < 2x)");
        } else if drift_factor < 5.0 {
            println!("  ⚠️  Moderate: Error accumulation noticeable");
        } else {
            println!("  ❌ High: Significant error accumulation");
        }
        drift_factor
    } else {
        f32::NAN
    };

    println!("\n✅ Rollout evaluation complete!");

    Ok(RolloutCommandSummary {
        mode,
        steps: num_steps,
        stride,
        window_count: windows.len(),
        simulation_count,
        object_trajectory_count,
        global_position_rmse: metrics.final_position_rmse,
        drift_factor,
        position: metrics.position_distribution()?,
        velocity: metrics.velocity_distribution()?,
        compliance,
    })
}

fn parse_rollout_options(arguments: &[String]) -> Result<(bool, usize)> {
    let mut hybrid = false;
    let mut stride = 1_usize;
    let mut index = 0;
    while index < arguments.len() {
        match arguments[index].as_str() {
            "--hybrid" => {
                hybrid = true;
                index += 1;
            }
            "--stride" => {
                let value = arguments
                    .get(index + 1)
                    .ok_or_else(|| anyhow::anyhow!("--stride requires a positive integer"))?;
                stride = value
                    .parse::<usize>()
                    .with_context(|| format!("Invalid rollout stride: {value}"))?;
                if stride == 0 {
                    anyhow::bail!("Rollout stride must be greater than zero");
                }
                index += 2;
            }
            unknown => anyhow::bail!("Unknown rollout option: {unknown}"),
        }
    }
    Ok((hybrid, stride))
}

fn rollout_suite_command(model_path: &str, hybrid: bool, stride: usize) -> Result<()> {
    use experiment::{run_dir_from_model, ExperimentManifest};

    println!("🧪 Rollout Evaluation Suite (10/30/60 steps)\n");
    let mut summaries = Vec::new();
    for steps in [10, 30, 60] {
        summaries.push(rollout_command(model_path, steps, hybrid, stride)?);
    }

    let run_dir = run_dir_from_model(Path::new(model_path))?;
    let mode = if hybrid { "hybrid" } else { "ml" };
    let output_path = run_dir.join(format!("rollout_suite_{mode}_summary.csv"));
    let mut file = std::fs::File::create(&output_path)?;
    writeln!(
        file,
        "mode,steps,stride,windows,simulations,object_trajectories,global_position_rmse,drift_factor,position_mean,position_median,position_std_dev,position_p90,position_p95,position_max,velocity_mean,velocity_median,velocity_p90,velocity_p95,velocity_max,penetration_count,max_penetration_depth_m,energy_increase_windows,mean_absolute_relative_energy_drift"
    )?;
    for summary in &summaries {
        writeln!(
            file,
            "{},{},{},{},{},{},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9},{},{:.9},{},{:.9}",
            summary.mode,
            summary.steps,
            summary.stride,
            summary.window_count,
            summary.simulation_count,
            summary.object_trajectory_count,
            summary.global_position_rmse,
            summary.drift_factor,
            summary.position.mean,
            summary.position.median,
            summary.position.std_dev,
            summary.position.p90,
            summary.position.p95,
            summary.position.max,
            summary.velocity.mean,
            summary.velocity.median,
            summary.velocity.p90,
            summary.velocity.p95,
            summary.velocity.max,
            summary.compliance.penetration_count,
            summary.compliance.max_penetration_depth_m,
            summary.compliance.energy_increase_windows,
            summary.compliance.mean_absolute_relative_energy_drift,
        )?;
    }
    file.sync_all()?;

    let mut manifest = ExperimentManifest::load(&run_dir)?;
    manifest.record_artifact(
        &format!("rollout_suite_{mode}_summary"),
        &run_dir,
        &output_path,
    )?;
    manifest.status = "rollout_suite_evaluated".to_owned();
    manifest.save(&run_dir)?;
    println!("\n✅ Suite summary saved to: {}", output_path.display());
    Ok(())
}

fn rollout_ensemble_command(
    model_paths: &[String],
    num_steps: usize,
    hybrid: bool,
    stride: usize,
) -> Result<()> {
    use burn::tensor::Device;
    use experiment::{run_dir_from_model, ExperimentManifest};
    use training::{
        autoregressive_rollout_generic, autoregressive_rollout_generic_hybrid,
        evaluate_physics_compliance, load_rollout_windows_with_stride, DistributionSummary,
        ModelArchitecture, PhysicsModel, RolloutScales,
    };

    println!("🤝 Stage 8: Multi-Model Ensemble Rollout Evaluation\n");
    println!("Ensemble size:  {} models", model_paths.len());
    println!("Rollout length: {} steps", num_steps);
    println!("Window stride:  {} frame(s)", stride);
    if hybrid {
        println!("Mode: HYBRID (ML Ensemble + Physics Constraints) ✨\n");
    } else {
        println!("Mode: Pure ML Ensemble\n");
    }

    let device = Device::default();
    let mut loaded_models = Vec::with_capacity(model_paths.len());
    let mut reference_test_path = None;
    let mut reference_stats_path = None;
    let mut reference_stats_sha256: Option<String> = None;

    for (idx, model_path) in model_paths.iter().enumerate() {
        let requested_model = Path::new(model_path);
        let run_dir = run_dir_from_model(requested_model)?;
        let manifest = ExperimentManifest::load(&run_dir)?;
        manifest.verify_contract()?;
        let verified_model = manifest.verify_artifact("model", &run_dir)?;
        ensure_requested_model(requested_model, &verified_model)?;
        let test_path = manifest.verify_artifact("test_data", &run_dir)?;
        let stats_path = manifest.verify_artifact("normalization_stats", &run_dir)?;

        let stats_sha = manifest
            .artifacts
            .get("normalization_stats")
            .map(|a| a.sha256.clone())
            .ok_or_else(|| anyhow::anyhow!("Missing normalization_stats in manifest"))?;

        if let Some(ref expected_sha) = reference_stats_sha256 {
            if &stats_sha != expected_sha {
                anyhow::bail!(
                    "Model '{}' uses different normalization_stats than model 1; cannot ensemble",
                    manifest.experiment_id
                );
            }
        } else {
            reference_stats_sha256 = Some(stats_sha);
            reference_test_path = Some(test_path);
            reference_stats_path = Some(stats_path);
        }

        let arch = ModelArchitecture::from_str(&manifest.model_architecture)?;
        let model = PhysicsModel::load(arch, &verified_model, &device)
            .with_context(|| format!("Failed to load ensemble member {}", idx + 1))?;
        println!(
            "  [{}] {} ({}) — {}",
            idx + 1,
            manifest.experiment_id,
            manifest.model_architecture,
            verified_model.display()
        );
        loaded_models.push(model);
    }

    let ensemble = PhysicsModel::ensemble(loaded_models)?;
    let test_path = reference_test_path.unwrap();
    let stats_path = reference_stats_path.unwrap();

    println!("\nLoading sequential data for rollout...");
    let (initial_states, ground_truth_trajs, windows) =
        load_rollout_windows_with_stride(&test_path, &device, num_steps, stride)
            .context("Failed to load rollout data")?;
    println!("  Windows found: {}\n", windows.len());

    let normalization_stats = dataset::NormalizationStats::load_json(&stats_path)
        .context("Failed to load normalization statistics")?;
    let scales = RolloutScales::from_normalization_stats(&normalization_stats)?;
    let initial_for_compliance = initial_states.clone();

    let (predicted_trajectory, metrics) = if hybrid {
        autoregressive_rollout_generic_hybrid(
            &ensemble,
            initial_states,
            ground_truth_trajs,
            num_steps,
            scales,
            0.0,
        )?
    } else {
        autoregressive_rollout_generic(
            &ensemble,
            initial_states,
            ground_truth_trajs,
            num_steps,
            scales,
        )?
    };

    let compliance =
        evaluate_physics_compliance(initial_for_compliance, predicted_trajectory, scales, 0.0)?;
    let summary = DistributionSummary::from_values(&metrics.final_position_rmse_per_window)?;

    println!("Ensemble Rollout Metrics ({} steps):", num_steps);
    println!("  Samples:             {}", metrics.num_samples);
    println!("  Final Position RMSE: {:.6} m", metrics.final_position_rmse);
    println!(
        "  Final Velocity RMSE: {:.6} m/s",
        metrics.final_velocity_rmse
    );
    println!(
        "  Window Pos RMSE Mean / Median: {:.6} / {:.6} m",
        summary.mean, summary.median
    );
    println!(
        "  Window Pos RMSE P90 / P95 / Max: {:.6} / {:.6} / {:.6} m",
        summary.p90, summary.p95, summary.max
    );
    println!(
        "  Ground penetrations: {} / {} states (max {:.6} m)",
        compliance.penetration_count,
        compliance.evaluated_states,
        compliance.max_penetration_depth_m
    );
    println!(
        "  Mean |relative energy drift|: {:.3}%",
        compliance.mean_absolute_relative_energy_drift * 100.0
    );

    let step1 = metrics.position_rmse_per_step[0];
    let step_n = metrics.final_position_rmse;
    let drift_ratio = step_n / step1;
    println!("\n📊 Ensemble Error Accumulation:");
    println!("  1-step position RMSE:  {:.6} m", step1);
    println!("  {}-step position RMSE: {:.6} m", num_steps, step_n);
    println!("  Drift factor:          {:.2}x", drift_ratio);

    Ok(())
}

fn export_trajectory_command(
    output_json: &Path,
    num_steps: usize,
    baseline_model_path: &str,
    ensemble_model_paths: &[String],
) -> Result<()> {
    use burn::tensor::Device;
    use experiment::{run_dir_from_model, ExperimentManifest};
    use training::{
        autoregressive_rollout_generic, autoregressive_rollout_generic_hybrid,
        load_rollout_windows_with_stride, ModelArchitecture, PhysicsModel, RolloutScales,
    };

    let device = Device::default();

    let load_verified = |model_path: &str| -> Result<(PhysicsModel, ExperimentManifest, std::path::PathBuf)> {
        let requested = Path::new(model_path);
        let run_dir = run_dir_from_model(requested)?;
        let manifest = ExperimentManifest::load(&run_dir)?;
        manifest.verify_contract()?;
        let verified = manifest.verify_artifact("model", &run_dir)?;
        ensure_requested_model(requested, &verified)?;
        let arch = ModelArchitecture::from_str(&manifest.model_architecture)?;
        let model = PhysicsModel::load(arch, &verified, &device)?;
        Ok((model, manifest, run_dir))
    };

    let (baseline_model, base_manifest, base_run_dir) = load_verified(baseline_model_path)?;
    let test_path = base_manifest.verify_artifact("test_data", &base_run_dir)?;
    let stats_path = base_manifest.verify_artifact("normalization_stats", &base_run_dir)?;

    let mut members = Vec::with_capacity(ensemble_model_paths.len());
    for p in ensemble_model_paths {
        let (m, _, _) = load_verified(p)?;
        members.push(m);
    }
    let ensemble = PhysicsModel::ensemble(members)?;

    let (initial_states, ground_truth_trajs, windows) =
        load_rollout_windows_with_stride(&test_path, &device, num_steps, 30)?;

    let normalization_stats = dataset::NormalizationStats::load_json(&stats_path)?;
    let scales = RolloutScales::from_normalization_stats(&normalization_stats)?;

    let (base_traj, _) = autoregressive_rollout_generic(
        &baseline_model,
        initial_states.clone(),
        ground_truth_trajs.clone(),
        num_steps,
        scales,
    )?;
    let (ens_pure_traj, _) = autoregressive_rollout_generic(
        &ensemble,
        initial_states.clone(),
        ground_truth_trajs.clone(),
        num_steps,
        scales,
    )?;
    let (ens_hyb_traj, _) = autoregressive_rollout_generic_hybrid(
        &ensemble,
        initial_states.clone(),
        ground_truth_trajs.clone(),
        num_steps,
        scales,
        0.0,
    )?;

    let init_vec = initial_states.to_data().try_to_vec::<f32>().map_err(|e| anyhow::anyhow!("{e}"))?;
    let gt_vec = ground_truth_trajs.to_data().try_to_vec::<f32>().map_err(|e| anyhow::anyhow!("{e}"))?;
    let base_vec = base_traj.to_data().try_to_vec::<f32>().map_err(|e| anyhow::anyhow!("{e}"))?;
    let ep_vec = ens_pure_traj.to_data().try_to_vec::<f32>().map_err(|e| anyhow::anyhow!("{e}"))?;
    let eh_vec = ens_hyb_traj.to_data().try_to_vec::<f32>().map_err(|e| anyhow::anyhow!("{e}"))?;

    let denorm_pos = |slice: &[f32]| -> [f32; 3] {
        [
            slice[0] * scales.position[0] + scales.position_mean[0],
            slice[1] * scales.position[1] + scales.position_mean[1],
            slice[2] * scales.position[2] + scales.position_mean[2],
        ]
    };

    // Pick first window per unique simulation (up to 6 distinct simulations)
    let mut seen_sims = BTreeSet::new();
    let mut exported = Vec::new();
    for (w_idx, win) in windows.iter().enumerate() {
        if !seen_sims.insert(win.simulation_id.clone()) {
            continue;
        }
        let init_off = w_idx * 13;
        let p0 = denorm_pos(&init_vec[init_off..init_off + 3]);

        let mut gt_pts = vec![p0];
        let mut base_pts = vec![p0];
        let mut ep_pts = vec![p0];
        let mut eh_pts = vec![p0];

        let mut base_sq = 0.0_f64;
        let mut eh_sq = 0.0_f64;

        for s in 0..num_steps {
            let off = (w_idx * num_steps + s) * 13;
            let gp = denorm_pos(&gt_vec[off..off + 3]);
            let bp = denorm_pos(&base_vec[off..off + 3]);
            let pp = denorm_pos(&ep_vec[off..off + 3]);
            let hp = denorm_pos(&eh_vec[off..off + 3]);

            for ax in 0..3 {
                base_sq += ((bp[ax] - gp[ax]) as f64).powi(2);
                eh_sq += ((hp[ax] - gp[ax]) as f64).powi(2);
            }
            gt_pts.push(gp);
            base_pts.push(bp);
            ep_pts.push(pp);
            eh_pts.push(hp);
        }

        let denom = (num_steps * 3) as f64;
        exported.push(serde_json::json!({
            "simulation_id": win.simulation_id,
            "object_id": win.object_id,
            "start_frame": win.start_frame,
            "end_frame": win.end_frame,
            "steps": num_steps,
            "baseline_rmse_m": (base_sq / denom).sqrt(),
            "ensemble_hybrid_rmse_m": (eh_sq / denom).sqrt(),
            "ground_truth": gt_pts,
            "stage7_3_baseline": base_pts,
            "stage8_ensemble_pure": ep_pts,
            "stage8_ensemble_hybrid": eh_pts,
        }));

        if exported.len() >= 6 {
            break;
        }
    }

    let payload = serde_json::json!({
        "source": "real_test_parquet",
        "steps": num_steps,
        "baseline_model": base_manifest.experiment_id,
        "trajectories": exported,
    });
    if let Some(parent) = output_json.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(output_json, serde_json::to_string_pretty(&payload)?)?;
    println!(
        "✅ Exported {} real test trajectories ({} steps) to {}",
        exported.len(),
        num_steps,
        output_json.display()
    );
    Ok(())
}

fn ensure_requested_model(requested: &Path, verified: &Path) -> Result<()> {
    let requested = std::fs::canonicalize(requested)
        .with_context(|| format!("Model file not found: {}", requested.display()))?;
    let verified = std::fs::canonicalize(verified)?;
    if requested != verified {
        anyhow::bail!(
            "Requested model is not the model recorded by this experiment manifest: {}",
            requested.display()
        );
    }
    Ok(())
}
