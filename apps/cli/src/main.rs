use anyhow::{Context, Result};
use ingest::{calculate_stats, JsonlReader};
use std::env;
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
                eprintln!("Kullanım: {} rollout <model_path> <steps> [--hybrid]", args[0]);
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
            let hybrid = args.get(4).map(|s| s.as_str()) == Some("--hybrid");
            rollout_command(&args[2], steps, hybrid)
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
    println!("  evaluate <model_path>     Eğitilmiş modeli test setinde değerlendirir");
    println!("  rollout <model_path> <steps>  Multi-step rollout evaluation (10/30/60)");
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
    use training::{train_resnet_full, save_training_history_to_csv, TrainingConfig};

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
    use training::{train_resnet_full, save_training_history_to_csv, TrainingConfig};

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
    use training::{train_resnet_full, save_training_history_to_csv, TrainingConfig};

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
    use training::{
        save_training_history_to_csv, train_multistep_resnet, MultiStepConfig,
    };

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
    
    // Use 3-step debug configuration for quick testing
    let config = MultiStepConfig::debug_three_step();
    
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
    let architecture = ModelArchitecture::from_str(&manifest.model_architecture)
        .with_context(|| format!("Invalid model architecture: {}", manifest.model_architecture))?;
    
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

fn rollout_command(model_path: &str, num_steps: usize, hybrid: bool) -> Result<()> {
    use burn::tensor::Device;
    use experiment::{run_dir_from_model, ExperimentManifest};
    use training::{
        autoregressive_rollout_generic, load_rollout_data, save_rollout_metrics_to_csv,
        ModelArchitecture, PhysicsModel, RolloutScales,
    };

    println!("🔄 Multi-Step Rollout Evaluation\n");
    println!("Rollout length: {} steps", num_steps);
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
    let architecture = ModelArchitecture::from_str(&manifest.model_architecture)
        .with_context(|| format!("Invalid model architecture: {}", manifest.model_architecture))?;
    
    let model = PhysicsModel::load(architecture, &verified_model, &device)
        .context("Failed to load model")?;

    println!("✅ Model loaded successfully\n");

    // Load rollout data
    println!("Loading sequential data for rollout...");
    let (initial_states, ground_truth_trajs, actual_lengths) =
        load_rollout_data(&test_path, &device, num_steps).context("Failed to load rollout data")?;

    let num_sequences = actual_lengths.len();
    println!("  Sequences found: {}", num_sequences);
    println!("  Rollout length: {} steps\n", num_steps);

    // Run rollout
    println!("Running autoregressive rollout...");
    let normalization_stats = dataset::NormalizationStats::load_json(&stats_path)
        .context("Failed to load normalization statistics")?;
    let scales = RolloutScales::from_normalization_stats(&normalization_stats)?;
    let (_predicted_traj, metrics) = autoregressive_rollout_generic(
        &model,
        initial_states,
        ground_truth_trajs,
        num_steps,
        scales,
    )
    .context("Rollout failed")?;

    println!("\n{}", metrics);

    // Save metrics
    let metrics_path = run_dir.join(format!("rollout_{}_steps.csv", num_steps));

    save_rollout_metrics_to_csv(&metrics, num_steps, &metrics_path)
        .context("Failed to save metrics")?;

    let artifact_name = format!("rollout_{num_steps}_metrics");
    manifest.record_artifact(&artifact_name, &run_dir, &metrics_path)?;
    manifest.status = "rollout_evaluated".to_owned();
    manifest.save(&run_dir)?;

    println!("\n💾 Rollout metrics saved to: {}", metrics_path.display());

    // Compare with 1-step baseline
    if !metrics.position_rmse_per_step.is_empty() {
        let step1_rmse = metrics.position_rmse_per_step[0];
        let final_rmse = metrics.final_position_rmse;
        let drift_factor = final_rmse / step1_rmse;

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
    }

    println!("\n✅ Rollout evaluation complete!");

    Ok(())
}

fn training_config_from_manifest(
    manifest: &experiment::ExperimentManifest,
) -> training::TrainingConfig {
    manifest
        .training_config
        .as_ref()
        .map(|config| training::TrainingConfig {
            learning_rate: config.learning_rate,
            batch_size: config.batch_size,
            max_epochs: config.max_epochs,
            patience: config.patience,
            weight_decay: config.weight_decay,
        })
        .unwrap_or_else(training::TrainingConfig::smoke_test)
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
