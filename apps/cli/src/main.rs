use anyhow::{Context, Result};
use ingest::{calculate_stats, JsonlReader};
use std::env;
use std::path::Path;
use validation::validate_all;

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
            prepare::prepare_smoke_data()
        }
        "smoke-test" => {
            smoke_test_command()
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
                eprintln!("Kullanım: {} rollout <model_path> <steps>", args[0]);
                eprintln!("Örnek: {} rollout output/smoke_test/best_model.bin 30", args[0]);
                std::process::exit(1);
            }
            let steps: usize = args[3].parse().unwrap_or_else(|_| {
                eprintln!("Hata: Geçersiz adım sayısı: {}", args[3]);
                std::process::exit(1);
            });
            rollout_command(&args[2], steps)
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
    println!("  prepare                   Smoke test verilerini hazırlar (JSONL → Parquet)");
    println!("  smoke-test                ML modelini smoke test ile eğitir");
    println!("  evaluate <model_path>     Eğitilmiş modeli test setinde değerlendirir");
    println!("  rollout <model_path> <steps>  Multi-step rollout evaluation (10/30/60)");
    println!("  help                      Bu yardım mesajını gösterir");
    println!();
    println!("ÖRNEKLER:");
    println!("  physics-ai-cli validate /Volumes/KENANAY/physics-ai-data/raw/smoke.jsonl");
    println!("  physics-ai-cli stats /Volumes/KENANAY/physics-ai-data/raw/smoke.jsonl");
    println!("  physics-ai-cli prepare");
    println!("  physics-ai-cli smoke-test");
}

fn validate_command(path: &str) -> Result<()> {
    println!("📂 Dosya okunuyor: {}", path);
    
    let path = Path::new(path);
    if !path.exists() {
        anyhow::bail!("Dosya bulunamadı: {}", path.display());
    }
    
    // Dosyayı oku
    let reader = JsonlReader::new(path);
    let records = reader
        .read_all()
        .context("JSONL dosyası okunamadı")?;
    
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
    let records = reader
        .read_all()
        .context("JSONL dosyası okunamadı")?;
    
    // İstatistikleri hesapla
    let stats = calculate_stats(&records);
    
    println!("\n=== İstatistikler ===");
    println!("Toplam kayıt sayısı:       {}", stats.total_records);
    println!("Benzersiz simülasyon:      {}", stats.unique_simulations);
    println!("Benzersiz nesne:           {}", stats.unique_objects);
    println!("Maksimum frame:            {}", stats.max_frame);
    println!("Zaman aralığı:             {:.6}s - {:.6}s", stats.time_range.0, stats.time_range.1);
    println!("Toplam simülasyon süresi:  {:.6}s", stats.time_range.1 - stats.time_range.0);
    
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

fn smoke_test_command() -> Result<()> {
    use training::{run_smoke_test, TrainingConfig};
    use burn::tensor::Device;
    use std::fs;
    
    println!("🔥 Starting ML Smoke Test\n");
    
    let train_path = "output/smoke_test/train_features.parquet";
    let val_path = "output/smoke_test/val_features.parquet";
    let model_path = "output/smoke_test/best_model.bin";
    
    if !Path::new(train_path).exists() {
        anyhow::bail!("Training data not found: {}\n\nRun 'prepare' command first.", train_path);
    }
    if !Path::new(val_path).exists() {
        anyhow::bail!("Validation data not found: {}\n\nRun 'prepare' command first.", val_path);
    }
    
    // Create output directory
    fs::create_dir_all("output/smoke_test")
        .context("Failed to create output directory")?;
    
    // Use CPU with autodiff enabled
    let device = Device::default().autodiff();
    let config = TrainingConfig::smoke_test();
    
    let history = run_smoke_test(
        train_path,
        val_path,
        device,
        config,
        Some(model_path)
    ).context("Smoke test failed")?;
    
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
    println!("   cargo run --bin physics-ai-cli evaluate {}", model_path);
    
    Ok(())
}

fn evaluate_command(model_path: &str) -> Result<()> {
    use training::{
        evaluate_model, load_tensors_from_parquet,
        save_metrics_to_csv, PhysicsTrainer, TrainingConfig,
    };
    use burn::tensor::Device;
    
    println!("📊 Model Evaluation\n");
    
    // Check if model file exists
    if !Path::new(model_path).exists() {
        anyhow::bail!("Model file not found: {}", model_path);
    }
    
    // Check if test data exists
    let test_path = "output/smoke_test/test_features.parquet";
    if !Path::new(test_path).exists() {
        anyhow::bail!("Test data not found: {}\n\nRun 'prepare' command first.", test_path);
    }
    
    println!("Loading model from: {}", model_path);
    
    // Initialize trainer and load model
    let device = Device::default();
    let config = TrainingConfig::smoke_test();
    let mut trainer = PhysicsTrainer::new(config, device.clone());
    
    trainer.load_model(model_path)
        .context("Failed to load model")?;
    
    println!("✅ Model loaded successfully\n");
    
    // Evaluate on all splits
    println!("=== Evaluating on All Splits ===\n");
    
    let splits = vec![
        ("train", "output/smoke_test/train_features.parquet"),
        ("val", "output/smoke_test/val_features.parquet"),
        ("test", test_path),
    ];
    
    for (split_name, split_path) in splits {
        println!("--- {} Set ---", split_name.to_uppercase());
        
        // Load data
        let (features, targets) = load_tensors_from_parquet(split_path, &device)
            .with_context(|| format!("Failed to load {} data", split_name))?;
        
        // Compute metrics
        let metrics = evaluate_model(&trainer, features, targets);
        println!("{}", metrics);
        
        // Save metrics to CSV
        let metrics_path = format!("output/smoke_test/{}_metrics.csv", split_name);
        save_metrics_to_csv(&metrics, split_name, &metrics_path)
            .context("Failed to save metrics")?;
        
        println!("💾 Metrics saved to: {}\n", metrics_path);
    }
    
    println!("✅ Evaluation complete!");
    
    Ok(())
}

fn rollout_command(model_path: &str, num_steps: usize) -> Result<()> {
    use training::{
        autoregressive_rollout, load_rollout_data, save_rollout_metrics_to_csv,
        PhysicsTrainer, TrainingConfig,
    };
    use burn::tensor::Device;
    use std::fs;
    
    println!("🔄 Multi-Step Rollout Evaluation\n");
    println!("Rollout length: {} steps", num_steps);
    
    // Check if model file exists
    if !Path::new(model_path).exists() {
        anyhow::bail!("Model file not found: {}", model_path);
    }
    
    // Check if test data exists
    let test_path = "output/smoke_test/test_features.parquet";
    if !Path::new(test_path).exists() {
        anyhow::bail!("Test data not found: {}\n\nRun 'prepare' command first.", test_path);
    }
    
    println!("Loading model from: {}", model_path);
    
    // Initialize trainer and load model
    let device = Device::default();
    let config = TrainingConfig::smoke_test();
    let mut trainer = PhysicsTrainer::new(config, device.clone());
    
    trainer.load_model(model_path)
        .context("Failed to load model")?;
    
    println!("✅ Model loaded successfully\n");
    
    // Load rollout data
    println!("Loading sequential data for rollout...");
    let (initial_states, ground_truth_trajs, actual_lengths) = 
        load_rollout_data(test_path, &device, num_steps)
            .context("Failed to load rollout data")?;
    
    let num_sequences = actual_lengths.len();
    println!("  Sequences found: {}", num_sequences);
    println!("  Rollout length: {} steps\n", num_steps);
    
    // Run rollout
    println!("Running autoregressive rollout...");
    let (_predicted_traj, metrics) = autoregressive_rollout(
        &trainer,
        initial_states,
        ground_truth_trajs,
        num_steps,
    ).context("Rollout failed")?;
    
    println!("\n{}", metrics);
    
    // Save metrics
    let metrics_path = format!("output/smoke_test/rollout_{}_steps.csv", num_steps);
    fs::create_dir_all("output/smoke_test")
        .context("Failed to create output directory")?;
    
    save_rollout_metrics_to_csv(&metrics, num_steps, &metrics_path)
        .context("Failed to save metrics")?;
    
    println!("\n💾 Rollout metrics saved to: {}", metrics_path);
    
    // Compare with 1-step baseline
    if metrics.position_rmse_per_step.len() > 0 {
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
