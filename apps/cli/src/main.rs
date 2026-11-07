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
    
    println!("🔥 Starting ML Smoke Test\n");
    
    let train_path = "output/smoke_test/train_features.parquet";
    let val_path = "output/smoke_test/val_features.parquet";
    
    if !Path::new(train_path).exists() {
        anyhow::bail!("Training data not found: {}\n\nRun 'prepare' command first.", train_path);
    }
    if !Path::new(val_path).exists() {
        anyhow::bail!("Validation data not found: {}\n\nRun 'prepare' command first.", val_path);
    }
    
    // Use CPU with autodiff enabled
    let device = Device::default().autodiff();
    let config = TrainingConfig::smoke_test();
    
    let history = run_smoke_test(train_path, val_path, device, config)
        .context("Smoke test failed")?;
    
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
    
    Ok(())
}
