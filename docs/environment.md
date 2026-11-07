# Geliştirme Ortamı

## Sistem Bilgileri

**Geliştirici:** Kenan AY  
**Tarih:** 7 Kasım 2026  
**Platform:** macOS (Darwin)  
**Mimari:** arm64 (Apple Silicon M2)  
**Disk:** KENANAY (/Volumes/KENANAY) - 877 GB boş alan

## Kurulu Yazılımlar

### Temel Araçlar
- **Python:** 3.11.5
- **Rust:** 1.92.0 (ded5c06cf 2025-12-08)
- **Cargo:** 1.92.0 (344c4567c 2025-10-21)
- **Blender:** 5.2.2 LTS (build d13f752e3b9c, 2026-09-15)
- **Xcode Command Line Tools:** 2409

### Rust Crate Versiyonları (Cargo.lock'tan)
```toml
serde = "1.0.229"
serde_json = "1.0.154"
anyhow = "1.0.104"
tempfile = "3.27.0"
```

## Çevre Değişkenleri

```bash
export DATA_ROOT=/Volumes/KENANAY/physics-ai-data
export ARTIFACT_ROOT=$DATA_ROOT/models
```

Bu değişkenleri kalıcı hale getirmek için `~/.zshrc` dosyasına ekleyin.

## Veri Yapısı

```
/Volumes/KENANAY/physics-ai-data/
├── raw/              # Ham simülasyon verileri (JSONL)
├── intermediate/     # İşleme aşamasındaki veriler
├── processed/        # İşlenmiş Parquet veri setleri
├── models/           # Eğitilmiş model artefaktları
├── runs/             # Deney çalıştırma logları ve manifestleri
├── reports/          # Değerlendirme raporları
└── cache/            # Geçici önbellek dosyaları
```

## Proje Yapısı

```
/Volumes/KENANAY/Blender-Rust-AI/
├── Cargo.toml        # Workspace tanımı
├── Cargo.lock        # Bağımlılık kilidi
├── crates/           # Rust kütüphaneleri
│   ├── schema/       # Veri şema tanımları
│   ├── ingest/       # JSONL okuma ve parse
│   └── validation/   # Veri doğrulama
├── apps/
│   └── cli/          # Komut satırı uygulaması
├── blender/          # Blender Python scriptleri
│   └── generate_smoke.py
├── configs/          # Konfigürasyon dosyaları
├── docs/             # Dokümantasyon
└── tests/            # Test dosyaları
```

## İlk Smoke Test Sonuçları

**Tarih:** 7 Kasım 2026  
**Toplam Kayıt:** 1200 (10 simülasyon × 120 frame)  
**Dosya Boyutu:** 413.04 KB  
**Doğrulama:** ✅ Tüm kayıtlar geçerli

### Test Parametreleri
- **Frame Rate:** 60 FPS
- **Zaman Adımı (dt):** 0.0166667 s
- **Toplam Süre:** 1.983 s
- **Yerçekimi:** [0, 0, -9.81] m/s²
- **Kütle:** 1.0 kg
- **Kaynak:** analytic

## Sonraki Adımlar

1. ✅ Temel araçlar kuruldu
2. ✅ Cargo workspace oluşturuldu
3. ✅ Schema, ingest, validation crate'leri tamamlandı
4. ✅ CLI uygulaması çalışıyor
5. ✅ Blender smoke test başarılı
6. ⏳ Polars/Parquet entegrasyonu (Aşama 3)
7. ⏳ Burn model eğitimi (Aşama 4)
8. ⏳ Değerlendirme ve görselleştirme (Aşama 5-7)

## Not

Bu belge her önemli değişiklikte güncellenmelidir. Yazılım sürümleri ve bağımlılıklar değiştiğinde ADR (Architecture Decision Record) oluşturulmalıdır.
