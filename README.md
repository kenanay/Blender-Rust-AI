# Blender-Rust-AI Research Framework V1.3

Blender simülasyonları ile fizik tabanlı yapay zeka araştırma çerçevesi. Mac mini M2 üzerinde geliştirme için optimize edilmiş, ancak taşınabilir mimari.

## 🎯 Amaç

Blender fizik simülasyonlarından veri üret → Rust ile doğrula ve işle → Makine öğrenmesi modelleri eğit → Tahminleri analiz et ve görselleştir.

## 📋 Özellikler

- ✅ **Blender Entegrasyonu**: Python scriptleri ile otomatik simülasyon üretimi
- ✅ **Rust Veri İşleme**: Tip güvenli, performanslı veri doğrulama ve işleme
- ✅ **Serde JSONL**: Esnek ve insan okunabilir veri formatı
- ⏳ **Polars/Parquet**: Yüksek performanslı veri analizi (Aşama 3)
- ⏳ **Burn ML**: Rust tabanlı derin öğrenme (Aşama 4)
- ⏳ **Fiziksel Doğrulama**: Enerji/momentum korunumu kontrolleri

## 🚀 Hızlı Başlangıç

### Gereksinimler

- macOS (Apple Silicon veya Intel)
- Rust 1.92+
- Python 3.11+
- Blender 5.2+
- Harici SSD (önerilen)

### Kurulum

1. **Repoyu klonla:**
```bash
cd /Volumes/KENANAY  # veya tercih ettiğin dizin
git clone <repo-url> Blender-Rust-AI
cd Blender-Rust-AI
```

2. **Çevre değişkenlerini ayarla:**
```bash
export DATA_ROOT=/Volumes/KENANAY/physics-ai-data
export ARTIFACT_ROOT=$DATA_ROOT/models
```

Kalıcı hale getirmek için `~/.zshrc` dosyasına ekle.

3. **Veri klasörlerini oluştur:**
```bash
mkdir -p $DATA_ROOT/{raw,intermediate,processed,models,runs,reports,cache}
```

4. **Bağımlılıkları kur:**
```bash
cargo build --workspace
```

5. **Testleri çalıştır:**
```bash
cargo test --workspace
```

### İlk Smoke Test

Tüm sistemi uçtan uca test et:

```bash
./scripts/smoke_test.sh
```

Bu script:
1. Rust testlerini çalıştırır
2. Blender ile 10 analitik simülasyon üretir (1200 kayıt)
3. JSONL verilerini doğrular
4. Temel istatistikleri hesaplar

Beklenen çıktı: ✅ Tüm adımlar başarılı

## 📂 Proje Yapısı

```
Blender-Rust-AI/
├── Cargo.toml              # Workspace tanımı
├── crates/
│   ├── schema/             # Veri şema ve tipler (SimulationRecord)
│   ├── ingest/             # JSONL okuma, parse (JsonlReader)
│   └── validation/         # Fiziksel doğrulama (validate_all)
├── apps/
│   └── cli/                # Komut satırı uygulaması
├── blender/
│   └── generate_smoke.py   # Analitik simülasyon üretici
├── configs/                # Ortam konfigürasyonları
├── docs/                   # Dokümantasyon
│   ├── environment.md      # Ortam bilgileri
│   ├── mathematics/        # Matematiksel formüller
│   ├── algorithms/         # Algoritma detayları
│   └── adr/                # Mimari kararlar
├── tests/fixtures/         # Test verileri
└── scripts/
    └── smoke_test.sh       # Uçtan uca test
```

## 🔧 Kullanım

### CLI Komutları

**Veri doğrulama:**
```bash
cargo run --bin physics-ai-cli -- validate <jsonl_dosyası>
```

**İstatistikler:**
```bash
cargo run --bin physics-ai-cli -- stats <jsonl_dosyası>
```

### Blender Simülasyon Üretimi

```bash
export DATA_ROOT=/Volumes/KENANAY/physics-ai-data
/Applications/Blender.app/Contents/MacOS/Blender \
    --background \
    --python blender/generate_smoke.py
```

## 📊 Veri Şeması (V1.3)

Her JSONL satırı tek nesnenin tek zaman adımını temsil eder:

```json
{
  "schema_version": "1.3.0",
  "simulation_id": "sim-0001",
  "object_id": "ball-1",
  "frame": 0,
  "time_s": 0.0,
  "dt_s": 0.016666667,
  "position_m": [0.0, 0.0, 2.0],
  "velocity_m_s": [0.2, 0.0, 0.0],
  "gravity_m_s2": [0.0, 0.0, -9.81],
  "mass_kg": 1.0,
  "friction": 0.0,
  "restitution": 0.8,
  "coordinate_system": "Z_UP",
  "source": "analytic"
}
```

### Doğrulama Kuralları

- ✅ Şema versiyonu desteklenmeli (1.3.0)
- ✅ Kimlikler boş olmamalı
- ✅ `dt_s > 0`, `mass_kg > 0`
- ✅ `0 <= restitution <= 1`
- ✅ `friction >= 0`
- ✅ Tüm sayılar sonlu (NaN/Infinity yok)
- ✅ Zaman geriye gitmemeli
- ✅ Frame'ler ardışık olmalı

## 🧪 Test

```bash
# Tüm testler
cargo test --workspace

# Spesifik modül
cargo test -p schema
cargo test -p ingest
cargo test -p validation

# Verbose çıktı
cargo test -- --nocapture
```

## 📈 Aşamalar

- [x] **Aşama 0**: Sistem kontrolü ve kurulum
- [x] **Aşama 1**: Cargo workspace + schema/ingest/validation
- [x] **Aşama 2**: Blender 10 analitik simülasyon (1200 JSONL)
- [ ] **Aşama 3**: Polars/Parquet, veri bölme ve normalizasyon
- [ ] **Aşama 4**: Burn CPU ile küçük MLP eğitimi
- [ ] **Aşama 5**: Analitik ve Blender solver referansı, rollout
- [ ] **Aşama 6**: CPU/Metal karşılaştırması, performans ölçümü
- [ ] **Aşama 7**: Blender görselleştirme, rapor/manifest
- [ ] **Aşama 8**: Genişletmeler (renk, şekil, görüntü, çoklu nesne)

## 📝 Dokümantasyon

- **[environment.md](docs/environment.md)**: Kurulu yazılımlar ve sürümler
- **[Kurulum Rehberi](Blender_Rust_AI_V1_3_Kurulum_ve_Gelistirme_Rehberi.md)**: Detaylı kurulum ve mimari
- **docs/mathematics/**: Matematiksel formüller ve algoritmalar
- **docs/adr/**: Architecture Decision Records

## 🤝 Katkıda Bulunma

1. Değişiklik öncesi ilgili testleri çalıştır
2. Yeni özellikler için testler ekle
3. Mimari kararlar için ADR oluştur
4. `cargo fmt` ve `cargo clippy` çalıştır

## 👨‍💻 Geliştirici

**Kenan AY**  
Blender-Rust-AI Research Framework

## 👨‍💻 Geliştirici

**Kenan AY**  
Proje Sahibi ve Baş Geliştirici

## 📄 Lisans

MIT

## 🔗 İlgili Projekte Linkler

- [Blender Python API](https://docs.blender.org/api/current/)
- [Rust Serde](https://serde.rs/)
- [Polars](https://pola.rs/)
- [Burn](https://burn.dev/)

---

**Not:** Bu proje araştırma amaçlıdır. Üretim kullanımı için ek güvenlik ve doğrulama kontrolleri gerekebilir.

**Son Güncelleme:** 7 Kasım 2026  
**Versiyon:** 1.3.0
