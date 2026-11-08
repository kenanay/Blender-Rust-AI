# Proje Durum Raporu

**Proje:** Blender-Rust-AI Research Framework  
**Geliştirici:** Kenan AY  
**Tarih:** 8 Kasım 2026  
**Versiyon:** 1.3.2  
**Aşama:** 4/8 TAMAMLANDI ✅

## 📊 Genel Durum

**Stage 4 (Burn ML Training & Evaluation) BAŞARIYLA TAMAMLANDI**

| Bileşen | Durum | Test | Notlar |
|---------|-------|------|--------|
| Sistem Kurulumu | ✅ | - | macOS M2, Rust 1.99.1, Blender 5.2.2 |
| SSD Veri Yapısı | ✅ | - | ExFAT format, CARGO_TARGET_DIR düzeltmesi |
| Cargo Workspace | ✅ | ✅ | 53 test geçti |
| Schema Crate | ✅ | ✅ | 8 test |
| Ingest Crate | ✅ | ✅ | 3 test |
| Validation Crate | ✅ | ✅ | 8 test |
| Dataset Crate | ✅ | ✅ | 24 test |
| **Model Crate** | ✅ | ✅ | **4 test** ← YENİ! |
| **Training Crate** | ✅ | ✅ | **8 test** ← YENİ! |
| CLI Uygulaması | ✅ | ✅ | validate, stats, prepare, smoke-test, evaluate, rollout |
| Blender Script | ✅ | ✅ | Run ID + manifest sistemi |
| Smoke Test | ✅ | ✅ | Uçtan uca başarılı |
| **ML Pipeline** | ✅ | ✅ | **Training + Evaluation + Rollout** ← YENİ! |

## 🧪 Test Durumu

**TOPLAM: 53 TEST PASSED, 2 IGNORED**

| Modül | Test Sayısı | Durum | Notlar |
|-------|------------|--------|---------|
| schema | 8 | ✅ Hepsi geçti | - |
| ingest | 3 | ✅ Hepsi geçti | - |
| validation | 8 | ✅ Hepsi geçti | - |
| dataset | 24 | ✅ Hepsi geçti | - |
| **model** | 4 | ✅ Hepsi geçti | PhysicsMLP (13→64→64→6) ← YENİ! |
| **training** | 8 | ⚠️ 6 passed, 2 ignored | Trainer, smoke test, evaluation, rollout ← YENİ! |

**Ignored Testler:**
1. `data_loader::test_load_from_actual_parquet` - Gerçek veri dosyası gerektirir
2. `smoke_test::test_smoke_test_run` - Gerçek veri dosyası gerektirir

## 🔧 Sistem Bilgileri

- **İşletim Sistemi:** macOS (Apple Silicon M2)
- **Rust:** 1.99.1 (1.92.0'dan upgrade edildi)
- **Blender:** 5.2.2 LTS
- **Python:** 3.11.5
- **Polars:** 0.55.2
- **Burn:** 0.22.1 (burn-ndarray, burn-autodiff, burn-store) ← YENİ!
- **SSD:** ExFAT format (/Volumes/KENANAY)
- **CARGO_TARGET_DIR:** `$HOME/Library/Caches/Blender-Rust-AI/target`

## ✅ Tamamlanan Aşamalar

### Stage 0: Sistem Kontrolü ✅
- macOS arm64, Rust, Blender, Python kurulu
- SSD bağlı ve veri dizinleri oluşturuldu

### Stage 1: Cargo Workspace ✅
- 4 crate oluşturuldu (schema, ingest, validation, dataset)
- 1 binary (apps/cli)
- 17+22=39 test yazıldı

### Stage 2: Blender Smoke Test ✅
- 10 simülasyon × 120 frame = 1200 kayıt
- Run ID sistemi, manifest dosyaları
- Analitik serbest düşüş simülasyonu

### Stage 2.1: İki Audit Düzeltmeleri ✅
- Validation report düzeltildi
- Multi-object grouping ((sim_id, obj_id) tuple)
- Run ID benzersizliği (timestamp + PID)
- Shell safety (set -uo pipefail)
- Model architecture: 13 inputs (ADR-0003)

### Stage 3: Polars/Parquet Pipeline ✅
**Modüller:**
- `convert.rs` - JSONL → DataFrame → Parquet
- `split.rs` - Simulation-based split (70/20/10)
- `features.rs` - Feature extraction (13 input, 6 target)
- `normalize.rs` - Normalizasyon (train stats only)

**Özellikler:**
- ✅ JSONL'den 1200 kayıt okuma
- ✅ 20-column DataFrame'e dönüşüm
- ✅ Parquet yazma (Snappy compression)
- ✅ Simulation-based split (data leakage önleme)
- ✅ 13 input feature extraction
- ✅ 6 target (residual: Δx, Δv) hesaplama
- ✅ Train istatistikleriyle normalizasyon
- ✅ Group-aware shifting (Stage 3.1 fix)

**Veri Akışı:**
```
1200 raw records (10 sims × 120 frames)
  ↓ convert
20-column DataFrame
  ↓ feature extraction (group-aware shift)
1190 transitions
  ↓ split (70/20/10, deterministic)
Train: 833, Val: 238, Test: 119
```

### Stage 4: Burn ML Training & Evaluation ✅ (YENİ!)

#### Stage 4.1: Framework Integration ✅
- **Burn 0.22** deep learning framework
- **PhysicsMLP**: 13→64→64→6 architecture
- **5,446 parameters** (Linear + ReLU layers)
- **CPU backend** (ndarray) with autodiff
- **No backend generic** (Burn 0.22 API)

#### Stage 4.2: Smoke Test Training ✅
- **200 epochs** training on 10 simulations
- **Loss improvement**: 0.009616 → 0.007015 (27.0%)
- **Best val loss**: 0.006818 (epoch 190)
- **AdamW optimizer** (lr=0.001, weight_decay=1e-4)
- **Early stopping** (patience=10)
- **Batch size**: 32

#### Stage 4.3: Model Evaluation ✅
- **Train/Val/Test** metrics computation
- **Physics metrics**: Position/Velocity RMSE separate
- **Model persistence**: Burnpack format (.bpk)
- **CSV export** for analysis
- **Test Results**:
  - Train RMSE: 0.0817 (8.2 cm position, 8.2 cm/s velocity)
  - Val RMSE: 0.0824 (8.2 cm, 8.3 cm/s)
  - **Test RMSE: 0.0835** (8.4 cm, 8.3 cm/s)
  - **Generalization gap: 2.2%** (excellent!)

#### Stage 4.4: Multi-Step Rollout ✅
- **Autoregressive prediction**: Model uses own predictions
- **10/30/60 step** rollouts tested
- **Error accumulation** measured per timestep
- **Rollout Results**:
  - **1-step**: 0.097m RMSE (baseline)
  - **10-step**: 0.704m RMSE (7.23x drift) ⚠️
  - **30-step**: 1.717m RMSE (17.64x drift) ❌
  - **60-step**: 4.859m RMSE (49.94x drift) ❌

**Key Finding**: Model excellent for 1-step but drifts significantly in long rollouts

## 📐 Model Architecture (ADR-0003)

### Input Features (13)
```
pos_x, pos_y, pos_z          # 3D position
vel_x, vel_y, vel_z          # 3D velocity
grav_x, grav_y, grav_z       # 3D gravity VECTOR (not scalar!)
mass_kg                       # Mass
friction                      # Friction coefficient
restitution                   # Restitution coefficient (0-1)
dt_s                          # Time step
```

**Önemli:** Yerçekimi 3D vektör! Tek skaler büyüklük değil.

### Target Features (6)
```
delta_x, delta_y, delta_z           # Position change (residual)
delta_vx, delta_vy, delta_vz        # Velocity change (residual)
```

Model **residual** tahmin ediyor (delta, not absolute state).

## 🚨 Polars 0.55 API Değişiklikleri

Stage 3 geliştirme sırasında major API changes tespit edildi:

1. **Column → Series dönüşümü gerekli**
   ```rust
   col.as_materialized_series().mean()
   ```

2. **DataFrame::new() signature değişti**
   ```rust
   DataFrame::new(height, vec_of_columns)  // height eklendi
   ```

3. **String iteration manuel**
   ```rust
   for idx in 0..str_chunked.len() {
       if let Some(val) = str_chunked.get(idx) { ... }
   }
   ```

4. **with_name() PlSmallStr gerektirir**
   ```rust
   series.with_name("name".into())
   ```

Detaylar: `docs/STAGE_3_COMPLETION.md`

## 📁 Proje Yapısı

```
/Volumes/KENANAY/Blender-Rust-AI/
├── Cargo.toml (workspace)
├── crates/
│   ├── schema/      (8 tests ✅)
│   ├── ingest/      (3 tests ✅)
│   ├── validation/  (8 tests ✅)
│   ├── dataset/     (24 tests ✅)
│   ├── model/       (4 tests ✅)   ← YENİ!
│   └── training/    (8 tests, 6✅ 2⚠️)  ← YENİ!
├── apps/cli/
├── blender/
│   └── generate_smoke.py
├── scripts/
│   └── smoke_test.sh
├── output/
│   └── smoke_test/  ← YENİ! (train/val/test parquet, model, metrics)
└── docs/
    ├── STAGE_3_COMPLETION.md
    ├── STAGE_4_1_COMPLETION.md  ← YENİ!
    ├── STAGE_4_3_COMPLETION.md  ← YENİ!
    ├── STAGE_4_4_COMPLETION.md  ← YENİ!
    ├── MODEL_ARCHITECTURE.md
    ├── adr/
    │   ├── 0001-*.md
    │   ├── 0002-*.md
    │   └── 0003-*.md
    └── mathematics/
```

## ⏭️ Sonraki: Stage 5 - Model Optimization

**Hedef:** Architecture tuning, Metal backend, larger dataset

**Yapılacaklar:**
- [ ] Hyperparameter search (learning rate, batch size, architecture)
- [ ] Learning rate scheduling
- [ ] Longer training (500-1000 epochs)
- [ ] Metal backend for GPU acceleration
- [ ] Larger dataset (100+ simulations)
- [ ] Multi-step training (curriculum learning)
- [ ] Physics-informed loss functions

**Beklenen Süre:** 3-5 gün

## 📊 Metrikler

### Kod İstatistikleri
- **Rust LOC:** ~6000 (testler dahil)
- **Python LOC:** ~200
- **Shell LOC:** ~70
- **Dokümantasyon:** ~3000 satır

### Performans
- **cargo test:** ~0.5 saniye (53 test)
- **Blender generate:** ~3 saniye (1200 kayıt)
- **CLI validate:** <1 saniye (1200 kayıt)
- **ML Training:** ~15 saniye (200 epochs, 833 samples)
- **Rollout 60-step:** ~3 saniye (1 sequence)

## 🔒 Bilinen Sınırlamalar

1. **Multi-step error accumulation:** 
   - Model drifts significantly after 10+ steps
   - 60-step: 50x error accumulation
   - **Çözüm:** Multi-step training, physics constraints

2. **Small training set:**
   - Only 10 simulations (833 samples)
   - May not generalize to diverse scenarios
   - **Çözüm:** Generate 100+ simulations

3. **CPU-only training:**
   - Slow for large models/datasets
   - **Çözüm:** Metal backend integration

4. **No physics constraints:**
   - Model can violate energy conservation
   - **Çözüm:** Physics-informed loss functions

## 🎯 Kontrol Listesi

- [x] Stage 0: Sistem kurulumu
- [x] Stage 1: Cargo workspace
- [x] Stage 2: Blender smoke test
- [x] Stage 2.1: İki audit düzeltmeleri
- [x] Stage 3: Polars/Parquet pipeline
- [x] Stage 3.1: Critical data correctness fixes
- [x] Stage 4: Burn ML training
  - [x] Stage 4.1: Framework integration
  - [x] Stage 4.2: Smoke test training
  - [x] Stage 4.3: Model evaluation
  - [x] Stage 4.4: Multi-step rollout
- [ ] Stage 5: Model optimization
- [ ] Stage 6: Production deployment
- [ ] Stage 7: Visualization
- [ ] Stage 8: Extensions

---

**Proje Sağlık Durumu:** 🟢 Mükemmel  
**Risk Seviyesi:** 🟢 Düşük (Stage 4 complete, solid foundation)  
**Sonraki Milestone:** Stage 5 - Model Optimization

**Son Güncelleme:** 2026-11-08, Kenan AY

