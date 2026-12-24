# Blender-Rust-AI Platform Dokümantasyonu

> **Sürüm:** v2.0.0 (Stage 9 PINN + Temporal GRU + 5'li Ensemble + Web Studio + Blender Add-on + GitHub Pages)  
> **Canlı Demo:** https://kenanay.github.io/Blender-Rust-AI/  
> **Teknoloji Yığını:** Rust · Burn ML (CPU + opsiyonel `--features gpu` WGPU) · Polars/Parquet · Blender (Rigid-Body Physics + Add-on) · Python · HTML5/Canvas

---

## 1. Platformun Amacı

**Blender-Rust-AI**, 3B fizik simülasyonlarının (serbest düşüş ve rijit cisim çarpışmaları) zaman içindeki yörüngelerini **makine öğrenmesi ile hızlı ve fiziksel olarak tutarlı biçimde tahmin etmek** için geliştirilmiş uçtan uca bir araştırma ve mühendislik platformudur.

### Çözdüğü Temel Problemler
1. **Simülasyon Maliyeti:** Geleneksel fizik motorları yüksek alt-adım (substep) sayısıyla doğru ancak yavaş çalışır. Eğitilmiş bir sinir ağı, tek bir ileri geçişte (<1 ms) sonraki fizik durumunu tahmin edebilir.
2. **Çok Adımlı Sapma (Rollout Drift):** Yalnızca 1 adım ileriyi tahmin etmek üzere eğitilen modeller, kendi tahminlerini tekrar girdi olarak kullandığında (otoregresif rollout) hata hızla büyür. Platform, **eksene özel fiziksel ölçeklemeli (`AxisScales`) doğrudan K=10 çok adımlı eğitim** ve **çoklu model topluluğu (Stage 8 Ensemble)** ile bu sapmayı dramatik biçimde azaltır.
3. **Fizik İhlalleri (Zemin Penetrasyonu):** Saf ML modelleri çarpışma anında cismin zeminin altına (`z < 0`) geçmesine yol açabilir. Platformun **Hibrit ML + Fizik Kısıtları** katmanı, zemin penetrasyonunu **%100 (0 ihlal)** ortadan kaldırır.
4. **Tekrarlanabilirlik ve İzlenebilirlik:** Her deney; veri SHA-256 hash'leri, normalizasyon istatistikleri, rastgele seed, hiperparametreler ve değerlendirme çıktılarıyla `manifest.json` altında kriptografik olarak doğrulanır.

---

## 2. Sistem Mimarisi ve Nasıl Çalışır?

Platform dört ana katmandan oluşur: **Veri Üretimi (Blender)**, **Veri & Eğitim Çekirdeği (Rust Crates)**, **Komut Satırı Uygulaması (`physics-ai-cli`)** ve **Görselleştirme / Kontrol Arayüzü (Web Studio & GitHub Pages)**.

```mermaid
flowchart LR
    A["Blender 5.2<br/>Rigid-Body Simülasyon"] -->|JSONL| B["ingest & validation<br/>Şema + Çarpışma Kontrolü"]
    B -->|Parquet| C["dataset (Polars)<br/>70/20/10 Split + Z-Score"]
    C -->|13 Girdi / 6 Delta| D["model & training (Burn)<br/>ResNet + K=10 AxisScales"]
    D -->|best_model.bin| E["Hibrit Rollout &<br/>Stage 8 Ensemble"]
    E --> F["physics-ai-cli<br/>(Terminal)"]
    E --> G["Web Studio (server.py)<br/>+ GitHub Pages"]
```

### Veri ve Model Sözleşmesi
- **Girdi Vektörü (13 özellik, normalize):** `pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, grav_x, grav_y, grav_z, mass_kg, friction, restitution, dt_s`
- **Hedef Vektörü (6 çıktı, fiziksel birimlerde artık/delta):** `delta_pos_x, delta_pos_y, delta_pos_z, delta_vel_x, delta_vel_y, delta_vel_z`
- **ResNet Mimarisi (`PhysicsResNet`, 76.486 parametre):** `13 → Dense(128) → ResBlock(128) × 2 → Dense(64) → Dense(6)`
- **Çok Adımlı Eğitim (`K=10` + `AxisScales`):** Model eğitim sırasında kendi tahminlerini 10 adım boyunca besler; her adımda X/Y/Z eksenlerinin kendi standart sapmasıyla fiziksel birimlere dönüştürülen ağırlıklı MSE kaybı (`weight_factor = 1.5`) hesaplanır.
- **Stage 8 Ensemble (`PhysicsModel::Ensemble`):** Farklı seed'lerle eğitilmiş birden fazla modelin (`seed=42`, `101`, `2026`) tahmin ettiği delta vektörlerinin aritmetik ortalamasını alarak varyansı ve birikimli hatayı düşürür.
- **Hibrit Fizik Katmanı (`--hybrid`):** Her rollout adımında `z < 0` kontrolü yapar; penetrasyon varsa konumu zemin düzlemine sabitler, çarpışma/sürtünme fiziğini uygular ve durumu sonraki ML adımı için yeniden normalize eder.

### Proje Dizin Yapısı
| Yol | Sorumluluk |
|---|---|
| `crates/schema` | 20 alanlı simülasyon kayıt şeması ve doğrulama kuralları |
| `crates/ingest` | JSONL okuma ve temel veri istatistikleri |
| `crates/validation` | Fizik tutarlılığı, zaman akışı, çarpışma ve penetrasyon denetimi |
| `crates/dataset` | Polars DataFrame dönüşümü, simülasyon bazlı sızıntısız 70/20/10 bölme, Z-score normalizasyon |
| `crates/model` | `PhysicsMLP` ve `PhysicsResNet` sinir ağı tanımları (Burn) |
| `crates/training` | Tek/çok adımlı eğitim, `AxisScales` kaybı, `PhysicsModel::Ensemble`, rollout ve hibrit fizik kısıtları |
| `apps/cli` | `physics-ai-cli` ana komut satırı uygulaması |
| `apps/web` | `Blender-Rust-AI Studio` (Python stdlib yerel sunucu + statik/dinamik HTML5 arayüzü) |
| `blender/` | Headless veri üretim script'leri (`generate_smoke.py`, `generate_collision.py`) ve etkileşimli demo sahnesi (`open_demo_scene.py`) |
| `scripts/` | Smoke test (`smoke_test.sh`) ve GitHub Pages statik veri aktarıcısı (`export_pages_data.py`) |
| `output/runs/` | Eğitilmiş modeller (`.bin`, Git LFS), manifestler ve rollout metrik CSV'leri |

---

## 3. Güncel Performans Özeti

Aynı çarpışma test seti (`1090` pencere @ 10-step, `890` pencere @ 30-step) üzerinde elde edilen doğrulanmış sonuçlar:

| Metrik | Stage 7.3 (Eski K=10) | Stage 7.4 (ResNet) | Stage 8 (3'lü ResNet) | Stage 9 PINN | **Stage 9 GRU (Tek)** | **Stage 9 (5'li Ensemble)** |
|---|---:|---:|---:|---:|---:|---:|
| **10-step Pure Pos RMSE** | 0.2327 m | 0.1254 m | 0.1010 m | 0.1266 m | **0.1004 m** | — |
| **10-step Pure Penetrasyon** | 348 | 329 | 367 | 337 (max 0.52m) | **16 (-95%)** | — |
| **10-step Hybrid Pos RMSE** | 0.2094 m | 0.1096 m | **0.0796 m** | 0.1124 m | 0.0997 m | **0.0823 m (Medyan 3.69 cm)** |
| **10-step Hybrid Vel RMSE** | 1.3728 m/s | 0.7925 m/s | 1.1388 m/s | 0.7242 m/s | **0.3255 m/s** | 0.7899 m/s |
| **10-step Hybrid Penetrasyon** | 0 | 0 | **0** | **0** | **0** | **0** |
| **30-step Pure Pos RMSE** | 0.7160 m | 0.2870 m | **0.2318 m** | 0.2740 m | **0.2464 m** | **0.2269 m (Hybrid, 0 pen)** |

---

## 4. Uygulama Nasıl Kullanılır?

### 4.1 Kurulum ve Derleme
```bash
git clone https://github.com/kenanay/Blender-Rust-AI.git
cd Blender-Rust-AI
git lfs pull

# exFAT disklerde CARGO_INCREMENTAL=0 kullanılması önerilir
CARGO_INCREMENTAL=0 cargo test --workspace
CARGO_INCREMENTAL=0 cargo build --release --bin physics-ai-cli
```

### 4.2 Web Arayüzü (Blender-Rust-AI Studio)
- **Canlı Statik Demo (Kurulumsuz):** https://kenanay.github.io/Blender-Rust-AI/
- **Lokal Canlı Mod (Gerçek Rust CLI Çalıştırır):**
  ```bash
  python3 apps/web/server.py
  # Tarayıcıda açın: http://127.0.0.1:8765
  ```
  Arayüzden tek bir model veya birden fazla model seçip (varsayılan: Stage 8 3'lü Ensemble), adım sayısını (`10/30/60`) ve `--hybrid` seçeneğini belirleyerek **"▶ Canlı Çalıştır"** butonuyla gerçek zamanlı rollout değerlendirmesi yapabilirsiniz.

### 4.3 Komut Satırı (`physics-ai-cli`)
```bash
# 1) Yeni çarpışma verisi üretme (Blender)
export DATA_ROOT="$PWD/data"
export RUN_ID="collision_$(date +%Y%m%d_%H%M%S)"
/Applications/Blender.app/Contents/MacOS/Blender --background --python-exit-code 1 \
  --python blender/generate_collision.py

# 2) Veriyi doğrulama ve eğitim/test bölünmesini hazırlama
./target/release/physics-ai-cli validate "$DATA_ROOT/raw/collision-v1/collision_${RUN_ID}.jsonl"
./target/release/physics-ai-cli prepare "$DATA_ROOT/raw/collision-v1/collision_${RUN_ID}.jsonl" "output/runs/$RUN_ID"

# 3) K=10 çok adımlı ResNet eğitimi (~2-3 dk, Apple Silicon CPU)
./target/release/physics-ai-cli train-k10 "output/runs/$RUN_ID"

# 4) Tek model değerlendirme ve rollout
./target/release/physics-ai-cli evaluate "output/runs/$RUN_ID/best_model.bin"
./target/release/physics-ai-cli rollout "output/runs/$RUN_ID/best_model.bin" 10 --hybrid
./target/release/physics-ai-cli rollout-suite "output/runs/$RUN_ID/best_model.bin" --hybrid

# 5) Stage 8 Çoklu Model Ensemble rollout
./target/release/physics-ai-cli rollout-ensemble 10 \
  output/runs/stage7-4-k10-axis-scales/best_model.bin \
  output/runs/stage8-k10-seed101/best_model.bin \
  output/runs/stage8-k10-seed2026/best_model.bin \
  --hybrid
```

### 4.4 Blender Etkileşimli Sahne
```bash
/Applications/Blender.app/Contents/MacOS/Blender --python blender/open_demo_scene.py
# Açılan Blender penceresinde Space tuşuyla simülasyonu oynatın.
```

### 4.5 GitHub Pages Güncelleme
Yeni deneyler eklendikten sonra statik web verisini güncelleyip yayınlamak için:
```bash
python3 scripts/export_pages_data.py
git add apps/web/runs.json
git commit -m "chore(pages): Update exported Studio metrics"
git push origin main
```

---

## 5. Geliştirme Alanları ve Yol Haritası

Platform sağlam bir araştırma ve demo temeline ulaştı; bir sonraki evrede en yüksek etkiyi sağlayacak geliştirme alanları şunlardır:

### A. Model ve Fizik Genellemesi
1. **Zamansal Bellekli Mimariler (GRU / LSTM / Transformer):** Mevcut `PhysicsResNet` yalnızca tek bir anlık duruma (`t`) bakar. Son `H` adımı girdi alan sekans tabanlı mimariler, çarpışma öncesi/sonrası ivme değişimlerini ve 60+ adım uzun ufuklu kararlılığı iyileştirecektir.
2. **Çoklu Cisim ve Karmaşık Geometri (GNN):** Şu an küre-zemin etkileşimi modelleniyor. Graph Neural Network (MeshGraphNets / GNS yaklaşımı) ile cisim-cisim çarpışmaları ve eğimli/karmaşık engeller öğrenilebilir.
3. **Rotasyonel Kinematik:** Yalnızca öteleme (`pos`, `vel`) yerine kuaterniyon yönelim ve açısal hız eklenerek küp/karmaşık mesh devrilme ve yuvarlanma hareketleri kapsanabilir.
4. **Fizik Bilgili Kayıp Fonksiyonu (PINN / Energy-Conserving Loss):** Hibrit modda zemin penetrasyonu sıfırlansa da saf ML modunda enerji ve penetrasyon cezalarının doğrudan eğitim kaybına eklenmesi, saf ML kararlılığını daha da artırır.

### B. Performans ve Çalışma Zamanı
5. **GPU Hızlandırma (`burn-wgpu` / Metal / CUDA):** Eğitim şu an CPU autodiff üzerinde çalışıyor. Apple Silicon Metal veya CUDA backend'i eklendiğinde daha büyük veri setleri (100K+ kare) ve GNN/Transformer modelleri dakikalar içinde eğitilebilir.
6. **Tarayıcıda Canlı ML Çıkarımı (Rust → WebAssembly / ONNX):** `crates/model` WebAssembly (`wasm32-unknown-unknown`) olarak derlenirse, GitHub Pages üzerindeki kullanıcılar hiçbir sunucu olmadan doğrudan tarayıcı içinde gerçek zamanlı model çıkarımı ve 3B fizik simülasyonu çalıştırabilir.

### C. Arayüz ve Blender Entegrasyonu
7. **Gerçek Yörünge Oynatıcı (Web Studio):** `apps/web` içindeki 3B sahneye `test.parquet` ve modelin ürettiği gerçek tahmin pencerelerini aktararak herhangi bir simülasyon penceresini kare kare (Ground Truth vs Pure ML vs Hybrid Ensemble) karşılaştırmak.
8. **Blender Eklentisi (Add-on):** Eğitilmiş `.bin` modellerini doğrudan Blender viewport içinde gerçek zamanlı önizleme motoru olarak çalıştıran bir Blender paneli.

### D. Mühendislik ve MLOps
9. **Otomatik CI Hattı:** GitHub Actions üzerinde her PR/push'ta `cargo test --workspace`, `cargo clippy` ve format kontrolü çalıştırmak.
10. **Hiperparametre Tarama & Model Kayıt Defteri:** Farklı `K`, öğrenme oranı, ağırlık faktörü ve ensemble boyutlarını otomatik tarayıp en iyi modelleri karşılaştıran CLI alt komutu (`sweep`).
