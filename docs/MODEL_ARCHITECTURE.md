# Model Mimarisi - Fizik Tahmin MLP

**Versiyon:** 1.3.1  
**Tarih:** 7 Kasım 2026  
**Geliştirici:** Kenan AY  
**Durum:** Planlama Aşaması (Aşama 4 öncesi)

---

## 🎯 Model Görevi

**Next-State Prediction:** Mevcut fiziksel durumdan bir sonraki durumu tahmin et.

---

## 📊 Giriş Özellikleri (13)

### Mevcut Veri Şemasından (SimulationRecord)

| # | Özellik | Kaynak Alan | Birim | Notlar |
|---|---------|-------------|-------|--------|
| 1-3 | Konum (x, y, z) | `position_m` | m | 3D uzayda konum |
| 4-6 | Hız (vx, vy, vz) | `velocity_m_s` | m/s | 3D hız vektörü |
| 7-9 | Yerçekimi (gx, gy, gz) | `gravity_m_s2` | m/s² | **3 bileşenli vektör** |
| 10 | Kütle | `mass_kg` | kg | Nesne kütlesi |
| 11 | Sürtünme | `friction` | - | Sürtünme katsayısı |
| 12 | Esneklik | `restitution` | - | 0.0-1.0 arası |
| 13 | Zaman Adımı | `dt_s` | s | Δt |

**Toplam:** 13 giriş özelliği

### İlk Plandaki Değişiklik

**Eski Plan (11 giriş):**
- Yerçekimi: **1 skaler** (büyüklük)
- Problem: Yerçekimi yönü kaybediliyor

**Yeni Plan (13 giriş):**
- Yerçekimi: **3 vektör** (gx, gy, gz)
- Avantaj: İleride farklı yönlerdeki ivmeler modellenebilir

---

## 📈 Çıkış (6)

### Next-State Delta Prediction

Model, bir sonraki durumu **fark** olarak tahmin eder:

| # | Özellik | Hesaplama | Notlar |
|---|---------|-----------|--------|
| 1-3 | Δ Konum | `next_pos - current_pos` | Konum farkı |
| 4-6 | Δ Hız | `next_vel - current_vel` | Hız farkı |

**Toplam:** 6 çıkış

**Tahmin Yöntemi:**
```
predicted_next_state = current_state + model_output_delta
```

---

## 🏗️ Mimari

### Residual MLP

```
Input (13) 
    ↓
Dense(64) + ReLU
    ↓
Dense(64) + ReLU  
    ↓
Dense(6)
    ↓
Output (6)
```

### Parametre Sayısı

```
Layer 1: (13 × 64) + 64 = 896
Layer 2: (64 × 64) + 64 = 4160
Layer 3: (64 × 6) + 6 = 390
─────────────────────────
Total: 5,446 parametres
```

**İlk Plan ile Karşılaştırma:**
- Eski (11 → 64 → 64 → 6): **5,318** parametre
- Yeni (13 → 64 → 64 → 6): **5,446** parametre
- **Fark:** +128 parametre (ihmal edilebilir)

---

## 🔧 Eğitim Detayları

### Kayıp Fonksiyonu

**Başlangıç:** Mean Squared Error (MSE)

```
L = MSE(predicted_delta, actual_delta)
```

**Gelecek:** Fiziksel kayıp terimleri eklenebilir
- Enerji korunumu
- Momentum korunumu
- Fiziksel sınır ihlalleri

### Optimizasyon

| Parametre | Değer | Notlar |
|-----------|-------|--------|
| Optimizer | AdamW | Ağırlık azaltma ile |
| Learning Rate | 1e-3 | Başlangıç değeri |
| Batch Size | 32/64 | Belleğe göre ayarlanacak |
| Epochs | Erken durdurma | Validation loss izle |

### Normalizasyon

**Önemli:** Tüm istatistikler **yalnızca train set'ten** hesaplanacak.

```python
# Train istatistikleri
mean_train = train_data.mean()
std_train = train_data.std()

# Tüm veri setlerini normalize et
train_normalized = (train_data - mean_train) / std_train
val_normalized = (val_data - mean_train) / std_train  # Train stats!
test_normalized = (test_data - mean_train) / std_train  # Train stats!
```

---

## 📊 Veri Bölme

### Simulation-Based Split

**Önemli:** Frame bazlı değil, simülasyon bazlı bölme!

```
Total: 10 simülasyonlar
├── Train:      7 simülasyon (70%)
├── Validation: 2 simülasyon (20%)
└── Test:       1 simülasyon (10%)
```

**Sebep:** Veri sızıntısını önlemek
- Aynı simülasyonun frame'leri train ve test'te karışmamalı

---

## 🧪 Değerlendirme Metrikleri

### Tek-Adım Hata

```
RMSE = sqrt(mean((predicted - actual)²))
MAE = mean(|predicted - actual|)
```

Bileşen bazında:
- Position RMSE (x, y, z)
- Velocity RMSE (vx, vy, vz)

### Rollout Hataları

**n-Adım Tahmin:**
```
for i in range(n):
    next_state = current_state + model(current_state)
    current_state = next_state
```

**Test Aralıkları:**
- 10 adım (~0.16 saniye)
- 30 adım (~0.5 saniye)
- 60 adım (~1 saniye)

### Fiziksel Artıklar

Enerji ve momentum korunumu (uygun sistemlerde):
```
ΔE = |E_predicted - E_actual|
Δp = |p_predicted - p_actual|
```

---

## 🔮 Backend Seçenekleri

### Burn Framework

| Backend | Platform | Notlar |
|---------|----------|--------|
| `burn-ndarray` | CPU | İlk geliştirme |
| `burn-wgpu` | Metal (M2) | Apple Silicon |
| `burn-cuda` | CUDA | Uzak GPU |

**İlk Aşama:** CPU ile smoke test ve overfit kontrolü

---

## 📝 Veri Sözleşmesi

### Varsayımlar

1. **Sabit Δt:** Tüm kayıtlar aynı zaman adımı (0.0166667s)
2. **Tek Nesne:** İlk smoke test (çoklu nesne Aşama 6+)
3. **Sabit Fizik:** Kütle, sürtünme, esneklik değişmez
4. **Çarpışmasız:** Smoke test zemin çarpışması yok

### Gelecek Genişletmeler

1. **Değişken Δt:** Farklı zaman adımları
2. **Çoklu Nesne:** Etkileşimler
3. **Çarpışmalar:** Temas noktaları
4. **Görsel:** Renk, şekil, doku

---

## 🚧 Uygulama Planı (Aşama 4)

### 4.1: Veri Hazırlama
- [ ] JSONL → Parquet (Aşama 3)
- [ ] Simulation-based split
- [ ] Train istatistikleri hesaplama
- [ ] Normalizasyon
- [ ] Feature ve target tensörleri

### 4.2: Model Tanımı
- [ ] `crates/model` modülü
- [ ] MLP yapısı (13→64→64→6)
- [ ] Forward pass
- [ ] Birim testleri

### 4.3: Eğitim Döngüsü
- [ ] `crates/training` modülü
- [ ] Dataloader
- [ ] Train loop
- [ ] Validation loop
- [ ] Checkpoint kaydetme
- [ ] Erken durdurma

### 4.4: Smoke Test
- [ ] 10 simülasyon ile overfit testi
- [ ] Tek-adım RMSE < 0.01
- [ ] CPU backend ile çalışırlık

### 4.5: Tam Eğitim
- [ ] Daha büyük veri seti (100+ simülasyon)
- [ ] Metal backend testi
- [ ] Performans profilleme

---

## 📚 Referanslar

- [Burn Framework](https://burn.dev/)
- [Physics-Informed Neural Networks](https://en.wikipedia.org/wiki/Physics-informed_neural_networks)
- Data Schema: `crates/schema/src/lib.rs`
- ADR-0001: Rust Workspace
- ADR-0002: Validation Improvements

---

## ✅ Karar Kayıtları

| Tarih | Karar | Sebep |
|-------|-------|-------|
| 2026-11-07 | 13 giriş (11 değil) | Yerçekimi vektörü için 3 bileşen |
| 2026-11-07 | Residual prediction | Daha kararlı eğitim |
| 2026-11-07 | Simulation-based split | Veri sızıntısını önlemek |

---

**Son Güncelleme:** 7 Kasım 2026  
**Durum:** İkinci denetim sonrası kesinleşti  
**Sonraki Adım:** Aşama 3 (Polars/Parquet) → Aşama 4 (Burn Eğitim)
