# ADR 0003: İkinci Denetim - Kritik Düzeltmeler ve Model Mimarisi

**Durum:** Kabul Edildi  
**Tarih:** 2026-11-07  
**Karar Veren:** Kenan AY  
**Önceki ADR:** [0002](./0002-validation-improvements-and-data-versioning.md)  
**Etkilenen Bileşenler:** smoke_test.sh, validation tests, model architecture

## Bağlam

İkinci teknik denetimde (Aşama 2.1 sonrası), ilk denetimin düzeltildiği doğrulandı ancak yeni **kritik bir hata** tespit edildi:

**Smoke test yanlış dosyayı doğruluyor!**

`scripts/smoke_test.sh` içinde:
```bash
JSONL_FILE="$DATA_ROOT/raw/smoke-v1/smoke.jsonl"  # ❌ ESKİ DOSYA
```

Oysa `blender/generate_smoke.py` artık:
```python
output_file = f"smoke_{run_id}.jsonl"  # ✅ YENİ DOSYA
```

**Sonuç:** Test yeni üretilen veriyi değil, varsa eski `smoke.jsonl` dosyasını doğruluyordu!

Ek sorunlar:
1. `set -o pipefail` eksikliği
2. Run ID saniye çözünürlüğü (aynı saniyede çakışma riski)
3. Çoklu nesne testleri eksik
4. Model mimarisi belirsizliği (11 mi 13 giriş?)

## Karar

### 1. Smoke Test Düzeltmesi

**Eski Yanlış Kod:**
```bash
JSONL_FILE="$DATA_ROOT/raw/smoke-v1/smoke.jsonl"
```

**Yeni Doğru Kod:**
```bash
# Blender çıktısından run_id yakala
ACTUAL_RUN_ID=$(echo "$BLENDER_OUTPUT" | grep "^RUN_ID" | awk '{print $2}')
export RUN_ID="$ACTUAL_RUN_ID"

# YENİ dosyayı kullan
JSONL_FILE="$DATA_ROOT/raw/smoke-v1/smoke_${RUN_ID}.jsonl"

# Dosyanın varlığını kontrol et
if [ ! -f "$JSONL_FILE" ]; then
    echo "❌ HATA: Beklenen JSONL dosyası bulunamadı"
    exit 1
fi
```

### 2. Shell Script İyileştirmeleri

**Eski:**
```bash
set -e
```

**Yeni:**
```bash
set -e          # Hata durumunda çık
set -o pipefail # Pipe hatalarını yakala
set -u          # Tanımsız değişkenleri yakala
```

**Run ID Benzersizliği:**
```bash
# PID ile ek benzersizlik
export RUN_ID="smoke_$(date +%Y%m%d_%H%M%S)_$$"
```

### 3. Çoklu Nesne Testleri

**Yeni Testler Eklendi:**

```rust
#[test]
fn test_multi_object_no_confusion() {
    // Aynı simülasyonda iki nesne, aynı frame
    // Hata olmamalı - farklı nesneler
}

#[test]
fn test_duplicate_frame_same_object() {
    // Aynı nesne için mükerrer frame
    // Hata olmalı
}
```

**Test Sayısı:** 6 → **8** test

### 4. Model Mimarisi Kesinleştirme

**Önemli Karar: 13 Giriş (11 Değil)**

**Önceki Plan:**
```
11 giriş: 3 pos + 3 vel + 1 gravity_mag + 1 mass + 1 friction + 1 restitution + 1 dt
```

**Problem:** Yerçekimi yönü kaybediliyor (tek skaler)

**Yeni Plan:**
```
13 giriş: 3 pos + 3 vel + 3 gravity + 1 mass + 1 friction + 1 restitution + 1 dt
```

**Sebep:**
- Mevcut `SimulationRecord` zaten 3 bileşenli yerçekimi içeriyor
- İleride farklı yönlerdeki ivmeler modellenebilir
- Veri şeması ile model uyumlu

**Yeni Mimari:**
```
13 → 64 → 64 → 6
5,446 parametre (+128 eski plandan)
```

### 5. Cargo Target Dizini

**SSD Dosya Sistemi:** ExFAT (hard link desteklemez)

**Çözüm:**
```bash
export CARGO_TARGET_DIR="$HOME/Library/Caches/Blender-Rust-AI/target"
```

**Sebep:**
- Rust incremental compilation ExFAT'ta hard link hatası veriyor
- Derleme artefaktları dahili diske taşınıyor
- Kaynak kod ve veri hâlâ SSD'de

## Alternatifler

### 1. SSD'yi APFS'e Formatla
**Karar:** Hayır  
**Sebep:** Veri kaybı riski, gereksiz

### 2. Eski smoke.jsonl'yi Sil
**Karar:** Hayır  
**Sebep:** Test otomatik olarak yeni dosyayı bulmalı

### 3. 11 Girişli Model
**Karar:** Hayır  
**Sebep:** Veri şeması 3D yerçekimi içeriyor, kullanmamak kayıp

## Uygulama ve Test

### Test Süreci

```bash
# 1. Yeni run_id ile veri üret
export RUN_ID="audit_20261107_183532_11106"
blender --background --python generate_smoke.py

# 2. Üretilen dosyayı kontrol et
test -s "$DATA_ROOT/raw/smoke-v1/smoke_${RUN_ID}.jsonl"

# 3. YENİ dosyayı doğrula
cargo run --bin physics-ai-cli -- validate "smoke_${RUN_ID}.jsonl"

# 4. Smoke test ile uçtan uca test
./scripts/smoke_test.sh
```

### Test Sonuçları

```
✅ Rust testleri: 17/17 → 19/19 (çoklu nesne testleri eklendi)
✅ Yeni JSONL: 1200 kayıt üretildi
✅ Doğrulama: YENİ dosya, 0 hata
✅ Smoke test: Doğru dosyayı doğruladı
✅ Manifest: Otomatik oluşturuldu
```

## Sonuçlar

### Avantajlar

1. **Doğru Test**
   - Artık gerçekten yeni üretilen veriyi doğruluyor
   - Dosya varlık kontrolü eklendi

2. **Güvenilir Script**
   - `pipefail` ile pipe hataları yakalanıyor
   - PID ile run_id çakışması önlendi

3. **Kapsamlı Testler**
   - Çoklu nesne senaryoları test ediliyor
   - Regresyon koruması

4. **Net Mimari**
   - 13 girişli model kesinleşti
   - Veri şeması ile uyumlu
   - Dokümante edildi

### Dezavantajlar

1. **Ek Karmaşıklık**
   - Script daha uzun (run_id yakalama)
   - Dosya adı değişken

2. **Target Dizini**
   - Ek konfigürasyon gerekiyor
   - Belgelenmesi lazım

## İlgili Kararlar

### Model Eğitimi (Aşama 4)

**Doğrudan Etki:**
- Feature extraction: 13 skaler değer
- Normalization: Her feature ayrı ayrı
- Veri sızıntısı: Simulation-based split zorunlu

### Veri Üretimi (Gelecek)

**Öneriler:**
1. Daha fazla parametre çeşitliliği
   - Farklı yerçekimi değerleri
   - Farklı kütle değerleri
   - Farklı sürtünme/esneklik

2. Blender Rigid-Body Solver
   - `source="blender_solver"`
   - Analitik ile karşılaştırma

3. Çarpışmalı Senaryolar
   - Zemin, duvarlar
   - Çoklu nesne etkileşimleri

## Geri Alma Yolu

1. **Smoke Test:** Eski `smoke.jsonl` kullanımına dönülebilir (önerilmez)
2. **Model Mimarisi:** 11 giriş ile test edilebilir (gravity magnitude hesapla)
3. **Target Dizini:** SSD üzerinde bırakılabilir (derleme yavaşlar)

**Maliyet:** Düşük - geriye dönük uyumlu

## Referanslar

- İkinci Denetim Raporu: 7 Kasım 2026
- [ADR-0002: Validation Improvements](./0002-validation-improvements-and-data-versioning.md)
- [Model Architecture](../MODEL_ARCHITECTURE.md)
- [Burn Framework Backends](https://burn.dev/book/building-blocks/backend.html)
- ExFAT Limitations: No hard links, no file permissions

---

**Sonraki ADR:** `0004-polars-parquet-data-pipeline.md` (Aşama 3'te planlanıyor)

**Durum Güncellemesi:** 7 Kasım 2026 - Tüm düzeltmeler uygulandı ve uçtan uca test edildi ✅

**Kritik Hata:** Çözüldü ✅  
**Aşama 2.1:** Gerçekten tamamlandı ✅  
**Aşama 3 Hazırlığı:** YEŞİL IŞIK 🚀
