# ADR 0002: Doğrulama İyileştirmeleri ve Veri Sürümleme

**Durum:** Kabul Edildi  
**Tarih:** 2026-11-07  
**Karar Veren:** Kenan AY  
**Önceki ADR:** [0001](./0001-rust-workspace-architecture.md)  
**Etkilenen Bileşenler:** validation crate, Blender script, veri yapısı

## Bağlam

İlk proje denetiminde (Aşama 2 tamamlandıktan sonra) kritik sorunlar tespit edildi:

1. **Hatalı Doğrulama Raporu**: `valid_records` hesabı yanlış - bir kayıt birden fazla hata üretebiliyor
2. **Çoklu Nesne Sorunları**: Kayıtlar yalnızca `simulation_id` ile gruplandırılıyor, `object_id` göz ardı ediliyor
3. **Ham Veri Üzerine Yazma**: Her çalıştırma `smoke.jsonl` dosyasının üzerine yazıyor
4. **Taşınabilirlik Sorunları**: Sabit SSD yolları (`/Volumes/KENANAY/...`)

Bu sorunlar, Aşama 3'e (Polars/Parquet) geçmeden önce çözülmelidir.

## Karar

### 1. Doğrulama Raporu Yapısı

**Eskisi:**
```rust
pub struct ValidationReport {
    pub total_records: usize,
    pub valid_records: usize,
    pub errors: Vec<(usize, ValidationError)>,
}
```

**Problemi:** `valid_records = total_records - errors.len()` — yanlış, bir kayıt birden fazla hata üretebilir

**Yenisi:**
```rust
pub struct ValidationReport {
    pub total_records: usize,
    pub valid_records: usize,
    pub record_errors: Vec<(usize, ValidationError)>,    // Kayıt bazlı
    pub consistency_errors: Vec<ValidationError>,         // Simülasyon bazlı
}
```

**Hesaplama:**
- `record_errors` kayıt indeksleri HashSet'te toplanır
- `valid_records = total_records - failed_records.len()`
- Tutarlılık hataları ayrı listededir

### 2. Çoklu Nesne Doğrulaması

**Eskisi:**
```rust
let mut by_simulation: HashMap<String, Vec<&SimulationRecord>> = HashMap::new();
```

**Problemi:** Aynı simülasyonda iki nesne olursa frame'ler karışır

**Yenisi:**
```rust
let mut by_sim_object: HashMap<(String, String), Vec<&SimulationRecord>> = HashMap::new();
```

**Ek Kontrol:** Mükerrer frame tespiti (HashSet ile)

### 3. Run ID ve Veri Sürümleme

**Eskisi:**
```python
output_file = output_dir / "smoke.jsonl"  # Her zaman aynı dosya
```

**Problemi:** Her çalıştırma önceki veriyi siler

**Yenisi:**
```python
run_id = os.environ.get("RUN_ID") or datetime.now().strftime("%Y%m%d_%H%M%S")
output_file = output_dir / f"smoke_{run_id}.jsonl"

if output_file.exists():
    raise FileExistsError(...)  # Üzerine yazma engellendi
```

**Manifest Sistemi:**
```json
{
  "run_id": "test_20261107_150400",
  "timestamp": "2026-11-07T15:04:04.107069",
  "blender_version": "5.2.2 LTS",
  "script": "generate_smoke.py",
  "data_file": "/path/to/smoke_test_20261107_150400.jsonl",
  "parameters": {
    "num_simulations": 10,
    "num_frames": 120,
    "fps": 60,
    "dt_s": 0.016666666666666666,
    "gravity_m_s2": [0.0, 0.0, -9.81],
    "coordinate_system": "Z_UP",
    "source": "analytic"
  },
  "schema_version": "1.3.0"
}
```

### 4. Taşınabilirlik

**Eskisi:** Sabit yollar script içinde

**Yenisi:** Environment variable'lar:
- `DATA_ROOT`: Veri kök dizini
- `RUN_ID`: İsteğe bağlı çalıştırma kimliği

**Varsayılan:** `/Volumes/KENANAY/physics-ai-data` (yerel geliştirme)

## Alternatifler

### 1. Doğrulama Raporunda Tüm Hataları Göster
**Karar:** Hayır - çok uzun olur  
**Sebep:** Tutarlılık hataları simülasyon bazlı, kayıt bazlı değil

### 2. Her Simülasyonu Ayrı Dosyaya Kaydet
**Karar:** Hayır - şimdilik tek JSONL  
**Sebep:** İleride Parquet ile partition yapılabilir

### 3. Git LFS ile Ham Veriyi Takip Et
**Karar:** Hayır - veriler SSD'de repo dışında  
**Sebep:** Büyük veri dosyaları repo'yu şişirir

## Sonuçlar

### Avantajlar

1. **Doğru Raporlama**
   - Geçerli kayıt sayısı artık doğru
   - Kayıt ve tutarlılık hataları ayrı

2. **Çoklu Nesne Desteği**
   - Farklı nesneler artık karışmıyor
   - Mükerrer frame tespiti eklendi

3. **Veri İzlenebilirliği**
   - Her çalıştırma benzersiz `run_id`
   - Manifest dosyası tüm parametreleri kaydediyor
   - Ham veri üzerine yazılmıyor

4. **Taşınabilirlik**
   - Environment variable'lar ile esneklik
   - Farklı makinelerde çalışabilir

### Dezavantajlar

1. **Daha Fazla Dosya**
   - Her çalıştırma yeni dosya + manifest
   - Düzenli temizlik gerekebilir

2. **Karmaşıklık**
   - Validation raporu daha karmaşık
   - İki ayrı hata listesi

### Test Sonuçları

```bash
cargo test --workspace
# 17/17 test geçti ✅

# Yeni Blender çalıştırma
export DATA_ROOT=/Volumes/KENANAY/physics-ai-data
export RUN_ID=test_20261107_150400
blender --background --python generate_smoke.py
# ✅ smoke_test_20261107_150400.jsonl üretildi
# ✅ manifest_test_20261107_150400.json oluşturuldu
```

## Uygulanmayan İyileştirmeler (Gelecek)

Bu denetimde tespit edilen ancak sonraya bırakılan iyileştirmeler:

### 1. Parametre Çeşitliliği
**Sorun:** Yerçekimi ve kütle sabit, yalnızca başlangıç koşulları değişiyor

**Öneri:** Farklı yerçekimi, kütle, sürtünme kombinasyonları

**Karar:** Aşama 4'te (model eğitimi) değerlendirilecek

### 2. Zemin Çarpışması
**Sorun:** Konum fiziksel olarak zeminin altına inebiliyor

**Not:** Bu analitik serbest düşüşün beklenen davranışı

**Gelecek:** Rigid-body solver kullanıldığında ele alınacak

### 3. Bilimsel Dokümantasyon
**Sorun:** `source="analytic"` net açıklanmalı

**Düzeltme:** Script başına ekstra açıklama eklendi:
```python
"""
ÖNEMLİ: Bu script GERÇEK Blender rigid-body fizik simülasyonu KULLANMAZ.
Yörüngeler matematiksel olarak (analitik çözüm) hesaplanır.
"""
```

## Geri Alma Yolu

Eğer bu değişiklikler sorun yaratırsa:

1. **ValidationReport:** Eski yapıya dönülebilir, ancak hata hesabı düzeltilmeli
2. **Run ID:** Kullanılmasa bile zararsız (manifest isteğe bağlı)
3. **Çoklu Nesne:** Tek nesne smoke test'te etkisiz

**Maliyet:** Düşük - geriye dönük uyumlu

## Referanslar

- Denetim Raporu: 7 Kasım 2026
- [ADR-0001: Rust Workspace Architecture](./0001-rust-workspace-architecture.md)
- Python `datetime` modülü: ISO 8601 timestamp
- Rust `HashSet` kullanımı: mükerrer tespit

---

**Sonraki ADR:** `0003-jsonl-vs-parquet-data-format.md` (Aşama 3'te planlanıyor)

**Durum Güncellemesi:** 7 Kasım 2026 - Tüm değişiklikler uygulandı ve test edildi ✅
