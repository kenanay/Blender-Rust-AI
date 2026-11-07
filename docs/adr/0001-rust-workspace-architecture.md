# ADR 0001: Rust Workspace Mimarisi ve Modüler Yapı

**Durum:** Kabul Edildi  
**Tarih:** 2026-11-07  
**Karar Veren:** Kenan AY  
**Etkilenen Bileşenler:** Tüm Rust kod tabanı

## Bağlam

Blender-Rust-AI projesi, simülasyon verilerini işlemek, doğrulamak ve makine öğrenmesi için hazırlamak üzere birden fazla Rust bileşenine ihtiyaç duyuyor. Bu bileşenlerin birlikte çalışabilir, test edilebilir ve bağımsız olarak geliştirilebilir olması gerekiyor.

## Karar

**Cargo Workspace** kullanarak modüler bir mimari benimsenmiştir:

### Workspace Yapısı

```
Blender-Rust-AI/
├── Cargo.toml          # Workspace tanımı
├── crates/
│   ├── schema/         # Veri tipleri ve şema
│   ├── ingest/         # JSONL okuma ve parse
│   └── validation/     # Fiziksel doğrulama
└── apps/
    └── cli/            # Komut satırı uygulaması
```

### Modül Sorumlulukları

1. **schema**: 
   - `SimulationRecord` veri tipi
   - Serde serileştirme
   - Temel yapısal doğrulama
   - Şema versiyonlama

2. **ingest**:
   - JSONL dosya okuma
   - Satır bazlı ve toplu okuma
   - Hata raporlama (dosya/satır numarası)
   - Temel istatistik hesaplama

3. **validation**:
   - Fiziksel kısıt kontrolleri
   - Simülasyon tutarlılığı (zaman sırası, frame ardışıklığı)
   - Doğrulama raporu üretimi

4. **apps/cli**:
   - Kullanıcı arayüzü
   - Komut işleme (validate, stats)
   - Çıktı formatlama

### Bağımlılık Grafiği

```
apps/cli
  ↓
  ├─→ ingest → schema
  └─→ validation → schema
```

## Alternatifler

### 1. Monolitik Tek Binary
**Avantaj**: Basitlik, tek derlemek yeterli  
**Dezavantaj**: Test zorluğu, modüler geliştirme yapılamaz

**Neden Reddedildi**: Proje ölçeklendiğinde (Polars, Burn modülleri) yönetimi zorlaşır.

### 2. Ayrı Git Repoları
**Avantaj**: Tam bağımsızlık, versiyonlama esnekliği  
**Dezavantaj**: Koordinasyon zorluğu, yerel geliştirme karmaşıklığı

**Neden Reddedildi**: Erken aşamada gereksiz koordinasyon yükü oluşturur.

### 3. Tek Lib Crate + Birden Fazla Binary
**Avantaj**: Tek kütüphane, çoklu giriş noktası  
**Dezavantaj**: Lib içinde modüler yapı gerektir, workspace kadar esnek değil

**Neden Reddedildi**: Workspace daha açık modül sınırları sağlar.

## Sonuçlar

### Avantajlar

1. **Modüler Test**: Her crate bağımsız test edilebilir
   ```bash
   cargo test -p schema
   cargo test -p validation
   ```

2. **Temiz Bağımlılıklar**: `schema` diğer modüllere bağımlı değil, temel tip tanımları içerir

3. **Artımlı Derleme**: Sadece değişen modüller yeniden derlenir

4. **Tip Güvenliği**: Modüller arası API'ler compile-time'da kontrol edilir

5. **Dokümantasyon**: Her modül kendi dokümantasyonunu taşır
   ```bash
   cargo doc --workspace --open
   ```

### Dezavantajlar

1. **Başlangıç Karmaşıklığı**: Yeni geliştiriciler workspace yapısını öğrenmeli

2. **Cargo.toml Çoğaltma**: Her crate'in kendi `Cargo.toml` dosyası var

3. **Versiyon Yönetimi**: Workspace versiyonları senkronize tutulmalı

### Taşınabilirlik Etkisi

- ✅ Platform bağımsız (macOS, Linux, Windows)
- ✅ CPU/GPU backend değişimi kolay (ileride Burn entegrasyonu)
- ✅ Harici SSD yolu environment variable ile ayarlanabilir

### Uyumluluk Etkisi

- Gelecekte eklenecek modüller:
  - `crates/features/` - Özellik çıkarımı
  - `crates/dataset/` - Parquet veri seti
  - `crates/model/` - Model tanımları
  - `crates/training/` - Eğitim döngüsü
  - `crates/evaluation/` - Metrikler ve değerlendirme

## Geri Alma Yolu

Eğer workspace yapısı sorunlu olursa:

1. Tüm `crates/*` modüllerini tek `src/` altında toplayabiliriz
2. `apps/cli/src/main.rs` → `src/main.rs` taşınabilir
3. Modül sistemi `mod` ile koruruz: `mod schema; mod ingest; mod validation;`

**Maliyet**: Modüler testler ve dokümantasyon kaybı, ancak kod işlevselliği korunur.

## Notlar

- Bu karar V1.3 için geçerlidir
- Polars ve Burn entegrasyonunda (Aşama 3-4) yeniden değerlendirilecek
- Workspace üyeleri `Cargo.toml` `[workspace.dependencies]` ile paylaşılan bağımlılıklar kullanır

## Referanslar

- [Cargo Workspaces](https://doc.rust-lang.org/book/ch14-03-cargo-workspaces.html)
- [Rust API Guidelines](https://rust-lang.github.io/api-guidelines/)
- Proje dokümantasyonu: `docs/environment.md`

---

**Sonraki ADR**: `0002-jsonl-vs-parquet-data-format.md` (Aşama 3'te)
