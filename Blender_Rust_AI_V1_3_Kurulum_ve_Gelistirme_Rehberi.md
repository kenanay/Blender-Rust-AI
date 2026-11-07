# Blender–Rust AI Research Framework V1.3
## Mac mini M2 Kurulum, Mimari ve Uçtan Uca Geliştirme Rehberi

**Belge durumu:** Uygulama rehberi, taslak. **Hedef:** İlk olarak 10 simülasyonluk uçtan uca smoke test; ardından ölçeklenebilir veri üretimi, eğitim ve doğrulama.

## 1. Amaç ve kapsam
Blender'da simülasyon oluştur, JSONL ile dışa aktar, Rust ile şema ve fiziksel doğrulama yap, Polars ile Parquet veri setine dönüştür, Burn ile tahmin modeli eğit, tahminleri analitik referans ve Blender çıktılarıyla karşılaştır, sonuçları Blender'da görselleştir ve tüm deneyleri manifestlerle kaydet. V1.3 mimarisi Mac mini M2/SSD'ye bağımlı değildir: bunlar başlangıç çalıştırma profilidir.

### Tamamlanma tanımı
- 10 simülasyon JSONL üretildi ve doğrulandı.
- Hatalı şema, negatif kütle, geçersiz zaman sırası ve NaN/sonsuz değerler reddedildi.
- Parquet veri seti üretildi; `simulation_id` temelinde train/validation/test ayrıldı.
- Model tek-adım ve 10/30/60-adım tahminleri üretti; referanslarla karşılaştırıldı.
- `run_id`, ortam, seed, veri/model hash, özellik sırası ve normalizasyon manifestte kaydedildi.
- RAM/swap ve süre ölçüldü; aynı deney tekrar çalıştırılabildi.

## 2. Donanım ve depolama
**Başlangıç:** Apple Silicon Mac mini M2, 8 GB birleşik bellek, harici Thunderbolt SSD. **Gelecek:** farklı CPU/GPU, NVMe, NAS ve bulut. SSD veriyi depolar; hesaplamayı CPU/GPU yapar. Ham veri ve artefakt yollarını sabit kodlama; `DATA_ROOT`, `ARTIFACT_ROOT` çevre değişkenlerini kullan. SSD için APFS önerilir (yalnız macOS kullanımında); farklı işletim sistemleriyle paylaşılacaksa dosya sistemi tercihini ayrıca değerlendir. Tek SSD üzerindeki `backup/` klasörü bağımsız yedek değildir. SSD'nin adını `AI_DATA` varsayarak örnek yollar kullanıyoruz; gerçek adı `ls /Volumes` ile kontrol et.

```bash
ls /Volumes
mkdir -p /Volumes/AI_DATA/physics-ai-data/{raw,intermediate,processed,models,runs,reports,cache}
export DATA_ROOT=/Volumes/AI_DATA/physics-ai-data
export ARTIFACT_ROOT=$DATA_ROOT/models
```

Kalıcı çevre değişkenlerini `~/.zshrc` içine ekle. SSD bağlı değilse sessizce sistem diskine yazma: başlangıçta yolun varlığını ve yazılabilirliğini kontrol et.

## 3. macOS kurulumları
Önce macOS güncellemeleri, yeterli boş alan ve SSD bağlantısını doğrula. Terminal:

```bash
uname -m               # arm64 beklenir
xcode-select --install # kuruluysa hata/uyarı normaldir
```

Homebrew'ü resmi yönergelerden kur: https://brew.sh ; ardından:

```bash
brew install git python uv
brew install --cask blender visual-studio-code
```

Rust'u resmi rustup yönergeleriyle kur: https://rustup.rs

```bash
rustc --version
cargo --version
rustup show
python3 --version
blender --version # CLI PATH içinde olmayabilir
```

Blender CLI PATH'te değilse:

```bash
/Applications/Blender.app/Contents/MacOS/Blender --version
```

VS Code eklentileri: rust-analyzer, CodeLLDB, Python, Even Better TOML (isteğe bağlı). Rust için `cargo fmt`, `cargo clippy`, `cargo test` rutinleri uygulanır. Kurulan sürümleri `docs/environment.md` dosyasına kaydet; sürümleri proje içinde kilitle ve değişiklikleri ADR ile yönet.

## 4. Dizin yapısı
Kaynak kodu örneğin `~/Projects/physics-ai` altında, büyük veri SSD'de tutulur:

```text
physics-ai/
  Cargo.toml
  Cargo.lock
  crates/
    schema/
    ingest/
    validation/
    features/
    dataset/
    model/
    training/
    evaluation/
    inference/
    manifest/
  apps/
    cli/
  blender/
    generate_smoke.py
    visualize_predictions.py
  configs/
    local-m2.toml
    cpu.toml
    gpu-remote.toml
  docs/
    manifesto.md
    mathematics/
    algorithms/
    adr/
    experiments/
  tests/
    fixtures/
  scripts/
    smoke_test.sh
```

İlk gün yalnız `schema`, `ingest`, `validation`, `apps/cli` oluştur; diğerleri aşama aşama eklenecek. Kod ve büyük veri ayrı köklerde tutulmalı. `Cargo.lock` uygulama workspace'inde versiyon kontrolüne alınmalı.

## 5. İlk Cargo Workspace

```bash
mkdir -p ~/Projects/physics-ai/crates ~/Projects/physics-ai/apps
cd ~/Projects/physics-ai
cargo new --lib crates/schema
cargo new --lib crates/ingest
cargo new --lib crates/validation
cargo new --bin apps/cli
cat > Cargo.toml <<'TOML'
[workspace]
resolver = "2"
members = ["crates/schema", "crates/ingest", "crates/validation", "apps/cli"]
TOML
cd crates/schema && cargo add serde --features derive && cd ../..
cd crates/ingest && cargo add serde_json anyhow && cargo add schema --path ../schema && cd ../..
cd crates/validation && cargo add schema --path ../schema && cd ../..
cd apps/cli && cargo add anyhow && cargo add ingest --path ../../crates/ingest && cargo add validation --path ../../crates/validation && cd ../..
cargo test --workspace
```

Bunlar **iskelet** komutlarıdır; veri okuma ve doğrulama işlevleri henüz yazılmamıştır. `cargo add` ile çözülen sürümleri `Cargo.lock` sabitler. Güncel Burn/Polars API'si ilgili modül yazılırken test edilmelidir.

## 6. Veri sözleşmesi (V1.3)
Başlangıçta her JSONL satırı tek nesnenin tek zaman adımını temsil eder. Örnek:

```json
{"schema_version":"1.3.0","simulation_id":"sim-0001","object_id":"ball-1","frame":0,"time_s":0.0,"dt_s":0.016666667,"position_m":[0.0,0.0,2.0],"velocity_m_s":[0.2,0.0,0.0],"gravity_m_s2":[0.0,0.0,-9.81],"mass_kg":1.0,"friction":0.0,"restitution":0.0,"coordinate_system":"Z_UP","source":"analytic"}
```

Zorunlu kurallar: şema sürümü desteklenmeli; kimlikler boş olmamalı; zaman ve frame artmalı; `dt_s > 0`; `mass_kg > 0`; `friction >= 0`; `0 <= restitution <= 1` (bu aralık başlangıç model sözleşmesidir); tüm sayılar sonlu olmalı; vektörler 3 elemanlı olmalı; koordinatlar Z_UP ve birimler SI. `source` mutlaka `analytic`, `blender_solver` veya başka açık tanımlı bir kaynak değeri taşımalı. Aynı kaynaktan gelmeyen veri etiketleri karıştırılmamalı. Simülasyonun global metadata'sı ayrı `simulation_manifest.json` dosyasında tutulabilir.

**Önemli:** JSONL yapısının Serde ile parse edilmesi yalnızca yapısal doğrulamadır. Fiziksel geçerlilik ve simülasyon tutarlılığı `validation` modülünde ayrıca kontrol edilir.

## 7. İlk Blender deneyinin kapsamı
İlk deney çarpışmasız serbest hareket ve sabit yerçekimi ile sınırlı. 10 farklı başlangıç konumu/hızı seçilir; her simülasyon için 120 karelik veri üretilir. Blender sahnesi bu yörüngeyi gösterebilir, ancak ilk smoke testte pozisyon ve hızlar **analitik denklemden** hesaplanır; bu nedenle kayıtlar `source=analytic` olarak etiketlenir. Bu, Blender fizik çözücüsünün doğrulandığı anlamına gelmez. İkinci aşamada rigid-body çözücü çıktısı ayrı kaynak olarak kaydedilir ve analitik referansla kıyaslanır.

Analitik hareket:

\[\mathbf{x}(t)=\mathbf{x}_0+\mathbf{v}_0 t+\tfrac12\mathbf{g}t^2,\quad \mathbf{v}(t)=\mathbf{v}_0+\mathbf{g}t\]

Blender Python örnek iskeleti (`blender/generate_smoke.py`):

```python
import bpy, json, os, math
from pathlib import Path

root = Path(os.environ["DATA_ROOT"]) / "raw" / "smoke-v1"
root.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene
scene.render.fps = 60
scene.frame_start = 0
scene.frame_end = 119
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.1)
ball = bpy.context.object
ball.name = "ball-1"
g = (0.0, 0.0, -9.81)
dt = 1.0 / 60.0
with (root / "smoke.jsonl").open("w", encoding="utf-8") as out:
    for sim in range(10):
        p0 = (0.0, 0.0, 2.0 + sim * 0.3)
        v0 = (0.1 * sim, 0.0, 0.0)
        for frame in range(120):
            t = frame * dt
            p = [p0[i] + v0[i]*t + 0.5*g[i]*t*t for i in range(3)]
            v = [v0[i] + g[i]*t for i in range(3)]
            scene.frame_set(frame)
            ball.location = p
            if sim == 0:
                ball.keyframe_insert(data_path="location", frame=frame)
            record = dict(schema_version="1.3.0", simulation_id=f"sim-{sim:04d}",
                          object_id="ball-1", frame=frame, time_s=t, dt_s=dt,
                          position_m=p, velocity_m_s=v, gravity_m_s2=list(g),
                          mass_kg=1.0, friction=0.0, restitution=0.0,
                          coordinate_system="Z_UP", source="analytic")
            out.write(json.dumps(record, separators=(",", ":")) + "\n")
print("SMOKE_JSONL", root / "smoke.jsonl")
```

Çalıştır:

```bash
/Applications/Blender.app/Contents/MacOS/Blender --background --python blender/generate_smoke.py
wc -l "$DATA_ROOT/raw/smoke-v1/smoke.jsonl" # 1200 beklenir
```

Not: Analitik düşüşte nesne zamanla zeminin altına geçebilir; bu smoke testte zemin/çarpışma yoktur. Blender animasyonunda yalnızca `sim-0000` keyframe'leri gösterilir, fakat JSONL'de 10 simülasyonun tamamı bulunur. Bu script üretim sistemi değil, veri sözleşmesi ve veri akışı için ilk doğrulama örneğidir.

## 8. Rust schema, ingest ve validation
`schema`: `SimulationRecord` tipi, sabit sürüm, serileştirme. `ingest`: JSONL'yi satır satır oku; hataları dosya/satır numarasıyla raporla; büyük dosyaları tümüyle RAM'e alma. `validation`: sonlu değerler, aralıklar, zaman sırası, kimlikler, birimler ve simülasyon bazlı kontrol. Test fixture'ları: geçerli kayıt; bozuk JSON; eksik alan; NaN/Infinity; negatif kütle; ters zaman sırası; yanlış sürüm; boş kimlik. İleride veri şeması genişlediğinde geriye dönük uyumluluk ve migrasyon testi ekle.

## 9. Özellik çıkarımı ve Parquet
`features`: başlangıç için konum (3), hız (3), yerçekimi büyüklüğü (1), sürtünme (1), restitution (1), kütle (1), zaman adımı (1) = 11 giriş; hedef: bir sonraki konum/hız farkı (6). Yerçekimi yönü değiştirilecekse tek büyüklük yetersizdir: şemayı/modeli açıkça genişletmek gerekir. Simülasyonlar `simulation_id` ile bölünür; ardışık kareler rastgele satır bazında bölünmez. Eğitim istatistikleri yalnız train kümesinden hesaplanır. `Polars` LazyFrame/Parquet tercih edilir; sorguların bellek tüketimi ölçülür. JSONL küçük örneklerde kalır, büyük veri setleri için Parquet kullanılır; IPC gerektiğinde ara aktarım seçeneğidir.

**10 simülasyon yalnız smoke testtir; model genellemesi için yeterli değildir.** Eğitim ve test için daha büyük, çeşitli koşulları kapsayan veri seti üret.

## 10. Burn ile eğitim
Başlangıç modeli 11 → 64 → 64 → 6 residual MLP, toplam 5.318 parametre (bias dahil). Tahmin: `next_state = current_state + predicted_delta`. MSE ile başla; ardından fiziksel hata analizi ve gerekirse seçici fiziksel kayıp ekle. Eğitim ayarları başlangıç önerisi: AdamW, öğrenme hızı 1e-3, batch 32/64, erken durdurma. Bunlar testle ayarlanacak, sabit mimari kararı değil. CPU backend ile önce çalışırlık; ardından kullanılan Burn sürümünün desteklediği Metal backend'i doğrula. CUDA, uzak GPU için ayrıca test edilir. Burn backend API'leri sürüme göre değiştiği için güncel resmi örneklerle kilitlenmelidir.

## 11. Değerlendirme ve fiziksel referans
Tek-adım RMSE, 10/30/60 adım rollout, bileşen bazında hata, hız/konum drift'i ve fiziksel artıklar raporlanır. Analitik çözüm, Blender solver çıktısı ve model tahmini ayrı kaynaklar olarak kaydedilir. Çarpışmasız serbest hareketten çarpışmalı senaryoya geçerken temas bilgisi, normal, geometri ve olay etiketleri eklenir; eski 11 girişli modelin yeterli olduğu varsayılmaz. Fiziksel enerji/momentum korunumu yalnız uygun sistemlerde uygulanır.

## 12. Matematiksel ve algoritmik katalog
Her modül için `docs/mathematics/<topic>.md` kaydı: amaç, matematik alanı, semboller/birimler, formül, algoritma adımları, Rust/Python fonksiyonları, varsayımlar, zaman/bellek karmaşıklığı, avantaj/dezavantaj, alternatifler, test örneği, kaynak ve ADR bağlantısı.

Başlangıç kataloğu:
- Kinematik: konum, hız, ivme; türev ve integrasyon; analitik serbest düşme.
- Lineer cebir: vektörler, normlar, matris çarpımı; `nalgebra`.
- Veri doğrulama: tip sistemleri, invariant'lar, sonlu sayı kontrolleri; `Serde`.
- İstatistik: ortalama, varyans, standartlaştırma; eğitim istatistikleriyle normalizasyon.
- Sayısal analiz: zaman ayrıklaştırma, yuvarlama hatası, hata birikimi.
- Optimizasyon: MSE, gradyan, geri yayılım, AdamW; `Burn`.
- Değerlendirme: RMSE, MAE, rollout ve baseline karşılaştırması.
- Geometri ve renk (ileriki sürümler): uzaysal dönüşümler, yüzey normal vektörleri, renk uzayı dönüşümleri.

**Yöntemsel şeffaflık**, modelin tekil kararlarının açıklanmasıyla aynı şey değildir; model davranışının açıklanabilirliği için ayrıca özellik duyarlılığı ve ablation testleri gerekir.

## 13. İzlenebilirlik, manifest ve yaşayan manifesto
Her deney `run_id` alır. Manifestte: kod commit'i, Blender/Rust/Burn/Polars sürümleri, OS/CPU/GPU, seed, simülasyon ayarları, veri seti hash, veri şeması, feature sırası, normalizasyon, hiperparametreler, metrikler, hata raporları ve çıktı dosyaları. SHA-256 bütünlük kontrolüdür, gizlilik veya kaynak doğrulaması sağlamaz. Gizlilik için şifreleme, kaynak doğrulaması için imza gerekebilir.

`docs/manifesto.md`: ilke, gerekçe, kapsam, ölçülebilir kabul kriteri, değişiklik yetkisi. `docs/adr/0001-*.md`: bağlam, alternatifler, seçilen karar, avantaj/dezavantaj, kanıt, uyumluluk etkisi, geri alma yolu. Manifesto yaşayan belgedir; iyi kanıtla karar değişebilir. A–E kapıları: sözleşme, veri, eğitim, bilimsel değerlendirme, taşınabilirlik.

## 14. Testler ve aşama planı
**Aşama 0:** Sistem ve SSD kontrolü; Git/Rust/Blender kurulumu.
**Aşama 1:** Cargo Workspace + schema/ingest/validation; unit test.
**Aşama 2:** Blender'da 10 analitik simülasyon, 1200 satır JSONL; ingest smoke test.
**Aşama 3:** Polars/Parquet, veri bölme ve normalizasyon; veri sızıntısı testi.
**Aşama 4:** Burn CPU ile küçük MLP; küçük veri üzerinde overfit testi; sonra daha büyük eğitim verisi.
**Aşama 5:** Analitik ve Blender solver referansı, rollout 10/30/60, RMSE.
**Aşama 6:** CPU/Metal doğruluk ve hız karşılaştırması, RAM/swap ve I/O ölçümleri.
**Aşama 7:** Blender'da tahmin ve referans yörüngelerini görselleştirme; rapor/manifest.
**Aşama 8:** Renk, şekil, görüntü, çoklu nesne ve uzaktan GPU gibi uzantılar için yeni ADR ve sürüm kararı.

## 15. Başlangıç güvenlik ve operasyon kuralları
- Ham veriyi değiştirmeden sakla; işlenmiş veriyi yeni dizine yaz.
- Kodu Git ile izle, büyük veri dosyalarını yanlışlıkla Git'e ekleme (`.gitignore`).
- Harici SSD çıkarılırsa deney otomatik olarak başarısız olsun; sessiz veri yönlendirmesi olmasın.
- Disk doluluğu ve RAM/swap izle (`df -h`, Activity Monitor).
- Buluta veri yükleme ayrı, açık bir karar ve erişim kontrolü gerektirsin.
- Verinin kaynağı, lisansı, simülasyon koşulları ve dönüşüm geçmişi belgeli olsun.
- SSD'den bağımsız bir yedekleme stratejisi kur.

## 16. İlk gün yapılacaklar (uygulama kontrolü)
1. `uname -m`, `xcode-select`, `rustc`, `cargo`, Blender CLI sürümlerini doğrula.
2. SSD'yi bağla, adını ve boş alanı doğrula; `DATA_ROOT` tanımla.
3. `~/Projects/physics-ai` Cargo Workspace oluştur; `cargo test --workspace` çalıştır.
4. JSONL şema alanlarını onayla; mock kayıtlarla doğrulama testlerini yaz.
5. Blender smoke script'ini çalıştır; 1200 JSONL satırı üret.
6. Rust ingest ile satır sayısını, veri aralıklarını ve hata raporlarını doğrula.
7. Test sonucu, sürümler, commit ve kullanılan yolları ilk `run_id` altında kaydet.

**Önemli durum notu:** Bu belge kurulum ve geliştirme planıdır; örnekler proje kodunun tamamlandığı veya M2 üzerinde test edildiği anlamına gelmez. Gerçek uygulama sırasında kütüphane sürümleri ve API uyumluluğu ayrıca doğrulanacaktır.
