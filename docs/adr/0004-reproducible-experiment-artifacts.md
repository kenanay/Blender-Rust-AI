# ADR-0004: Tekrarlanabilir ve İzole Deney Artefaktları

**Tarih:** 8 Kasım 2026  
**Durum:** Kabul edildi

## Bağlam

Önceki Aşama 4 akışı bütün veri, model ve metrikleri `output/smoke_test`
altında tutuyordu. Yeni bir hazırlama veya eğitim çalışması önceki dosyalarla
karışabiliyor; kullanılan veri, split, seed ve modelin birbirine ait olduğu
kanıtlanamıyordu. Rollout ayrıca Parquet'teki fiziksel sütun sırasına güveniyor
ve kesintili frame dizilerini ardışık kabul edebiliyordu.

## Karar

- Her deney benzersiz ve başlangıçta boş bir `output/runs/<run_id>` dizininde yaşar.
- `prepare`, artefakt üretmeden önce kaynak JSONL'nin bütün doğrulamasını zorunlu yapar.
- `manifest.json`; kaynak/artefakt SHA-256 değerlerini ve boyutlarını, uygulama
  sürümünü, model mimarisini, feature/target sırasını, split oranı ve seed'lerini,
  model seed'ini, Git commit/dirty durumunu ve her split'in simülasyon kimliklerini kaydeder.
- Eğitim, değerlendirme ve rollout başlamadan önce ilgili artefaktların hash ve
  boyutları manifest ile karşılaştırılır. Uyuşmazlıkta işlem durdurulur.
- Rollout özellikleri yalnızca `MODEL_INPUT_FEATURES` sözleşmesi sırasıyla okunur.
- `(simulation_id, object_id)` dizileri frame boşluklarında ayrı segmentlere bölünür.
- Analitik veri için sabit ivme denklemi bağımsız baseline olarak test metriğine eklenir.

## Sonuçlar

Deneyler birbirinin modelini veya verisini sessizce kullanamaz. Bir sonuç;
kaynak veri, split, normalizasyon, model ve metrik dosyalarıyla tek dizinde yeniden
incelenebilir. Bilerek değiştirilen bir artefakt sonraki aşamalarda reddedilir.
Analitik baseline, öğrenilen modelin yalnızca kendi kaybına göre değil bilinen fizik
denklemine göre de yorumlanmasını sağlar.
