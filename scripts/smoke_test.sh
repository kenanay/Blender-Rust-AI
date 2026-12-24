#!/bin/zsh
#
# Smoke Test Script
# Blender-Rust-AI projesi için uçtan uca smoke test
#
# Yazar: Kenan AY
# Kullanım: ./scripts/smoke_test.sh
#

set -e          # Hata durumunda çık
set -o pipefail # Pipe hatalarını yakala
set -u          # Tanımsız değişkenleri yakala

# Renkli çıktı
GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo "${BLUE}============================================================${NC}"
echo "${BLUE}  Blender-Rust-AI Smoke Test${NC}"
echo "${BLUE}============================================================${NC}"
echo

# Çevre değişkenlerini kontrol et
if [ -z "${DATA_ROOT:-}" ]; then
    echo "${YELLOW}⚠️  DATA_ROOT tanımlı değil, varsayılan kullanılıyor${NC}"
    export DATA_ROOT="/Volumes/KENANAY/physics-ai-data"
fi

# RUN_ID oluştur (saniye + PID ile benzersizlik)
if [ -z "${RUN_ID:-}" ]; then
    export RUN_ID="smoke_$(date +%Y%m%d_%H%M%S)_$$"
fi

echo "${BLUE}Veri klasörü:${NC} $DATA_ROOT"
echo "${BLUE}Run ID:${NC} $RUN_ID"
echo

# SSD bağlı mı kontrol et
if [ ! -d "$DATA_ROOT" ]; then
    echo "${RED}❌ Hata: DATA_ROOT dizini bulunamadı: $DATA_ROOT${NC}"
    echo "${YELLOW}   SSD bağlı olduğundan emin olun.${NC}"
    exit 1
fi

# Proje kök dizini (script konumundan taşınabilir biçimde çöz)
PROJECT_ROOT=$(cd -- "$(dirname -- "$0")/.." && pwd)

# ExFAT üzerinde Cargo linker/hard-link sorunlarını önle.
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/Library/Caches/Blender-Rust-AI/target}"

echo "${GREEN}[1/6] Rust testleri çalıştırılıyor...${NC}"
cd "$PROJECT_ROOT"
cargo test --workspace --quiet
echo "${GREEN}      ✅ Tüm Rust testleri geçti${NC}"
echo

echo "${GREEN}[2/6] Blender simülasyonu üretiliyor...${NC}"
BLENDER_OUTPUT=$(/Applications/Blender.app/Contents/MacOS/Blender \
    --background --python-exit-code 1 \
    --python "$PROJECT_ROOT/blender/generate_smoke.py" \
    2>&1)

# Blender çıktısını kontrol et
echo "$BLENDER_OUTPUT" | grep -E "(Run ID|Simülasyon|kayıt|SMOKE_JSONL|RUN_ID|✅)"

# Blender'dan dönen run_id'yi yakala (eğer script sağladıysa)
ACTUAL_RUN_ID=$(echo "$BLENDER_OUTPUT" | grep "^RUN_ID" | awk '{print $2}')

if [ -n "$ACTUAL_RUN_ID" ]; then
    echo "${BLUE}Blender tarafından kullanılan RUN_ID: $ACTUAL_RUN_ID${NC}"
    export RUN_ID="$ACTUAL_RUN_ID"
fi

echo "${GREEN}      ✅ Simülasyon verileri oluşturuldu${NC}"
echo

# YENİ: run_id ile oluşturulan dosyayı kullan
JSONL_FILE="$DATA_ROOT/raw/smoke-v1/smoke_${RUN_ID}.jsonl"

# Dosyanın varlığını kontrol et
if [ ! -f "$JSONL_FILE" ]; then
    echo "${RED}❌ HATA: Beklenen JSONL dosyası bulunamadı${NC}"
    echo "${RED}   Beklenen: $JSONL_FILE${NC}"
    echo "${YELLOW}   Mevcut dosyalar:${NC}"
    ls -lh "$DATA_ROOT/raw/smoke-v1/" | grep "smoke_"
    exit 1
fi

echo "${BLUE}Doğrulanacak dosya:${NC} $JSONL_FILE"
echo

echo "${GREEN}[3/6] JSONL dosyası doğrulanıyor...${NC}"
cargo run --quiet --bin physics-ai-cli -- validate "$JSONL_FILE"
echo

echo "${GREEN}[4/6] İstatistikler hesaplanıyor...${NC}"
cargo run --quiet --bin physics-ai-cli -- stats "$JSONL_FILE"
echo

RUN_DIR="$PROJECT_ROOT/output/runs/$RUN_ID"
echo "${GREEN}[5/6] Deney verileri hazırlanıyor...${NC}"
cargo run --quiet --bin physics-ai-cli -- prepare "$JSONL_FILE" "$RUN_DIR"
echo

echo "${GREEN}[6/6] Dosya bilgileri:${NC}"
RECORD_COUNT=$(wc -l < "$JSONL_FILE")
FILE_SIZE=$(du -h "$JSONL_FILE" | cut -f1)
echo "      Satır sayısı: $RECORD_COUNT"
echo "      Dosya boyutu: $FILE_SIZE"
echo "      Dosya yolu:   $JSONL_FILE"
echo "      Run ID:       $RUN_ID"
echo "      Deney dizini: $RUN_DIR"

# Manifest dosyasını kontrol et
MANIFEST_FILE="$DATA_ROOT/raw/smoke-v1/manifest_${RUN_ID}.json"
if [ -f "$MANIFEST_FILE" ]; then
    echo "      Manifest:     $MANIFEST_FILE ✅"
else
    echo "${RED}      Manifest bulunamadı: $MANIFEST_FILE${NC}"
    exit 1
fi
echo

# Beklenen kayıt sayısını doğrula
EXPECTED_RECORDS=$(python3 - "$MANIFEST_FILE" <<'PYTHON'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as manifest:
    params = json.load(manifest)["parameters"]
print(params["num_simulations"] * params["num_frames"])
PYTHON
)
if [ "$RECORD_COUNT" -ne "$EXPECTED_RECORDS" ]; then
    echo "${RED}❌ UYARI: Kayıt sayısı beklenenle uyuşmuyor${NC}"
    echo "${RED}   Beklenen: $EXPECTED_RECORDS, Bulunan: $RECORD_COUNT${NC}"
    exit 1
fi

echo "${BLUE}============================================================${NC}"
echo "${GREEN}✅ Smoke test başarıyla tamamlandı!${NC}"
echo "${BLUE}============================================================${NC}"
echo
echo "${BLUE}Test Özeti:${NC}"
echo "  • Rust workspace testleri geçti"
echo "  • Yeni veri: $RECORD_COUNT kayıt"
echo "  • Doğrulama: 0 hata"
echo "  • Run ID: $RUN_ID"
echo "  • Manifestli deney: $RUN_DIR"
echo
echo "${YELLOW}Sonraki adımlar:${NC}"
echo "  • Eğit: cargo run --bin physics-ai-cli -- smoke-test \"$RUN_DIR\""
echo "  • Değerlendir: cargo run --bin physics-ai-cli -- evaluate \"$RUN_DIR/best_model.bin\""
echo
