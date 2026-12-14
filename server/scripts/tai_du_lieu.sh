#!/usr/bin/env bash
# Tải thư mục khkt từ Google Drive về server rồi giải nén mọi file .zip / .tar.gz bên trong.
#     bash scripts/tai_du_lieu.sh <URL_hoac_ID> [thu_muc_dich]
#     VISLIM_DRIVE_URL=<URL_hoac_ID> bash scripts/tai_du_lieu.sh
#
# Lưu ý giấy phép: Dữ liệu ViMD (CC-BY-NC-ND) KHÔNG được phân phối lại trong repo này.
# Người dùng cần tự tải bộ dữ liệu từ nguồn gốc của tác giả rồi đặt vào $VISLIM_ROOT/data/ViMD_Data.
set -euo pipefail
NGUON="${1:-${VISLIM_DRIVE_URL:-}}"
DICH="${2:-${VISLIM_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)/khkt}}"

if [[ -z "$NGUON" ]]; then
    echo "Lỗi: Chưa cung cấp URL/ID thư mục dữ liệu (tham số \$1 hoặc biến VISLIM_DRIVE_URL)."
    echo "Cách dùng: bash scripts/tai_du_lieu.sh <URL_hoac_ID> [thu_muc_dich]"
    echo "Lưu ý: Bộ dữ liệu ViMD thuộc giấy phép CC-BY-NC-ND, vui lòng tải trực tiếp từ nguồn gốc của tác giả."
    exit 1
fi

python3 -m pip show gdown >/dev/null 2>&1 || python3 -m pip install --quiet gdown

echo "== Tải $NGUON -> $DICH =="
mkdir -p "$DICH"
# gdown tải cả cây thư mục; --remaining-ok cho phép thư mục > 50 file; --continue bỏ qua file đã có
gdown --folder "$NGUON" -O "$DICH" --remaining-ok --continue

echo "== Giải nén =="
find "$DICH" -type f \( -name '*.zip' -o -name '*.tar.gz' -o -name '*.tgz' \) | while read -r f; do
    d="$(dirname "$f")"
    echo "  $f"
    case "$f" in
        *.zip)          unzip -oq "$f" -d "$d" ;;
        *.tar.gz|*.tgz) tar -xzf "$f" -C "$d" ;;
    esac
done

echo "== Kiểm tra cấu trúc =="
for s in train valid test; do
    n=$(find "$DICH/data/ViMD_Data/$s" -name '*.wav' 2>/dev/null | wc -l)
    echo "  $s: $n file wav · $(ls "$DICH/data/ViMD_Data/$s" 2>/dev/null | grep -c csv) file csv"
done
echo "  (ViMD: train 15023 · valid 1900 · test 2026)"
du -sh "$DICH"/* 2>/dev/null || true
echo
echo "Nếu thư mục dữ liệu nằm chỗ khác (vd \$DICH/khkt/data), chuyển vào đúng \$DICH/data/ViMD_Data/{train,valid,test}"
