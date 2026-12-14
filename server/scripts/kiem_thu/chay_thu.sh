#!/usr/bin/env bash
# Chạy thử toàn chuỗi bằng DỮ LIỆU GIẢ + MÔ HÌNH TÍ HON (CPU cũng được, vài phút) — chỉ để bắt lỗi mã, không có ý nghĩa khoa học.
#     bash scripts/kiem_thu/chay_thu.sh                 # tất cả các bước
#     bash scripts/kiem_thu/chay_thu.sh 04_cat_va_phuc_hoi.py
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -d .venv ] && source .venv/bin/activate
export VISLIM_ROOT="${VISLIM_ROOT_GIA:-/tmp/vislim_gia}"
export VISLIM_MO_HINH=$VISLIM_ROOT/model/ti_hon_small
export VISLIM_MO_HINH_BASE=$VISLIM_ROOT/model/ti_hon_base
export VISLIM_MO_HINH_TINY=$VISLIM_ROOT/model/ti_hon_tiny
[ -d "$VISLIM_ROOT/model/ti_hon_small" ] || python scripts/kiem_thu/tao_du_lieu_gia.py "$VISLIM_ROOT"
python scripts/kiem_thu/test_co_che.py
CAC_BUOC="${*:-00_kiem_tra_moi_truong.py 01_baseline.py 02_ban_do_do_nhay.py 03_duong_cong_danh_doi.py 04_cat_va_phuc_hoi.py 05_cat_tu_vung.py 06_luong_tu_hoa.py 07_so_sanh_tong_hop.py 08_danh_gia_test.py}"
for sc in $CAC_BUOC; do
  echo "################ $sc"
  python "thi_nghiem/$sc" --nhanh --batch 4
done
echo "CHUỖI THỬ CHẠY THÔNG."
