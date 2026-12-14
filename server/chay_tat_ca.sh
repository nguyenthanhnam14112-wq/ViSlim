#!/usr/bin/env bash
# Chạy trọn chuỗi thí nghiệm 00 -> 07 (08 = test, chạy tay khi đã chốt). Dừng ngay khi một bước lỗi.
# Mọi bước tự ghi log vào $VISLIM_ROOT/logs và kết quả vào $VISLIM_ROOT/results/<bước>/.
#
#     bash chay_tat_ca.sh            # chạy thật
#     bash chay_tat_ca.sh --nhanh    # chạy thử vài phút để bắt lỗi (không dùng để báo cáo)
#
# Nên chạy trong tmux/screen để tắt SSH không mất tiến trình:  tmux new -s vislim
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
export VISLIM_ROOT="${VISLIM_ROOT:-$(cd .. && pwd)/khkt}"   # mặc định: thư mục khkt cạnh thư mục mã
THEM="${*:-}"
mkdir -p "$VISLIM_ROOT/logs"
TONG="$VISLIM_ROOT/logs/chay_tat_ca__$(date +%Y%m%d_%H%M%S).log"
echo "Gốc dữ liệu: $VISLIM_ROOT · log tổng: $TONG" | tee "$TONG"

buoc() {
    echo | tee -a "$TONG"
    echo "########## $(date '+%F %T')  $1 $THEM" | tee -a "$TONG"
    python "thi_nghiem/$1" $THEM 2>&1 | tee -a "$TONG"
    echo "########## xong $1" | tee -a "$TONG"
}

buoc 00_tai_du_lieu.py
buoc 00_kiem_tra_moi_truong.py
buoc 01_baseline.py
buoc 02_ban_do_do_nhay.py
buoc 03_duong_cong_danh_doi.py
buoc 04_cat_va_phuc_hoi.py
buoc 05_cat_tu_vung.py
buoc 06_luong_tu_hoa.py
buoc 07_so_sanh_tong_hop.py

echo | tee -a "$TONG"
echo "HOÀN TẤT. Đọc: $VISLIM_ROOT/results/07_so_sanh_tong_hop/KET_LUAN.txt" | tee -a "$TONG"
echo "Bước 08 (tập TEST, chỉ mở một lần): python thi_nghiem/08_danh_gia_test.py --xac_nhan" | tee -a "$TONG"
