#!/usr/bin/env bash
# CHẠY TỪ ĐẦU TỚI CUỐI trên server. Đứng trong thư mục dự án (có vislim/, thi_nghiem/) rồi:
#     bash bat_dau.sh          # cài (nếu chưa) -> thử mã bằng dữ liệu giả -> tải valid+test -> thử nhanh -> CHẠY THẬT 00..07
#     bash bat_dau.sh thu      # dừng sau các bước thử (chưa chạy thật)
# Nên chạy trong tmux. Dữ liệu để ở $VISLIM_ROOT (mặc định: thư mục khkt nằm cạnh thư mục mã, vd ~/vislim/khkt).
set -euo pipefail
cd "$(dirname "$0")"
export VISLIM_ROOT="${VISLIM_ROOT:-$(cd .. && pwd)/khkt}"   # mặc định: thư mục khkt cạnh thư mục mã
echo "Dự án: $PWD · dữ liệu: $VISLIM_ROOT"

if [ ! -x .venv/bin/python ]; then
    echo "== 1/5 Cài môi trường =="
    bash scripts/cai_dat.sh
fi
source .venv/bin/activate
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv || true

echo "== 2/5 Thử mã bằng dữ liệu giả + mô hình tí hon (bắt lỗi, ~5 phút) =="
bash scripts/kiem_thu/chay_thu.sh

echo "== 3/5 Tải ViMD valid + test từ Hugging Face (~15 phút) =="
python thi_nghiem/00_tai_du_lieu.py --split valid,test

echo "== 4/5 Chạy thử toàn chuỗi trên dữ liệu thật, ít câu (~15 phút) =="
bash chay_tat_ca.sh --nhanh

if [ "${1:-}" = "thu" ]; then
    echo "Dừng sau bước thử. Chạy thật:  bash chay_tat_ca.sh"
    exit 0
fi

echo "== 5/5 CHẠY THẬT 00..07 (tự tải train ~48 GB trước) =="
bash chay_tat_ca.sh
