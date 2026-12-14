#!/usr/bin/env bash
# Sau khi tháo GPU: các phép đo còn làm được trên CPU (không học thêm). Chạy trong tmux khkt.
#     tmux new -d -s khkt -n cpu 'bash scripts/chay_cpu_dot4.sh'
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export VISLIM_ROOT="${VISLIM_ROOT:-$(cd .. && pwd)/khkt}"
export CUDA_VISIBLE_DEVICES=""
TONG="$VISLIM_ROOT/logs/cpu_dot4__$(date +%Y%m%d_%H%M%S).log"
buoc() {
    echo "########## $(date '+%F %T')  $*" | tee -a "$TONG"
    python "$@" 2>&1 | grep --line-buffered -v -E "it/s\]$" | tee -a "$TONG"
    echo "########## xong (${PIPESTATUS[0]}) $*" | tee -a "$TONG"
}
P=vislim_e12f50_d4_thanh_thay-medium
# 1. CH2 công bằng: thanh vs dolon ở nấc 2 rồi nấc 1
buoc scripts/do_cpu_dot4.py --cap nac2
buoc scripts/do_cpu_dot4.py --cap nac1
# 2. Bản tí hon: cắt từ vựng + lượng tử 4 bit thật (QAT vs không QAT)
buoc thi_nghiem/05_cat_tu_vung.py --checkpoint ${P}_qat-q4k,$P --batch 8
buoc thi_nghiem/06_luong_tu_hoa.py --checkpoint ${P}_qat-q4k_tv,${P}_tv --dinh_dang q4k_emb8,q5_1 --batch 8
echo "CPU ĐỢT 4 XONG $(date '+%F %T')" | tee -a "$TONG"
