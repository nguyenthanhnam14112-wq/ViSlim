#!/usr/bin/env bash
# Đợt 2 (2026-09-15): phục hồi DÀI (12k bước ≈ 12 epoch, SpecAugment + tốc độ, 0.8·CE + 1.0·KL) thay cho 2k bước của đợt 1,
# kèm ablation thầy small vs medium trên cùng một ứng viên, rồi cắt từ vựng (05) -> lượng tử chỉ trọng số (06) -> tổng hợp (07).
# Kết quả đợt 1 đã được chép sang khkt/results__dot1 và khkt/checkpoints_dot1 để so sánh 2k vs 12k bước.
#
#     tmux new -d -s vislim2 'bash scripts/chay_dot2.sh'     # theo dõi: tmux a -t vislim2 · log: khkt/logs/dot2__*.log
# Từng bước lỗi thì bỏ qua bước đó và chạy tiếp (không set -e) để GPU không đứng chờ.
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export VISLIM_ROOT="${VISLIM_ROOT:-$(cd .. && pwd)/khkt}"
mkdir -p "$VISLIM_ROOT/logs"
TONG="$VISLIM_ROOT/logs/dot2__$(date +%Y%m%d_%H%M%S).log"
echo "Đợt 2 · log tổng: $TONG" | tee "$TONG"

buoc() {
    echo | tee -a "$TONG"
    echo "########## $(date '+%F %T')  $*" | tee -a "$TONG"
    python "$@" 2>&1 | grep --line-buffered -v -E "it/s\]$" | tee -a "$TONG"
    echo "########## xong ($?) $*" | tee -a "$TONG"
}

# 1. Ứng viên chính, thầy small (12k bước) — trả lời "học đủ lâu thì phục hồi được bao nhiêu?"
buoc thi_nghiem/04_cat_va_phuc_hoi.py --ung_vien e12_d4
# 2. Cùng ứng viên, thầy medium — ablation "thầy lớn hơn giúp thêm bao nhiêu?"
buoc thi_nghiem/04_cat_va_phuc_hoi.py --ung_vien e12_d4 --thay vinai/PhoWhisper-medium
# 3. Ứng viên an toàn cho mốc 120 MB (Q5_1 ≈ 115 MB) và ứng viên cắt dần cho mốc nhỏ hơn
buoc thi_nghiem/04_cat_va_phuc_hoi.py --ung_vien e12_d6,e12_d3_dan,e10_d4_dan
# 4. Cắt từ vựng (gốc, base, tiny, mọi vislim_*) -> lượng tử chỉ trọng số trên toàn valid -> tổng hợp
buoc thi_nghiem/05_cat_tu_vung.py
buoc thi_nghiem/06_luong_tu_hoa.py
buoc thi_nghiem/07_so_sanh_tong_hop.py

echo | tee -a "$TONG"
echo "ĐỢT 2 HOÀN TẤT $(date '+%F %T') · đọc $VISLIM_ROOT/results/07_so_sanh_tong_hop/KET_LUAN.txt" | tee -a "$TONG"
