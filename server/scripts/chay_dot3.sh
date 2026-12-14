#!/usr/bin/env bash
# Đợt 3 (2026-09-15): mọi ứng viên học với THẦY MEDIUM (đợt 2 cho thấy thầy medium tốt hơn thầy small 2,8 điểm WER)
# + đối chứng công bằng (fine-tune không cắt cùng công thức) + ứng viên ≤ 60 MB + bản "nano" nén thẳng từ medium.
# Tự đợi đợt 2 (tmux vislim2) chạy xong rồi mới bắt đầu.
#
#     tmux new -d -s vislim3 'bash scripts/chay_dot3.sh'      # theo dõi: tmux a -t vislim3 · log: khkt/logs/dot3__*.log
# Thứ tự = thứ tự ưu tiên (dừng giữa chừng vẫn có kết quả quan trọng nhất). Bước lỗi thì bỏ qua, chạy tiếp.
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export VISLIM_ROOT="${VISLIM_ROOT:-$(cd .. && pwd)/khkt}"
mkdir -p "$VISLIM_ROOT/logs"
TONG="$VISLIM_ROOT/logs/dot3__$(date +%Y%m%d_%H%M%S).log"
THAY="--thay vinai/PhoWhisper-medium"
echo "Đợt 3 · log tổng: $TONG" | tee "$TONG"

while tmux has-session -t vislim2 2>/dev/null; do sleep 60; done
echo "đợt 2 đã xong — bắt đầu $(date '+%F %T')" | tee -a "$TONG"

buoc() {
    echo | tee -a "$TONG"
    echo "########## $(date '+%F %T')  $*" | tee -a "$TONG"
    python "$@" 2>&1 | grep --line-buffered -v -E "it/s\]$" | tee -a "$TONG"
    local rc=${PIPESTATUS[0]}
    echo "########## xong ($rc) $*" | tee -a "$TONG"
    return $rc
}

# 0. Mốc thầy: WER của PhoWhisper-medium trên valid (~15 phút)
buoc scripts/do_mo_hinh.py vinai/PhoWhisper-medium --ten phowhisper-medium_fp16 --nhom A·thầy
# 1. Ứng viên chính dự kiến: 3 tầng decoder, cắt dần, thầy medium
buoc thi_nghiem/04_cat_va_phuc_hoi.py --ung_vien e12_d3_dan $THAY
# 2. Đối chứng công bằng: small KHÔNG cắt, cùng công thức -> tách "lợi ích học ViMD" khỏi "cái giá của nén"
buoc thi_nghiem/04_cat_va_phuc_hoi.py --ung_vien e12_d12 $THAY
# 3. Đối thủ cùng cỡ ở điều kiện công bằng: base, tiny fine-tune cùng công thức
buoc thi_nghiem/04_cat_va_phuc_hoi.py --hoc_sinh vinai/PhoWhisper-base --ung_vien e6_d6 $THAY
buoc thi_nghiem/04_cat_va_phuc_hoi.py --hoc_sinh vinai/PhoWhisper-tiny --ung_vien e4_d4 $THAY
# 4. Ứng viên nhỏ hơn: e10_d4 (cắt dần cả encoder) và e8_d3 cho mốc phụ 60 MB
buoc thi_nghiem/04_cat_va_phuc_hoi.py --ung_vien e10_d4_dan $THAY
buoc thi_nghiem/04_cat_va_phuc_hoi.py --ung_vien e8_d3_dan $THAY
# 5. "Nano": nén thẳng PhoWhisper-medium xuống cỡ ViSlim (enc 24 -> 8, dec 24 -> 2), thầy là chính medium.
#    Học sinh lớn -> nếu tràn bộ nhớ GPU thì thử lại với batch nhỏ hơn (cùng batch hiệu dụng 16).
buoc thi_nghiem/04_cat_va_phuc_hoi.py --hoc_sinh vinai/PhoWhisper-medium --ung_vien e8_d2_dan $THAY \
  || buoc thi_nghiem/04_cat_va_phuc_hoi.py --hoc_sinh vinai/PhoWhisper-medium --ung_vien e8_d2_dan $THAY --batch_hl 4 --tich_luy 4 --ghi_de
# 6. Cắt từ vựng (mọi checkpoint mới) -> lượng tử chỉ trọng số -> tổng hợp
buoc thi_nghiem/05_cat_tu_vung.py
buoc thi_nghiem/06_luong_tu_hoa.py
buoc thi_nghiem/07_so_sanh_tong_hop.py

echo | tee -a "$TONG"
echo "ĐỢT 3 HOÀN TẤT $(date '+%F %T') · đọc $VISLIM_ROOT/results/07_so_sanh_tong_hop/KET_LUAN.txt" | tee -a "$TONG"
