#!/usr/bin/env bash
# Đợt 5 (2026-10-22, GPU thuê V100 32 GB): hoàn tất CH2 sau khi server cũ mất GPU.
#   1. Đường cong phục hồi: cắt MỘT LẦN theo 4 tiêu chí rồi học lại 4.000 bước, đo WER theo số bước (~6 giờ)
#   2. Chạy lại 'dolon' cắt dần tới nấc cuối (đợt 4 bị ngắt ở bước 3.880/6.000) + cắt từ vựng + lượng tử + tổng hợp (~5 giờ)
#   3. 'ce' cắt dần, bản chính e12f75_d8 + QAT 4 bit, small + QAT 3 bit (~10 giờ)
#     tmux new -d -s khkt 'bash scripts/chay_dot5.sh'
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export VISLIM_ROOT="${VISLIM_ROOT:-$(cd .. && pwd)/khkt}"
mkdir -p "$VISLIM_ROOT/logs"
TONG="$VISLIM_ROOT/logs/dot5__$(date +%Y%m%d_%H%M%S).log"
THAY="--thay vinai/PhoWhisper-medium"
M=_thay-medium
P=vislim_e12f50_d4
echo "Đợt 5 · log tổng: $TONG · bắt đầu $(date '+%F %T')" | tee "$TONG"

buoc() {
    echo | tee -a "$TONG"
    echo "########## $(date '+%F %T')  $*" | tee -a "$TONG"
    python "$@" 2>&1 | grep --line-buffered -v -E "it/s\]$" | tee -a "$TONG"
    local rc=${PIPESTATUS[0]}
    echo "########## xong ($rc) $*" | tee -a "$TONG"
    return $rc
}

# 1. Đường cong phục hồi (ưu tiên cao nhất: rẻ, trả lời trực tiếp "thanh điệu giúp phục hồi nhanh hơn?")
buoc thi_nghiem/12_duong_cong_phuc_hoi.py --tieu_chi thanh,dolon,ngaunhien,ce

# 2. Hoàn tất dolon cắt dần ở kích thước cuối -> so cùng cỡ với thanh (đã có từ đợt 4)
buoc thi_nghiem/04_cat_va_phuc_hoi.py --ung_vien e12f50_d4_dolon $THAY --ghi_de
buoc thi_nghiem/05_cat_tu_vung.py --checkpoint ${P}_dolon$M
buoc thi_nghiem/06_luong_tu_hoa.py --dinh_dang q8_0,q5_1,q4_k,q4k_emb8 --checkpoint ${P}_dolon${M}_tv

# 3. Tách đóng góp thành phần thanh điệu (ce cắt dần), bản chính lớn hơn + QAT, đối chứng chỉ lượng tử + QAT
buoc thi_nghiem/04_cat_va_phuc_hoi.py --ung_vien e12f50_d4_ce $THAY
buoc thi_nghiem/04_cat_va_phuc_hoi.py --ung_vien e12f75_d8_thanh $THAY --qat q4_k
buoc thi_nghiem/04_cat_va_phuc_hoi.py --tu_checkpoint ft_phowhisper-small_thay-medium $THAY --qat q3_k
buoc thi_nghiem/05_cat_tu_vung.py --checkpoint ${P}_ce$M,vislim_e12f75_d8_thanh$M,vislim_e12f75_d8_thanh${M}_qat-q4k,ft_phowhisper-small${M}_qat-q3k
buoc thi_nghiem/06_luong_tu_hoa.py --dinh_dang q8_0,q5_1,q4_k,q4k_emb8,q3k_emb8 \
  --checkpoint ${P}_ce${M}_tv,vislim_e12f75_d8_thanh${M}_tv,vislim_e12f75_d8_thanh${M}_qat-q4k_tv,ft_phowhisper-small${M}_qat-q3k_tv

echo | tee -a "$TONG"
echo "ĐỢT 5 HOÀN TẤT $(date '+%F %T')" | tee -a "$TONG"
