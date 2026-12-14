#!/usr/bin/env bash
# Đợt 4 (2026-10-06): CHỨNG MINH cắt + lượng tử có nhận biết thanh điệu thắng cách mù, và ra ViSlim v3 nhỏ hơn + tốt hơn.
#
#   CH2  cắt tỉa: e12f50_d4 (giữ 50 % kênh FFN encoder, decoder 12 -> 4) với 4 tiêu chí, CÙNG lịch cắt dần, CÙNG
#        công thức học (thầy medium, 12000 bước, SpecAugment + tốc độ) — chỉ khác cách chọn phần bỏ:
#          thanh (đề xuất) · ce (bỏ phần thanh) · dolon (mù: độ lớn trọng số) · ngaunhien (mù: ngẫu nhiên)
#   CH2b lượng tử hoá hỗn hợp có nhận biết thanh điệu vs chia đều / chia mù, cùng dung lượng (09, không cần học)
#   SP   ViSlim v3 = cắt có thanh điệu + QAT 4 bit; đối chứng "chỉ lượng tử" mạnh nhất = small fine-tune + QAT 3 bit
#
#     tmux new -d -s khkt 'bash scripts/chay_dot4.sh'      # theo dõi: tmux a -t khkt · log: khkt/logs/dot4__*.log
# Thứ tự = thứ tự ưu tiên; bước lỗi thì bỏ qua, chạy tiếp. Chạy lại script thì checkpoint đã có được dùng lại.
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export VISLIM_ROOT="${VISLIM_ROOT:-$(cd .. && pwd)/khkt}"
mkdir -p "$VISLIM_ROOT/logs"
TONG="$VISLIM_ROOT/logs/dot4__$(date +%Y%m%d_%H%M%S).log"
THAY="--thay vinai/PhoWhisper-medium"
DD="q8_0,q5_1,q4_k,q4k_emb8,q3k_emb8,enc3k_dec4k"
echo "Đợt 4 · log tổng: $TONG · bắt đầu $(date '+%F %T')" | tee "$TONG"

buoc() {
    echo | tee -a "$TONG"
    echo "########## $(date '+%F %T')  $*" | tee -a "$TONG"
    python "$@" 2>&1 | grep --line-buffered -v -E "it/s\]$" | tee -a "$TONG"
    local rc=${PIPESTATUS[0]}
    echo "########## xong ($rc) $*" | tee -a "$TONG"
    return $rc
}

P=vislim_e12f50_d4          # họ chứng minh
M=_thay-medium

# 0. Lượng tử hoá hỗn hợp có thanh điệu trên các mô hình đã có (không học, ~1 giờ) — có kết quả CH2b sớm
buoc thi_nghiem/09_luong_tu_hon_hop_thanh.py --checkpoint vislim_e12_d3_dan_thay-medium_tv,ft_phowhisper-small_thay-medium_tv

# 1. CH2 — ba ứng viên quan trọng nhất (đề xuất kèm QAT -> bản tí hon), rồi tổng hợp giữa chừng
buoc thi_nghiem/04_cat_va_phuc_hoi.py --ung_vien e12f50_d4_thanh $THAY --qat q4_k
buoc thi_nghiem/04_cat_va_phuc_hoi.py --ung_vien e12f50_d4_dolon $THAY
buoc thi_nghiem/04_cat_va_phuc_hoi.py --ung_vien e12f50_d4_ce $THAY
buoc thi_nghiem/05_cat_tu_vung.py --checkpoint ${P}_thanh$M,${P}_thanh${M}_qat-q4k,${P}_dolon$M,${P}_ce$M
buoc thi_nghiem/06_luong_tu_hoa.py --dinh_dang $DD \
  --checkpoint ${P}_thanh${M}_tv,${P}_thanh${M}_qat-q4k_tv,${P}_dolon${M}_tv,${P}_ce${M}_tv
buoc thi_nghiem/10_tong_hop_dot4.py

# 2. Sản phẩm chính ViSlim v3: giữ 75 % kênh FFN encoder, decoder 12 -> 8, tiêu chí thanh điệu, + QAT 4 bit (~85–90 MB)
buoc thi_nghiem/04_cat_va_phuc_hoi.py --ung_vien e12f75_d8_thanh $THAY --qat q4_k
# 3. Đối chứng "chỉ lượng tử" mạnh nhất: small fine-tune (không cắt) + QAT 3 bit -> cùng cỡ ~90 MB
buoc thi_nghiem/04_cat_va_phuc_hoi.py --tu_checkpoint ft_phowhisper-small_thay-medium $THAY --qat q3_k
# 4. Mốc sàn ngẫu nhiên cho CH2
buoc thi_nghiem/04_cat_va_phuc_hoi.py --ung_vien e12f50_d4_ngaunhien $THAY

# 5. Cắt từ vựng + lượng tử + hỗn hợp + tổng hợp cuối
buoc thi_nghiem/05_cat_tu_vung.py --checkpoint vislim_e12f75_d8_thanh$M,vislim_e12f75_d8_thanh${M}_qat-q4k,ft_phowhisper-small${M}_qat-q3k,${P}_ngaunhien$M
buoc thi_nghiem/06_luong_tu_hoa.py --dinh_dang $DD \
  --checkpoint vislim_e12f75_d8_thanh${M}_tv,vislim_e12f75_d8_thanh${M}_qat-q4k_tv,ft_phowhisper-small${M}_qat-q3k_tv,${P}_ngaunhien${M}_tv,ft_phowhisper-small${M}_tv,ft_phowhisper-base${M}_tv
buoc thi_nghiem/09_luong_tu_hon_hop_thanh.py \
  --checkpoint vislim_e12f75_d8_thanh${M}_tv,${P}_thanh${M}_tv,vislim_e12_d3_dan_thay-medium_tv,ft_phowhisper-small_thay-medium_tv
buoc thi_nghiem/10_tong_hop_dot4.py
buoc thi_nghiem/07_so_sanh_tong_hop.py

echo | tee -a "$TONG"
echo "ĐỢT 4 HOÀN TẤT $(date '+%F %T') · đọc $VISLIM_ROOT/results/10_tong_hop_dot4/KET_LUAN_DOT4.txt" | tee -a "$TONG"
