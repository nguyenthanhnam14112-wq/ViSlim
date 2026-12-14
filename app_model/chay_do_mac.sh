#!/usr/bin/env bash
# Hàng đợi đo trên Mac (ONNX Runtime CPU) sau khi server mất GPU. Mỗi mô hình: xuất ONNX (encoder nhận audio) -> WER toàn valid.
cd "$(dirname "$0")"
export VISLIM_ROOT="${VISLIM_ROOT:-$(cd "$(dirname "$0")/.." && pwd)/khkt}"
PY=../.venv_app/bin/python
CK=$VISLIM_ROOT/checkpoints
while pgrep -f "do_wer_app.py vislim_app_q4 0" >/dev/null; do sleep 30; done
for tc in thanh dolon; do for nac in nac_e12_d8_k2304 nac_e12_d6_k1536; do
  ten=${tc}_${nac}_fp32
  $PY xuat_sherpa.py --app --bit 32 --checkpoint $CK/vislim_e12f50_d4_${tc}_thay-medium__${nac}__tot_nhat --ra $ten 2>&1 | grep -E "MB|Δlogits|Error"
  rm -f $ten/*.fp32.onnx
  $PY do_wer_app.py $ten 0 8 2>&1 | grep -v -iE "warn|redirect" | tail -16
done; done
# PTQ 4 bit (không QAT) của bản tí hon -> tách lợi ích của QAT
$PY xuat_sherpa.py --app --bit 4 --checkpoint $CK/vislim_e12f50_d4_thanh_thay-medium --ra vislim_ptq_q4 2>&1 | grep -E "MB|Δlogits|Error"
rm -f vislim_ptq_q4/*.fp32.onnx
$PY do_wer_app.py vislim_ptq_q4 0 8 2>&1 | grep -v -iE "warn|redirect" | tail -16
echo HANG_DOI_MAC_XONG
