#!/usr/bin/env bash
# Cài môi trường trên server Linux có GPU (đã có driver NVIDIA). Chạy MỘT lần:
#     bash scripts/cai_dat.sh
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== Python =="
python3 --version
if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv || { echo "Thiếu python3-venv. Chạy:  sudo apt install -y python3-venv   rồi chạy lại."; exit 1; }
fi
source .venv/bin/activate
pip install --upgrade pip wheel

echo "== PyTorch 2.6 (CUDA 12.4; chạy được trên driver 535 nhờ tương thích phiên bản phụ của CUDA 12) =="
# Cần torch >= 2.6: transformers từ chối nạp checkpoint .bin (PhoWhisper chỉ có .bin) với torch cũ hơn (CVE-2025-32434)
pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124

echo "== Thư viện còn lại =="
pip install -r requirements.txt

echo "== Kiểm tra =="
python - <<'EOF'
import torch, transformers, peft
print('torch', torch.__version__, '| CUDA', torch.version.cuda, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'KHÔNG THẤY')
print('transformers', transformers.__version__, '| peft', peft.__version__)
print('engine INT8:', torch.backends.quantized.supported_engines)
assert torch.cuda.is_available(), 'torch không thấy GPU — kiểm tra nvidia-smi và bản torch'
EOF
echo
echo "Xong. Mỗi lần mở terminal mới:  source .venv/bin/activate"
