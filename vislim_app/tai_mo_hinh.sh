#!/usr/bin/env bash
# Tải mô hình ViSlim v3 (ONNX 4 bit, 137,6 MB) từ GitHub Release về assets/models/.
# Hỗ trợ cả repo Public (dùng curl) và repo Private (dùng GitHub CLI `gh`).
# Có thể ghi đè repo bằng biến môi trường VISLIM_REPO=<owner>/<repo>
set -euo pipefail
cd "$(dirname "$0")"
TAG="${1:-v1.0}"
REPO="${VISLIM_REPO:-nguyenthanhnam14112-wq/ViSlim}"
mkdir -p assets/models
for f in encoder.onnx decoder.onnx app_config.json SHA256SUMS.txt; do
  if [[ "$f" != SHA256SUMS.txt && -s "assets/models/$f" ]]; then echo "đã có assets/models/$f"; continue; fi
  echo "tải $f ..."
  if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
    gh release download "$TAG" -R "$REPO" -p "$f" -D assets/models --clobber
  else
    curl -fL "https://github.com/$REPO/releases/download/$TAG/$f" -o "assets/models/$f"
  fi
done
cd assets/models
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c SHA256SUMS.txt && rm -f SHA256SUMS.txt
else
  shasum -a 256 -c SHA256SUMS.txt && rm -f SHA256SUMS.txt
fi
echo "Xong. Chạy: flutter pub get && flutter run"
