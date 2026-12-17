# ViSlim

**Sensitivity-Guided Pruning & 4-Bit Quantization for Offline Vietnamese Multi-Dialect Speech Recognition**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/Runtime-ONNX%204--bit-005CED.svg)](https://onnxruntime.ai/)
[![Flutter](https://img.shields.io/badge/App-Flutter%20Offline-02569B.svg)](https://flutter.dev/)

[English](README.md) · [Tiếng Việt](README_VI.md)

**ViSlim** compresses `PhoWhisper-small` (**967 MB**) into a **137.6 MB** (`7×` smaller) 4-bit ONNX model (**ViSlim v3**) capable of **100% offline** Vietnamese speech recognition across Northern, Central, and Southern dialects — running **4.2× faster than real-time on CPU** (`RTF = 0.24`), shipped with the cross-platform Flutter app **ViSlim Live**.

---

## Highlights & Benchmark Results

Evaluated on the **ViMD** (Vietnamese Multi-Dialect) benchmark:

| Metric | PhoWhisper-small (Vanilla) | Full Fine-Tuned Pipeline | **ViSlim v3 (ONNX 4-bit)** |
| :--- | :---: | :---: | :---: |
| **Model Size** | 967 MB | 967 MB | **137.6 MB (`7×` smaller)** |
| **Architecture** | 12 enc / 12 dec | 12 enc / 12 dec | **12 enc (FFN 2304) / 8 dec · 151.5M params · 1,971 tokens** |
| **ViMD Test WER** | 14.02% | 9.65% | **9.89%** *(no statistically significant drop vs. 967 MB; -4.13 pts vs. vanilla)* |
| **ViMD Val WER (95% CI)** | 15.27% | — | **10.96%** *(10.57–11.36: North 8.95 · Central 13.34 · South 11.17)* |
| **CPU Inference Speed** | — | — | **RTF 0.24** *(4.2× real-time on Apple M1 Pro CPU, 8 threads, offline)* |

- **Diagnostic / Sensitivity-Guided Pruning:** Achieves ~1.0 percentage point lower WER than magnitude-based or random pruning (statistically significant), with zero degenerate repetitions.
- **Privacy-First On-Device App (`ViSlim Live`):** Audio never leaves the device (`encoder.onnx` 73.9 MB + `decoder.onnx` 63.6 MB) — runs 100% offline in airplane mode to **prevent unauthorized voice data collection/leaks**, enhance **data safety**, and enable **personalized local speech processing** without cloud servers.
- **Real-World Applications & Embedded Path:** Real-time captions for **deaf/hard-of-hearing users**, **split-screen two-way conversation**, and **regional-to-standard Vietnamese translation** (`"Bữa ni mần chi?" → "Hôm nay làm gì?"`) in offline areas and **confidential settings (clinics/medical)**, targeting **embedded deployment** (smart hearing aids, low-resource devices, ethnic minority languages).

---

## Visual Overview

| ViSlim Live — Offline Captions | ViSlim Live — Conversation Mode |
| :---: | :---: |
| ![ViSlim Live Subtitles](docs/assets/app_phu_de.png) | ![ViSlim Live Conversation](docs/assets/app_hoi_thoai.png) |

| Size vs. WER Pareto Frontier | Sensitivity Map & Multi-Dialect WER |
| :---: | :---: |
| ![Pareto Frontier](docs/assets/H10_pareto_dot4.png) | ![Dialect WER](docs/assets/phuong_ngu.png) |

---

## Compression Pipeline

```mermaid
flowchart LR
    A["PhoWhisper-small (967 MB)"] --> B["Sensitivity-Guided Structured Pruning"]
    B --> C["Vocabulary Pruning (1,971 Vietnamese tokens)"]
    C --> D["4-Bit Quantization-Aware Training (QAT)"]
    D --> E["Matched-Grid 4-Bit ONNX Export (137.6 MB)"]
    E --> F["ViSlim Live (Offline Flutter CPU App · RTF 0.24)"]
```

---

## Repository Structure & Codebase Map (English)

```text
ViSlim/
├── server/          # Compression, sensitivity pruning, QAT, and evaluation pipeline
├── app_model/       # ONNX 4-bit export, matched-grid quantization & RTF/WER verification
├── vislim_app/      # ViSlim Live — Offline Flutter ASR application (Android/iOS/macOS)
├── results/         # Benchmark summary CSV + ViSlim v3 JSON evaluation logs
├── docs/assets/     # App screenshots & research charts
├── notebooks/       # Early Colab exploration notebooks (reproducible pipeline is in server/ + app_model/)
├── LICENSE          # MIT License (for source code)
└── CITATION.cff     # Academic citation metadata
```

Key modules (Vietnamese filenames preserved for backward compatibility with experiment scripts):

| Path | English Role |
| :--- | :--- |
| `server/vislim/do_nhay_tf.py` | Layer & FFN/head sensitivity profiling for Whisper encoder/decoder |
| `server/vislim/cat_tia.py` | Sensitivity-guided structured pruning (FFN width & decoder layers) |
| `server/vislim/luong_tu.py` | 4-bit Quantization-Aware Training (QAT) utilities |
| `server/vislim/danh_gia.py` | ViMD multi-dialect WER evaluation with 95% bootstrap confidence intervals |
| `app_model/xuat_sherpa.py` | Export pruned & vocab-trimmed ViSlim model to ONNX encoder/decoder |
| `app_model/nen_dung_luoi_qat.py` | Matched-grid 4-bit quantization for ONNX Runtime CPU inference |
| `app_model/do_wer_app.py` | End-to-end ONNX WER & real-time factor (RTF) benchmark |
| `vislim_app/lib/pho_thong.dart` | Dialect-to-standard Vietnamese normalization (unit-tested in `test/pho_thong_test.dart`) |

---

## Project Status

- **Completed:** Full compression pipeline (`967 MB → 137.6 MB`), multi-dialect ViMD evaluation (`9.89%` Test WER, `RTF 0.24`), and offline Flutter app (`ViSlim Live`) with unit tests & CI.
- **In Progress:** Uploading standalone `v1.0` ONNX weights & Android APK to GitHub Releases and adding a 1-command local audio demo.

---

## Quickstart

### 1. Compression & Evaluation Pipeline (`server/`)
> Requires Python 3.10+, Linux GPU environment (tested on RTX 3090), and `torch >= 2.6.0` (required by `transformers` to safely load `.bin` checkpoints).

```bash
cd server
pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

See [server/README.md](server/README.md) for full step-by-step dataset layout and experiment scripts.

### 2. Offline Flutter App (`vislim_app/`)
```bash
cd vislim_app
flutter pub get
# Place or download ViSlim v3 ONNX weights (encoder.onnx + decoder.onnx) via tai_mo_hinh.sh
flutter run
```

See [vislim_app/README.md](vislim_app/README.md) for platform build instructions.

---

## License & Third-Party Notices

- **Source Code:** Licensed under the **[MIT License](LICENSE)** — Copyright (c) 2026 `Nguyen Thanh Nam` (@nguyenthanhnam14112-wq).
- **ViMD Dataset:** **NOT redistributed** in this repository. The ViMD dataset is governed by its original **CC-BY-NC-ND** license; users must obtain it directly from the original authors and comply with its terms.
- **Pretrained Base Model (`PhoWhisper-small`):** Retains its original license from its respective authors (VinAI / OpenAI Whisper). Model checkpoints are excluded from Git tracking.
