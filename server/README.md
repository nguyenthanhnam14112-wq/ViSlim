# ViSlim — nén PhoWhisper-small cho thiết bị nhỏ, giữ độ chính xác trên cả ba miền

Pipeline nghiên cứu chạy trọn trên server Linux có GPU (RTX 3090). Mọi bước tự ghi **log** (`logs/`) và
**kết quả có cấu trúc** (`results/<bước>/*.csv, *.json, *.png, KET_LUAN.txt`) để lưu vết.

## 1 · Cài đặt (một lần)

```bash
git clone <repo>  hoặc  scp -r server/ user@server:~/vislim
cd ~/vislim
bash scripts/cai_dat.sh            # tạo .venv, cài torch CUDA 12.1 + thư viện, kiểm tra GPU
```

Dùng **torch 2.6.0 + cu124**: PhoWhisper chỉ phát hành checkpoint `.bin`, transformers từ chối nạp `.bin` với torch < 2.6 (CVE-2025-32434). Bản cu124 chạy được trên driver 535 nhờ tương thích phiên bản phụ của CUDA 12 (Colab từng chạy đúng cặp này).

## 2 · Dữ liệu

Dữ liệu, checkpoint, log và kết quả nằm trong thư mục `khkt` **cạnh thư mục mã** (mã ở `~/vislim/server` → dữ liệu ở
`~/vislim/khkt`), cùng cấu trúc với thư mục `khkt` trên Drive: `data/`, `hf_cache/`, `checkpoints/`, `results/`, `logs/`.
Muốn để chỗ khác: `export VISLIM_ROOT=/duong/dan/khkt` (thêm vào `~/.bashrc`).

**Cách chính — tải thẳng từ Hugging Face** (nhanh, tải song song; không cần Drive):

```bash
source .venv/bin/activate
python thi_nghiem/00_tai_du_lieu.py --split valid,test     # ~12 GB tải về -> gói còn ~2,5 GB, đủ cho bước 00–03
python thi_nghiem/00_tai_du_lieu.py --split train          # ~48 GB tải về -> gói còn ~9,4 GB, cần cho bước 04–05
```

Từng shard parquet được tải → giải mã → ghi thẳng vào `data/ViMD_16k/<split>_16k.pcm` (16 kHz mono) → xoá shard,
nên cần trống khoảng **60 GB** lúc tải train (peak), sau đó chỉ còn ~12 GB. `chay_tat_ca.sh` tự chạy bước này (cả ba split).

**Cách phụ — thư mục `khkt` trên Drive** (đã có `data/ViMD_Data/*/*.wav`): chỉ dùng nếu Hugging Face bị chặn.

```bash
bash scripts/tai_du_lieu.sh        # gdown; cần thư mục Drive ở chế độ "Bất kỳ ai có liên kết"
```

Nếu gdown báo lỗi quyền, dùng rclone: `rclone config` (storage: drive; "auto config" chọn n; chạy lệnh `rclone authorize`
mà nó in ra trên máy Mac có trình duyệt, dán mã về server) rồi `rclone copy gdrive:khkt ../khkt --drive-shared-with-me -P`.
Với wav rời, bước 00_kiem_tra sẽ tự gói sang 16 kHz.

## 3 · Chạy

```bash
source .venv/bin/activate
tmux new -s vislim                       # để tắt SSH không mất tiến trình (thoát: Ctrl-B rồi D; vào lại: tmux a)
bash chay_tat_ca.sh --nhanh              # ~10 phút: chạy thử toàn chuỗi với ít dữ liệu, chỉ để bắt lỗi
bash chay_tat_ca.sh                      # chạy thật: 00 -> 07
python thi_nghiem/08_danh_gia_test.py --xac_nhan    # tập TEST, chỉ mở MỘT lần khi đã chốt cấu hình
```

Mỗi bước cũng chạy riêng được: `python thi_nghiem/04_cat_va_phuc_hoi.py --ung_vien e10_d4 --so_buoc 3000` (thêm `--lora` nếu muốn nhẹ).
Xem tham số: `python thi_nghiem/<bước>.py -h`. Kết quả đã có thì bước đó đọc lại, không tính lại (`--ghi_de` để chạy lại).

## 4 · Chuỗi thí nghiệm

| Bước | Làm gì | Trả lời câu hỏi | Ước tính trên 3090 |
|---|---|---|---|
| 00 tải | Tải ViMD từ Hugging Face, gói 16 kHz mono | — | valid+test ~15 phút · train ~1 giờ |
| 00 kiểm | Kiểm tra môi trường, đặc trưng vùng, tải 3 mô hình, kiểm bộ đo | Dữ liệu đúng chưa? | 5 phút |
| 01 | Baseline small (fp32/fp16), base, tiny trên toàn bộ valid; đối chiếu số ViMD | Pipeline đo đúng chưa? Gốc bao nhiêu? | 20–30 phút |
| 02 | **Bản đồ độ nhạy**: bỏ từng tầng → ΔWER/ΔTER/ΔBER/Δgap (H3) | Tầng nào cắt được, tầng nào giữ thanh, giữ phương ngữ? | 20–40 phút |
| 03 | Đường cong cắt mù (không phục hồi): bỏ đầu/bỏ theo độ nhạy/gộp tầng | Cắt tới đâu thì gãy? | 20–40 phút |
| 04 | **Cắt có hướng dẫn (giữ đầu+cuối+nhạy) + fine-tune toàn bộ + chưng cất** → `checkpoints/vislim_*` | Phục hồi cứu được bao nhiêu? | 30–60 phút / ứng viên, 6 ứng viên |
| 05 | Cắt từ vựng (giữ token tiếng Việt trong train) → `vislim_*_tv` | Rẻ bao nhiêu, mất bao nhiêu? | 15 phút |
| 06 | INT8 + đo CPU (RTF, dung lượng thật), giả thuyết chừa `proj_out` | Chạy được trên thiết bị nhỏ không? | 1–2 giờ (CPU) |
| 07 | Tổng hợp A–F: bảng + hình H1 H2 H4 H5 H6, chọn ViSlim chính, ĐẠT/TỐT/XUẤT SẮC | Toàn bộ bảng cho báo cáo | 1 phút |
| 08 | Tập TEST một lần: gốc, base, tiny, ViSlim (GPU) + INT8 CPU | Kết quả cuối | 30 phút |

Tiêu chí đặt trước ở `vislim/cau_hinh.py`: ngân sách **≤ 120 MB (INT8)**, ĐẠT = WER tăng **≤ 3 điểm** so với gốc,
TỐT = thắng PhoWhisper-base/tiny ở cùng cỡ, XUẤT SẮC = khoảng cách Trung−Bắc không rộng ra.

## 5 · Đọc kết quả ở đâu

- `results/bang_ket_qua.csv` — **bảng tổng của cả đề tài**: mỗi cấu hình một dòng (WER từng vùng + CI95, BER, TER, gap, MB, RTF).
- `results/<bước>/KET_LUAN.txt` — kết luận ngắn của từng bước.
- `results/07_so_sanh_tong_hop/` — bảng A–F và hình H1…H6 để đưa vào báo cáo.
- `results/du_doan/*.csv` — dự đoán từng câu của từng cấu hình (để soi lỗi, làm ví dụ).
- `logs/*.log` — toàn bộ màn hình của từng lần chạy (kể cả tham số, phiên bản thư viện, GPU).

## 6 · Cấu trúc mã

```
vislim/            package lõi
  cau_hinh.py      đường dẫn, thiết bị, hằng số, tiêu chí
  du_lieu.py       manifest, gói audio 16 kHz (memmap), tập con cân bằng vùng, Dataset huấn luyện
  danh_gia.py      chuẩn hoá, tách thanh, WER/BER/TER, bootstrap, ma trận nhầm thanh, chạy mô hình, bảng chung
  mo_hinh.py       tải/lưu/đo mô hình
  cat_tia.py       bỏ tầng, gộp tầng (BaldWhisper), cắt từ vựng (ánh xạ id hai chiều)
  luong_tu.py      fp16, INT8 động (có chừa proj_out), bitsandbytes, CTranslate2
  phuc_hoi.py      LoRA + chưng cất, vòng huấn luyện, giữ trạng thái tốt nhất
  nhat_ky.py       log ra file + results/<bước>/
thi_nghiem/        các bước 00–08 (chạy tuần tự), tai_lieu_so_sanh.csv (số liệu tài liệu cho H6)
scripts/           cai_dat.sh, tai_du_lieu.sh (Drive, dự phòng), kiem_thu/ (chạy thử bằng dữ liệu giả)
chay_tat_ca.sh     chạy trọn chuỗi
```

## 7 · Nếu lỗi

- `CUDA out of memory` ở 04: `--batch_hl 4 --tich_luy 4` (giữ hiệu dụng 16), hoặc `--chi_decoder`; ở 01–03: `--batch 12`.
- Bước 01 báo *LỆCH XA* so với số ViMD: đừng đi tiếp; xem `results/01_baseline/cap_nham__*.csv` để tìm lỗi chuẩn hoá/đọc audio.
- Mất kết nối SSH giữa chừng: vào lại `tmux a`; kết quả các bước đã xong vẫn còn, chạy lại `chay_tat_ca.sh` sẽ bỏ qua chúng.
- Chạy thử toàn chuỗi mà không cần dữ liệu thật (dữ liệu giả + mô hình tí hon, CPU cũng được): `bash scripts/kiem_thu/chay_thu.sh`.
