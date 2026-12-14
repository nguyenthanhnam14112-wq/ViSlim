# ViSlim

**Nén mô hình nhận dạng giọng nói phương ngữ tiếng Việt bằng cắt tỉa có chẩn đoán và lượng tử hóa 4-bit**

[English](README.md) · [Tiếng Việt](README_VI.md)

**ViSlim** nén mô hình `PhoWhisper-small` (**967 MB**) xuống còn **137,6 MB** (nhỏ hơn **7 lần**, định dạng ONNX 4-bit — **ViSlim v3**) để nhận dạng giọng nói tiếng Việt 3 miền (Bắc – Trung – Nam) **hoàn toàn ngoại tuyến**, nhanh gấp **4,2 lần thời gian thực trên CPU** (`RTF = 0,24`), đi kèm ứng dụng Flutter **ViSlim Live**.

---

## Kết quả Benchmark (Tập dữ liệu phương ngữ ViMD)

| Chỉ số | PhoWhisper-small gốc | Bản 967 MB cùng quy trình | **ViSlim v3 (ONNX 4-bit)** |
| :--- | :---: | :---: | :---: |
| **Dung lượng** | 967 MB | 967 MB | **137,6 MB (nhỏ hơn 7×)** |
| **Kiến trúc** | 12 enc / 12 dec | 12 enc / 12 dec | **12 enc (FFN 2.304) / 8 dec · 151,5M tham số · 1.971 token** |
| **WER tập kiểm thử (Test)** | 14,02% | 9,65% | **9,89%** *(không kém có ý nghĩa thống kê bản 967 MB; tốt hơn bản gốc 4,13 điểm)* |
| **WER tập kiểm định (Val)** | 15,27% | — | **10,96%** *(CI95: 10,57–11,36 · Bắc 8,95 · Trung 13,34 · Nam 11,17)* |
| **Tốc độ CPU (Offline)** | — | — | **RTF 0,24** *(4,2× thời gian thực trên CPU Apple M1 Pro, 8 luồng)* |

- **Cắt tỉa theo độ nhạy chức năng:** WER thấp hơn cắt tỉa theo độ lớn trọng số / ngẫu nhiên ~1 điểm (có ý nghĩa thống kê) và không sinh câu lặp suy biến.
- **Ứng dụng `ViSlim Live`:** Chạy 100% trên thiết bị (`encoder.onnx` 73,9 MB + `decoder.onnx` 63,6 MB), không cần mạng và không gửi dữ liệu giọng nói ra ngoài.

---

## Cấu trúc thư mục

- `server/` — Mã nguồn pipeline nén mô hình, cắt tỉa, QAT 4-bit, xuất ONNX và đánh giá WER ([xem chi tiết](server/README.md)).
- `vislim_app/` — Ứng dụng Flutter **ViSlim Live** chạy offline ([xem chi tiết](vislim_app/README.md)).
- `notebooks/` — Các notebook thực nghiệm ban đầu trên Colab.
- `results/bang_ket_qua.csv` — Bảng tổng hợp kết quả thực nghiệm.

---

## Giấy phép & Lưu ý bên thứ ba

- **Mã nguồn dự án:** Phát hành theo **[Giấy phép MIT](LICENSE)** — Copyright (c) 2026 `Nguyen Thanh Nam` (@nguyenthanhnam14112-wq).
- **Dữ liệu ViMD:** **Không phát tán lại** trong kho này (tuân thủ giấy phép `CC-BY-NC-ND` của tác giả gốc).
- **Mô hình nền (`PhoWhisper-small`):** Giữ nguyên giấy phép gốc của tác giả; các file trọng số không đưa vào lịch sử Git.
