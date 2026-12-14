# Đợt 4 — Định hướng v3 của ViSlim

## Vì sao phải có đợt 4

Kiểm tra kết quả đợt 3 cho thấy:

1. **Chưa chứng minh được đóng góp chính.** Chưa có đối chứng "cắt mù" nào được phục hồi bằng cùng công thức, nên chưa nói được "cắt có hiểu biết thắng cắt mù".
2. **Kiểu `_dan` thực ra chưa "nhận biết thanh điệu".** Nó chỉ dùng ΔWER khi sinh câu. Ở các nấc sâu, bỏ bất kỳ tầng nào mô hình cũng sập (WER 80–290), nên xếp hạng chỉ còn là nhiễu.
3. **Đối chứng "chỉ lượng tử" thắng ViSlim trong ngân sách 120 MB.** Small fine-tune + q4_0 cho 119,8 MB, WER 10,90, so với ViSlim 93,3 MB, WER 12,35.
4. **Bản ≤ 60 MB thua base fine-tune q4_k.** Base q4_k chỉ 29 MB mà WER 13,82.

## Câu chốt mới

> "Em nén PhoWhisper bằng **cắt tỉa và lượng tử hoá có nhận biết thanh điệu**: trước khi bỏ một phần hay hạ bit một tầng, em đo xem nó giữ **thanh điệu** tới đâu — bằng một thước đo mới là **CE thanh điệu có điều kiện**. Ở cùng kích thước và cùng cách huấn luyện, cách này thắng các cách cắt và lượng tử 'mù'."

## Thước đo mới: TCE (CE thanh điệu có điều kiện)

- **Nhóm thanh:** 45% token nhãn ViMD có "anh em" chỉ khác dấu thanh, ví dụ ` bảo` / ` bao` / ` bào` / ` báo` / ` bạo`.
- **Định nghĩa:** TCE = −log P(đúng thanh | đúng âm nền). Đây là softmax chỉ trên nhóm token cùng âm khác thanh.
- **Cách đo:** dùng **teacher forcing**, tức đưa nhãn thật vào decoder thay vì để mô hình tự sinh câu. Nhờ vậy:
  - Không bị "sập" như WER khi sinh câu.
  - Đo được cả thay đổi rất nhỏ.
  - Nhanh, mỗi lần đo chỉ vài giây.
- **Tập đo:** 40 câu/vùng lấy từ **train**. Valid để dành cho đánh giá; test vẫn chưa mở.

## Hàm mục tiêu (chốt TRƯỚC khi chạy, ngày 2026-10-06)

```
L = CE/CE0 + 1.0 · TCE/TCE0 + 0.5 · CE_Trung/CE_Trung0
```

Ba thành phần: nhận dạng chung, thanh điệu, và giọng miền Trung (vùng khó nhất).

- **Độ nhạy của một tầng** = L(bỏ tầng) − L(gốc).
- **Độ quan trọng của một kênh FFN** = |Σ a·∂L/∂a|, tức khai triển Taylor bậc 1 (Molchanov 2019).

## Thí nghiệm

| Mã | Câu hỏi | Cách làm |
|---|---|---|
| **CH2** | Cắt có thanh điệu thắng cắt mù? | Họ `e12f50_d4`: giữ 50% kênh FFN encoder, decoder 12 → 4. Bốn tiêu chí, **cùng lịch cắt dần, cùng công thức học** (thầy medium, 12.000 bước): `thanh` (đề xuất), `ce` (bỏ phần thanh, để tách đóng góp của thanh), `dolon` (mù, độ lớn trọng số, chuẩn công nghiệp), `ngaunhien` (mù, mốc sàn). |
| **CH2b** | Lượng tử hoá hỗn hợp có thanh điệu thắng chia đều / chia mù? | Script 09: mỗi tầng một số bit (q8 → q2), phân bit tham lam theo độ nhạy, **cùng dung lượng**. So với chia đều, chia theo sai số trọng số (mù) và chia ngẫu nhiên. |
| **SP** | ViSlim v3 nhỏ hơn và tốt hơn? | `e12f75_d8_thanh` + **QAT 4 bit** (huấn luyện có lượng tử, vẫn chưng cất từ thầy) → mục tiêu ≤ 90 MB và WER < 12,35. Bản tí hon `e12f50_d4_thanh` + QAT 4 bit ≈ 60 MB. |
| **B4+** | Đối chứng "chỉ lượng tử" mạnh nhất | Small fine-tune, không cắt, + QAT 3 bit, cùng cỡ khoảng 90 MB. |

Mọi so sánh đều **cùng câu** trên toàn bộ valid (bootstrap ghép cặp, CI 95%). Một cách chỉ được gọi là "thắng" khi khoảng tin cậy nằm hẳn trên 0.

## Chạy

```bash
cd ~/vislim/server
tmux new -d -s khkt 'bash scripts/chay_dot4.sh'     # theo dõi: tmux a -t khkt
# kết quả: khkt/results/10_tong_hop_dot4/KET_LUAN_DOT4.txt · hình H8, H9, H10
```

## Điều chỉnh sau lần chạy thử (ghi lại cho trung thực)

- **Script 09 bỏ mức q2_k** khỏi thang bit. Trong lần chạy thử, nén một tầng xuống q2_k chỉ làm CE theo teacher forcing tăng khoảng 0,006, nhưng khi sinh câu thật thì mô hình sập.
- Như vậy, **thước đo teacher forcing không bắt được kiểu hỏng "sập khi sinh câu" ở mức bit quá thấp**. Đây là một giới hạn cần nêu trong báo cáo.
- Tập đo của 09 tăng từ 40 lên 60 câu/vùng để giảm nhiễu.

## Lưu ý triển khai

- **Cắt kênh FFN và cắt từ vựng làm mô hình không còn đúng khuôn của whisper.cpp.** Trên thiết bị nên chạy bằng ONNX Runtime (MatMulNBits 4 bit) hoặc CTranslate2.
- **Kích thước MB là ước tính theo định dạng thiết bị.** WER được đo bằng cách "nén rồi giải nén" trọng số trên GPU. Cách này khớp với file thật, vì định dạng thiết bị chỉ nén trọng số.
