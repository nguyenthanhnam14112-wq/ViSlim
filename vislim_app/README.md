# ViSlim Live: nhận dạng giọng nói tiếng Việt ba miền, chạy offline

Ứng dụng Flutter nhận dạng giọng nói tiếng Việt cho cả ba giọng Bắc, Trung, Nam. Mô hình chạy hoàn toàn trên thiết bị, không cần mạng và không gửi âm thanh đi đâu. Mô hình là **ViSlim v3** của đề tài: PhoWhisper-small được cắt tỉa có chẩn đoán, huấn luyện lượng tử hoá (QAT) 4 bit, rồi đóng gói 4 bit đúng lưới mà QAT đã học.

| | |
|---|---|
| Mô hình | 12 tầng mã hoá (FFN 2.304), 8 tầng giải mã, 1.971 token, 151,5 M tham số |
| Dung lượng | 137,6 MB (`encoder.onnx` 73,9 MB + `decoder.onnx` 63,6 MB) |
| WER tập kiểm định ViMD | 10,96%, CI95 10,57-11,36 (Bắc 8,95 · Trung 13,34 · Nam 11,17). PhoWhisper-small gốc 967 MB: 15,27% |
| WER tập kiểm thử ViMD | 9,89% (bản 967 MB cùng quy trình: 9,65%; gốc: 14,02%) |
| Tốc độ | RTF 0,24 trên CPU Apple M1 Pro (8 luồng): câu 10 giây nhận dạng trong ~2,4 giây |
| Nền tảng | Android 7.0+ (API 24), iOS, macOS 14+ |

## Các chế độ
- **Phụ đề** (`man_phu_de.dart`): nghe liên tục, hiện chữ ngay, cho người khiếm thính.
- **Hội thoại** (`man_hoi_thoai.dart`): màn hình chia đôi cho hai người ngồi đối diện.
- **Ghi chú** (`man_ghi_chu.dart`): bấm micro để ghi, sao chép, chia sẻ.
- **Đọc to** câu đã nhận dạng bằng giọng đọc của hệ điều hành.
- **Phụ đề phổ thông** (`pho_thong.dart`): đổi từ địa phương sang từ phổ thông, ví dụ "Bữa ni mần chi?" → "Hôm nay làm gì?".

---

## 1. Cài nhanh trên Android (không cần build)

1. Vào trang **Releases** của repo: https://github.com/nguyenthanhnam14112-wq/ViSlim/releases, mở bản mới nhất.
2. Tải file APK hợp với máy:
   | File | Dùng cho |
   |---|---|
   | `ViSlim-Live-arm64-v8a.apk` | **hầu hết điện thoại Android từ 2017 trở lại đây** (chọn file này nếu không chắc) |
   | `ViSlim-Live-armeabi-v7a.apk` | điện thoại Android 32 bit đời cũ |
   | `ViSlim-Live-x86_64.apk` | máy ảo Android (emulator) trên máy tính |
3. Mở file APK trên điện thoại → cho phép **"Cài ứng dụng không rõ nguồn gốc"** khi được hỏi → Cài đặt.
4. Mở app, cho phép **micro**. Lần mở đầu tiên app giải nén mô hình mất vài giây.
5. Để chứng minh chạy offline: bật **chế độ máy bay** rồi dùng bình thường.

Có thể cài bằng cáp: `adb install ViSlim-Live-arm64-v8a.apk`.

---

## 2. Chạy từ mã nguồn

### Cần cài
- [Flutter](https://docs.flutter.dev/get-started/install) 3.47 trở lên (`flutter doctor` không báo lỗi cho nền tảng muốn chạy).
- Android: Android Studio + Android SDK (API 24+). iOS/macOS: Xcode + CocoaPods.
- [GitHub CLI](https://cli.github.com/) đã đăng nhập (`gh auth login`) để tải mô hình, tự động dùng `gh` nếu repo Private hoặc `curl` nếu repo Public.

### Bước 1: tải mô hình (không có sẵn trong git vì nặng 137,6 MB)
```bash
cd vislim_app
./tai_mo_hinh.sh          # tải encoder.onnx, decoder.onnx, app_config.json từ Release v1.0 vào assets/models/ và kiểm tra SHA-256
```
Không dùng được `gh`: tải tay 3 file `encoder.onnx`, `decoder.onnx`, `app_config.json` ở trang Release rồi chép vào `vislim_app/assets/models/`.

### Bước 2: chạy
```bash
flutter pub get
flutter devices           # xem các thiết bị đang cắm / máy ảo
flutter run --release     # chạy trên thiết bị đầu tiên; thêm -d <id> để chọn (vd. -d macos)
```
Nên chạy `--release`: bản debug chậm hơn nhiều khi suy luận.

### Bước 3: xuất file cài
```bash
# Android: APK tách theo kiến trúc, nhỏ hơn APK gộp
flutter build apk --release --split-per-abi
#   -> build/app/outputs/flutter-apk/app-arm64-v8a-release.apk  (~170 MB, dùng cho đa số điện thoại)
#      build/app/outputs/flutter-apk/app-armeabi-v7a-release.apk
#      build/app/outputs/flutter-apk/app-x86_64-release.apk

# Android: một APK chạy mọi máy (nặng hơn)
flutter build apk --release

# macOS
flutter build macos --release
#   -> build/macos/Build/Products/Release/ViSlim Live.app

# iOS (cần tài khoản Apple Developer để ký; cài qua Xcode hoặc TestFlight)
flutter build ipa --release
```
APK release hiện được ký bằng khoá debug, đủ để cài thử và trình diễn, không dùng để đưa lên Google Play.

### Lưu ý theo nền tảng
- **macOS:** `macos/Podfile` phải dùng `use_frameworks! :linkage => :static`, vì ONNX Runtime là thư viện tĩnh. Cần quyền micro trong `macos/Runner/*.entitlements` (đã cấu hình).
- **iOS:** phiên bản tối thiểu theo yêu cầu của `onnxruntime-objc` 1.28.
- **Android:** `minSdk = 24`, `applicationId = vn.khkt.vislim_app`.

---

## 3. Thử nhanh trên máy tính bằng file âm thanh
Biến môi trường khi chạy trên máy tính (macOS):
- `VISLIM_TEST_WAV=a.wav flutter run -d macos`: nhận dạng file rồi in kết quả ra terminal.
- `VISLIM_DEMO=a.wav,b.wav`: nhận dạng sẵn các file khi mở app.
- `VISLIM_CHUP=anh.png`: app tự chụp giao diện của chính nó.

File WAV nên là 16 kHz, một kênh.

---

## 4. Kiến trúc
- `lib/nhan_dang.dart`: bộ nhận dạng.
  - Đệm audio 16 kHz bằng 0 cho đủ 30 giây, đưa vào `encoder.onnx`. Encoder tự tính log-mel bên trong đồ thị, khớp `WhisperFeatureExtractor` với sai số khoảng 2·10⁻⁵.
  - Giải mã tham lam bằng `decoder.onnx` với KV cache 448 vị trí; cache đầu ra đưa thẳng vào bước sau, không chép qua lại giữa Dart và native.
  - Văn bản dựng bằng cách **ghép byte** của các token rồi mới giải mã UTF-8, vì một chữ có dấu như "ỡ" (3 byte) có thể nằm vắt qua hai token.
  - Bản ghi dài được cắt thành đoạn ≤ 28 giây tại khung có năng lượng thấp nhất.
- `lib/nghe_lien_tuc.dart`: nghe gần thời gian thực bằng mô hình không streaming: VAD năng lượng thích nghi tách đoạn nói; trong lúc nói cứ thêm ~1,5 giây thì nhận dạng lại cả đoạn (chữ tạm), im lặng đủ lâu thì chốt câu (chữ chính thức).
- `lib/main.dart`, `lib/man_*.dart`: giao diện ba chế độ.
- `lib/kho.dart`: lưu các phiên (hội thoại, phụ đề, ghi chú) vào file JSON trong thư mục của ứng dụng, chỉ trên máy.
- `lib/chung.dart`: thành phần dùng chung: đọc to bằng TTS của hệ điều hành, thanh âm lượng, nút micro.

## 5. Tạo lại mô hình
Mô hình được xuất bằng `../app_model/xuat_sherpa.py --app` rồi `../app_model/nen_dung_luoi_qat.py` (đóng gói 4 bit đúng lưới QAT) từ checkpoint `vislim_e12f75_d8_thanh_thay-medium_qat-q4k`. Script `../app_model/do_wer_app.py` đo WER của đúng chuỗi xử lý này trên tập kiểm định.

Dữ liệu ViMD có giấy phép CC-BY-NC-ND 4.0, nên **không** đóng gói âm thanh ViMD vào ứng dụng.
