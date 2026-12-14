// Nghe liên tục "gần thời gian thực" bằng mô hình không streaming (Whisper):
//   micro (PCM 16 kHz) -> VAD năng lượng thích nghi -> đoạn nói
//   * đang nói: cứ thêm ~1,5 s âm thanh thì nhận dạng lại cả đoạn hiện tại -> chữ TẠM (onTam)
//   * im lặng ≥ imLangChot giây (hoặc đoạn dài quá toiDaGiay) -> chốt câu -> chữ CHÍNH THỨC (onChot)
// Toàn bộ chạy trên máy, không dùng mạng.
import 'dart:async';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:path_provider/path_provider.dart';
import 'package:record/record.dart';

import 'nhan_dang.dart';

class NgheLienTuc {
  NgheLienTuc(
    this.bo, {
    required this.onTam,
    required this.onChot,
    this.onMucAm,
    this.onTrangThai,
    this.imLangChot = 0.7,
    this.toiDaGiay = 25,
  });

  final BoNhanDang bo;
  final void Function(int id, String vanBan) onTam;
  final void Function(int id, String vanBan, double giay) onChot;
  final void Function(double muc)? onMucAm;          // 0..1, để vẽ thanh âm lượng
  final void Function(bool dangNoi)? onTrangThai;
  final double imLangChot, toiDaGiay;

  static const _sr = BoNhanDang.sr;
  // Kiểm thử A/B từ máy tính: VISLIM_VP=1 bật lại bộ xử lý giọng nói của hệ điều hành.
  static final _xuLyGiong = Platform.environment['VISLIM_VP'] == '1';
  static const _khung = 480;                          // 30 ms
  final _ghi = AudioRecorder();
  StreamSubscription<Uint8List>? _sub;
  bool dangNghe = false;

  // trạng thái VAD
  double _nen = 0.004;                                // mức ồn nền (thích nghi)
  bool _dangNoi = false;
  int _soKhungNoi = 0, _msIm = 0;
  final List<double> _truoc = [];                     // 0,3 s trước khi bắt đầu nói (không cắt mất âm đầu)
  final List<double> _doan = [];
  final List<double> _du = [];                        // mẫu lẻ chưa đủ một khung
  int _id = 0, _daGiaiTam = 0;
  bool _dangGiaiTam = false;
  final Set<int> _daChot = {};
  DateTime _lanBaoMuc = DateTime(0);

  Future<bool> batDau() async {
    if (dangNghe) return true;
    if (!await _ghi.hasPermission()) return false;
    final luong = await _ghi.startStream(RecordConfig(
      encoder: AudioEncoder.pcm16bits,
      sampleRate: _sr,
      numChannels: 1,
      // Âm thanh THÔ: mô hình học trên âm thanh phỏng vấn truyền hình; bộ xử lý giọng nói của hệ điều hành
      // (khử vọng / khử ồn / tự chỉnh âm lượng — làm cho cuộc gọi áp tai) lọc mất tiếng người nói ở xa máy.
      autoGain: _xuLyGiong,
      echoCancel: _xuLyGiong,
      noiseSuppress: _xuLyGiong,
    ));
    _datLai();
    _du.clear();
    dangNghe = true;
    _sub = luong.listen(_nhan);
    return true;
  }

  Future<void> dung() async {
    if (!dangNghe) return;
    dangNghe = false;
    await _sub?.cancel();
    _sub = null;
    await _ghi.stop();
    if (_dangNoi) _chot();
    onMucAm?.call(0);
  }

  Future<void> huy() async {
    await dung();
    await _ghi.dispose();
  }

  void _datLai() {
    _dangNoi = false;
    _soKhungNoi = 0;
    _msIm = 0;
    _truoc.clear();
    _doan.clear();
    // KHÔNG xoá _du (mẫu lẻ chưa đủ khung): _chot() được gọi từ giữa vòng lặp duyệt _du trong _nhan().
  }

  /// Kiểm thử không cần micro: đưa trực tiếp PCM 16 bit vào bộ nghe như thể đến từ micro.
  void napMau(Uint8List b) => _nhan(b);

  /// Kết thúc luồng kiểm thử (chốt câu đang dở).
  void ketThucThu() {
    if (_dangNoi) _chot();
  }

  void _nhan(Uint8List b) {
    final bd = ByteData.sublistView(b);
    for (var i = 0; i + 1 < b.length; i += 2) {
      _du.add(bd.getInt16(i, Endian.little) / 32768.0);
    }
    var k = 0;
    while (_du.length - k >= _khung) {
      _xuLyKhung(_du.sublist(k, k + _khung));
      k += _khung;
    }
    _du.removeRange(0, k);
  }

  void _xuLyKhung(List<double> f) {
    var e = 0.0;
    for (final x in f) {
      e += x * x;
    }
    final rms = math.sqrt(e / f.length);
    final nguong = math.max(0.012, _nen * 3.0);
    final noi = rms > nguong;
    final now = DateTime.now();
    if (now.difference(_lanBaoMuc).inMilliseconds > 60) {
      _lanBaoMuc = now;
      onMucAm?.call(math.min(1.0, rms / 0.15));
    }

    if (!_dangNoi) {
      // chỉ học mức nền khi không có tiếng nói
      _nen = noi ? _nen : 0.98 * _nen + 0.02 * rms;
      _truoc.addAll(f);
      if (_truoc.length > (0.3 * _sr).toInt()) _truoc.removeRange(0, _truoc.length - (0.3 * _sr).toInt());
      _soKhungNoi = noi ? _soKhungNoi + 1 : 0;
      if (_soKhungNoi >= 5) {                         // 150 ms liên tục có tiếng -> bắt đầu câu
        _dangNoi = true;
        _id++;
        _daGiaiTam = 0;
        _doan
          ..clear()
          ..addAll(_truoc);
        _msIm = 0;
        onTrangThai?.call(true);
      }
      return;
    }
    _doan.addAll(f);
    _msIm = noi ? 0 : _msIm + 30;
    if (_msIm >= imLangChot * 1000 || _doan.length >= toiDaGiay * _sr) {
      _chot();
      return;
    }
    if (!_dangGiaiTam && !bo.ban && _doan.length - _daGiaiTam >= (1.5 * _sr).toInt()) {
      _giaiTam();
    }
  }

  void _giaiTam() {
    final id = _id;
    _dangGiaiTam = true;
    _daGiaiTam = _doan.length;
    final y = Float32List.fromList(_doan);
    bo.nhanDang(y).then((kq) {
      if (!_daChot.contains(id) && kq.vanBan.isNotEmpty) onTam(id, kq.vanBan);
    }).whenComplete(() => _dangGiaiTam = false);
  }

  void _chot() {
    final id = _id;
    _daChot.add(id);
    // bỏ phần im lặng cuối (giữ 0,2 s) để mô hình không "bịa" chữ ở đuôi
    final cat = math.max(0, _doan.length - math.max(0, (_msIm / 1000 * _sr).toInt() - (0.2 * _sr).toInt())).toInt();
    final y = Float32List.fromList(_doan.sublist(0, cat));
    _datLai();
    onTrangThai?.call(false);
    if (y.length < 0.35 * _sr) {                      // tiếng động ngắn, không phải câu nói
      onChot(id, '', 0);
      return;
    }
    bo.nhanDang(y).then((kq) {
      onChot(id, kq.vanBan, y.length / _sr);
      _luuChanDoan(y, kq.vanBan);
    });
  }

  /// CHẨN ĐOÁN (tạm thời): giữ 20 câu gần nhất (WAV 16 kHz + chữ nhận dạng) trong thư mục Documents/ghi_am của app,
  /// để kéo về máy tính phân tích lỗi. Chỉ nằm trên máy, không gửi đi đâu.
  static Future<void> _luuChanDoan(Float32List y, String vanBan) async {
    try {
      final d = Directory('${(await getApplicationDocumentsDirectory()).path}/ghi_am')..createSync(recursive: true);
      final ten = DateTime.now().toIso8601String().replaceAll(':', '-').split('.').first;
      final b = BytesBuilder();
      final n = y.length * 2;
      void u32(int v) => b.add([v & 255, (v >> 8) & 255, (v >> 16) & 255, (v >> 24) & 255]);
      void u16(int v) => b.add([v & 255, (v >> 8) & 255]);
      b.add('RIFF'.codeUnits); u32(36 + n); b.add('WAVEfmt '.codeUnits); u32(16); u16(1); u16(1); u32(_sr); u32(_sr * 2); u16(2); u16(16);
      b.add('data'.codeUnits); u32(n);
      final pcm = ByteData(n);
      for (var i = 0; i < y.length; i++) {
        pcm.setInt16(2 * i, (y[i] * 32767).round().clamp(-32768, 32767), Endian.little);
      }
      b.add(pcm.buffer.asUint8List());
      await File('${d.path}/$ten.wav').writeAsBytes(b.takeBytes());
      await File('${d.path}/$ten.txt').writeAsString(vanBan);
      final cu = d.listSync().whereType<File>().where((f) => f.path.endsWith('.wav')).toList()..sort((a, b) => a.path.compareTo(b.path));
      for (final f in cu.take(math.max(0, cu.length - 20))) {
        f.deleteSync();
        final t = File(f.path.replaceAll('.wav', '.txt'));
        if (t.existsSync()) t.deleteSync();
      }
    } catch (_) {}
  }
}
