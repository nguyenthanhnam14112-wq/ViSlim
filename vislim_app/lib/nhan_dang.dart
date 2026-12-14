// Bộ nhận dạng ViSlim chạy OFFLINE bằng ONNX Runtime (flutter_onnxruntime).
//
// Mô hình (xuất bởi app_model/xuat_sherpa.py --app):
//   encoder.onnx : audio [1, 480000] (16 kHz, đệm 0 đủ 30 s) -> n_layer_cross_k / n_layer_cross_v
//                  (log-mel tính NGAY TRONG đồ thị, khớp WhisperFeatureExtractor — app không tự tính đặc trưng)
//   decoder.onnx : tokens, cache self-attention, cross k/v, offset -> logits + cache mới
//   app_config.json : id điều khiển (eot, chuỗi mở đầu <|startoftranscript|><|vi|><|transcribe|><|notimestamps|>)
//                     và bảng byte của từng token (từ vựng đã cắt còn 1.971 token).
// Vòng giải mã tham lam giống hệt app_model/do_wer_app.py (đã đo WER trên toàn bộ valid ViMD).
import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/services.dart' show rootBundle;
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:path_provider/path_provider.dart';

class KetQua {
  KetQua(this.vanBan, this.giayAudio, this.giayXuLy);
  final String vanBan;
  final double giayAudio;
  final double giayXuLy;
  double get rtf => giayAudio > 0 ? giayXuLy / giayAudio : 0;
}

class BoNhanDang {
  static const int sr = 16000;
  late final OrtSession _enc, _dec;
  late final OrtValue _cacheRongK, _cacheRongV;   // cache tự chú ý ban đầu (toàn 0): tạo MỘT lần, dùng lại mọi câu
  late final int _eot, _ctx, _nLayer, _d, _soMau;
  late final List<int> _init;
  late final List<List<int>> _tokenBytes;
  bool sanSang = false;

  Future<void> khoiTao() async {
    final cfg = jsonDecode(await rootBundle.loadString('assets/models/app_config.json')) as Map<String, dynamic>;
    _eot = cfg['eot'] as int;
    _ctx = cfg['n_text_ctx'] as int;
    _nLayer = cfg['n_layer'] as int;
    _d = cfg['d_model'] as int;
    _soMau = cfg['so_mau'] as int;
    _init = (cfg['init'] as List).cast<int>();
    _tokenBytes = (cfg['token_bytes'] as List).map((e) => (e as List).cast<int>()).toList();
    final ort = OnnxRuntime();
    final ten = cfg['ten'] as String;
    _enc = await ort.createSession(await _giaiNen('assets/models/encoder.onnx', ten));
    _dec = await ort.createSession(await _giaiNen('assets/models/decoder.onnx', ten));
    _cacheRongK = await OrtValue.fromList(Float32List(_nLayer * _ctx * _d), [_nLayer, 1, _ctx, _d]);
    _cacheRongV = await OrtValue.fromList(Float32List(_nLayer * _ctx * _d), [_nLayer, 1, _ctx, _d]);
    sanSang = true;
  }

  // createSessionFromAsset của plugin giữ bản sao cũ theo tên file và không bao giờ làm mới, nên khi cập nhật
  // app sang mô hình khác nó vẫn nạp mô hình cũ. Tự chép asset ra file có tên theo mô hình, xoá các bản cũ.
  static Future<String> _giaiNen(String asset, String ten) async {
    final thuMuc = Directory('${(await getApplicationSupportDirectory()).path}/mo_hinh')..createSync(recursive: true);
    final goc = asset.split('/').last.replaceAll('.onnx', '');
    final f = File('${thuMuc.path}/${ten}_$goc.onnx');
    if (!f.existsSync()) {
      for (final cu in thuMuc.listSync().whereType<File>()) {
        if (cu.path.endsWith('_$goc.onnx') || cu.path.endsWith('.tam')) cu.deleteSync();
      }
      final b = await rootBundle.load(asset);
      final tam = File('${f.path}.tam');
      await tam.writeAsBytes(b.buffer.asUint8List(b.offsetInBytes, b.lengthInBytes), flush: true);
      await tam.rename(f.path);   // đổi tên nguyên tử: file đã tồn tại thì chắc chắn đầy đủ
    }
    return f.path;
  }

  // Mọi lần nhận dạng xếp hàng nối tiếp: một phiên ONNX không chạy song song, và nhận dạng tạm (khi đang nói)
  // không được chen ngang lần chốt câu.
  Future<void> _hang = Future<void>.value();
  int _dangCho = 0;
  bool get ban => _dangCho > 0;

  Future<KetQua> nhanDang(Float32List y) {
    final c = Completer<KetQua>();
    _dangCho++;
    _hang = _hang.then((_) async {
      try {
        c.complete(await _nhanDang(y));
      } catch (e, st) {
        c.completeError(e, st);
      } finally {
        _dangCho--;
      }
    });
    return c.future;
  }

  /// Nhận dạng cả bản ghi: cắt thành đoạn ≤ 28 s ở chỗ lặng nhất (giống vislim/du_lieu.py: cat_doan).
  Future<KetQua> _nhanDang(Float32List y) async {
    final t0 = DateTime.now();
    final doan = catDoan(y);
    final ra = <String>[];
    for (final x in doan) {
      final s = await _nhanDangMotDoan(x);
      if (s.isNotEmpty) ra.add(s);
    }
    final giay = DateTime.now().difference(t0).inMilliseconds / 1000.0;
    return KetQua(ra.join(' '), y.length / sr, giay);
  }

  Future<String> _nhanDangMotDoan(Float32List y) async {
    final x = Float32List(_soMau)..setRange(0, math.min(y.length, _soMau), y);
    final a = await OrtValue.fromList(x, [1, _soMau]);
    final eo = await _enc.run({'audio': a});
    await a.dispose();
    final ck = eo['n_layer_cross_k']!, cv = eo['n_layer_cross_v']!;
    var sk = _cacheRongK, sv = _cacheRongV;   // ONNX Runtime không ghi vào tensor đầu vào -> dùng lại an toàn
    var tok = await OrtValue.fromList(Int64List.fromList(_init), [1, _init.length]);
    var soTok = _init.length;
    var off = 0;
    final ids = <int>[];
    try {
      // Giới hạn số token theo độ dài âm thanh: tiếng Việt nói nhanh nhất ~6 từ/giây (valid/test ViMD), 16 token/giây
      // là dư gấp đôi. Chặn vòng lặp ảo giác (nhất là chữ tạm trên đoạn bị cắt giữa từ) khỏi chạy tới 448 token.
      final toiDa = math.min(_ctx - _init.length - 1, 10 + (16 * y.length / sr).ceil());
      for (var buoc = 0; buoc < toiDa; buoc++) {
        final offV = await OrtValue.fromList(Int64List.fromList([off]), [1]);
        final o = await _dec.run({
          'tokens': tok,
          'in_n_layer_self_k_cache': sk,
          'in_n_layer_self_v_cache': sv,
          'n_layer_cross_k': ck,
          'n_layer_cross_v': cv,
          'offset': offV,
        });
        await offV.dispose();
        await tok.dispose();
        await _boCache(sk, sv);
        sk = o['out_n_layer_self_k_cache']!;
        sv = o['out_n_layer_self_v_cache']!;
        off += soTok;
        final lg = (await o['logits']!.asFlattenedList()).cast<num>();
        await o['logits']!.dispose();
        final v = _tokenBytes.length;
        final dau = lg.length - v;                 // chỉ cần vị trí cuối
        var tot = dau;
        for (var k = dau + 1; k < lg.length; k++) {
          if (lg[k] > lg[tot]) tot = k;
        }
        final nxt = tot - dau;
        if (nxt == _eot) break;
        ids.add(nxt);
        tok = await OrtValue.fromList(Int64List.fromList([nxt]), [1, 1]);
        soTok = 1;
      }
    } finally {
      await _boCache(sk, sv);
      await ck.dispose();
      await cv.dispose();
    }
    // Ghép BYTE của các token rồi mới giải mã UTF-8: một chữ có dấu ('ỡ' = 3 byte) có thể nằm vắt qua 2 token.
    final b = <int>[for (final i in ids) if (i < _eot) ..._tokenBytes[i]];
    return utf8.decode(b, allowMalformed: true).trim();
  }

  Future<void> _boCache(OrtValue k, OrtValue v) async {
    if (!identical(k, _cacheRongK)) await k.dispose();
    if (!identical(v, _cacheRongV)) await v.dispose();
  }

  /// Cắt audio dài: mỗi đoạn ≤ toiDa giây, điểm cắt = khung 0,1 s năng lượng thấp nhất trong [timTu, toiDa].
  static List<Float32List> catDoan(Float32List y, {double toiDa = 28, double timTu = 18}) {
    final ra = <Float32List>[];
    final maxMau = (toiDa * sr).toInt(), khung = (0.1 * sr).toInt();
    var dau = 0;
    while (y.length - dau > maxMau) {
      final a = dau + (timTu * sr).toInt(), b = dau + maxMau;
      var cat = b, nhoNhat = double.infinity;
      for (var k = a; k + khung <= b; k += khung) {
        var e = 0.0;
        for (var j = k; j < k + khung; j++) {
          e += y[j] * y[j];
        }
        if (e < nhoNhat) {
          nhoNhat = e;
          cat = k + khung ~/ 2;
        }
      }
      ra.add(Float32List.sublistView(y, dau, cat));
      dau = cat;
    }
    ra.add(Float32List.sublistView(y, dau));
    return ra;
  }

  /// Đọc WAV PCM 16 bit (mono hoặc stereo -> lấy trung bình), trả về float [-1, 1] ở tần số gốc của file.
  static (Float32List, int) docWav(Uint8List bytes) {
    final bd = ByteData.sublistView(bytes);
    var p = 12, kenh = 1, tanSo = sr, bit = 16;
    while (p + 8 <= bytes.length) {
      final id = String.fromCharCodes(bytes.sublist(p, p + 4));
      final n = bd.getUint32(p + 4, Endian.little);
      if (id == 'fmt ') {
        kenh = bd.getUint16(p + 10, Endian.little);
        tanSo = bd.getUint32(p + 12, Endian.little);
        bit = bd.getUint16(p + 22, Endian.little);
      } else if (id == 'data') {
        final dau = p + 8, cuoi = math.min(bytes.length, dau + n);
        if (bit != 16) throw const FormatException('chỉ hỗ trợ WAV 16 bit');
        final soMau = (cuoi - dau) ~/ (2 * kenh);
        final out = Float32List(soMau);
        for (var i = 0; i < soMau; i++) {
          var s = 0;
          for (var c = 0; c < kenh; c++) {
            s += bd.getInt16(dau + 2 * (i * kenh + c), Endian.little);
          }
          out[i] = s / kenh / 32768.0;
        }
        return (out, tanSo);
      }
      p += 8 + n + (n & 1);
    }
    throw const FormatException('không tìm thấy dữ liệu WAV');
  }

  /// Đổi tần số lấy mẫu bằng nội suy tuyến tính (đủ cho giọng nói khi thiết bị không ghi được 16 kHz).
  static Float32List doiTanSo(Float32List y, int tu) {
    if (tu == sr) return y;
    final n = (y.length * sr / tu).floor();
    final out = Float32List(n);
    for (var i = 0; i < n; i++) {
      final t = i * tu / sr;
      final k = t.floor();
      final f = t - k;
      out[i] = k + 1 < y.length ? y[k] * (1 - f) + y[k + 1] * f : y[math.min(k, y.length - 1)];
    }
    return out;
  }
}
