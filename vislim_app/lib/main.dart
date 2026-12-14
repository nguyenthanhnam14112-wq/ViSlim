// ViSlim Live — nghe hiểu tiếng Việt ba miền, chạy HOÀN TOÀN OFFLINE trên thiết bị.
//   • Hội thoại : hai người đối diện, lời mỗi bên hiện ngay khi đang nói (như chế độ hội thoại của Google Dịch)
//   • Phụ đề    : nghe liên tục người đối diện / loa, chữ lớn, tự ngắt câu
//   • Ghi chú   : các phiên đã lưu — xem, sao chép, chia sẻ, đọc to
// Mô hình: ViSlim v3 (PhoWhisper-small nén có chẩn đoán: cắt tỉa + QAT 4 bit, nén đúng lưới QAT), 137,6 MB.
import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';

import 'chung.dart';
import 'kho.dart';
import 'man_ghi_chu.dart';
import 'man_hoi_thoai.dart';
import 'man_phu_de.dart';
import 'nghe_lien_tuc.dart';
import 'nhan_dang.dart';
import 'pho_thong.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  // Máy tính: VISLIM_TEST_WAV=<file.wav> -> nhận dạng, in kết quả ra terminal, thoát (kiểm thử tự động).
  final f = Platform.environment['VISLIM_TEST_WAV'];
  if (f != null && f.isNotEmpty) {
    final bo = BoNhanDang();
    await bo.khoiTao();
    final (y, tanSo) = BoNhanDang.docWav(await File(f).readAsBytes());
    final kq = await bo.nhanDang(BoNhanDang.doiTanSo(y, tanSo));
    stdout.writeln('VISLIM_KQ\t${kq.vanBan}\t${kq.giayAudio.toStringAsFixed(2)}\t${kq.giayXuLy.toStringAsFixed(2)}');
    exit(0);
  }
  // Máy tính: VISLIM_STREAM_WAV=<file.wav> -> phát file vào bộ nghe liên tục ĐÚNG NHỊP thời gian thực (gói 100 ms),
  // in các sự kiện chữ tạm / chốt câu — kiểm thử VAD + nhận dạng gần thời gian thực mà không cần micro.
  final sw = Platform.environment['VISLIM_STREAM_WAV'];
  if (sw != null && sw.isNotEmpty) {
    final bo = BoNhanDang();
    await bo.khoiTao();
    final t0 = DateTime.now();
    String t() => (DateTime.now().difference(t0).inMilliseconds / 1000).toStringAsFixed(1);
    var conCho = 0;
    final nghe = NgheLienTuc(bo,
        onTam: (id, s) => stdout.writeln('[${t()}s] TẠM #$id: $s'),
        onChot: (id, s, g) {
          stdout.writeln('[${t()}s] CHỐT #$id (${g.toStringAsFixed(1)}s audio): $s');
          conCho--;
        },
        onTrangThai: (noi) {
          if (noi) conCho++;
          stdout.writeln('[${t()}s] ${noi ? 'bắt đầu nói' : 'dừng nói'}');
        });
    final (y, tanSo) = BoNhanDang.docWav(await File(sw).readAsBytes());
    final x = BoNhanDang.doiTanSo(y, tanSo);
    const goi = 1600;
    for (var i = 0; i < x.length; i += goi) {
      final n = (i + goi < x.length ? goi : x.length - i);
      final b = ByteData(n * 2);
      for (var k = 0; k < n; k++) {
        b.setInt16(2 * k, (x[i + k] * 32767).round().clamp(-32768, 32767), Endian.little);
      }
      nghe.napMau(b.buffer.asUint8List());
      await Future<void>.delayed(const Duration(milliseconds: 100));
    }
    nghe.ketThucThu();
    while (conCho > 0) {
      await Future<void>.delayed(const Duration(milliseconds: 100));
    }
    await Future<void>.delayed(const Duration(milliseconds: 300));
    stdout.writeln('[${t()}s] HẾT (audio ${(x.length / 16000).toStringAsFixed(1)}s)');
    exit(0);
  }
  await napCheDo();
  await kiemTraAI();
  // TẠM: in trạng thái Apple Intelligence + một câu thử ra log thiết bị (để kiểm tra từ máy tính)
  stdout.writeln('VISLIM_AI ${trangThaiAI.value}');
  if (trangThaiAI.value == 'ok') {
    const thu = ['Bữa ni mạ đi mô rồi?', 'Răng mà chi phí mô hình ni mắc rứa?', 'Ảnh biểu tui vô lấy cái chén'];
    for (final c in thu) {
      try {
        final t0 = DateTime.now();
        final r = await const MethodChannel('vislim/pho_thong').invokeMethod<String>('chuyen', {'cau': c, 'vung': 'tuDong'});
        stdout.writeln('VISLIM_AI_THU $c => $r (${DateTime.now().difference(t0).inMilliseconds} ms)');
      } catch (e) {
        stdout.writeln('VISLIM_AI_LOI $e');
      }
    }
  }
  runApp(const UngDung());
}

class UngDung extends StatelessWidget {
  const UngDung({super.key});

  @override
  Widget build(BuildContext context) {
    const hat = Color(0xFF0B6E4F);
    return MaterialApp(
      title: 'ViSlim Live',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(colorSchemeSeed: hat, useMaterial3: true),
      darkTheme: ThemeData(colorSchemeSeed: hat, brightness: Brightness.dark, useMaterial3: true),
      home: const KhoiDong(),
    );
  }
}

/// Nạp mô hình + kho ghi chú (vài giây lần đầu), rồi vào màn chính.
class KhoiDong extends StatefulWidget {
  const KhoiDong({super.key});

  @override
  State<KhoiDong> createState() => _KhoiDongState();
}

class _KhoiDongState extends State<KhoiDong> {
  String? _loi;

  @override
  void initState() {
    super.initState();
    _nap();
  }

  Future<void> _nap() async {
    try {
      final bo = BoNhanDang();
      final kho = Kho();
      await Future.wait([bo.khoiTao(), kho.nap()]);
      // Máy tính: VISLIM_DEMO=a.wav,b.wav -> nhận dạng thật các file này để trình diễn / chụp màn hình.
      final demo = <String>[];
      for (final f in (Platform.environment['VISLIM_DEMO'] ?? '').split(',').where((x) => x.isNotEmpty)) {
        final (y, tanSo) = BoNhanDang.docWav(await File(f).readAsBytes());
        demo.add((await bo.nhanDang(BoNhanDang.doiTanSo(y, tanSo))).vanBan);
      }
      if (!mounted) return;
      Navigator.of(context).pushReplacement(PageRouteBuilder(
        pageBuilder: (_, _, _) => TrangChinh(bo: bo, kho: kho, demo: demo),
        transitionsBuilder: (_, a, _, c) => FadeTransition(opacity: a, child: c),
      ));
    } catch (e) {
      setState(() => _loi = '$e');
    }
  }

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    return Scaffold(
      body: Center(
        child: Padding(
          padding: const EdgeInsets.all(32),
          child: Column(mainAxisSize: MainAxisSize.min, children: [
            Icon(Icons.graphic_eq_rounded, size: 72, color: cs.primary),
            const SizedBox(height: 16),
            Text('ViSlim Live', style: Theme.of(context).textTheme.headlineMedium),
            const SizedBox(height: 8),
            Text('Nghe hiểu tiếng Việt ba miền · không cần mạng', style: TextStyle(color: cs.onSurfaceVariant)),
            const SizedBox(height: 28),
            if (_loi == null) ...[
              const SizedBox(width: 180, child: LinearProgressIndicator()),
              const SizedBox(height: 12),
              Text('Đang nạp mô hình ViSlim v3…', style: Theme.of(context).textTheme.bodySmall),
            ] else
              Text('Không nạp được mô hình:\n$_loi', textAlign: TextAlign.center, style: TextStyle(color: cs.error)),
          ]),
        ),
      ),
    );
  }
}

class TrangChinh extends StatefulWidget {
  const TrangChinh({super.key, required this.bo, required this.kho, this.demo = const []});
  final BoNhanDang bo;
  final Kho kho;
  final List<String> demo;

  @override
  State<TrangChinh> createState() => _TrangChinhState();
}

class _TrangChinhState extends State<TrangChinh> {
  final _tab = ValueNotifier<int>(int.tryParse(Platform.environment['VISLIM_TAB'] ?? '') ?? 0);
  final _docLen = DocLen();
  final _khung = GlobalKey();

  @override
  void initState() {
    super.initState();
    // Máy tính: VISLIM_CHUP=<file.png> -> app tự chụp giao diện của chính nó (cho báo cáo) rồi thoát.
    final chup = Platform.environment['VISLIM_CHUP'];
    if (chup != null && chup.isNotEmpty) {
      Future<void>.delayed(const Duration(milliseconds: 1200), () async {
        final r = _khung.currentContext!.findRenderObject()! as RenderRepaintBoundary;
        final anh = await r.toImage(pixelRatio: 2);
        final png = await anh.toByteData(format: ui.ImageByteFormat.png);
        await File(chup).writeAsBytes(png!.buffer.asUint8List());
        exit(0);
      });
    }
  }

  @override
  void dispose() {
    _tab.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final demo = widget.demo;
    final batDau = _tab.value;
    return RepaintBoundary(
      key: _khung,
      child: ValueListenableBuilder<int>(
        valueListenable: _tab,
        builder: (context, tab, _) => Scaffold(
          body: IndexedStack(index: tab, children: [
            ManHoiThoai(bo: widget.bo, kho: widget.kho, docLen: _docLen, tab: _tab, demo: batDau == 0 ? demo : const []),
            ManPhuDe(bo: widget.bo, kho: widget.kho, docLen: _docLen, tab: _tab, demo: batDau == 1 ? demo : const []),
            ManGhiChu(kho: widget.kho, docLen: _docLen),
          ]),
          bottomNavigationBar: NavigationBar(
            selectedIndex: tab,
            onDestinationSelected: (i) => _tab.value = i,
            destinations: const [
              NavigationDestination(icon: Icon(Icons.forum_outlined), selectedIcon: Icon(Icons.forum), label: 'Hội thoại'),
              NavigationDestination(icon: Icon(Icons.subtitles_outlined), selectedIcon: Icon(Icons.subtitles), label: 'Phụ đề'),
              NavigationDestination(icon: Icon(Icons.sticky_note_2_outlined), selectedIcon: Icon(Icons.sticky_note_2), label: 'Ghi chú'),
            ],
          ),
        ),
      ),
    );
  }
}
