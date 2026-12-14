// Thành phần dùng chung: đọc to (TTS của hệ điều hành, offline nếu máy có giọng tiếng Việt), thanh âm lượng, nút micro.
import 'package:flutter/material.dart';
import 'package:flutter_tts/flutter_tts.dart';

import 'pho_thong.dart';

class DocLen {
  final _tts = FlutterTts();
  bool _san = false;

  Future<void> _khoiTao() async {
    if (_san) return;
    try {
      await _tts.setLanguage('vi-VN');
      await _tts.setSpeechRate(0.48);
    } catch (_) {}
    _san = true;
  }

  Future<void> doc(String s) async {
    await _khoiTao();
    try {
      await _tts.stop();
      await _tts.speak(s);
    } catch (_) {}
  }

  Future<void> dung() async {
    try {
      await _tts.stop();
    } catch (_) {}
  }
}

/// Thanh âm lượng nhỏ: cho người dùng thấy micro đang nghe.
class ThanhAmLuong extends StatelessWidget {
  const ThanhAmLuong({super.key, required this.muc, this.rong = 120});
  final double muc;
  final double rong;

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    return SizedBox(
      width: rong,
      height: 6,
      child: ClipRRect(
        borderRadius: BorderRadius.circular(3),
        child: LinearProgressIndicator(
          value: muc.clamp(0.0, 1.0),
          backgroundColor: cs.surfaceContainerHighest,
          color: cs.primary,
        ),
      ),
    );
  }
}

/// Nút micro tròn lớn, đổi màu khi đang nghe, có vòng "thở" khi đang có tiếng nói.
class NutMicro extends StatelessWidget {
  const NutMicro({super.key, required this.dangNghe, required this.dangNoi, required this.onTap, this.coNut = 72, this.bat = true});
  final bool dangNghe, dangNoi, bat;
  final VoidCallback onTap;
  final double coNut;

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    return AnimatedContainer(
      duration: const Duration(milliseconds: 180),
      padding: EdgeInsets.all(dangNoi ? 7 : 0),
      decoration: BoxDecoration(shape: BoxShape.circle, color: dangNoi ? cs.error.withValues(alpha: .25) : Colors.transparent),
      child: SizedBox(
        width: coNut,
        height: coNut,
        child: FilledButton(
          onPressed: bat ? onTap : null,
          style: FilledButton.styleFrom(
            shape: const CircleBorder(),
            padding: EdgeInsets.zero,
            backgroundColor: dangNghe ? cs.error : cs.primary,
          ),
          child: Icon(dangNghe ? Icons.stop_rounded : Icons.mic_rounded, size: coNut * .48),
        ),
      ),
    );
  }
}

/// Nút trên thanh tiêu đề: chọn nguyên văn / phổ thông và vùng của người nói.
class NutPhoThong extends StatelessWidget {
  const NutPhoThong({super.key});

  @override
  Widget build(BuildContext context) => ListenableBuilder(
        listenable: Listenable.merge([cheDoPhuDe, trangThaiAI]),
        builder: (context, _) {
          final cd = cheDoPhuDe.value;
          return PopupMenuButton<CheDo>(
          tooltip: 'Phụ đề: ${cd.ten}',
          initialValue: cd,
          onSelected: (v) {
            cheDoPhuDe.value = v;
            baoNhanh(context, 'Phụ đề: ${v.ten}');
          },
          itemBuilder: (_) => [
            for (final v in CheDo.values) ...[
              if (v == CheDo.bac) const PopupMenuDivider(),
              CheckedPopupMenuItem(value: v, checked: v == cd, child: Text(v.ten)),
            ],
            const PopupMenuDivider(),
            PopupMenuItem(
              enabled: false,
              child: Row(children: [
                Icon(trangThaiAI.value == 'ok' ? Icons.auto_awesome : Icons.menu_book_outlined, size: 18),
                const SizedBox(width: 8),
                Flexible(child: Text(moTaAI(), style: const TextStyle(fontSize: 13))),
              ]),
            ),
          ],
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 8),
            child: Chip(
              avatar: const Icon(Icons.translate_rounded, size: 18),
              label: Text(cd.ngan),
              visualDensity: VisualDensity.compact,
            ),
          ),
        );
        },
      );
}

/// Dòng nhỏ "nguyên văn" dưới câu đã chuyển sang phổ thông (chỉ hiện khi có từ bị đổi).
class DongNguyenVan extends StatelessWidget {
  const DongNguyenVan(this.goc, {super.key, required this.mau, this.co = 13});
  final String goc;
  final Color mau;
  final double co;

  @override
  Widget build(BuildContext context) {
    if (hienThi(goc) == goc) return const SizedBox.shrink();
    return Padding(
      padding: const EdgeInsets.only(top: 2),
      child: Text('Nguyên văn: $goc', style: TextStyle(fontSize: co, fontStyle: FontStyle.italic, color: mau)),
    );
  }
}

void baoNhanh(BuildContext context, String s) =>
    ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(s), duration: const Duration(seconds: 2)));
