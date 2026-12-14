// PHỤ ĐỀ — nghe liên tục người đối diện / loa / video và hiện chữ lớn; tự ngắt câu khi người nói dừng.
// Dùng cho người khiếm thính, khi nghe giọng vùng khác khó hiểu, hoặc ghi lại một buổi họp / bài giảng.
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import 'chung.dart';
import 'kho.dart';
import 'nghe_lien_tuc.dart';
import 'nhan_dang.dart';
import 'pho_thong.dart';

class ManPhuDe extends StatefulWidget {
  const ManPhuDe({super.key, required this.bo, required this.kho, required this.docLen, required this.tab, this.demo = const []});
  final BoNhanDang bo;
  final Kho kho;
  final DocLen docLen;
  final ValueNotifier<int> tab;
  final List<String> demo;

  @override
  State<ManPhuDe> createState() => _ManPhuDeState();
}

class _ManPhuDeState extends State<ManPhuDe> {
  final _dong = <Dong>[];
  final _tam = <int, String>{};
  NgheLienTuc? _nghe;
  bool _dangNoi = false;
  double _muc = 0, _co = 26;

  @override
  void initState() {
    super.initState();
    widget.tab.addListener(_doiTab);
    _dong.addAll(widget.demo.map((s) => Dong(s, luc: DateTime.now())));
    // Kiểm thử từ máy tính: VISLIM_TU_NGHE=1 (kèm VISLIM_TAB=1) -> tự bật nghe ngay khi mở app.
    if (Platform.environment['VISLIM_TU_NGHE'] == '1') {
      WidgetsBinding.instance.addPostFrameCallback((_) => Future<void>.delayed(const Duration(seconds: 2), _batTat));
    }
  }

  @override
  void dispose() {
    widget.tab.removeListener(_doiTab);
    _nghe?.huy();
    super.dispose();
  }

  void _doiTab() {
    if (widget.tab.value != 1) _dung();
  }

  Future<void> _dung() async {
    final n = _nghe;
    _nghe = null;
    if (mounted) setState(() {});
    await n?.dung();
  }

  Future<void> _batTat() async {
    if (_nghe != null) {
      await _dung();
      return;
    }
    final n = NgheLienTuc(
      widget.bo,
      imLangChot: 0.6,
      toiDaGiay: 20,
      onTam: (id, s) => mounted ? setState(() => _tam[id] = s) : null,
      onChot: (id, s, _) {
        if (!mounted) return;
        setState(() {
          _tam.remove(id);
          if (s.trim().isNotEmpty) _dong.add(Dong(s, luc: DateTime.now()));
        });
      },
      onMucAm: (m) => mounted ? setState(() => _muc = m) : null,
      onTrangThai: (noi) {
        if (Platform.environment['VISLIM_TU_NGHE'] == '1') stdout.writeln('VISLIM_NGHE ${noi ? 'noi' : 'dung'} muc=${_muc.toStringAsFixed(2)}');
        if (mounted) setState(() => _dangNoi = noi);
      },
    );
    final duoc = await n.batDau();
    if (Platform.environment['VISLIM_TU_NGHE'] == '1') stdout.writeln('VISLIM_NGHE batDau=$duoc');
    if (!duoc) {
      if (mounted) baoNhanh(context, 'Chưa có quyền dùng micro');
      return;
    }
    setState(() => _nghe = n);
  }

  Future<void> _luu() async {
    if (_dong.isEmpty) {
      baoNhanh(context, 'Chưa có câu nào để lưu');
      return;
    }
    await widget.kho.them(Phien(
      id: DateTime.now().microsecondsSinceEpoch.toString(),
      loai: 'phu_de',
      luc: _dong.first.luc,
      dong: List.of(_dong),
    ));
    if (mounted) baoNhanh(context, 'Đã lưu vào Ghi chú');
  }

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    final dangNghe = _nghe != null;
    final tam = _tam.values.join(' ');
    final muc = [..._dong.map((d) => (d.vanBan, false)), if (tam.isNotEmpty) (tam, true)].reversed.toList();
    return ListenableBuilder(listenable: Listenable.merge([cheDoPhuDe, phienBanAI, trangThaiAI]), builder: (context, _) => Scaffold(
      appBar: AppBar(
        title: const Text('Phụ đề trực tiếp'),
        actions: [
          const NutPhoThong(),
          IconButton(tooltip: 'Chữ nhỏ hơn', icon: const Icon(Icons.text_decrease), onPressed: () => setState(() => _co = (_co - 3).clamp(16, 56))),
          IconButton(tooltip: 'Chữ lớn hơn', icon: const Icon(Icons.text_increase), onPressed: () => setState(() => _co = (_co + 3).clamp(16, 56))),
          IconButton(tooltip: 'Sao chép tất cả', icon: const Icon(Icons.copy_all_outlined), onPressed: () {
            Clipboard.setData(ClipboardData(text: _dong.map((d) => hienThi(d.vanBan)).join('\n')));
            baoNhanh(context, 'Đã sao chép');
          }),
          IconButton(tooltip: 'Lưu', icon: const Icon(Icons.bookmark_add_outlined), onPressed: _luu),
          IconButton(tooltip: 'Xoá màn hình', icon: const Icon(Icons.delete_sweep_outlined), onPressed: () => setState(() {
                _dong.clear();
                _tam.clear();
              })),
        ],
      ),
      body: SafeArea(
        child: Column(
          children: [
            Expanded(
              child: muc.isEmpty
                  ? Center(
                      child: Padding(
                        padding: const EdgeInsets.all(32),
                        child: Column(mainAxisSize: MainAxisSize.min, children: [
                          Icon(Icons.hearing_rounded, size: 64, color: cs.primary),
                          const SizedBox(height: 16),
                          Text('Đặt máy gần người nói rồi bấm nút bên dưới.\nChữ sẽ hiện ra khi họ nói — giọng Bắc, Trung hay Nam đều được.',
                              textAlign: TextAlign.center, style: TextStyle(color: cs.onSurfaceVariant, fontSize: 16)),
                        ]),
                      ),
                    )
                  : ListView.builder(
                      reverse: true,
                      padding: const EdgeInsets.fromLTRB(20, 16, 20, 8),
                      itemCount: muc.length,
                      itemBuilder: (_, i) {
                        final (s, laTam) = muc[i];
                        final moiNhat = i == 0 || (i == 1 && muc[0].$2);
                        return GestureDetector(
                          onTap: laTam ? null : () => widget.docLen.doc(hienThi(s)),
                          child: Padding(
                            padding: const EdgeInsets.symmetric(vertical: 6),
                            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                              Text(
                                hienThi(s, daChot: !laTam),
                                style: TextStyle(
                                  fontSize: _co,
                                  height: 1.35,
                                  fontWeight: moiNhat ? FontWeight.w600 : FontWeight.w400,
                                  fontStyle: laTam ? FontStyle.italic : FontStyle.normal,
                                  color: laTam ? cs.primary : (moiNhat ? cs.onSurface : cs.onSurfaceVariant),
                                ),
                              ),
                              if (!laTam) DongNguyenVan(s, mau: cs.onSurfaceVariant, co: (_co * .5).clamp(12, 18)),
                            ]),
                          ),
                        );
                      },
                    ),
            ),
            Container(
              padding: const EdgeInsets.fromLTRB(20, 10, 20, 16),
              decoration: BoxDecoration(color: cs.surfaceContainerLow, border: Border(top: BorderSide(color: cs.outlineVariant))),
              child: Row(
                children: [
                  Expanded(
                    child: Column(crossAxisAlignment: CrossAxisAlignment.start, mainAxisSize: MainAxisSize.min, children: [
                      Text(
                        dangNghe ? (_dangNoi ? 'Đang có người nói…' : 'Đang nghe · chờ tiếng nói') : 'Đã dừng · ${_dong.length} câu',
                        style: Theme.of(context).textTheme.titleSmall,
                      ),
                      const SizedBox(height: 6),
                      if (dangNghe) ThanhAmLuong(muc: _muc, rong: 160) else Text('Chạm vào một câu để máy đọc lại', style: Theme.of(context).textTheme.bodySmall),
                    ]),
                  ),
                  NutMicro(dangNghe: dangNghe, dangNoi: dangNghe && _dangNoi, onTap: _batTat, coNut: 76),
                ],
              ),
            ),
          ],
        ),
      ),
    ));
  }
}
