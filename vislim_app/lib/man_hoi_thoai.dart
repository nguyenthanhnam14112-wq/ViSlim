// HỘI THOẠI — hai người ngồi đối diện, mỗi người một nửa màn hình (nửa trên xoay ngược 180°).
// Ai bấm micro phía mình thì lời người đó hiện NGAY KHI ĐANG NÓI ở cả hai nửa; chạm vào câu để máy đọc lại.
// Hữu ích khi hai người khác vùng (Bắc – Trung – Nam) khó nghe giọng nhau, hoặc khi một người khiếm thính.
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import 'chung.dart';
import 'kho.dart';
import 'nghe_lien_tuc.dart';
import 'nhan_dang.dart';
import 'pho_thong.dart';

class TinNhan {
  TinNhan(this.khoa, this.nguoi, this.vanBan, {this.tam = true}) : luc = DateTime.now();
  final String khoa;
  final int nguoi;
  String vanBan;
  bool tam;
  final DateTime luc;
}

class ManHoiThoai extends StatefulWidget {
  const ManHoiThoai({super.key, required this.bo, required this.kho, required this.docLen, required this.tab, this.demo = const []});
  final BoNhanDang bo;
  final Kho kho;
  final DocLen docLen;
  final ValueNotifier<int> tab;
  final List<String> demo;

  @override
  State<ManHoiThoai> createState() => _ManHoiThoaiState();
}

class _ManHoiThoaiState extends State<ManHoiThoai> {
  final _ds = <TinNhan>[];
  NgheLienTuc? _nghe;
  int? _nguoiNghe;
  int _soLanNghe = 0;
  bool _doiDien = true, _dangNoi = false;
  double _muc = 0;

  static const _ten = ['A', 'B'];

  @override
  void initState() {
    super.initState();
    widget.tab.addListener(_doiTab);
    for (var i = 0; i < widget.demo.length; i++) {
      _ds.add(TinNhan('demo$i', i % 2, widget.demo[i], tam: false));
    }
  }

  @override
  void dispose() {
    widget.tab.removeListener(_doiTab);
    _nghe?.huy();
    super.dispose();
  }

  void _doiTab() {
    if (widget.tab.value != 0) _dungNghe();
  }

  Future<void> _dungNghe() async {
    final n = _nghe;
    _nghe = null;
    if (mounted) setState(() => _nguoiNghe = null);
    await n?.dung();
  }

  Future<void> _bam(int nguoi) async {
    if (_nguoiNghe == nguoi) {
      await _dungNghe();
      return;
    }
    await _dungNghe();
    final lan = ++_soLanNghe;
    final n = NgheLienTuc(
      widget.bo,
      imLangChot: 0.8,
      onTam: (id, s) => _capNhat('$lan.$id', nguoi, s, tam: true),
      onChot: (id, s, _) => _capNhat('$lan.$id', nguoi, s, tam: false),
      onMucAm: (m) => mounted ? setState(() => _muc = m) : null,
      onTrangThai: (noi) => mounted ? setState(() => _dangNoi = noi) : null,
    );
    if (!await n.batDau()) {
      if (mounted) baoNhanh(context, 'Chưa có quyền dùng micro');
      return;
    }
    setState(() {
      _nghe = n;
      _nguoiNghe = nguoi;
    });
  }

  void _capNhat(String khoa, int nguoi, String s, {required bool tam}) {
    if (!mounted) return;
    setState(() {
      final i = _ds.indexWhere((t) => t.khoa == khoa);
      if (s.trim().isEmpty) {
        if (!tam && i >= 0) _ds.removeAt(i);
        return;
      }
      if (i < 0) {
        _ds.add(TinNhan(khoa, nguoi, s, tam: tam));
      } else {
        _ds[i]
          ..vanBan = s
          ..tam = tam;
      }
    });
  }

  Future<void> _luu() async {
    final xong = _ds.where((t) => !t.tam).toList();
    if (xong.isEmpty) {
      baoNhanh(context, 'Chưa có câu nào để lưu');
      return;
    }
    await widget.kho.them(Phien(
      id: DateTime.now().microsecondsSinceEpoch.toString(),
      loai: 'hoi_thoai',
      luc: xong.first.luc,
      dong: [for (final t in xong) Dong(t.vanBan, nguoi: t.nguoi, luc: t.luc)],
    ));
    if (mounted) baoNhanh(context, 'Đã lưu vào Ghi chú');
  }

  Future<void> _xoaHet() async {
    await _dungNghe();
    setState(_ds.clear);
  }

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    return ListenableBuilder(listenable: Listenable.merge([cheDoPhuDe, phienBanAI, trangThaiAI]), builder: (context, _) => Scaffold(
      appBar: AppBar(
        title: const Text('Hội thoại'),
        actions: [
          const NutPhoThong(),
          IconButton(
            tooltip: _doiDien ? 'Hai người ngồi cạnh nhau' : 'Hai người ngồi đối diện',
            icon: Icon(_doiDien ? Icons.screen_rotation_alt : Icons.stay_current_portrait),
            onPressed: () => setState(() => _doiDien = !_doiDien),
          ),
          IconButton(tooltip: 'Lưu hội thoại', icon: const Icon(Icons.bookmark_add_outlined), onPressed: _luu),
          IconButton(tooltip: 'Xoá hội thoại', icon: const Icon(Icons.delete_sweep_outlined), onPressed: _xoaHet),
        ],
      ),
      body: SafeArea(
        child: Column(
          children: [
            Expanded(child: RotatedBox(quarterTurns: _doiDien ? 2 : 0, child: _nua(1, cs.tertiaryContainer.withValues(alpha: .35)))),
            Container(height: 1, color: cs.outlineVariant),
            Expanded(child: _nua(0, cs.primaryContainer.withValues(alpha: .25))),
          ],
        ),
      ),
    ));
  }

  Widget _nua(int nguoi, Color nen) {
    final cs = Theme.of(context).colorScheme;
    final dangNghe = _nguoiNghe == nguoi;
    final dsDao = _ds.reversed.toList();
    return ClipRect(child: Container(
      color: nen,
      child: Column(
        children: [
          Expanded(
            child: _ds.isEmpty
                ? Center(
                    child: Padding(
                      padding: const EdgeInsets.all(24),
                      child: Text(
                        'Người ${_ten[nguoi]}: bấm micro bên dưới rồi nói.\nLời của hai bên hiện ở cả hai nửa màn hình.',
                        textAlign: TextAlign.center,
                        style: TextStyle(color: cs.onSurfaceVariant),
                      ),
                    ),
                  )
                : ListView.builder(
                    reverse: true,
                    padding: const EdgeInsets.fromLTRB(12, 12, 12, 4),
                    itemCount: dsDao.length,
                    itemBuilder: (_, i) => _bongBong(dsDao[i], laCuaToi: dsDao[i].nguoi == nguoi),
                  ),
          ),
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 4, 16, 12),
            child: Row(
              children: [
                CircleAvatar(radius: 16, child: Text(_ten[nguoi])),
                const SizedBox(width: 10),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Text(
                        dangNghe ? (_dangNoi ? 'Đang nghe bạn nói…' : 'Đang chờ bạn nói…') : 'Chạm micro để nói',
                        style: Theme.of(context).textTheme.labelLarge,
                      ),
                      const SizedBox(height: 6),
                      if (dangNghe) ThanhAmLuong(muc: _muc),
                    ],
                  ),
                ),
                NutMicro(dangNghe: dangNghe, dangNoi: dangNghe && _dangNoi, onTap: () => _bam(nguoi), coNut: 64),
              ],
            ),
          ),
        ],
      ),
    ));
  }

  Widget _bongBong(TinNhan t, {required bool laCuaToi}) {
    final cs = Theme.of(context).colorScheme;
    final mau = laCuaToi ? cs.primary : cs.surfaceContainerHigh;
    final chu = laCuaToi ? cs.onPrimary : cs.onSurface;
    return Align(
      alignment: laCuaToi ? Alignment.centerRight : Alignment.centerLeft,
      child: GestureDetector(
        onTap: t.tam ? null : () => widget.docLen.doc(hienThi(t.vanBan)),
        onLongPress: () {
          Clipboard.setData(ClipboardData(text: hienThi(t.vanBan)));
          baoNhanh(context, 'Đã sao chép');
        },
        child: Container(
          constraints: BoxConstraints(maxWidth: MediaQuery.of(context).size.width * .78),
          margin: const EdgeInsets.symmetric(vertical: 4),
          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
          decoration: BoxDecoration(
            color: t.tam ? mau.withValues(alpha: .55) : mau,
            borderRadius: BorderRadius.only(
              topLeft: const Radius.circular(18),
              topRight: const Radius.circular(18),
              bottomLeft: Radius.circular(laCuaToi ? 18 : 4),
              bottomRight: Radius.circular(laCuaToi ? 4 : 18),
            ),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text('${_ten[t.nguoi]} · ${gioPhut(t.luc)}${t.tam ? ' · đang nghe…' : ''}',
                  style: TextStyle(fontSize: 11, color: chu.withValues(alpha: .75))),
              const SizedBox(height: 2),
              Text(hienThi(t.vanBan, daChot: !t.tam),
                  style: TextStyle(fontSize: 18, height: 1.3, color: chu, fontStyle: t.tam ? FontStyle.italic : FontStyle.normal)),
              if (!t.tam) DongNguyenVan(t.vanBan, mau: chu.withValues(alpha: .7)),
            ],
          ),
        ),
      ),
    );
  }
}
