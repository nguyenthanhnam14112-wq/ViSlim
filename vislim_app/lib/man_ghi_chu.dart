// GHI CHÚ — các phiên hội thoại / phụ đề đã lưu trên máy: xem, đổi tên, sao chép, chia sẻ, đọc to, xoá.
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:share_plus/share_plus.dart';

import 'chung.dart';
import 'kho.dart';
import 'pho_thong.dart';

class ManGhiChu extends StatelessWidget {
  const ManGhiChu({super.key, required this.kho, required this.docLen});
  final Kho kho;
  final DocLen docLen;

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    return Scaffold(
      appBar: AppBar(title: const Text('Ghi chú đã lưu')),
      body: ListenableBuilder(
        listenable: kho,
        builder: (context, _) => kho.phien.isEmpty
            ? Center(
                child: Padding(
                  padding: const EdgeInsets.all(32),
                  child: Column(mainAxisSize: MainAxisSize.min, children: [
                    Icon(Icons.sticky_note_2_outlined, size: 56, color: cs.outline),
                    const SizedBox(height: 12),
                    Text('Chưa có ghi chú.\nBấm biểu tượng lưu ở màn Hội thoại hoặc Phụ đề.',
                        textAlign: TextAlign.center, style: TextStyle(color: cs.onSurfaceVariant)),
                  ]),
                ),
              )
            : ListView.separated(
                padding: const EdgeInsets.all(12),
                itemCount: kho.phien.length,
                separatorBuilder: (_, _) => const SizedBox(height: 8),
                itemBuilder: (context, i) {
                  final p = kho.phien[i];
                  return Card(
                    clipBehavior: Clip.antiAlias,
                    child: ListTile(
                      leading: CircleAvatar(child: Icon(p.loai == 'hoi_thoai' ? Icons.forum_outlined : Icons.subtitles_outlined)),
                      title: Text(p.tieuDe ?? '${p.tenLoai} · ${ngayGio(p.luc)}', maxLines: 1, overflow: TextOverflow.ellipsis),
                      subtitle: Text('${p.dong.length} câu · ${hienThi(p.dong.first.vanBan)}', maxLines: 2, overflow: TextOverflow.ellipsis),
                      onTap: () => Navigator.of(context).push(MaterialPageRoute(builder: (_) => ManChiTiet(phien: p, kho: kho, docLen: docLen))),
                    ),
                  );
                },
              ),
      ),
    );
  }
}

class ManChiTiet extends StatelessWidget {
  const ManChiTiet({super.key, required this.phien, required this.kho, required this.docLen});
  final Phien phien;
  final Kho kho;
  final DocLen docLen;

  Future<void> _doiTen(BuildContext context) async {
    final c = TextEditingController(text: phien.tieuDe ?? '');
    final ten = await showDialog<String>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Đặt tên ghi chú'),
        content: TextField(controller: c, autofocus: true, decoration: const InputDecoration(hintText: 'Ví dụ: Họp tổ chiều thứ Hai')),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Huỷ')),
          FilledButton(onPressed: () => Navigator.pop(ctx, c.text.trim()), child: const Text('Lưu')),
        ],
      ),
    );
    if (ten != null && ten.isNotEmpty) await kho.doiTen(phien, ten);
  }

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    return ListenableBuilder(
      listenable: kho,
      builder: (context, _) => Scaffold(
        appBar: AppBar(
          title: Text(phien.tieuDe ?? phien.tenLoai),
          actions: [
            IconButton(tooltip: 'Đổi tên', icon: const Icon(Icons.edit_outlined), onPressed: () => _doiTen(context)),
            IconButton(tooltip: 'Sao chép', icon: const Icon(Icons.copy_all_outlined), onPressed: () {
              Clipboard.setData(ClipboardData(text: phien.vanBan));
              baoNhanh(context, 'Đã sao chép');
            }),
            IconButton(tooltip: 'Chia sẻ', icon: const Icon(Icons.share_outlined), onPressed: () {
              SharePlus.instance.share(ShareParams(text: phien.vanBan, subject: phien.tieuDe ?? phien.tenLoai));
            }),
            IconButton(tooltip: 'Xoá', icon: const Icon(Icons.delete_outline), onPressed: () async {
              final ok = await showDialog<bool>(
                context: context,
                builder: (ctx) => AlertDialog(
                  title: const Text('Xoá ghi chú này?'),
                  actions: [
                    TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('Huỷ')),
                    FilledButton(onPressed: () => Navigator.pop(ctx, true), child: const Text('Xoá')),
                  ],
                ),
              );
              if (ok == true && context.mounted) {
                await kho.xoa(phien);
                if (context.mounted) Navigator.pop(context);
              }
            }),
          ],
        ),
        body: ListView.builder(
          padding: const EdgeInsets.all(16),
          itemCount: phien.dong.length + 1,
          itemBuilder: (_, i) {
            if (i == 0) {
              return Padding(
                padding: const EdgeInsets.only(bottom: 12),
                child: Text('${phien.tenLoai} · ${ngayGio(phien.luc)} · ${phien.dong.length} câu',
                    style: TextStyle(color: cs.onSurfaceVariant)),
              );
            }
            final d = phien.dong[i - 1];
            return ListTile(
              contentPadding: EdgeInsets.zero,
              leading: d.nguoi == null ? null : CircleAvatar(radius: 14, child: Text(d.nguoi == 0 ? 'A' : 'B', style: const TextStyle(fontSize: 12))),
              title: SelectableText(hienThi(d.vanBan), style: const TextStyle(fontSize: 17, height: 1.35)),
              subtitle: Text(gioPhut(d.luc)),
              trailing: IconButton(icon: const Icon(Icons.volume_up_outlined), tooltip: 'Đọc to', onPressed: () => docLen.doc(hienThi(d.vanBan))),
            );
          },
        ),
      ),
    );
  }
}
