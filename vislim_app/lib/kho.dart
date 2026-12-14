// Lưu các phiên (hội thoại, phụ đề, ghi chú) vào một file JSON trong thư mục tài liệu của ứng dụng — chỉ trên máy.
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:path_provider/path_provider.dart';

import 'pho_thong.dart';

class Dong {
  Dong(this.vanBan, {this.nguoi, required this.luc});
  final String vanBan;
  final int? nguoi;          // hội thoại: 0 = người A (phía dưới), 1 = người B (phía trên)
  final DateTime luc;

  Map<String, dynamic> toJson() => {'t': vanBan, if (nguoi != null) 'n': nguoi, 'l': luc.toIso8601String()};
  factory Dong.fromJson(Map<String, dynamic> j) =>
      Dong(j['t'] as String, nguoi: j['n'] as int?, luc: DateTime.parse(j['l'] as String));
}

class Phien {
  Phien({required this.id, required this.loai, required this.luc, required this.dong, this.tieuDe});
  final String id;
  final String loai;         // 'hoi_thoai' | 'phu_de'
  final DateTime luc;
  final List<Dong> dong;
  String? tieuDe;

  String get tenLoai => loai == 'hoi_thoai' ? 'Hội thoại' : 'Phụ đề';
  String get vanBan => dong
      .map((d) => d.nguoi == null ? hienThi(d.vanBan) : '${d.nguoi == 0 ? 'A' : 'B'}: ${hienThi(d.vanBan)}')
      .join('\n');

  Map<String, dynamic> toJson() =>
      {'id': id, 'loai': loai, 'luc': luc.toIso8601String(), 'tieu_de': tieuDe, 'dong': dong.map((d) => d.toJson()).toList()};
  factory Phien.fromJson(Map<String, dynamic> j) => Phien(
        id: j['id'] as String,
        loai: j['loai'] as String,
        luc: DateTime.parse(j['luc'] as String),
        tieuDe: j['tieu_de'] as String?,
        dong: (j['dong'] as List).map((e) => Dong.fromJson(e as Map<String, dynamic>)).toList(),
      );
}

class Kho extends ChangeNotifier {
  final List<Phien> phien = [];
  File? _file;

  Future<void> nap() async {
    try {
      final d = await getApplicationDocumentsDirectory();
      _file = File('${d.path}/nghe_deu_ghi_chu.json');
      if (await _file!.exists()) {
        final j = jsonDecode(await _file!.readAsString()) as List;
        phien
          ..clear()
          ..addAll(j.map((e) => Phien.fromJson(e as Map<String, dynamic>)));
      }
    } catch (_) {
      // file hỏng hoặc không đọc được: bắt đầu trống, không làm sập ứng dụng
    }
    notifyListeners();
  }

  Future<void> _luu() async {
    if (_file == null) return;
    await _file!.writeAsString(jsonEncode(phien.map((p) => p.toJson()).toList()));
  }

  Future<void> them(Phien p) async {
    if (p.dong.isEmpty) return;
    phien.insert(0, p);
    notifyListeners();
    await _luu();
  }

  Future<void> xoa(Phien p) async {
    phien.remove(p);
    notifyListeners();
    await _luu();
  }

  Future<void> doiTen(Phien p, String ten) async {
    p.tieuDe = ten;
    notifyListeners();
    await _luu();
  }
}

String gioPhut(DateTime t) => '${t.hour.toString().padLeft(2, '0')}:${t.minute.toString().padLeft(2, '0')}';
String ngayGio(DateTime t) =>
    '${t.day.toString().padLeft(2, '0')}/${t.month.toString().padLeft(2, '0')}/${t.year} ${gioPhut(t)}';
