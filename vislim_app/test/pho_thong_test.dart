import 'package:flutter_test/flutter_test.dart';
import 'package:vislim_app/pho_thong.dart';

void main() {
  test('tự động: chỉ đổi từ chắc chắn, giữ từ ghép phổ thông', () {
    expect(phoThong('Bữa ni mần chi?'), 'Hôm nay làm gì?');
    expect(phoThong('Răng rứa hè?'), 'Sao vậy nhỉ?');
    expect(phoThong('chi phí cho mô hình này'), 'chi phí cho mô hình này');
    expect(phoThong('đau bên hông, mùa hè'), 'đau bên hông, mùa hè');
    expect(phoThong('thôn Chi Chỉ'), 'thôn Chi Chỉ');
  });
  test('giọng Trung', () {
    const v = CheDo.trung;
    expect(phoThong('Mạ ơi mi đi mô rứa?', vung: v), 'Mẹ ơi mày đi đâu vậy?');
    expect(phoThong('gieo mạ xong rồi', vung: v), 'gieo mạ xong rồi');
    expect(phoThong('con bọ xít', vung: v), 'con bọ xít');
    expect(phoThong('lông mi dài', vung: v), 'lông mi dài');
    expect(phoThong('đau răng hàm', vung: v), 'đau răng hàm');
    expect(phoThong('Mạ ơi', vung: CheDo.tuDong), 'Mạ ơi');
  });
  test('giọng Nam', () {
    const v = CheDo.nam;
    expect(phoThong('Má biểu tui vô nhà', vung: v), 'Mẹ bảo tôi vào nhà');
    expect(phoThong('ảnh nói ảnh hông đi', vung: v), 'anh ấy nói anh ấy không đi');
    expect(phoThong('hình ảnh đẹp', vung: v), 'hình ảnh đẹp');
    expect(phoThong('vô cùng vui', vung: v), 'vô cùng vui');
    expect(phoThong('giá mắc quá', vung: v), 'giá đắt quá');
    expect(phoThong('mắc mưa rồi', vung: v), 'mắc mưa rồi');
    expect(phoThong('đi nghen', vung: v), 'đi nhé');
  });
  test('giọng Bắc', () {
    const v = CheDo.bac;
    expect(phoThong('ông giời ơi', vung: v), 'ông trời ơi');
    expect(phoThong('giăng lưới bắt cá', vung: v), 'giăng lưới bắt cá');
    expect(phoThong('thằng con giai', vung: v), 'thằng con trai');
  });
}
