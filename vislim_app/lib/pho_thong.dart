// Chuyển phụ đề sang tiếng Việt phổ thông (chạy trên máy, không dùng mạng).
//
// Giọng địa phương không đổi cách VIẾT (mô hình đã ghi đúng chính tả); khác biệt còn lại là TỪ VỰNG địa phương:
// "mô, răng, rứa, chi, tê, ni, chừ, mần, tui, hông…". Phần lớn các từ này cũng là một nửa của từ ghép phổ thông
// ("mô hình", "chi phí", "ni lông", "bên hông", "mùa hè" — trên valid ViMD, 104/104 lần "mô" là "mô hình"),
// nên chỉ thay khi từ đứng riêng, không tạo thành từ ghép đã biết với từ đứng trước / sau.

import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:path_provider/path_provider.dart';

/// Cách hiện phụ đề. Chọn đúng vùng của người nói thì bật thêm các từ đặc trưng của vùng đó
/// (ở chế độ tự động chúng bị bỏ qua vì dễ nhầm với nghĩa phổ thông, vd "mạ" = mẹ / mạ lúa).
enum CheDo {
  nguyenVan('Nguyên văn lời nói', 'Nguyên văn'),
  tuDong('Phổ thông · tự nhận vùng', 'Phổ thông'),
  bac('Phổ thông · người nói giọng Bắc', 'Bắc → PT'),
  trung('Phổ thông · người nói giọng Trung', 'Trung → PT'),
  nam('Phổ thông · người nói giọng Nam', 'Nam → PT');

  const CheDo(this.ten, this.ngan);
  final String ten, ngan;
}

/// Chế độ phụ đề toàn app (mặc định: phổ thông, tự nhận vùng). Bản gốc luôn được lưu nguyên văn.
final cheDoPhuDe = ValueNotifier<CheDo>(CheDo.tuDong);

Future<File> _fileCheDo() async => File('${(await getApplicationSupportDirectory()).path}/che_do_phu_de.txt');

/// Nạp chế độ đã chọn lần trước, và tự lưu mỗi khi người dùng đổi.
Future<void> napCheDo() async {
  try {
    final f = await _fileCheDo();
    if (f.existsSync()) cheDoPhuDe.value = CheDo.values.byName(f.readAsStringSync().trim());
  } catch (_) {}
  cheDoPhuDe.addListener(() async {
    try {
      await (await _fileCheDo()).writeAsString(cheDoPhuDe.value.name);
    } catch (_) {}
  });
}

// ── Hiểu ngữ cảnh bằng Apple Intelligence (iOS 26, chạy trên máy). Không có thì dùng bảng quy tắc bên dưới. ──
const _kenh = MethodChannel('vislim/pho_thong');

/// "ok" khi dùng được; còn lại là lý do (xem [moTaAI]).
final trangThaiAI = ValueNotifier<String>('chua_kiem_tra');

/// Tăng mỗi khi có thêm một câu được mô hình chuyển xong -> giao diện vẽ lại.
final phienBanAI = ValueNotifier<int>(0);

final _daChuyen = <String, String>{};
final _dangCho = <String>{};
Future<void> _hangAI = Future<void>.value();

Future<void> kiemTraAI() async {
  if (!Platform.isIOS) {
    trangThaiAI.value = 'chi_iphone';
    return;
  }
  try {
    trangThaiAI.value = await _kenh.invokeMethod<String>('trangThai') ?? 'khong_kha_dung';
  } catch (_) {
    trangThaiAI.value = 'khong_kha_dung';
  }
}

String moTaAI() => switch (trangThaiAI.value) {
      'ok' => 'Hiểu ngữ cảnh: Apple Intelligence (trên máy)',
      'chua_ho_tro_tieng_viet' => 'Apple Intelligence chưa hỗ trợ tiếng Việt · dùng bảng từ',
      'chua_bat_apple_intelligence' => 'Bật Apple Intelligence trong Cài đặt để hiểu ngữ cảnh',
      'mo_hinh_dang_tai' => 'Apple Intelligence đang tải mô hình · tạm dùng bảng từ',
      'may_khong_ho_tro' => 'Máy không hỗ trợ Apple Intelligence · dùng bảng từ',
      'chi_iphone' => 'Hiểu ngữ cảnh chỉ có trên iPhone · dùng bảng từ',
      _ => 'Dùng bảng từ địa phương',
    };

final _tuTach = RegExp(r'[\p{L}\p{N}]+', unicode: true);

/// Chặn kết quả "lạc đề" của mô hình ngôn ngữ: phải giữ phần lớn từ gốc và độ dài tương đương.
bool _hopLe(String goc, String moi) {
  final a = _tuTach.allMatches(goc.toLowerCase()).map((m) => m.group(0)!).toList();
  final b = _tuTach.allMatches(moi.toLowerCase()).map((m) => m.group(0)!).toSet();
  if (a.isEmpty || b.isEmpty) return false;
  final giu = a.where(b.contains).length / a.length;
  final tiLe = b.length / a.toSet().length;
  return giu >= 0.5 && tiLe > 0.6 && tiLe < 1.7;
}

/// Câu đang chờ mô hình ngôn ngữ chuyển (để giao diện hiện dấu "đang hiểu ngữ cảnh").
bool dangChoAI(String s) => _dangCho.contains('${cheDoPhuDe.value.name}|$s');

/// Văn bản để hiển thị / đọc / chia sẻ theo chế độ hiện tại.
/// [daChot]: câu đã chốt thì gửi thêm cho mô hình ngôn ngữ (chữ tạm chỉ dùng bảng quy tắc cho nhanh).
String hienThi(String s, {bool daChot = true}) {
  final cd = cheDoPhuDe.value;
  if (cd == CheDo.nguyenVan) return s;
  final luat = phoThong(s, vung: cd);
  if (!daChot || trangThaiAI.value != 'ok' || s.trim().isEmpty) return luat;
  final k = '${cd.name}|$s';
  final ai = _daChuyen[k];
  if (ai != null) return ai;
  if (_dangCho.add(k)) {
    _hangAI = _hangAI.then((_) async {
      try {
        final r = await _kenh.invokeMethod<String>('chuyen', {'cau': s, 'vung': cd.name});
        _daChuyen[k] = (r != null && _hopLe(s, r)) ? r : luat;
      } catch (_) {
        _daChuyen[k] = luat;
      }
      _dangCho.remove(k);
      phienBanAI.value++;
    });
  }
  return luat;
}

class _Luat {
  const _Luat(this.thay, {this.sauCam = const {}, this.truocCam = const {}, this.truocCan, this.sauCan, this.chiCuoiCau = false});
  final String thay;
  final Set<String> sauCam, truocCam;     // không thay nếu từ sau / từ trước thuộc tập này (từ ghép phổ thông)
  final Set<String>? truocCan, sauCan;    // chỉ thay nếu từ trước HOẶC từ sau thuộc một trong hai tập này
  final bool chiCuoiCau;                  // trợ từ cuối câu ("hè" -> "nhỉ")
}

// Cụm nhiều từ: thay trước, khớp nguyên cụm.
const _cum = <String, String>{
  'bây chừ': 'bây giờ',
  'giờ chừ': 'giờ',
  'tụi tui': 'chúng tôi',
  'bữa ni': 'hôm nay',
  'bựa ni': 'hôm nay',
  'khi tê': 'hồi trước',
  'bên tê': 'bên kia',
  'bên nớ': 'bên đó',
  'như ri': 'như thế này',
  'như rứa': 'như vậy',
  'răng rứa': 'sao vậy',
  'làm răng': 'làm sao',
  'chi rứa': 'gì vậy',
  'ở mô': 'ở đâu',
  'đi mô': 'đi đâu',
  'chỗ mô': 'chỗ nào',
  'khi mô': 'khi nào',
  'răng mà': 'sao mà',
};

const _tu = <String, _Luat>{
  'mô': _Luat('đâu', sauCam: {'hình', 'phỏng', 'tả', 'đun', 'tô', 'men', 'típ', 'tơ', 'tê'}, truocCam: {'quy', 'đại', 'thể', 'vi', 'vĩ'}),
  // "chi" còn nghĩa là chi tiêu ("chi thường xuyên", "tổng chi") -> chỉ đổi khi đứng sau động từ / danh từ chung
  'chi': _Luat('gì',
      truocCan: {'làm', 'mần', 'cái', 'hàng', 'rau', 'thứ', 'việc', 'chuyện', 'mua', 'hỏi', 'biết', 'nói', 'ăn', 'có', 'là', 'chi'},
      sauCan: {'rứa', 'ri', 'nữa'},
      sauCam: {'phí', 'hội', 'bộ', 'tiết', 'tiêu', 'trả', 'cục', 'nhánh', 'đoàn', 'viện', 'phối', 'li', 'tiền', 'ngân', 'cấp', 'lương', 'đội', 'chít', 'đạo', 'ủy', 'uỷ', 'trội', 'thu', 'phiếu', 'đảng', 'đầu', 'thường', 'là'},
      truocCam: {'thu', 'tứ', 'kinh', 'các', 'những', 'tám', 'mỗi', 'linh', 'rất', 'tổng', 'mức'}),
  'răng': _Luat('sao', truocCan: {'làm', 'mần', 'vì', 'tại', 'chi', 'thế', 'ra', 'có'}, sauCan: {'rứa', 'mà', 'không', 'rồi'}),
  'rứa': _Luat('vậy'),
  'tê': _Luat('kia', sauCam: {'liệt', 'tái', 'giác', 'buốt', 'tê', 'cóng', 'bì', 'dại', 'thấp'}, truocCam: {'tê'}),
  'nớ': _Luat('đó'),
  'ni': _Luat('này', sauCam: {'lông', 'cô', 'sư', 'tơ', 'ken', 'trát'}),
  'chừ': _Luat('giờ'),
  'mần': _Luat('làm'),
  'nỏ': _Luat('không'),
  'tau': _Luat('tao'),
  'tui': _Luat('tôi'),
  'nhứt': _Luat('nhất'),
  'thiệt': _Luat('thật', sauCam: {'hại', 'thòi', 'mạng', 'thân'}, truocCam: {'thất', 'thua', 'chịu', 'bị'}),
  'hổng': _Luat('không'),
  'hông': _Luat('không', truocCam: {'bên', 'xương', 'eo', 'đau', 'hai', 'vòng', 'cửa', 'mông'}, sauCam: {'hông', 'xe'}),
  'dìa': _Luat('về'),
  'ưng': _Luat('thích', sauCam: {'ý', 'thuận', 'chuẩn'}),
  'ổng': _Luat('ông ấy'),
  'bả': _Luat('bà ấy', sauCam: {'vai', 'chó', 'chuột'}),
  'trển': _Luat('trên đó'),
  'bển': _Luat('bên đó'),
  'tề': _Luat('kìa'),
  'nì': _Luat('này'),
  'hỉ': _Luat('nhỉ'),
  'hè': _Luat('nhỉ', truocCam: {'mùa', 'dịp', 'kỳ', 'kì', 'nghỉ', 'đầu', 'cuối', 'trại', 'vỉa', 'chợ', 'hội'}, chiCuoiCau: true),
};

// Từ đặc trưng từng vùng: chỉ dùng khi người dùng chọn đúng vùng đó. Ghi đè luật chung cùng từ.
const _rang = {'hàm', 'sâu', 'khôn', 'sữa', 'cửa', 'nanh', 'giả', 'miệng', 'lợi', 'cỏ', 'cưa', 'lược', 'bừa', 'cấm'};
const _tuVung = <CheDo, Map<String, _Luat>>{
  CheDo.trung: {
    // ở miền Trung "răng" đứng riêng thường là "sao"; vẫn giữ nghĩa cái răng khi đi với từ chỉ răng
    'răng': _Luat('sao', sauCam: _rang, truocCam: {'hàm', 'cái', 'đánh', 'mọc', 'đau', 'sâu', 'nhổ', 'trám', 'chải', 'hở', 'gãy', 'chân', 'kem', 'bàn', 'những', 'các', 'hai', 'cạo', 'nghiến'}),
    'mi': _Luat('mày', sauCam: {'mắt', 'li', 'lông', 'ni', 'nơ', 'ca', 'crô', 'nhon', 'mi'}, truocCam: {'lông', 'hàng', 'mi', 'vi', 'đô', 'si'}),
    'mạ': _Luat('mẹ', sauCam: {'non', 'vàng', 'kẽm', 'điện', 'lúa', 'bạc', 'crôm', 'đồng', 'ruộng', 'mùa', 'chiêm', 'xuân', 'mạ'}, truocCam: {'gieo', 'cấy', 'nhổ', 'ruộng', 'mạ', 'bó', 'xi', 'lớp', 'đất', 'được', 'bị'}),
    'bọ': _Luat('bố', sauCam: {'xít', 'gậy', 'cạp', 'hung', 'ngựa', 'chét', 'rùa', 'que', 'cánh', 'rầy', 'trĩ', 'hà', 'nẹt', 'dừa', 'gạo', 'chó', 'mắt', 'xòe', 'nhảy'}, truocCam: {'con', 'sâu', 'loài', 'côn', 'diệt', 'các', 'những', 'bắt', 'lũ', 'đàn'}),
    'ri': _Luat('thế này', truocCan: {'làm', 'mần', 'cứ', 'răng', 'rứa', 'cái', 'chi'}),
    'hấn': _Luat('hắn'),
    'choa': _Luat('chúng tôi'),
    'nác': _Luat('nước'),
    'ngái': _Luat('xa'),
    'nhởi': _Luat('chơi'),
    'chộ': _Luat('thấy'),
    'trù': _Luat('đâu', truocCan: {'ở', 'đi', 'mô'}),
  },
  CheDo.nam: {
    'vô': _Luat('vào', sauCam: {'cùng', 'cơ', 'địch', 'hạn', 'tận', 'ích', 'lý', 'lí', 'tư', 'số', 'danh', 'gia', 'hình', 'điều', 'tình', 'ý', 'tri', 'trùng', 'thường', 'vị', 'hiệu', 'nghĩa', 'tuyến', 'sản', 'chính', 'căn', 'ơn', 'duyên', 'cảm', 'giá', 'học', 'minh', 'dụng', 'tội', 'tâm', 'can', 'phúc', 'cực', 'biên', 'lại', 'ưu', 'thần', 'cớ', 'song', 'thức', 'trách', 'vàn', 'kể', 'khối', 'tính', 'sinh', 'nhân', 'vọng', 'đạo', 'cố', 'lo', 'vi'}, truocCam: {'hư', 'thiên', 'hồ', 'tham'}),
    'ảnh': _Luat('anh ấy',
        truocCan: {'mà', 'thì', 'là', 'nói', 'hỏi', 'kêu', 'biểu', 'với', 'cho', 'gặp', 'thấy', 'nhờ', 'còn', 'rồi', 'tại'},
        sauCan: {'nói', 'đi', 'làm', 'có', 'về', 'biểu', 'kêu', 'ở', 'cũng', 'không', 'hông', 'đang', 'mới', 'đã', 'sẽ', 'thì', 'hỏi', 'bảo', 'muốn', 'thích', 'lo'},
        truocCam: {'hình', 'bức', 'tấm', 'chụp', 'những', 'các', 'của', 'in', 'ảnh', 'phản', 'điện', 'nhiếp', 'xem', 'đăng', 'gửi', 'tranh', 'mấy'},
        sauCam: {'hưởng', 'chụp', 'đẹp', 'cưới', 'thẻ', 'màu', 'số', 'viện', 'hậu', 'tĩnh', 'động', 'ảo', 'chân', 'minh', 'trên', 'này', 'đó'}),
    'biểu': _Luat('bảo',
        truocCan: {'má', 'ba', 'ổng', 'bả', 'ảnh', 'chỉ', 'nó', 'tui', 'ông', 'bà', 'anh', 'chị', 'em', 'cô', 'chú', 'người', 'mẹ', 'bố', 'họ', 'ai', 'thầy', 'ngoại', 'nội'},
        sauCam: {'diễn', 'tình', 'quyết', 'hiện', 'đồ', 'mẫu', 'tượng', 'ngữ', 'thị', 'dương', 'lộ', 'trưng', 'giá', 'thuế', 'ngân', 'cảm', 'đạt', 'bì'}),
    'mắc': _Luat('đắt',
        sauCan: {'quá', 'lắm', 'hơn', 'dữ', 'tiền', 'thấy', 'mỏ'},
        truocCan: {'giá', 'hơi', 'rất', 'quá', 'cũng', 'đồ', 'hàng', 'bán', 'mua', 'vậy', 'nhiêu'},
        sauCam: {'công', 'mưa', 'kẹt', 'nợ', 'bệnh', 'lỗi', 'cỡ', 'cạn', 'câu', 'cười', 'màn', 'võng', 'áo', 'bẫy', 'lừa', 'nghẹn', 'xương'}),
    'má': _Luat('mẹ', sauCam: {'hồng', 'lúm', 'phính', 'ửng', 'đỏ', 'bánh', 'trái', 'phải', 'đào', 'cóp'}, truocCam: {'gò', 'hai', 'đôi', 'bầu', 'hôn', 'xoa', 'má', 'tát', 'vào', 'lên'}),
    'nghen': _Luat('nhé', chiCuoiCau: true),
    'nhen': _Luat('nhé', chiCuoiCau: true),
    'hen': _Luat('nhé', chiCuoiCau: true),
    'nha': _Luat('nhé', chiCuoiCau: true),
    'dzậy': _Luat('vậy'),
    'dô': _Luat('vào', sauCam: {'tư'}),
  },
  CheDo.bac: {
    'giời': _Luat('trời'),
    'nhời': _Luat('lời'),
    'giăng': _Luat('trăng', sauCam: {'lưới', 'dây', 'mắc', 'bẫy', 'tơ', 'câu', 'hàng', 'biểu', 'ngữ', 'đèn', 'kín', 'khắp', 'ra'}, truocCam: {'được', 'bị', 'đã', 'đang', 'đem', 'mang', 'đi'}),
    'giai': _Luat('trai', truocCan: {'con', 'thằng', 'anh', 'bạn', 'trai', 'gái'}, sauCan: {'gái', 'tráng'}),
    'giồng': _Luat('trồng'),
    'giâu': _Luat('trâu'),
  },
};

final _tachTu = RegExp(r'[\p{L}\p{N}]+|[^\p{L}\p{N}]+', unicode: true);
final _laTu = RegExp(r'^[\p{L}\p{N}]+$', unicode: true);
final _ketCau = RegExp(r'[.?!,;:]');

String _giuHoa(String goc, String moi) =>
    goc.isNotEmpty && goc[0] != goc[0].toLowerCase() ? moi[0].toUpperCase() + moi.substring(1) : moi;

/// Chuyển một câu sang từ vựng phổ thông. Không đổi những gì không chắc chắn.
/// [vung]: vùng của người nói; chọn đúng vùng thì đổi thêm các từ đặc trưng của vùng đó.
String phoThong(String s, {CheDo vung = CheDo.tuDong}) {
  final rieng = _tuVung[vung] ?? const <String, _Luat>{};
  _Luat? luat(String w) => rieng[w] ?? _tu[w];
  final phan = _tachTu.allMatches(s).map((m) => m.group(0)!).toList();
  // chỉ số các phần là từ
  final viTri = [for (var i = 0; i < phan.length; i++) if (_laTu.hasMatch(phan[i])) i];
  String thap(int k) => k >= 0 && k < viTri.length ? phan[viTri[k]].toLowerCase() : '';
  bool cuoiCau(int k) {
    final i = viTri[k];
    if (i + 1 >= phan.length) return true;
    return _ketCau.hasMatch(phan[i + 1]);
  }

  // viết hoa mà không đứng đầu câu -> tên riêng ("thôn Chi Chỉ", "Rộc Rứa"): không đổi
  bool tenRieng(int k) {
    final w = phan[viTri[k]];
    if (w[0] == w[0].toLowerCase()) return false;
    if (k == 0) return false;
    final giua = phan.sublist(viTri[k - 1] + 1, viTri[k]).join();
    return !RegExp(r'[.?!]').hasMatch(giua);
  }

  final ra = List<String>.from(phan);
  var k = 0;
  while (k < viTri.length) {
    // cụm hai từ, chỉ khi giữa hai từ là khoảng trắng
    if (k + 1 < viTri.length && phan[viTri[k] + 1].trim().isEmpty && viTri[k + 1] == viTri[k] + 2) {
      final c = _cum['${thap(k)} ${thap(k + 1)}'];
      final camSau = luat(thap(k + 1))?.sauCam.contains(thap(k + 2)) ?? false;
      if (c != null && !camSau && !tenRieng(k) && !tenRieng(k + 1)) {
        ra[viTri[k]] = _giuHoa(phan[viTri[k]], c);
        ra[viTri[k] + 1] = '';
        ra[viTri[k + 1]] = '';
        k += 2;
        continue;
      }
    }
    final l = luat(thap(k));
    if (l != null && !tenRieng(k)) {
      final truoc = thap(k - 1), sau = cuoiCau(k) ? '' : thap(k + 1);
      var duoc = !l.sauCam.contains(sau) && !l.truocCam.contains(truoc);
      if (l.truocCan != null || l.sauCan != null) {
        duoc = duoc && ((l.truocCan?.contains(truoc) ?? false) || (l.sauCan?.contains(sau) ?? false));
      }
      if (l.chiCuoiCau) duoc = duoc && cuoiCau(k);
      if (duoc) ra[viTri[k]] = _giuHoa(phan[viTri[k]], l.thay);
    }
    k++;
  }
  return ra.join();
}
