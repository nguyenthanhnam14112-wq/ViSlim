import Flutter
import UIKit
#if canImport(FoundationModels)
import FoundationModels
#endif

@main
@objc class AppDelegate: FlutterAppDelegate, FlutterImplicitEngineDelegate {
  override func application(
    _ application: UIApplication,
    didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]?
  ) -> Bool {
    return super.application(application, didFinishLaunchingWithOptions: launchOptions)
  }

  func didInitializeImplicitFlutterEngine(_ engineBridge: FlutterImplicitEngineBridge) {
    GeneratedPluginRegistrant.register(with: engineBridge.pluginRegistry)
    if let reg = engineBridge.pluginRegistry.registrar(forPlugin: "VislimPhoThong") {
      PhoThongLLM.dangKy(reg.messenger())
    }
  }
}

/// Chuyển phụ đề phương ngữ sang tiếng Việt phổ thông bằng mô hình ngôn ngữ của Apple Intelligence,
/// chạy NGAY TRÊN MÁY (iOS 26+, máy hỗ trợ Apple Intelligence). Không có thì app dùng bảng quy tắc.
enum PhoThongLLM {
  static func dangKy(_ messenger: FlutterBinaryMessenger) {
    let kenh = FlutterMethodChannel(name: "vislim/pho_thong", binaryMessenger: messenger)
    kenh.setMethodCallHandler { call, result in
      switch call.method {
      case "trangThai":
        result(trangThai())
      case "chuyen":
        guard let a = call.arguments as? [String: Any], let cau = a["cau"] as? String else {
          result(nil)
          return
        }
        let vung = a["vung"] as? String ?? ""
        #if canImport(FoundationModels)
        if #available(iOS 26.0, *) {
          Task {
            let ra = await chuyen(cau, vung: vung)
            DispatchQueue.main.async { result(ra) }
          }
          return
        }
        #endif
        result(nil)
      default:
        result(FlutterMethodNotImplemented)
      }
    }
  }

  /// "ok" hoặc lý do không dùng được (để hiện cho người dùng).
  static func trangThai() -> String {
    #if canImport(FoundationModels)
    if #available(iOS 26.0, *) {
      let m = SystemLanguageModel.default
      switch m.availability {
      case .available:
        return m.supportsLocale(Locale(identifier: "vi_VN")) ? "ok" : "chua_ho_tro_tieng_viet"
      case .unavailable(.deviceNotEligible):
        return "may_khong_ho_tro"
      case .unavailable(.appleIntelligenceNotEnabled):
        return "chua_bat_apple_intelligence"
      case .unavailable(.modelNotReady):
        return "mo_hinh_dang_tai"
      case .unavailable:
        return "khong_kha_dung"
      }
    }
    #endif
    return "can_ios_26"
  }

  static let tenVung = [
    "bac": "miền Bắc", "trung": "miền Trung (Thanh Hoá, Nghệ An, Hà Tĩnh, Quảng Bình, Quảng Trị, Huế, Quảng Nam...)",
    "nam": "miền Nam (Nam Bộ)", "tuDong": "chưa rõ vùng nào",
  ]

  #if canImport(FoundationModels)
  @available(iOS 26.0, *)
  @Generable
  struct KetQua {
    @Guide(description: "Câu đã chuyển sang tiếng Việt phổ thông, giữ nguyên ý và thứ tự, không thêm lời giải thích")
    var cauPhoThong: String
  }

  @available(iOS 26.0, *)
  static func chuyen(_ cau: String, vung: String) async -> String? {
    let chiDan = """
    Bạn là bộ chuyển phụ đề. Đầu vào là lời nói tiếng Việt đã được ghi lại, người nói giọng \(tenVung[vung] ?? tenVung["tuDong"]!).
    Nhiệm vụ: viết lại câu bằng tiếng Việt phổ thông. Chỉ thay từ địa phương và cách nói địa phương bằng từ phổ thông \
    tương đương, dựa vào ngữ cảnh của cả câu để chọn nghĩa đúng. Ví dụ "mô" là "đâu" nhưng "mô hình" giữ nguyên; \
    "chi" là "gì" nhưng "chi phí", "chi bộ", "linh chi" giữ nguyên; "răng" là "sao" nhưng "đau răng" giữ nguyên; \
    "mạ" là "mẹ" nhưng "gieo mạ" giữ nguyên; "ảnh" là "anh ấy" nhưng "hình ảnh" giữ nguyên.
    Giữ nguyên mọi phần còn lại: tên người, tên địa danh, con số, thứ tự từ. Không thêm, không bớt ý, không trả lời \
    hay bình luận nội dung câu, không dịch sang tiếng Anh. Nếu câu đã là tiếng phổ thông thì trả lại y nguyên.
    """
    let viDu = """
    Ví dụ:
    «Bữa ni mạ đi mô rồi?» -> «Hôm nay mẹ đi đâu rồi?»
    «Răng mà mần lâu rứa hè?» -> «Sao mà làm lâu vậy nhỉ?»
    «Má biểu tui vô nhà lấy cái chén» -> «Mẹ bảo tôi vào nhà lấy cái bát»
    «Chi phí mô hình ni hơi mắc» -> «Chi phí mô hình này hơi đắt»
    «Hôm nay trời đẹp quá» -> «Hôm nay trời đẹp quá»

    Câu cần chuyển: «\(cau)»
    """
    do {
      let mo = SystemLanguageModel(useCase: .general, guardrails: .permissiveContentTransformations)
      let phien = LanguageModelSession(model: mo, instructions: chiDan)
      let tl = try await phien.respond(
        to: viDu, generating: KetQua.self,
        options: GenerationOptions(sampling: .greedy, maximumResponseTokens: max(64, cau.count * 2)))
      let ra = tl.content.cauPhoThong.trimmingCharacters(in: CharacterSet(charactersIn: " «»\"\n"))
      return ra.isEmpty ? nil : ra
    } catch {
      return nil
    }
  }
  #endif
}
