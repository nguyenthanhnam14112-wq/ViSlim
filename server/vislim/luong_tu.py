"""
Lượng tử hoá.

  fp16          GPU, gần như không mất gì, dung lượng ×½ — điểm mốc đầu tiên của đường cong.
  int8_dong     PyTorch dynamic quantization trên CPU: nén Linear xuống INT8, kích hoạt lượng tử lúc chạy.
                Tuỳ chọn chừa proj_out (tầng chọn từ) — kiểm tra giả thuyết "nén proj_out gây phần lớn lỗi".
  int8_bnb / int4_bnb   bitsandbytes trên GPU (LLM.int8 / NF4) — điểm tham chiếu, cần cài bitsandbytes.
  ctranslate2   xuất sang CTranslate2 int8 — đúng định dạng chạy trên thiết bị (faster-whisper), đo RTF CPU thật.
"""
import copy
import os

import torch
from torch import nn


def fp16(model):
    return model.half().eval()


def _chon_engine():
    """x86 (server): fbgemm · ARM: qnnpack. Không có engine nào thì PyTorch không nén INT8 được trên máy này."""
    ho_tro = torch.backends.quantized.supported_engines
    for e in ('fbgemm', 'x86', 'qnnpack'):
        if e in ho_tro:
            torch.backends.quantized.engine = e
            return e
    raise RuntimeError(f'Máy này không có engine lượng tử INT8 của PyTorch (có: {ho_tro})')


def int8_dong(model, chua_proj_out=False, chua_tang=()):
    """Bản sao CPU đã lượng tử động INT8 các nn.Linear. chua_tang: tên module (chuỗi con) không nén."""
    _chon_engine()
    m = copy.deepcopy(model).float().cpu().eval()
    bo_qua = set(chua_tang) | ({'proj_out'} if chua_proj_out else set())
    if not bo_qua:
        return torch.quantization.quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8, inplace=True)
    # quantize_dynamic không có "danh sách trừ" — đổi tạm kiểu các tầng cần chừa để nó bỏ qua (khớp đúng kiểu nn.Linear)
    class LinearGiu(nn.Linear):
        pass
    doi = []
    for ten, mod in m.named_modules():
        if type(mod) is nn.Linear and any(b in ten for b in bo_qua):
            mod.__class__ = LinearGiu
            doi.append(mod)
    m = torch.quantization.quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8, inplace=True)
    for mod in doi:
        mod.__class__ = nn.Linear
    return m


# ═══════════════════════════════════════════════════════════════════════════
# Lượng tử hoá CHỈ TRỌNG SỐ, mô phỏng trên GPU ("fake-quant")
#
# Định dạng chạy trên thiết bị (GGML của whisper.cpp, MatMulNBits của ONNX Runtime) chỉ nén trọng số theo từng khối
# nhỏ rồi giải nén lại lúc nhân; kích hoạt vẫn fp16/fp32. Nên WER của mô hình "nén rồi giải nén" trên GPU
# = WER của file thật trên điện thoại (sai khác chỉ ở làm tròn fp16). Nhờ vậy quét được nhiều cấu hình
# trên toàn bộ valid trong vài phút thay vì đo trên CPU cả giờ.
#
# Công thức một khối K trọng số (GGML):
#   Q8_0  K=32  đối xứng   d = max|x|/127,          q ∈ [-127, 127]       8.5  bit/trọng số
#   Q5_0  K=32  đối xứng   d = max_signed/-16,      q ∈ [-16, 15]         5.5
#   Q4_0  K=32  đối xứng   d = max_signed/-8,       q ∈ [-8, 7]           4.5
#   Q5_1  K=32  bất đối xứng d=(max-min)/31, m=min  q ∈ [0, 31]           6.0
#   Q4_1  K=32  bất đối xứng d=(max-min)/15, m=min  q ∈ [0, 15]           5.0
#   Q4_K  K=32 trong siêu khối 256, scale 6 bit     (xấp xỉ bằng Q4_1 về độ chính xác)   4.5
# ONNX Runtime: int8 per-channel (K = cả hàng, 8 bit) · MatMulNBits 4 bit khối 32/64/128 (= Q4_0 / Q4_1 với K khác)
# ═══════════════════════════════════════════════════════════════════════════
DINH_DANG = {   # tên -> (bit, kích thước khối (None = cả hàng), bất đối xứng?, bit/trọng số kể cả scale)
    'f16':   (16, None, False, 16.0),
    'q8_0':  (8, 32, False, 8.5),
    'q8_ch': (8, None, False, 8.0),      # int8 per-channel (ONNX Runtime, CTranslate2)
    'q6_0':  (6, 32, False, 6.5),
    'q5_1':  (5, 32, True, 6.0),
    'q5_0':  (5, 32, False, 5.5),
    'q4_1':  (4, 32, True, 5.0),
    'q4_k':  (4, 32, True, 4.5),         # xấp xỉ: Q4_1 khối 32 nhưng scale rẻ hơn (chia sẻ trong siêu khối)
    'q4_0':  (4, 32, False, 4.5),
    'q4_b64': (4, 64, False, 4.25),      # MatMulNBits khối 64
    'q4_b128': (4, 128, False, 4.125),   # MatMulNBits khối 128
    'q3_0':  (3, 32, False, 3.5),
    'q3_k':  (3, 32, True, 3.4375),      # xấp xỉ Q3_K của GGML (3,4375 bit/trọng số): 3 bit bất đối xứng khối 32
    'q2_k':  (2, 16, True, 2.625),
}


@torch.no_grad()
def _nen_giai_nen(W, bit, khoi, bat_doi_xung):
    """Lượng tử rồi giải nén một ma trận [out, in] theo khối dọc trục in. Trả về tensor cùng dtype/device."""
    kieu = W.dtype
    x = W.float()
    out, inn = x.shape
    K = inn if khoi is None else khoi
    if inn % K:   # đệm cho chia hết (chỉ xảy ra với khối lạ)
        x = torch.nn.functional.pad(x, (0, K - inn % K))
    x = x.reshape(out, -1, K)
    if bat_doi_xung:
        lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
        muc = 2 ** bit - 1
        d = (hi - lo) / muc
        d = torch.where(d == 0, torch.ones_like(d), d)
        q = ((x - lo) / d).round().clamp(0, muc)
        y = q * d + lo
    else:
        # GGML: d = max_signed / -(2^(bit-1)): giá trị có trị tuyệt đối lớn nhất được ánh xạ đúng vào -2^(bit-1)
        idx = x.abs().argmax(-1, keepdim=True)
        max_signed = x.gather(-1, idx)
        d = max_signed / -(2 ** (bit - 1))
        d = torch.where(d == 0, torch.ones_like(d), d)
        q = (x / d).round().clamp(-(2 ** (bit - 1)), 2 ** (bit - 1) - 1)
        y = q * d
    y = y.reshape(out, -1)[:, :inn]
    return y.to(kieu)


def don_vi(ten):
    """Tên tham số -> đơn vị lượng tử: 'encoder.3' / 'decoder.0' / 'embed' (dùng cho phân bit theo từng tầng)."""
    import re
    m = re.search(r'\.(encoder|decoder)\.layers\.(\d+)\.', ten)
    return f'{m.group(1)}.{m.group(2)}' if m else 'embed'


def _muc_cua(cau_hinh, ten, phan):
    """Định dạng của một ma trận: ưu tiên khoá theo tầng ('encoder.3'), rồi theo phần ('encoder'), mặc định f16."""
    return cau_hinh.get(don_vi(ten), cau_hinh.get(phan, 'f16'))


def _cac_ma_tran(model):
    """[(tên, tham số, phần)] của mọi ma trận 2 chiều đáng nén: Linear trong enc/dec, embed_tokens (= proj_out)."""
    ra, da = [], set()
    for ten, p in model.named_parameters():
        if p.dim() != 2 or id(p) in da:
            continue
        da.add(id(p))
        if 'embed_positions' in ten:
            continue          # bảng vị trí: GGML giữ f16/f32
        phan = 'encoder' if '.encoder.' in ten else 'decoder' if '.decoder.layers' in ten else 'embed'
        ra.append((ten, p, phan))
    return ra


@torch.no_grad()
def gia_lap(model, cau_hinh):
    """Bản sao mô hình đã nén-giải nén trọng số. cau_hinh: tên định dạng cho cả mô hình ('q4_0')
    hoặc dict theo phần {'encoder': 'q4_k', 'decoder': 'q8_0', 'embed': 'q8_0'}. Trả về (model, MB ước tính)."""
    m = copy.deepcopy(model).eval()
    if isinstance(cau_hinh, str):
        cau_hinh = {'encoder': cau_hinh, 'decoder': cau_hinh, 'embed': cau_hinh}
    byte = 0
    nen = set()
    for ten, p, phan in _cac_ma_tran(m):
        dd = _muc_cua(cau_hinh, ten, phan)
        bit, khoi, bdx, bpw = DINH_DANG[dd]
        if bit < 16:
            p.copy_(_nen_giai_nen(p.data, bit, khoi, bdx))
        byte += p.numel() * bpw / 8
        nen.add(id(p))
    for p in m.parameters():   # phần còn lại (conv, layer norm, bias, vị trí): f16
        if id(p) not in nen:
            byte += p.numel() * 2
    return m, byte / 1e6


def kich_thuoc_uoc_tinh(model, cau_hinh):
    """MB ước tính khi lưu ở định dạng thiết bị, không cần nén thật."""
    if isinstance(cau_hinh, str):
        cau_hinh = {'encoder': cau_hinh, 'decoder': cau_hinh, 'embed': cau_hinh}
    byte, nen = 0, set()
    for ten, p, phan in _cac_ma_tran(model):
        byte += p.numel() * DINH_DANG[_muc_cua(cau_hinh, ten, phan)][3] / 8
        nen.add(id(p))
    byte += sum(p.numel() * 2 for p in model.parameters() if id(p) not in nen)
    return byte / 1e6


# ═══════════════════════════════════════════════════════════════════════════
# QAT — huấn luyện có lượng tử (lượng tử giả + Straight-Through Estimator)
# Lượt đi dùng trọng số đã nén-giải nén đúng như định dạng thiết bị; lượt về coi phép làm tròn như hàm đồng nhất,
# nên trọng số "học cách" nằm gần các mức lượng tử. Sau khi học, gỡ ra -> trọng số thực, nén bằng gia_lap như thường.
# ═══════════════════════════════════════════════════════════════════════════
class _GiaLuongTu(nn.Module):
    def __init__(self, dinh_dang):
        super().__init__()
        self.bit, self.khoi, self.bdx, _ = DINH_DANG[dinh_dang]

    def forward(self, W):
        with torch.no_grad():
            Wq = _nen_giai_nen(W, self.bit, self.khoi, self.bdx)
        return W + (Wq - W).detach()


def gan_qat(model, dinh_dang='q4_k', phan=('encoder', 'decoder')):
    """Gắn lượng tử giả vào mọi nn.Linear trong các tầng encoder/decoder (không đụng embed/proj_out dùng chung).
    Trả về số ma trận đã gắn."""
    from torch.nn.utils import parametrize
    goc = model.get_base_model() if hasattr(model, 'get_base_model') else model
    so = 0
    for ten, mod in goc.named_modules():
        if isinstance(mod, nn.Linear) and any(f'.{p}.layers.' in f'.{ten}' for p in phan) \
                and not parametrize.is_parametrized(mod, 'weight'):
            parametrize.register_parametrization(mod, 'weight', _GiaLuongTu(dinh_dang))
            so += 1
    return so


def go_qat(model):
    """Gỡ lượng tử giả, giữ trọng số thực đã học (leave_parametrized=False)."""
    from torch.nn.utils import parametrize
    goc = model.get_base_model() if hasattr(model, 'get_base_model') else model
    for mod in goc.modules():
        if parametrize.is_parametrized(mod, 'weight'):
            parametrize.remove_parametrizations(mod, 'weight', leave_parametrized=False)
    return model


def la_int8(mod):
    """Module đã là Linear lượng tử động của PyTorch?"""
    import torch.ao.nn.quantized.dynamic as qd
    return isinstance(mod, qd.Linear)


def dem_tang_int8(model):
    return sum(la_int8(x) for x in model.modules())


def tai_bnb(duong_dan, bit=8, device='cuda'):
    """Tải checkpoint đã lưu với bitsandbytes 8 hoặc 4 bit (chỉ tầng Linear)."""
    from transformers import BitsAndBytesConfig, WhisperForConditionalGeneration
    cfg = (BitsAndBytesConfig(load_in_8bit=True) if bit == 8 else
           BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16))
    m = WhisperForConditionalGeneration.from_pretrained(duong_dan, quantization_config=cfg, device_map={'': 0})
    m.generation_config.forced_decoder_ids = None
    return m.eval()


def kich_thuoc_bnb_mb(model):
    return model.get_memory_footprint() / 1e6


def xuat_ctranslate2(duong_dan_checkpoint, duong_dan_ra, kieu='int8'):
    """Chuyển checkpoint HF -> CTranslate2 (định dạng faster-whisper). Trả về dung lượng MB."""
    import subprocess
    cmd = ['ct2-transformers-converter', '--model', duong_dan_checkpoint, '--output_dir', duong_dan_ra,
           '--quantization', kieu, '--force']
    subprocess.run(cmd, check=True)
    tong = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(duong_dan_ra) for f in fs)
    return tong / 1e6
