"""
Cắt tỉa có cấu trúc cho Whisper — bỏ tầng, gộp tầng, cắt từ vựng.

Chỉ cắt "có cấu trúc" (bỏ hẳn khối) vì đó là cách duy nhất làm file nhỏ đi và chạy nhanh hơn thật;
cắt "không cấu trúc" (đặt trọng số = 0) không giảm dung lượng khi lưu.
"""
import contextlib
import copy

import numpy as np
import torch
from torch import nn


# ═══════════════════════════════════════════════════════════════════════════
# Bỏ tầng
# ═══════════════════════════════════════════════════════════════════════════
def _cac_attn(tang):
    return [a for a in (getattr(tang, 'self_attn', None), getattr(tang, 'encoder_attn', None)) if a is not None]


def _danh_lai_chi_so(model):
    """Mỗi attention giữ layer_idx để tra cache KV; sau khi bỏ tầng phải đánh số lại 0..n−1."""
    for khoi in (model.model.encoder, model.model.decoder):
        for k, tang in enumerate(khoi.layers):
            for a in _cac_attn(tang):
                if hasattr(a, 'layer_idx'):
                    a.layer_idx = k


def _dat_so_tang(model, so_enc, so_dec):
    c = model.config
    # LƯU Ý: trong WhisperConfig, num_hidden_layers là bí danh của encoder_layers — không đặt riêng
    c.encoder_layers, c.decoder_layers = so_enc, so_dec
    if getattr(model.generation_config, 'alignment_heads', None) is not None:
        model.generation_config.alignment_heads = None  # chỉ số (tầng, đầu) không còn đúng sau khi cắt
    _danh_lai_chi_so(model)


@contextlib.contextmanager
def tam_bo_tang(model, enc=(), dec=()):
    """Tạm thời bỏ các tầng (chỉ số) rồi trả lại nguyên trạng — dùng để đo độ nhạy mà không sao chép mô hình."""
    E, D = model.model.encoder.layers, model.model.decoder.layers
    cu = (E, D, model.config.encoder_layers, model.config.decoder_layers,
          getattr(model.generation_config, 'alignment_heads', None))
    chi_so_cu = [(a, a.layer_idx) for khoi in (E, D) for t in khoi for a in _cac_attn(t) if hasattr(a, 'layer_idx')]
    try:
        model.model.encoder.layers = nn.ModuleList([l for i, l in enumerate(E) if i not in set(enc)])
        model.model.decoder.layers = nn.ModuleList([l for i, l in enumerate(D) if i not in set(dec)])
        _dat_so_tang(model, len(model.model.encoder.layers), len(model.model.decoder.layers))
        yield model
    finally:
        model.model.encoder.layers, model.model.decoder.layers = E, D
        model.config.encoder_layers, model.config.decoder_layers = cu[2:4]
        if cu[4] is not None:
            model.generation_config.alignment_heads = cu[4]
        for a, k in chi_so_cu:
            a.layer_idx = k


def bo_tang(model, enc=(), dec=()):
    """Bỏ hẳn các tầng (tại chỗ). Trả về model."""
    E, D = model.model.encoder.layers, model.model.decoder.layers
    model.model.encoder.layers = nn.ModuleList([l for i, l in enumerate(E) if i not in set(enc)])
    model.model.decoder.layers = nn.ModuleList([l for i, l in enumerate(D) if i not in set(dec)])
    _dat_so_tang(model, len(model.model.encoder.layers), len(model.model.decoder.layers))
    return model


def giu_tang(model, enc=None, dec=None):
    """Giữ đúng các tầng liệt kê (chỉ số gốc), bỏ phần còn lại. None = giữ nguyên."""
    E, D = len(model.model.encoder.layers), len(model.model.decoder.layers)
    bo_e = [] if enc is None else [i for i in range(E) if i not in set(enc)]
    bo_d = [] if dec is None else [i for i in range(D) if i not in set(dec)]
    return bo_tang(model, bo_e, bo_d)


# ═══════════════════════════════════════════════════════════════════════════
# Cắt KÊNH FFN (độ rộng tầng ẩn fc1 -> fc2) — có cấu trúc: bỏ hẳn hàng của fc1 và cột của fc2
# Mọi tầng của một khối giữ CÙNG số kênh (config chỉ có một encoder_ffn_dim / decoder_ffn_dim, tải lại được bằng
# from_pretrained); kênh nào được giữ thì mỗi tầng chọn riêng.
# ═══════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def cat_kenh_ffn(model, phan, giu_moi_tang):
    """phan: 'enc' | 'dec'. giu_moi_tang: list (mỗi tầng) các chỉ số kênh giữ lại, cùng độ dài. Tại chỗ."""
    khoi = model.model.encoder if phan == 'enc' else model.model.decoder
    k = len(giu_moi_tang[0])
    assert all(len(g) == k for g in giu_moi_tang), 'mọi tầng phải giữ cùng số kênh'
    for tang, giu in zip(khoi.layers, giu_moi_tang):
        w1, w2 = tang.fc1.weight, tang.fc2.weight
        idx = torch.as_tensor(sorted(int(i) for i in giu), device=w1.device)
        fc1 = nn.Linear(w1.shape[1], k, bias=tang.fc1.bias is not None).to(w1.device, w1.dtype)
        fc2 = nn.Linear(k, w2.shape[0], bias=tang.fc2.bias is not None).to(w2.device, w2.dtype)
        fc1.weight.copy_(w1[idx])
        fc2.weight.copy_(w2[:, idx])
        if tang.fc1.bias is not None:
            fc1.bias.copy_(tang.fc1.bias[idx])
        if tang.fc2.bias is not None:
            fc2.bias.copy_(tang.fc2.bias)
        fc1.weight.requires_grad_(w1.requires_grad)
        fc2.weight.requires_grad_(w2.requires_grad)
        tang.fc1, tang.fc2 = fc1, fc2
    setattr(model.config, 'encoder_ffn_dim' if phan == 'enc' else 'decoder_ffn_dim', k)
    return model


def chon_kenh(diem_moi_tang, k):
    """Giữ k kênh điểm cao nhất ở mỗi tầng -> list chỉ số (đã sắp xếp)."""
    return [sorted(torch.topk(torch.as_tensor(d, dtype=torch.float64), k).indices.tolist()) for d in diem_moi_tang]


# ═══════════════════════════════════════════════════════════════════════════
# Gộp tầng (BaldWhisper): thay hai tầng kề nhau bằng trung bình có trọng số của chúng
# ═══════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def gop_hai_tang(tang_a, tang_b, alpha=0.5):
    """Tầng mới = alpha·A + (1−alpha)·B (mọi tham số cùng hình). Trả về tầng mới (bản sao của A)."""
    moi = copy.deepcopy(tang_a)
    for (ten, p), (_, pa), (_, pb) in zip(moi.named_parameters(), tang_a.named_parameters(), tang_b.named_parameters()):
        p.copy_(alpha * pa + (1 - alpha) * pb)
    return moi


def gop_tang(model, phan, cac_cap, alpha=0.5):
    """Gộp các cặp tầng kề nhau [(i, i+1), ...] của 'encoder' hoặc 'decoder' (chỉ số gốc), tại chỗ."""
    khoi = model.model.encoder if phan == 'encoder' else model.model.decoder
    L = list(khoi.layers)
    bo = set()
    for i, j in cac_cap:
        assert j == i + 1, 'chỉ gộp hai tầng kề nhau'
        L[i] = gop_hai_tang(L[i], L[j], alpha)
        bo.add(j)
    khoi.layers = nn.ModuleList([l for k, l in enumerate(L) if k not in bo])
    _dat_so_tang(model, len(model.model.encoder.layers), len(model.model.decoder.layers))
    return model


# ═══════════════════════════════════════════════════════════════════════════
# Cắt từ vựng: Whisper mang 51.865 token cho 99 thứ tiếng; tiếng Việt chỉ dùng một phần nhỏ
# ═══════════════════════════════════════════════════════════════════════════
class TuVung:
    """Ánh xạ hai chiều giữa id gốc và id sau khi cắt."""

    def __init__(self, giu, kich_thuoc_goc):
        self.moi_sang_cu = np.asarray(sorted(set(int(i) for i in giu)), dtype=np.int64)
        self.kich_thuoc_goc = int(kich_thuoc_goc)
        self.cu_sang_moi = np.full(self.kich_thuoc_goc, -100, dtype=np.int64)   # -100: token đã bỏ
        self.cu_sang_moi[self.moi_sang_cu] = np.arange(len(self.moi_sang_cu))

    def __len__(self):
        return len(self.moi_sang_cu)

    def moi(self, id_cu):
        v = int(self.cu_sang_moi[id_cu])
        assert v >= 0, f'token {id_cu} không nằm trong từ vựng giữ lại'
        return v

    def bo_giai_ma(self, processor):
        """Hàm (ids sinh ra theo id mới) -> list[str], dùng tokenizer gốc."""
        bang = torch.as_tensor(self.moi_sang_cu)

        def giai_ma(ids):
            ids = ids.detach().cpu()
            return processor.batch_decode(bang[ids], skip_special_tokens=True)
        return giai_ma

    def luu(self):
        return {'moi_sang_cu': self.moi_sang_cu.tolist(), 'kich_thuoc_goc': self.kich_thuoc_goc}

    @classmethod
    def tai(cls, d):
        return cls(d['moi_sang_cu'], d['kich_thuoc_goc'])


def chon_token_giu(processor, model, cac_cau):
    """Tập id cần giữ: mọi token xuất hiện khi mã hoá các câu + token điều khiển mà generate cần."""
    tok = processor.tokenizer
    giu = set()
    for cau in cac_cau:
        giu.update(tok(cau).input_ids)          # đã gồm <|startoftranscript|><|vi|><|transcribe|><|notimestamps|> ... <|endoftext|>
    gc, c = model.generation_config, model.config
    for v in [c.decoder_start_token_id, c.eos_token_id, c.pad_token_id, c.bos_token_id,
              gc.decoder_start_token_id, gc.eos_token_id, gc.pad_token_id, gc.bos_token_id,
              gc.no_timestamps_token_id, getattr(gc, 'prev_sot_token_id', None)]:
        if v is not None:
            giu.add(int(v))
    giu.update(int(v) for v in (gc.begin_suppress_tokens or []))
    giu.add(int(gc.lang_to_id['<|vi|>']))
    giu.update(int(v) for v in gc.task_to_id.values())
    return sorted(giu)


def _anh_xa_danh_sach(ds, tv):
    return [tv.moi(i) for i in (ds or []) if tv.cu_sang_moi[i] >= 0]


@torch.no_grad()
def cat_tu_vung(model, tu_vung: TuVung):
    """Thu nhỏ ma trận từ vựng + đầu ra, ánh xạ lại mọi id điều khiển. Tại chỗ. Trả về model."""
    dec = model.model.decoder
    W = dec.embed_tokens.weight.data[torch.as_tensor(tu_vung.moi_sang_cu, device=dec.embed_tokens.weight.device)]
    c, gc = model.config, model.generation_config
    pad_moi = tu_vung.moi(c.pad_token_id)

    emb = nn.Embedding(len(tu_vung), W.shape[1], padding_idx=pad_moi).to(W.device, W.dtype)
    emb.weight.data.copy_(W)
    dec.embed_tokens = emb
    model.proj_out = nn.Linear(W.shape[1], len(tu_vung), bias=False).to(W.device, W.dtype)
    model.proj_out.weight = emb.weight                      # giữ ràng buộc chung trọng số như gốc

    # Ánh xạ id điều khiển
    for obj in (c, gc):
        for ten in ['decoder_start_token_id', 'eos_token_id', 'pad_token_id', 'bos_token_id']:
            v = getattr(obj, ten, None)
            if v is not None:
                setattr(obj, ten, tu_vung.moi(v))
        for ten in ['suppress_tokens', 'begin_suppress_tokens']:
            if getattr(obj, ten, None) is not None:
                setattr(obj, ten, _anh_xa_danh_sach(getattr(obj, ten), tu_vung))
        if getattr(obj, 'forced_decoder_ids', None) is not None:
            obj.forced_decoder_ids = None
    gc.no_timestamps_token_id = tu_vung.moi(gc.no_timestamps_token_id)
    if getattr(gc, 'prev_sot_token_id', None) is not None:
        gc.prev_sot_token_id = tu_vung.moi(gc.prev_sot_token_id)
    gc.lang_to_id = {'<|vi|>': tu_vung.moi(gc.lang_to_id['<|vi|>'])}
    gc.task_to_id = {k: tu_vung.moi(v) for k, v in gc.task_to_id.items()}
    c.vocab_size = len(tu_vung)
    return model
