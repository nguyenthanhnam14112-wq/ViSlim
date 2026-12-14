"""
Xuất một checkpoint ViSlim (Hugging Face, đã/ chưa cắt từ vựng, có thể đã cắt kênh FFN) sang định dạng Whisper của
sherpa-onnx: encoder.onnx · decoder.onnx · tokens.txt — để chạy offline trên điện thoại (Flutter: package sherpa_onnx).

Giao diện (giống scripts/whisper/export-onnx.py của sherpa-onnx):
  encoder:  mel [N, 80, 3000] -> n_layer_cross_k, n_layer_cross_v   [L_dec, N, 1500, d]
  decoder:  tokens [N, T], in_n_layer_self_k_cache, in_n_layer_self_v_cache [L_dec, N, n_text_ctx, d],
            n_layer_cross_k, n_layer_cross_v, offset [1]
            -> logits [N, T, V], out_n_layer_self_k_cache, out_n_layer_self_v_cache
Siêu dữ liệu (sot_sequence, eot, mã ngôn ngữ...) ghi vào encoder.onnx; tokens.txt = "<base64 bytes> <id mới>".

    python xuat_sherpa.py --checkpoint <thư mục> --ra <thư mục ra> [--bit 4]
"""
import argparse
import base64
import json
import os
import sys

import onnx
import torch
from torch import nn

GOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(GOC, '..', 'server'))
from transformers import WhisperForConditionalGeneration, WhisperProcessor  # noqa: E402

from vislim.cat_tia import TuVung, cat_tu_vung  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--checkpoint', required=True)
ap.add_argument('--tu_vung', default=os.path.join(GOC, '..', 'khkt/results/05_cat_tu_vung/tu_vung.json'))
ap.add_argument('--ra', required=True)
ap.add_argument('--app', action='store_true', help='encoder nhận AUDIO THÔ [N, 480000] (mel tính trong đồ thị, khớp HF) + app_config.json cho Flutter')
ap.add_argument('--bit', type=int, default=4, help='4 = MatMulNBits khối 32 bất đối xứng (khớp QAT q4_k) · 8 = int8 · 32 = giữ fp32')
a = ap.parse_args()
os.makedirs(a.ra, exist_ok=True)

p = WhisperProcessor.from_pretrained('vinai/PhoWhisper-small')
m = WhisperForConditionalGeneration.from_pretrained(a.checkpoint, torch_dtype=torch.float32).eval()
tt = {}
if os.path.exists(f'{a.checkpoint}/vislim.json'):
    tt = json.load(open(f'{a.checkpoint}/vislim.json', encoding='utf-8'))
if m.config.vocab_size > 10000:            # chưa cắt từ vựng -> cắt (phép biến đổi chính xác)
    tv = TuVung.tai(json.load(open(a.tu_vung)))
    m = cat_tu_vung(m, tv)
else:
    tv = TuVung.tai(tt['tu_vung'])
c, gc = m.config, m.generation_config
L, d, H = c.decoder_layers, c.d_model, c.decoder_attention_heads
CTX = c.max_target_positions
print(f'enc {c.encoder_layers} · dec {L} · d {d} · ffn enc {c.encoder_ffn_dim} · vocab {c.vocab_size} · '
      f'{sum(x.numel() for x in m.parameters()) / 1e6:.1f} M tham số')


def chu_y(q, k, v, n_dau, mask=None):
    N, T, D = q.shape
    S = k.shape[1]
    hd = D // n_dau
    q = q.view(N, T, n_dau, hd).transpose(1, 2)
    k = k.view(N, S, n_dau, hd).transpose(1, 2)
    v = v.view(N, S, n_dau, hd).transpose(1, 2)
    w = (q @ k.transpose(-1, -2)) * (hd ** -0.5)
    if mask is not None:
        w = w + mask
    o = torch.softmax(w.float(), dim=-1).to(q.dtype) @ v
    return o.transpose(1, 2).reshape(N, T, D)


class MaHoa(nn.Module):
    def __init__(s, m):
        super().__init__()
        s.enc, s.dl = m.model.encoder, m.model.decoder.layers

    def forward(s, mel):
        # sherpa đưa số khung thay đổi (độ dài câu + đệm đuôi); encoder Whisper cần đúng 3000 khung.
        # Đệm bằng mức "im lặng" = giá trị nhỏ nhất của mel đã chuẩn hoá (đúng như HF đệm audio bằng 0), cắt nếu dài hơn.
        mel = mel[:, :, :3000]
        nen = mel.amin(dim=(1, 2), keepdim=True)
        dem = nen.expand(mel.shape[0], mel.shape[1], 3000)
        mel = torch.cat([mel, dem], dim=2)[:, :, :3000]
        h = s.enc(input_features=mel).last_hidden_state
        k = torch.stack([l.encoder_attn.k_proj(h) for l in s.dl])
        v = torch.stack([l.encoder_attn.v_proj(h) for l in s.dl])
        return k, v


class GiaiMa(nn.Module):
    def __init__(s, m):
        super().__init__()
        s.dec = m.model.decoder

    def forward(s, tokens, self_k, self_v, cross_k, cross_v, offset):
        T = tokens.shape[1]
        off = offset[0]
        pos = s.dec.embed_positions.weight[off: off + T]
        x = s.dec.embed_tokens(tokens) + pos
        S = off + T
        hang = torch.arange(T).unsqueeze(1) + off           # vị trí tuyệt đối của truy vấn
        cot = torch.arange(S).unsqueeze(0)
        mask = torch.where(cot > hang, torch.tensor(float('-inf')), torch.tensor(0.0)).view(1, 1, T, S)
        ok, ov = [], []
        for i, l in enumerate(s.dec.layers):
            h = l.self_attn_layer_norm(x)
            q, k, v = l.self_attn.q_proj(h), l.self_attn.k_proj(h), l.self_attn.v_proj(h)
            kk = torch.cat([self_k[i, :, :off], k], dim=1)
            vv = torch.cat([self_v[i, :, :off], v], dim=1)
            x = x + l.self_attn.out_proj(chu_y(q, kk, vv, H, mask))
            h = l.encoder_attn_layer_norm(x)
            x = x + l.encoder_attn.out_proj(chu_y(l.encoder_attn.q_proj(h), cross_k[i], cross_v[i], H))
            h = l.final_layer_norm(x)
            x = x + l.fc2(l.activation_fn(l.fc1(h)))
            ok.append(torch.cat([kk, self_k[i, :, S:]], dim=1))
            ov.append(torch.cat([vv, self_v[i, :, S:]], dim=1))
        x = s.dec.layer_norm(x)
        logits = x @ s.dec.embed_tokens.weight.t()
        return logits, torch.stack(ok), torch.stack(ov)


class MaHoaAudio(nn.Module):
    """Audio 16 kHz đã đệm 0 đủ 30 s -> log-mel ĐÚNG như WhisperFeatureExtractor (STFT = conv1d với nhân cos/sin có
    cửa sổ Hann, đệm phản xạ 200 mẫu) -> encoder. Sai khác so với HF ~2e-5. App không phải tự tính đặc trưng."""
    def __init__(s, m):
        super().__init__()
        import numpy as np
        from transformers import WhisperFeatureExtractor
        s.ma_hoa = MaHoa(m)
        fe = WhisperFeatureExtractor.from_pretrained('vinai/PhoWhisper-small')
        n, k = torch.arange(400), torch.arange(201).unsqueeze(1)
        win = torch.hann_window(400, periodic=True)
        s.register_buffer('cos', (torch.cos(2 * np.pi * k * n / 400) * win).unsqueeze(1))
        s.register_buffer('sin', (-torch.sin(2 * np.pi * k * n / 400) * win).unsqueeze(1))
        s.register_buffer('mel_fb', torch.from_numpy(fe.mel_filters.T.astype(np.float32)))

    def forward(s, audio):
        x = torch.nn.functional.pad(audio.unsqueeze(1), (200, 200), mode='reflect')
        re = torch.nn.functional.conv1d(x, s.cos, stride=160)
        im = torch.nn.functional.conv1d(x, s.sin, stride=160)
        pw = (re * re + im * im)[:, :, :3000]
        ls = torch.log10(torch.clamp(s.mel_fb @ pw, min=1e-10))
        ls = torch.maximum(ls, ls.amax(dim=(1, 2), keepdim=True) - 8.0)
        return s.ma_hoa((ls + 4.0) / 4.0)


enc, dec = (MaHoaAudio(m) if a.app else MaHoa(m)).eval(), GiaiMa(m).eval()
mel = torch.randn(1, c.num_mel_bins, 3000)
if a.app:     # mel tham chiếu = đặc trưng HF của cùng một đoạn audio
    from transformers import WhisperFeatureExtractor
    am = torch.randn(1, 480000) * 0.1
    mel = torch.from_numpy(WhisperFeatureExtractor.from_pretrained('vinai/PhoWhisper-small')(
        am[0].numpy(), sampling_rate=16000, return_tensors='np').input_features)
with torch.no_grad():
    ck, cv = enc(am if a.app else mel)
    tok = torch.tensor([[gc.decoder_start_token_id, 1, 2]], dtype=torch.long)
    sk = torch.zeros(L, 1, CTX, d)
    out = dec(tok, sk, sk.clone(), ck, cv, torch.tensor([0]))

    # kiểm tra: decoder tự viết == HF (teacher forcing) trên cùng đầu vào
    ref = m(input_features=mel, decoder_input_ids=tok).logits
    print('|Δlogits| tối đa so với HF:', float((ref - out[0]).abs().max()))

f_enc, f_dec = f'{a.ra}/encoder.fp32.onnx', f'{a.ra}/decoder.fp32.onnx'
if a.app:
    torch.onnx.export(enc, (torch.randn(1, 480000) * 0.1,), f_enc, input_names=['audio'],
                      output_names=['n_layer_cross_k', 'n_layer_cross_v'],
                      dynamic_axes={'audio': {0: 'N'}, 'n_layer_cross_k': {1: 'N'}, 'n_layer_cross_v': {1: 'N'}},
                      opset_version=17, dynamo=False)
else:
  torch.onnx.export(enc, (mel[:, :, :1234],), f_enc, input_names=['mel'], output_names=['n_layer_cross_k', 'n_layer_cross_v'],
                  dynamic_axes={'mel': {0: 'N', 2: 'T'}, 'n_layer_cross_k': {1: 'N'}, 'n_layer_cross_v': {1: 'N'}},
                  opset_version=17, dynamo=False)
torch.onnx.export(dec, (tok, sk, sk.clone(), ck, cv, torch.tensor([0])), f_dec,
                  input_names=['tokens', 'in_n_layer_self_k_cache', 'in_n_layer_self_v_cache', 'n_layer_cross_k',
                               'n_layer_cross_v', 'offset'],
                  output_names=['logits', 'out_n_layer_self_k_cache', 'out_n_layer_self_v_cache'],
                  dynamic_axes={'tokens': {0: 'N', 1: 'T'}, 'in_n_layer_self_k_cache': {1: 'N'},
                                'in_n_layer_self_v_cache': {1: 'N'}, 'n_layer_cross_k': {1: 'N'},
                                'n_layer_cross_v': {1: 'N'}, 'logits': {0: 'N', 1: 'T'},
                                'out_n_layer_self_k_cache': {1: 'N'}, 'out_n_layer_self_v_cache': {1: 'N'}},
                  opset_version=17, dynamo=False)

# ── siêu dữ liệu + tokens.txt ──
vi, tr, tl = gc.lang_to_id['<|vi|>'], gc.task_to_id['transcribe'], gc.task_to_id.get('translate', gc.task_to_id['transcribe'])
tok_cu = p.tokenizer
def moi(t):
    return tv.moi(tok_cu.convert_tokens_to_ids(t))
sot = gc.decoder_start_token_id
eot = gc.eos_token_id
blank = tv.moi(tok_cu(' ', add_special_tokens=False).input_ids[0]) if tv.cu_sang_moi[tok_cu(' ', add_special_tokens=False).input_ids[0]] >= 0 else eot
meta = {
    'model_type': 'whisper-vislim', 'version': '1', 'maintainer': 'ViSlim (KHKT 2026)',
    'comment': 'PhoWhisper-small nén: cắt tỉa + lượng tử có nhận biết thanh điệu; từ vựng đã cắt',
    'n_mels': c.num_mel_bins, 'n_audio_ctx': c.max_source_positions, 'n_audio_state': d,
    'n_audio_head': c.encoder_attention_heads, 'n_audio_layer': c.encoder_layers, 'n_vocab': c.vocab_size,
    'n_text_ctx': CTX, 'n_text_state': d, 'n_text_head': H, 'n_text_layer': L,
    'sot_sequence': f'{sot},{vi},{tr}', 'all_language_tokens': str(vi), 'all_language_codes': 'vi',
    'sot': sot, 'sot_index': 0, 'eot': eot, 'blank_id': blank, 'is_multilingual': 1,
    'no_speech': moi('<|nospeech|>') if tv.cu_sang_moi[tok_cu.convert_tokens_to_ids('<|nospeech|>')] >= 0 else eot,
    'non_speech_tokens': '', 'transcribe': tr, 'translate': tl,
    'sot_prev': gc.prev_sot_token_id if getattr(gc, 'prev_sot_token_id', None) is not None else sot,
    'sot_lm': sot, 'no_timestamps': gc.no_timestamps_token_id,
}
mo = onnx.load(f_enc)
for k, v in meta.items():
    e = mo.metadata_props.add()
    e.key, e.value = k, str(v)
onnx.save(mo, f_enc)

def bytes_to_unicode():
    """Bảng byte <-> ký tự của BPE kiểu GPT-2 (Whisper dùng chung)."""
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


u2b = {u: b for b, u in bytes_to_unicode().items()}
with open(f'{a.ra}/tokens.txt', 'w', encoding='utf-8') as f:
    for moi_id, cu in enumerate(tv.moi_sang_cu):
        t = tok_cu.convert_ids_to_tokens(int(cu))
        # Ghi token ở dạng "ký tự byte" GPT-2 (luôn là UTF-8 hợp lệ). Lý do: BPE mức byte có thể tách một chữ có dấu
        # ('ỡ' = 3 byte) sang 2 token; sherpa đổi TỪNG token ra chuỗi nên mảnh byte lẻ bị mất ('dưỡng' -> 'dưng').
        # App ghép lại: mỗi ký tự -> 1 byte (bảng u2b) rồi mới giải mã UTF-8 (giai_ma_van_ban bên dưới / main.dart).
        f.write(f"{base64.b64encode(t.encode('utf-8')).decode()} {moi_id}\n")
json.dump({ch: b for ch, b in u2b.items()}, open(f'{a.ra}/byte_map.json', 'w', encoding='utf-8'), ensure_ascii=False)
json.dump({'ten': os.path.basename(os.path.normpath(a.checkpoint)), 'eot': eot,
           'init': [sot, vi, tr, gc.no_timestamps_token_id], 'n_text_ctx': CTX, 'n_layer': L, 'd_model': d,
           'sample_rate': 16000, 'so_mau': 480000,
           'token_bytes': [[u2b[ch] for ch in tok_cu.convert_ids_to_tokens(int(cu))] if i < eot else []
                           for i, cu in enumerate(tv.moi_sang_cu)]},
          open(f'{a.ra}/app_config.json', 'w'), separators=(',', ':'))
print('meta:', {k: meta[k] for k in ['sot_sequence', 'eot', 'no_timestamps', 'n_vocab', 'blank_id']})

# ── lượng tử hoá ──
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402
for f in (f_enc, f_dec):
    ra = f.replace('.fp32.onnx', '.onnx')
    if a.bit == 4:
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
        q = MatMulNBitsQuantizer(onnx.load(f), block_size=32, is_symmetric=False, accuracy_level=4)
        q.process()
        q.model.save_model_to_file(ra, use_external_data_format=False)
    elif a.bit == 8:
        quantize_dynamic(f, ra, weight_type=QuantType.QInt8)
    else:
        os.replace(f, ra)
    # metadata phải giữ ở encoder
    if 'encoder' in ra and a.bit != 32:
        mm = onnx.load(ra)
        if not any(x.key == 'sot' for x in mm.metadata_props):
            for k, v in meta.items():
                e = mm.metadata_props.add()
                e.key, e.value = k, str(v)
            onnx.save(mm, ra)
    print(f'{ra}: {os.path.getsize(ra) / 1e6:.1f} MB')
