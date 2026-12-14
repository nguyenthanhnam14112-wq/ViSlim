"""Kiểm tra từng tầng của chuỗi triển khai: HF  vs  ONNX fp32  vs  ONNX 4 bit (cùng đặc trưng mel của HF, giải mã tham lam
tự viết) — để biết sai khác đến từ lượng tử hoá hay từ cách sherpa trích đặc trưng/giải mã."""
import json
import os
import sys

import numpy as np
import onnxruntime as ort
import pandas as pd

GOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(GOC, '..', 'server'))
os.environ.setdefault('VISLIM_ROOT', os.path.join(GOC, '..', 'khkt'))
from transformers import WhisperFeatureExtractor  # noqa: E402

from vislim import danh_gia  # noqa: E402
from vislim.du_lieu import cat_doan  # noqa: E402

M = os.path.join(GOC, sys.argv[1] if len(sys.argv) > 1 else 'vislim_tihon_q4')
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
fe = WhisperFeatureExtractor.from_pretrained('vinai/PhoWhisper-small')
meta = {p.key: p.value for p in __import__('onnx').load(f'{M}/encoder.onnx', load_external_data=False).metadata_props}
U2B = json.load(open(f'{M}/byte_map.json', encoding='utf-8'))
tok = {}
import base64  # noqa: E402
for l in open(f'{M}/tokens.txt', encoding='utf-8'):
    s, i = l.split()
    tok[int(i)] = base64.b64decode(s).decode('utf-8')
eot = int(meta['eot'])
init = [int(x) for x in meta['sot_sequence'].split(',')] + [int(meta['no_timestamps'])]


def giai_ma_txt(ids):
    b = bytearray()
    for i in ids:
        if i < eot:
            for ch in tok[i]:
                b.append(U2B[ch])
    return b.decode('utf-8', errors='ignore')


def phien(ten):
    o = ort.SessionOptions()
    o.intra_op_num_threads = 4
    return ort.InferenceSession(f'{M}/{ten}', o, providers=['CPUExecutionProvider'])


def nhan_dang(enc, dec, y):
    mel = fe(y, sampling_rate=16000, return_tensors='np').input_features.astype(np.float32)
    ck, cv = enc.run(None, {'mel': mel})
    L, _, _, d = ck.shape
    ctx = int(meta['n_text_ctx'])
    sk = np.zeros((L, 1, ctx, d), np.float32)
    sv = np.zeros_like(sk)
    t = np.array([init], np.int64)
    off, ra = 0, []
    for _ in range(ctx - len(init) - 1):
        lg, sk, sv = dec.run(None, {'tokens': t, 'in_n_layer_self_k_cache': sk, 'in_n_layer_self_v_cache': sv,
                                     'n_layer_cross_k': ck, 'n_layer_cross_v': cv, 'offset': np.array([off], np.int64)})
        off += t.shape[1]
        nxt = int(lg[0, -1].argmax())
        if nxt == eot:
            break
        ra.append(nxt)
        t = np.array([[nxt]], np.int64)
    return giai_ma_txt(ra)


D = os.path.join(os.environ['VISLIM_ROOT'], 'data', 'ViMD_16k')
bang = pd.read_csv(f'{D}/valid_bang.csv')
audio = np.memmap(f'{D}/valid_16k.pcm', dtype=np.int16, mode='r')
bang = pd.concat([g.sample(min(N, len(g)), random_state=1) for _, g in bang.groupby('region')]).reset_index(drop=True)
kq = {}
for ten, (fe_, fd_) in {'onnx_fp32': ('encoder.fp32.onnx', 'decoder.fp32.onnx'), 'onnx_q4': ('encoder.onnx', 'decoder.onnx')}.items():
    if not os.path.exists(f'{M}/{fe_}'):
        continue
    enc, dec = phien(fe_), phien(fd_)
    dd = []
    for r in bang.itertuples():
        y = np.asarray(audio[r.bat_dau: r.bat_dau + r.so_mau], dtype=np.float32) / 32768.0
        dd.append(' '.join(nhan_dang(enc, dec, x) for x in cat_doan(y)))
    b = bang.copy()
    b['du_doan'] = dd
    diem, _ = danh_gia.cham_diem(b)
    kq[ten] = danh_gia.tong_hop(diem).set_index('nhom').loc['Tất cả', ['WER', 'TER']].to_dict()
    print(ten, kq[ten], '|', dd[0][:160], flush=True)
h = pd.read_csv(os.path.join(os.environ['VISLIM_ROOT'], 'results/du_doan/vislim_e12f50_d4_thanh_thay-medium_qat-q4k__valid.csv'))
h['du_doan'] = h.du_doan.fillna('')
h = h[h.filename.isin(bang.filename)]
diem, _ = danh_gia.cham_diem(h)
print('HF', danh_gia.tong_hop(diem).set_index('nhom').loc['Tất cả', ['WER', 'TER']].to_dict())
