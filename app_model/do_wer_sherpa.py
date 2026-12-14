"""
Đo WER của ĐÚNG file mô hình sẽ chạy trong app (sherpa-onnx, CPU) trên valid ViMD — cùng bộ chấm điểm của đề tài.

    python do_wer_sherpa.py --model vislim_tihon_q4 [--n_moi_vung 0 (= cả valid)] [--luong 4]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import sherpa_onnx

GOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(GOC, '..', 'server'))
os.environ.setdefault('VISLIM_ROOT', os.path.join(GOC, '..', 'khkt'))
from vislim import danh_gia  # noqa: E402
from vislim.du_lieu import cat_doan  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--n_moi_vung', type=int, default=0)
ap.add_argument('--luong', type=int, default=4)
ap.add_argument('--ten', default='')
a = ap.parse_args()

D = os.path.join(os.environ['VISLIM_ROOT'], 'data', 'ViMD_16k')
bang = pd.read_csv(f'{D}/valid_bang.csv')
audio = np.memmap(f'{D}/valid_16k.pcm', dtype=np.int16, mode='r')
if a.n_moi_vung:
    bang = pd.concat([g.sample(min(a.n_moi_vung, len(g)), random_state=1) for _, g in bang.groupby('region')])
bang = bang.reset_index(drop=True)

M = os.path.join(GOC, a.model)
U2B = json.load(open(f'{M}/byte_map.json', encoding='utf-8'))


def giai_ma(t):
    """Chuỗi 'ký tự byte' GPT-2 từ sherpa -> văn bản UTF-8 (ký tự lạ thì giữ nguyên)."""
    b = bytearray()
    for ch in t:
        if ch in U2B:
            b.append(U2B[ch])
        else:
            b += ch.encode('utf-8')
    return b.decode('utf-8', errors='ignore')
rec = sherpa_onnx.OfflineRecognizer.from_whisper(
    encoder=f'{M}/encoder.onnx', decoder=f'{M}/decoder.onnx', tokens=f'{M}/tokens.txt',
    language='vi', task='transcribe', num_threads=a.luong, tail_paddings=3000)   # sherpa cấp ngân sách 6 token/giây tính cả phần đệm

du_doan, t0 = [], time.perf_counter()
for i, r in enumerate(bang.itertuples()):
    y = np.asarray(audio[r.bat_dau: r.bat_dau + r.so_mau], dtype=np.float32) / 32768.0
    doan = cat_doan(y, toi_da=15.0, tim_tu=10.0)   # đoạn ≤ 15 s cắt ở chỗ lặng: không chạm trần 224 token của sherpa
    ra = []
    for x in doan:
        s = rec.create_stream()
        s.accept_waveform(16000, x)
        rec.decode_stream(s)
        ra.append(giai_ma(s.result.text).strip())
    du_doan.append(' '.join(ra))
    if i < 3 or i % 100 == 0:
        print(i, '| THẬT:', r.text, '| MÁY:', du_doan[-1], flush=True)
tg = time.perf_counter() - t0
bang['du_doan'] = du_doan
diem, _ = danh_gia.cham_diem(bang)
th = danh_gia.tong_hop(diem).set_index('nhom')
kc = danh_gia.khoang_cach_vung(diem)
giay = float(bang.thoi_luong.sum())
kq = {'model': a.model, 'so_cau': len(bang), 'WER': th.loc['Tất cả', 'WER'],
      **{f'WER_{v}': th.loc[v, 'WER'] for v in ['Bắc', 'Trung', 'Nam'] if v in th.index},
      'TER': th.loc['Tất cả', 'TER'], 'BER': th.loc['Tất cả', 'BER'], 'gap': kc[0],
      'RTF_cpu': round(tg / giay, 4), 'luong': a.luong, 'may': 'Apple M1 Pro (CPU)',
      'MB': round(sum(os.path.getsize(f'{M}/{f}') for f in ['encoder.onnx', 'decoder.onnx', 'tokens.txt']) / 1e6, 1)}
print(json.dumps(kq, ensure_ascii=False, indent=1))
ten = a.ten or f'{a.model}_{a.n_moi_vung or "all"}'
bang.to_csv(os.path.join(GOC, f'du_doan__{ten}.csv'), index=False)
json.dump(kq, open(os.path.join(GOC, f'kq__{ten}.json'), 'w'), ensure_ascii=False, indent=1)
