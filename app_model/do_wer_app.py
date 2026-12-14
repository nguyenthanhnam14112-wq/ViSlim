"""
WER + tốc độ của ĐÚNG chuỗi xử lý trong app Flutter (encoder nhận audio thô, giải mã tham lam như main.dart),
trên toàn bộ valid ViMD, CPU máy tính (Apple M1 Pro). Ghi kq__app_<tên>.json + dự đoán.

    python do_wer_app.py vislim_app_q4 [n_moi_vung=0 -> cả valid] [so_luong=4]
"""
import json
import os
import sys
import time

import numpy as np
import onnxruntime as ort
import pandas as pd

GOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(GOC, '..', 'server'))
os.environ.setdefault('VISLIM_ROOT', os.path.join(GOC, '..', 'khkt'))
from vislim import danh_gia  # noqa: E402
from vislim.du_lieu import cat_doan  # noqa: E402

TEN = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 0
LUONG = int(sys.argv[3]) if len(sys.argv) > 3 else 4
M = os.path.join(GOC, TEN)
cfg = json.load(open(f'{M}/app_config.json'))
EOT, INIT, CTX = cfg['eot'], cfg['init'], cfg['n_text_ctx']
TB = cfg['token_bytes']


def phien(f):
    o = ort.SessionOptions()
    o.intra_op_num_threads = LUONG
    return ort.InferenceSession(f'{M}/{f}', o, providers=os.environ.get('ORT_PROVIDERS', 'CPUExecutionProvider').split(','))


enc, dec = phien('encoder.onnx'), phien('decoder.onnx')


def nhan_dang(y):
    x = np.zeros((1, cfg['so_mau']), np.float32)
    x[0, :min(len(y), cfg['so_mau'])] = y[:cfg['so_mau']]
    ck, cv = enc.run(None, {'audio': x})
    sk = np.zeros((ck.shape[0], 1, CTX, ck.shape[3]), np.float32)
    sv = np.zeros_like(sk)
    t, off, ra = np.array([INIT], np.int64), 0, []
    for _ in range(CTX - len(INIT) - 1):
        lg, sk, sv = dec.run(None, {'tokens': t, 'in_n_layer_self_k_cache': sk, 'in_n_layer_self_v_cache': sv,
                                     'n_layer_cross_k': ck, 'n_layer_cross_v': cv, 'offset': np.array([off], np.int64)})
        off += t.shape[1]
        nxt = int(lg[0, -1].argmax())
        if nxt == EOT:
            break
        ra.append(nxt)
        t = np.array([[nxt]], np.int64)
    return bytes(b for i in ra if i < EOT for b in TB[i]).decode('utf-8', errors='ignore').strip()


BEAM = int(os.environ.get('BEAM', '1'))   # BEAM>1: beam search (mỗi giả thuyết một bộ nhớ đệm riêng, batch 1)


def _log_softmax(z):
    z = z - z.max()
    return z - np.log(np.exp(z).sum())


def nhan_dang_beam(y, k=BEAM):
    x = np.zeros((1, cfg['so_mau']), np.float32)
    x[0, :min(len(y), cfg['so_mau'])] = y[:cfg['so_mau']]
    ck, cv = enc.run(None, {'audio': x})
    toi_da = min(CTX - len(INIT) - 1, 10 + int(np.ceil(16 * len(y) / 16000)))
    sk0 = np.zeros((ck.shape[0], 1, CTX, ck.shape[3]), np.float32)

    def buoc(tok, sk, sv, off):
        lg, sk, sv = dec.run(None, {'tokens': np.array([tok], np.int64), 'in_n_layer_self_k_cache': sk,
                                     'in_n_layer_self_v_cache': sv, 'n_layer_cross_k': ck, 'n_layer_cross_v': cv,
                                     'offset': np.array([off], np.int64)})
        return _log_softmax(lg[0, -1].astype(np.float64)), sk, sv

    lp, sk, sv = buoc(INIT, sk0, np.zeros_like(sk0), 0)
    off = len(INIT)
    song = [([], 0.0, lp, sk, sv)]   # (token, tổng log p, log p bước kế, cache k, cache v)
    xong = []
    for _ in range(toi_da):
        ung = []
        for ids, d, lp, sk, sv in song:
            for t in np.argsort(-lp)[:k + 1]:
                ung.append((d + lp[t], ids, int(t), sk, sv))
        ung.sort(key=lambda u: -u[0])
        moi = []
        for d, ids, t, sk, sv in ung:
            if t == EOT:
                xong.append((ids, d))
            elif len(moi) < k:
                moi.append((ids + [t], d, sk, sv))
            if len(moi) >= k and len(xong) >= k:
                break
        if len(xong) >= k or not moi:
            break
        song = []
        for ids, d, sk, sv in moi:
            lp, sk2, sv2 = buoc([ids[-1]], sk, sv, off)
            song.append((ids, d, lp, sk2, sv2))
        off += 1
    if not xong:
        xong = [(s[0], s[1]) for s in song]
    ids = max(xong, key=lambda h: h[1] / max(1, len(h[0])))[0]   # chuẩn hoá theo độ dài, như Whisper mặc định
    return bytes(b for i in ids if i < EOT for b in TB[i]).decode('utf-8', errors='ignore').strip()


if BEAM > 1:
    nhan_dang = nhan_dang_beam  # noqa: F811


D = os.path.join(os.environ['VISLIM_ROOT'], 'data', 'ViMD_16k')
TAP = os.environ.get('TAP', 'valid')   # TAP=test: chỉ dùng cho lần đánh giá cuối, cấu hình đã chốt trên valid
bang = pd.read_csv(f'{D}/{TAP}_bang.csv')
audio = np.memmap(f'{D}/{TAP}_16k.pcm', dtype=np.int16, mode='r')
DUOI = ('' if TAP == 'valid' else f'_{TAP}') + (f'_beam{BEAM}' if BEAM > 1 else '')
if N:
    bang = pd.concat([g.sample(min(N, len(g)), random_state=1) for _, g in bang.groupby('region')])
bang = bang.reset_index(drop=True)
dd, t0 = [], time.perf_counter()
for i, r in enumerate(bang.itertuples()):
    y = np.asarray(audio[r.bat_dau: r.bat_dau + r.so_mau], dtype=np.float32) / 32768.0
    dd.append(' '.join(nhan_dang(x) for x in cat_doan(y)))
    if i % 100 == 0:
        print(f'{i}/{len(bang)} · {time.perf_counter() - t0:.0f} s', flush=True)
tg = time.perf_counter() - t0
bang['du_doan'] = dd
diem, _ = danh_gia.cham_diem(bang)
th = danh_gia.tong_hop(diem).set_index('nhom')
kc = danh_gia.khoang_cach_vung(diem)
kq = {'model': TEN, 'tap': TAP, 'so_cau': len(bang), 'gio_audio': round(float(bang.thoi_luong.sum()) / 3600, 2),
      'WER': th.loc['Tất cả', 'WER'], 'CI95': f"{th.loc['Tất cả', 'WER_thap']}–{th.loc['Tất cả', 'WER_cao']}",
      **{f'WER_{v}': th.loc[v, 'WER'] for v in ['Bắc', 'Trung', 'Nam']},
      'TER': th.loc['Tất cả', 'TER'], 'BER': th.loc['Tất cả', 'BER'], 'gap': kc[0], 'gap_CI95': f'{kc[1]}–{kc[2]}',
      'RTF_cpu': round(tg / float(bang.thoi_luong.sum()), 4), 'luong_cpu': LUONG, 'may': os.environ.get('MAY', 'Apple M1 Pro (CPU, onnxruntime)'),
      'MB_file': round(sum(os.path.getsize(f'{M}/{f}') for f in ['encoder.onnx', 'decoder.onnx', 'app_config.json']) / 1e6, 1)}
print(json.dumps(kq, ensure_ascii=False, indent=1))
bang.to_csv(f'{GOC}/du_doan__app_{TEN}_{N or "all"}{DUOI}.csv', index=False)
json.dump(kq, open(f'{GOC}/kq__app_{TEN}_{N or "all"}{DUOI}.json', 'w'), ensure_ascii=False, indent=1)
