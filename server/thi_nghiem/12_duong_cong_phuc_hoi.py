"""
12 · ĐƯỜNG CONG PHỤC HỒI — tiêu chí cắt có thanh điệu có giúp mô hình phục hồi NHANH hơn khi chỉ được học lại ít không?

Bối cảnh (đợt 4): sau 3.000-6.000 bước học lại có chưng cất, cắt có thanh điệu và cắt mù chênh nhau < 0,4 điểm WER (không
có ý nghĩa). Nhưng khi KHÔNG học lại (lượng tử hỗn hợp), tiêu chí có thanh điệu thắng rõ. Câu hỏi tự nhiên: lợi thế nằm ở
đâu giữa hai thái cực đó? Trả lời bằng đường cong WER theo số bước học lại.

Thiết kế (mọi thứ giống nhau trừ TIÊU CHÍ chọn phần bỏ):
  * từ PhoWhisper-small gốc, cắt MỘT LẦN xuống cấu hình mục tiêu (mặc định e12f50_d4: 12 tầng mã hoá với FFN 50 %,
    4 tầng giải mã) theo tiêu chí c ∈ {thanh, ce, dolon, ngaunhien}; luôn giữ tầng đầu/cuối của bộ giải mã;
    độ nhạy đo bằng teacher forcing trên tập con TRAIN (vislim/do_nhay_tf.py);
  * học lại bằng chưng cất từ thầy medium (cùng công thức đợt 4), --so_buoc bước, đo WER tập con valid cân bằng
    (--n_moi_vung câu/vùng) ở bước 0 và mỗi --moi bước -> đường cong;
  * cuối cùng đo toàn bộ valid, so cùng câu với tiêu chí 'thanh'.
Lưu ý: các điểm giữa đường cong nằm trong CÙNG một lần học (lịch lr cosine theo --so_buoc), không phải các lần học riêng.
"""
from _chung import tham_so, wer_nhanh

import copy
import gc
import json
import os

import pandas as pd
import torch

from vislim import cat_tia, danh_gia, do_nhay_tf, mo_hinh, nhat_ky, phuc_hoi
from vislim.cau_hinh import MO_HINH_GOC, THU_MUC

args = tham_so('Đường cong phục hồi theo tiêu chí cắt',
               tieu_chi=(str, 'thanh,dolon,ngaunhien,ce', 'các tiêu chí (phẩy)'),
               dec=(int, 4, 'số tầng giải mã giữ lại'),
               ffn=(int, 50, '% kênh FFN mã hoá giữ lại'),
               so_buoc=(int, 4000, 'số bước học lại'),
               moi=(int, 250, 'đo đường cong mỗi bao nhiêu bước'),
               n_moi_vung=(int, 60, 'số câu/vùng của tập con valid đo đường cong'),
               thay=(str, 'vinai/PhoWhisper-medium', 'mô hình thầy'),
               so_cau_do=(int, 40, 'số câu/vùng tập đo độ nhạy (train)'),
               batch_hl=(int, 8, 'batch học'), tich_luy=(int, 2, 'tích luỹ gradient'),
               lr=(float, 5e-5, 'learning rate'))
KQ = nhat_ky.bat_dau('12_duong_cong_phuc_hoi', vars(args))
so_buoc = 30 if args.nhanh else args.so_buoc
moi = 10 if args.nhanh else args.moi
n = 3 if args.nhanh else args.n_moi_vung

processor, goc = mo_hinh.tai_mo_hinh(MO_HINH_GOC, dtype=torch.float32)
_, thay = mo_hinh.tai_mo_hinh(args.thay, dtype=torch.float16)
for p in thay.parameters():
    p.requires_grad_(False)
lo = do_nhay_tf.tap_do(processor, 3 if args.nhanh else args.so_cau_do, seed=7, split='valid' if args.nhanh else 'train')
nhom = do_nhay_tf.nhom_thanh(processor, goc.config.vocab_size)
F0, D0 = goc.config.encoder_ffn_dim, goc.config.decoder_layers
kf = int(round(F0 * args.ffn / 100 / 64) * 64)


def cat_mot_lan(tc):
    """Cắt một lần theo tiêu chí tc -> (model, mô tả)."""
    m = copy.deepcopy(goc)
    diem, _ = do_nhay_tf.diem_tang(m, 'dec', tc, lo, nhom, seed=0)
    bo = sorted(sorted(diem, key=diem.get)[: D0 - args.dec])
    cat_tia.bo_tang(m, dec=bo)
    dk = do_nhay_tf.diem_kenh(m, 'enc', tc, lo, nhom, seed=0)
    giu = cat_tia.chon_kenh(dk, kf)
    cat_tia.cat_kenh_ffn(m, 'enc', giu)
    return m, {'tieu_chi': tc, 'dec_bo': bo, 'dec_giu': [i for i in range(D0) if i not in bo], 'kenh_ffn': kf,
               'diem_dec': diem, 'kenh_giu': giu}


ket, diem_cuoi = [], {}
for tc in [t.strip() for t in args.tieu_chi.split(',') if t.strip()]:
    nhat_ky.muc(f'Tiêu chí {tc}: cắt một lần -> e12f{args.ffn}_d{args.dec}, học lại {so_buoc} bước')
    ten = f'phuchoi_e12f{args.ffn}_d{args.dec}_{tc}' + ('_nhanh' if args.nhanh else '')
    m, tt = cat_mot_lan(tc)
    print(f"  bỏ tầng giải mã {tt['dec_bo']} · {mo_hinh.mo_ta(m)}", flush=True)
    duong = []

    def do(mm, buoc):
        r = wer_nhanh(mm, processor, n, ten='12_duong', batch=args.batch)
        duong.append({'tieu_chi': tc, 'buoc': buoc, 'WER': r['WER'], 'TER': r['TER'], 'BER': r['BER'], 'gap': r['gap']})
        print(f"  [{tc}] bước {buoc:5d}: WER {r['WER']:.2f} · TER {r['TER']:.2f} · gap {r['gap']:+.2f}", flush=True)
        return r['WER']

    m.eval()
    do(m, 0)
    for p in m.parameters():
        p.requires_grad_(True)
    dem = {'b': 0}

    def ham(mm):
        dem['b'] += moi
        return do(mm, dem['b'])
    ls = phuc_hoi.huan_luyen(m, processor, ten=ten, thay=thay, so_buoc=so_buoc, batch_size=args.batch_hl,
                             tich_luy=args.tich_luy, lr=args.lr, warmup=max(20, so_buoc // 20), lambda_kd=1.0,
                             lambda_ce=0.8, danh_gia_moi=moi, ham_danh_gia=ham, so_cau=300 if args.nhanh else None,
                             tap='valid' if args.nhanh else 'train', tang_cuong=True, luu_tot_nhat=False, nap_tot_nhat=False)
    # giữ trạng thái CUỐI (nap_tot_nhat=False): không có lựa chọn nào dựa trên valid
    m.eval()
    tt.update({'duong_cong': duong, 'phut': ls['phut'], 'WER_nhanh_tot_nhat': ls['tot_nhat']})
    mo_hinh.luu_mo_hinh(m, processor, ten, {k: v for k, v in tt.items() if k != 'kenh_giu'})
    kq = danh_gia.danh_gia_day_du(m, processor, 'valid', ten, nhom='12·phục hồi', kich_thuoc_mb=mo_hinh.kich_thuoc_mb(m),
                                  so_tham_so=mo_hinh.dem_tham_so(m), batch_size=args.batch, ghi_de=args.ghi_de,
                                  **({'so_cau_moi_vung': 10, 'seed': 1} if args.nhanh else {}))
    diem_cuoi[tc] = kq['diem']
    th = kq['tong_hop'].set_index('nhom')
    ket.append({'tieu_chi': tc, 'dec_giu': tt['dec_giu'], 'WER_buoc0': duong[0]['WER'],
                'WER_valid': th.loc['Tất cả', 'WER'], 'TER': th.loc['Tất cả', 'TER'], 'gap': kq['khoang_cach'][0],
                'phut': ls['phut']})
    pd.DataFrame(duong).to_csv(f'{KQ}/duong_cong__{tc}.csv', index=False)
    nhat_ky.ghi_json(f'cat__{tc}', {k: v for k, v in tt.items() if k != 'kenh_giu'})
    del m
    gc.collect()
    torch.cuda.empty_cache()

B = pd.DataFrame(ket)
print('\n' + B.to_string(index=False))
nhat_ky.ghi_bang('tong_ket', B)
D = pd.concat([pd.read_csv(f'{KQ}/duong_cong__{t}.csv') for t in B.tieu_chi])
nhat_ky.ghi_bang('duong_cong', D)

import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(figsize=(7, 4))
for tc, g in D.groupby('tieu_chi'):
    ax.plot(g.buoc, g.WER.clip(upper=60), 'o-', ms=3, label=tc)
ax.set_xlabel('số bước học lại (chưng cất)')
ax.set_ylabel(f'WER tập con valid ({n} câu/vùng), %, cắt ở 60')
ax.set_yscale('log')
ax.grid(alpha=.3)
ax.legend()
fig.savefig(nhat_ky.duong_dan_hinh('H12_duong_cong_phuc_hoi'), dpi=150, bbox_inches='tight')

dong = []
if 'thanh' in diem_cuoi:
    for tc, d in diem_cuoi.items():
        if tc == 'thanh':
            continue
        x, t, c = danh_gia.so_sanh_cap(diem_cuoi['thanh'], d)
        dong.append(f'  WER({tc}) − WER(thanh) toàn valid = {x:+.2f} [{t}, {c}]')
for b in sorted(D.buoc.unique()):
    g = D[D.buoc == b].set_index('tieu_chi').WER
    dong.append(f'  bước {b:5d}: ' + ' · '.join(f'{k} {v:.2f}' for k, v in g.items()))
nhat_ky.ket_thuc('Đường cong phục hồi (WER tập con valid theo số bước):\n' + '\n'.join(dong))
