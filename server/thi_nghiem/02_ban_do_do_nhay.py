"""
02 · Bản đồ độ nhạy — bỏ (hoặc gộp) từng tầng thì hỏng cái gì: WER, thanh (TER), âm nền (BER), hay phương ngữ (gap)?

Đo trên tập con cân bằng vùng của valid (mặc định 40 câu/vùng). Kết quả: bảng xếp hạng tầng "cắt được" -> "phải giữ",
và heatmap H3. Đây là đầu vào cho bước chọn cấu hình cắt (04).
"""
from _chung import tham_so, wer_nhanh

import numpy as np
import pandas as pd
import torch

from vislim import cat_tia, mo_hinh, nhat_ky
from vislim.cau_hinh import MO_HINH_GOC

args = tham_so('Bản đồ độ nhạy theo tầng',
               so_cau=(int, 40, 'số câu mỗi vùng trong tập con'),
               gop=(bool, False, 'đo thêm: gộp từng cặp tầng kề nhau (BaldWhisper) thay vì bỏ'),
               cap=(bool, False, 'đo thêm: bỏ từng cặp 2 tầng decoder kề nhau'))
KQ = nhat_ky.bat_dau('02_ban_do_do_nhay', vars(args))
n = 5 if args.nhanh else args.so_cau

processor, model = mo_hinh.tai_mo_hinh(MO_HINH_GOC, dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
E, D = model.config.encoder_layers, model.config.decoder_layers
print(mo_hinh.mo_ta(model))

nhat_ky.muc(f'Mốc: mô hình gốc trên tập con {n} câu/vùng')
goc = wer_nhanh(model, processor, n, ten='02_goc', batch=args.batch)
print({k: v for k, v in goc.items() if k != 'diem'})


def do(ten, phan, chi_so, **bo):
    with cat_tia.tam_bo_tang(model, **bo):
        r = wer_nhanh(model, processor, n, ten='02_thu', batch=args.batch)
    hang = {'cau_hinh': ten, 'phan': phan, 'tang': chi_so, 'WER': r['WER'], 'dWER': round(r['WER'] - goc['WER'], 2),
            'dTER': round(r['TER'] - goc['TER'], 2), 'dBER': round(r['BER'] - goc['BER'], 2),
            'dBac': round(r['Bắc'] - goc['Bắc'], 2), 'dTrung': round(r['Trung'] - goc['Trung'], 2),
            'dNam': round(r['Nam'] - goc['Nam'], 2), 'dgap': round(r['gap'] - goc['gap'], 2)}
    print(f"  {ten:14s} WER {r['WER']:6.2f} (Δ{hang['dWER']:+6.2f}) · ΔTER {hang['dTER']:+5.2f} · ΔBER {hang['dBER']:+5.2f}"
          f" · Δgap {hang['dgap']:+5.2f}", flush=True)
    return hang


hang = []
nhat_ky.muc('Bỏ từng tầng ENCODER')
for i in range(E):
    hang.append(do(f'bo_enc_{i}', 'encoder', i, enc=[i]))
nhat_ky.muc('Bỏ từng tầng DECODER')
for j in range(D):
    hang.append(do(f'bo_dec_{j}', 'decoder', j, dec=[j]))
if args.cap:
    nhat_ky.muc('Bỏ từng CẶP tầng decoder kề nhau')
    for j in range(D - 1):
        hang.append(do(f'bo_dec_{j}+{j + 1}', 'decoder_cap', j, dec=[j, j + 1]))
if args.gop:
    import copy
    nhat_ky.muc('GỘP từng cặp tầng kề nhau (thay vì bỏ) — decoder rồi encoder')
    for phan, so in [('decoder', D), ('encoder', E)]:
        for j in range(so - 1):
            m2 = cat_tia.gop_tang(copy.deepcopy(model), phan, [(j, j + 1)], alpha=0.5)
            r = wer_nhanh(m2, processor, n, ten='02_thu', batch=args.batch)
            hang.append({'cau_hinh': f'gop_{phan[:3]}_{j}+{j + 1}', 'phan': f'{phan}_gop', 'tang': j, 'WER': r['WER'],
                         'dWER': round(r['WER'] - goc['WER'], 2), 'dTER': round(r['TER'] - goc['TER'], 2),
                         'dBER': round(r['BER'] - goc['BER'], 2), 'dBac': round(r['Bắc'] - goc['Bắc'], 2),
                         'dTrung': round(r['Trung'] - goc['Trung'], 2), 'dNam': round(r['Nam'] - goc['Nam'], 2),
                         'dgap': round(r['gap'] - goc['gap'], 2)})
            print(f"  gộp {phan} {j}+{j + 1}: WER {r['WER']:.2f} (Δ{hang[-1]['dWER']:+.2f})", flush=True)
            del m2

bang = pd.DataFrame(hang)
bang['muc_do'] = pd.cut(bang.dWER, [-np.inf, 0.5, 2, 5, np.inf], labels=['cắt được', 'cắt nhẹ', 'cẩn thận', 'PHẢI GIỮ'])
nhat_ky.ghi_bang('ban_do_do_nhay', bang)
nhat_ky.ghi_json('moc_goc', {k: v for k, v in goc.items() if k != 'diem'})

nhat_ky.muc('Xếp hạng')
xh = bang[bang.phan.isin(['encoder', 'decoder'])].sort_values('dWER')
print(xh[['cau_hinh', 'dWER', 'dTER', 'dBER', 'dgap', 'muc_do']].to_string(index=False))
xh.to_csv(f'{KQ}/xep_hang.csv', index=False, encoding='utf-8')

# Heatmap H3
import matplotlib.pyplot as plt
b1 = bang[bang.phan.isin(['encoder', 'decoder'])]
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
for ax, phan in zip(axes, ['encoder', 'decoder']):
    g = b1[b1.phan == phan].set_index('tang')[['dWER', 'dBER', 'dTER', 'dgap']].T
    im = ax.imshow(g.values, cmap='RdYlGn_r', aspect='auto', vmin=-1, vmax=max(5, np.nanmax(g.values)))
    ax.set_xticks(range(g.shape[1]), g.columns)
    ax.set_yticks(range(4), ['ΔWER', 'ΔBER (âm)', 'ΔTER (thanh)', 'Δgap Trung−Bắc'])
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            ax.text(j, i, f'{g.values[i, j]:+.1f}', ha='center', va='center', fontsize=8)
    ax.set_title(f'Bỏ từng tầng {phan} → thay đổi (điểm %)')
    ax.set_xlabel('chỉ số tầng')
fig.colorbar(im, ax=axes, shrink=0.8)
fig.savefig(nhat_ky.duong_dan_hinh('H3_ban_do_do_nhay'), dpi=150, bbox_inches='tight')

enc_re = b1[(b1.phan == 'encoder')].nsmallest(4, 'dWER').tang.tolist()
dec_re = b1[(b1.phan == 'decoder')].nsmallest(6, 'dWER').tang.tolist()
thanh_nhay = b1.nlargest(3, 'dTER')[['cau_hinh', 'dTER']].values.tolist()
gap_nhay = b1.nlargest(3, 'dgap')[['cau_hinh', 'dgap']].values.tolist()
nhat_ky.ket_thuc(
    f'Mốc gốc (tập con): WER {goc["WER"]:.2f} · TER {goc["TER"]:.2f} · gap {goc["gap"]:+.2f}\n'
    f'Tầng encoder rẻ nhất để bỏ (ΔWER nhỏ nhất): {enc_re}\n'
    f'Tầng decoder rẻ nhất để bỏ: {dec_re}\n'
    f'Tầng làm hỏng THANH nhiều nhất khi bỏ: {thanh_nhay}\n'
    f'Tầng làm rộng khoảng cách vùng nhiều nhất khi bỏ: {gap_nhay}\n'
    f'Bước 04 sẽ dùng bảng này để chọn cấu hình cắt.')
