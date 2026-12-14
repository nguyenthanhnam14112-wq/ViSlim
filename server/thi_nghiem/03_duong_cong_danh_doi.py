"""
03 · Đường cong đánh đổi KHÔNG phục hồi ("cắt mù"): cắt tới đâu thì WER gãy?

Các họ cấu hình (đo trên tập con valid, fp16):
  dec_dau_k    giữ k tầng decoder ĐẦU (cắt đuôi)
  dec_dc_k     giữ tầng đầu + tầng cuối + nhạy nhất (Distil-Whisper giữ đầu+cuối; đây là quy tắc của bước 04)
  dec_nhay_k   giữ k tầng decoder ít nhạy nhất theo bản đồ 02
  dec_gop_k    gộp cặp kề nhau cho tới khi còn k tầng (BaldWhisper)
  enc_dau_k    giữ k tầng encoder đầu
  enc_nhay_k   giữ k tầng encoder ít nhạy nhất
  to_hop       vài tổ hợp encoder+decoder
Kết quả: bảng kích thước × WER cho từng cấu hình -> H1 (nháp, chưa phục hồi). Các cấu hình này là ĐỐI THỦ
"cùng cỡ nhưng cắt mù" của ViSlim ở bước 07.
"""
from _chung import tham_so, wer_nhanh

import copy
import os

import pandas as pd
import torch

from vislim import cat_tia, mo_hinh, nhat_ky
from vislim.cau_hinh import MO_HINH_GOC, THU_MUC

args = tham_so('Đường cong đánh đổi không phục hồi', so_cau=(int, 40, 'số câu mỗi vùng'))
KQ = nhat_ky.bat_dau('03_duong_cong_danh_doi', vars(args))
n = 5 if args.nhanh else args.so_cau

processor, goc = mo_hinh.tai_mo_hinh(MO_HINH_GOC, dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
E, D = goc.config.encoder_layers, goc.config.decoder_layers
moc = wer_nhanh(goc, processor, n, ten='03_goc', batch=args.batch)
print('gốc:', {k: v for k, v in moc.items() if k != 'diem'})

# Thứ tự "ít nhạy -> nhạy" từ bước 02 (nếu có)
f02 = f"{THU_MUC['results']}/02_ban_do_do_nhay/ban_do_do_nhay.csv"
if os.path.exists(f02):
    b02 = pd.read_csv(f02)
    thu_tu_dec = b02[b02.phan == 'decoder'].sort_values('dWER').tang.tolist()
    thu_tu_enc = b02[b02.phan == 'encoder'].sort_values('dWER').tang.tolist()
    print('thứ tự bỏ decoder (rẻ trước):', thu_tu_dec, '· encoder:', thu_tu_enc)
else:
    thu_tu_dec = thu_tu_enc = None
    print('CHƯA có bản đồ độ nhạy (02) — bỏ qua họ *_nhay_k')


def tao(ten, enc_giu=None, dec_giu=None, gop_dec=None):
    m = copy.deepcopy(goc)
    if gop_dec:
        m = cat_tia.gop_tang(m, 'decoder', gop_dec)
    m = cat_tia.giu_tang(m, enc=enc_giu, dec=dec_giu)
    return m


hang = []


def do(ten, ho, m):
    r = wer_nhanh(m, processor, n, ten='03_thu', batch=args.batch)
    h = {'cau_hinh': ten, 'ho': ho, 'enc': m.config.encoder_layers, 'dec': m.config.decoder_layers,
         'tham_so_trieu': round(mo_hinh.dem_tham_so(m) / 1e6, 1), 'MB_fp16': round(mo_hinh.kich_thuoc_mb(m), 1),
         'WER': r['WER'], 'TER': r['TER'], 'BER': r['BER'], 'Bắc': r['Bắc'], 'Trung': r['Trung'], 'Nam': r['Nam'],
         'gap': r['gap'], 'dWER': round(r['WER'] - moc['WER'], 2)}
    hang.append(h)
    print(f"  {ten:16s} enc{h['enc']:2d}/dec{h['dec']:2d} · {h['tham_so_trieu']:6.1f} M · {h['MB_fp16']:6.1f} MB fp16 · "
          f"WER {h['WER']:6.2f} (Δ{h['dWER']:+6.2f}) · TER {h['TER']:5.2f} · gap {h['gap']:+5.2f}", flush=True)
    del m
    torch.cuda.empty_cache()


do('goc', 'gốc', copy.deepcopy(goc))
nhat_ky.muc('Decoder: giữ k tầng đầu')
for k in [k for k in [10, 8, 6, 4, 3, 2] if k < D]:
    do(f'dec_dau_{k}', 'dec_dau', tao('', dec_giu=list(range(k))))
if thu_tu_dec:
    nhat_ky.muc('Decoder: giữ k tầng ít nhạy nhất')
    for k in [k for k in [10, 8, 6, 4, 3] if k < D]:
        do(f'dec_nhay_{k}', 'dec_nhay', tao('', dec_giu=sorted(thu_tu_dec[-k:])))
nhat_ky.muc('Decoder: giữ tầng đầu + tầng cuối + (k−2) tầng nhạy nhất — quy tắc dùng ở bước 04')
def dau_cuoi(k, so_tang, thu_tu=None):
    giu = {0, so_tang - 1}
    for t in (list(reversed(thu_tu)) if thu_tu else range(so_tang)):
        if len(giu) >= k:
            break
        giu.add(int(t))
    return sorted(giu)
for k in [k for k in [8, 6, 4, 3, 2] if k < D]:
    do(f'dec_dc_{k}', 'dec_dau_cuoi', tao('', dec_giu=dau_cuoi(k, D, thu_tu_dec)))
nhat_ky.muc('Decoder: gộp cặp kề nhau (BaldWhisper) tới k tầng')
tat_ca_cap = [(i, i + 1) for i in range(0, D - 1, 2)]                 # (0,1),(2,3),... -> còn D/2 tầng
for cap, giu_sau in [(tat_ca_cap[::2], None),          # gộp cách cặp    -> 12 tầng thành 9
                     (tat_ca_cap, None),               # gộp mọi cặp     -> 6
                     (tat_ca_cap, list(range(D // 3)))]:  # gộp mọi cặp rồi giữ 4 tầng đầu -> 4
    m = tao('', gop_dec=cap)
    if giu_sau:
        m = cat_tia.giu_tang(m, dec=giu_sau)
    do(f'dec_gop_{m.config.decoder_layers}', 'dec_gop', m)
nhat_ky.muc('Encoder: giữ k tầng đầu / ít nhạy nhất')
for k in [k for k in [10, 8, 6] if k < E]:
    do(f'enc_dau_{k}', 'enc_dau', tao('', enc_giu=list(range(k))))
    if thu_tu_enc:
        do(f'enc_nhay_{k}', 'enc_nhay', tao('', enc_giu=sorted(thu_tu_enc[-k:])))
nhat_ky.muc('Tổ hợp encoder + decoder')
for ke, kd in [(ke, kd) for ke, kd in [(12, 4), (10, 4), (8, 6), (8, 4), (10, 6)] if ke <= E and kd < D]:
    if thu_tu_dec and thu_tu_enc:
        do(f'th_nhay_e{ke}_d{kd}', 'to_hop_nhay', tao('', enc_giu=sorted(thu_tu_enc[-ke:]), dec_giu=sorted(thu_tu_dec[-kd:])))
    do(f'th_dau_e{ke}_d{kd}', 'to_hop_dau', tao('', enc_giu=list(range(ke)), dec_giu=list(range(kd))))
    do(f'th_dc_e{ke}_d{kd}', 'to_hop_dau_cuoi', tao('', enc_giu=dau_cuoi(ke, E, thu_tu_enc), dec_giu=dau_cuoi(kd, D, thu_tu_dec)))

bang = pd.DataFrame(hang)
nhat_ky.ghi_bang('duong_cong_khong_phuc_hoi', bang)

import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(9, 6))
for ho, g in bang.groupby('ho'):
    ax.plot(g.tham_so_trieu, g.WER, 'o-', label=ho, alpha=0.85)
    for _, r in g.iterrows():
        ax.annotate(r.cau_hinh.replace('dec_', '').replace('enc_', '').replace('th_', ''), (r.tham_so_trieu, r.WER),
                    textcoords='offset points', xytext=(4, 4), fontsize=7)
ax.axhline(moc['WER'] + 3, ls='--', c='gray', lw=0.8, label='ngưỡng ĐẠT (gốc + 3 điểm)')
ax.set_xlabel('Số tham số (triệu)')
ax.set_ylabel('WER (%) trên tập con valid — CHƯA phục hồi')
ax.set_title('H1 nháp · Cắt mù: tham số × WER')
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(nhat_ky.duong_dan_hinh('H1_nhap_cat_mu'), dpi=150)

trong_nguong = bang[(bang.dWER <= 3) & (bang.cau_hinh != 'goc')].sort_values('tham_so_trieu')
nho_nhat = trong_nguong.head(3)[['cau_hinh', 'tham_so_trieu', 'WER', 'dWER']].values.tolist() if len(trong_nguong) else []
gay = bang[bang.dWER > 10].sort_values('tham_so_trieu', ascending=False).head(3)[['cau_hinh', 'dWER']].values.tolist()
nhat_ky.ket_thuc(
    f'Gốc: {moc["WER"]:.2f} WER. Không phục hồi, cấu hình nhỏ nhất còn trong ngưỡng +3 điểm: {nho_nhat}\n'
    f'Cấu hình "gãy" (ΔWER > 10) lớn nhất: {gay}\n'
    f'=> Vùng cần phục hồi bằng LoRA (bước 04) là các cấu hình giữa hai mốc trên.')
