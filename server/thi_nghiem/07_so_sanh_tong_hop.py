"""
07 · Tổng hợp toàn bộ khung so sánh A–F từ bảng kết quả chung + kết quả các bước trước -> bảng và hình cho báo cáo.

  A  ViSlim vs gốc: kích thước, WER từng vùng, TER/BER, % chất lượng giữ được, khoảng cách vùng
  B  cùng cỡ: ViSlim vs PhoWhisper-base/tiny vs "cắt mù" (03, 04 --khong_phuc_hoi) vs chỉ lượng tử
  C  so với tài liệu: % tham số cắt × ΔWER (tai_lieu_so_sanh.csv)
  D  phương ngữ: WER ba vùng trước/sau, gap + CI
  E  ngữ âm: ma trận nhầm thanh trước/sau, TER/BER
  F  thiết bị: dung lượng theo định dạng thiết bị (Q8_0/Q5_1/Q4_K...), WER sau nén, đường Pareto MB × WER (06)
Chọn ViSlim "chính" = (checkpoint vislim_*_tv, định dạng) có WER SAU NÉN thấp nhất trong số cấu hình nằm trong ngân sách
(06), hoặc chỉ định --vislim (và --dinh_dang). Chọn thêm bản "siêu nhỏ" ≤ 60 MB.
"""
from _chung import tham_so, ten_tap

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vislim import danh_gia, nhat_ky
from vislim.cau_hinh import NGAN_SACH_MB, NGUONG_TANG_WER, THU_MUC

args = tham_so('Tổng hợp so sánh', vislim=(str, '', 'tên checkpoint ViSlim chính (vd vislim_e12_d6_tv)'),
               dinh_dang=(str, '', 'định dạng lượng tử của ViSlim chính (vd q5_1); trống = chọn theo 06'))
NGAN_SACH_PHU_MB = 60
KQ = nhat_ky.bat_dau('07_so_sanh_tong_hop', vars(args))
R = THU_MUC['results']
bang = danh_gia.doc_bang_ket_qua()
assert len(bang), 'chưa có bảng kết quả — chạy 01 trước'
TAP = ten_tap(args)
valid = bang[bang.tap == TAP].copy()
assert len(valid), f'chưa có kết quả nào trên tập {TAP} — chạy 01 trước (cùng chế độ --nhanh hay không)'
goc = valid[valid.cau_hinh == 'phowhisper-small_fp32'].iloc[0]
WER_GOC = goc['WER_Tất cả']


def diem_cua(cau_hinh, tap=None):
    f = f'{R}/du_doan/{cau_hinh}__{tap or TAP}.csv'
    if not os.path.exists(f):
        return None, None
    df = pd.read_csv(f)
    df['text'], df['du_doan'] = df['text'].fillna(''), df['du_doan'].fillna('')
    return danh_gia.cham_diem(df)


# ── chọn ViSlim chính ────────────────────────────────────────────────────────
nhat_ky.muc('Chọn ViSlim chính')
f06 = f'{R}/06_luong_tu_hoa/tong_ket_luong_tu.csv'
b06 = pd.read_csv(f06) if os.path.exists(f06) else pd.DataFrame()
if len(b06) and 'dinh_dang' not in b06.columns:
    print('bảng 06 là định dạng cũ (INT8 động PyTorch) — chạy lại 06 để có bảng theo định dạng thiết bị')
    b06 = pd.DataFrame()
ung = valid[valid.cau_hinh.str.startswith('vislim_') & valid.cau_hinh.str.endswith('_tv')]
nen = pd.Series(dtype=object)          # dòng 06 của ViSlim chính (định dạng đã chọn)
nen_60 = pd.Series(dtype=object)       # bản siêu nhỏ ≤ 60 MB
if len(b06):
    vs06 = b06[b06.mo_hinh.str.startswith('vislim_') & (b06.dinh_dang != 'f16')]
    if args.vislim:
        VISLIM = args.vislim
        r = vs06[(vs06.mo_hinh == VISLIM) & ((vs06.dinh_dang == args.dinh_dang) if args.dinh_dang else vs06.trong_ngan_sach)]
        nen = r.sort_values('WER').iloc[0] if len(r) else nen
    else:
        ok = vs06[vs06.trong_ngan_sach].sort_values('WER')
        assert len(ok), f'không có cấu hình ViSlim nào ≤ {NGAN_SACH_MB} MB trong 06'
        nen = ok.iloc[0]
        VISLIM = nen.mo_hinh
    ok60 = vs06[vs06.trong_60MB].sort_values('WER')
    if len(ok60):
        nen_60 = ok60.iloc[0]
else:
    VISLIM = args.vislim or (ung.sort_values('WER_Tất cả').cau_hinh.iloc[0] if len(ung) else None)
assert VISLIM, 'chưa có checkpoint ViSlim nào (chạy 04, 05)'
vs = valid[valid.cau_hinh == VISLIM].iloc[0]
DINH_DANG = nen.dinh_dang if len(nen) else None
print('ViSlim chính:', VISLIM, '· định dạng:', DINH_DANG, '· ghi chú:', vs.ghi_chu)
if len(nen_60):
    print(f'Bản siêu nhỏ ≤ {NGAN_SACH_PHU_MB} MB: {nen_60.mo_hinh} · {nen_60.dinh_dang} · {nen_60.MB} MB · WER {nen_60.WER}')

# ── A · vs gốc ────────────────────────────────────────────────────────────────
nhat_ky.muc('A · ViSlim vs gốc')
mb_nen = wer_nen = mb_goc_q8 = None
if len(nen):
    mb_nen, wer_nen = float(nen.MB), float(nen.WER)
    r0 = b06[(b06.mo_hinh.str.startswith('phowhisper-small')) & (b06.dinh_dang == 'q8_0')]
    mb_goc_q8 = float(r0.MB.iloc[0]) if len(r0) else None
A = pd.DataFrame([
    ['Tham số (triệu)', goc.tham_so_trieu, vs.tham_so_trieu, 'tỉ lệ'],
    ['Dung lượng FP32 (MB)', goc.kich_thuoc_MB, vs.kich_thuoc_MB, 'tỉ lệ'],
    [f'Dung lượng thiết bị (MB): gốc Q8_0 vs ViSlim {DINH_DANG}', mb_goc_q8, mb_nen, 'tỉ lệ'],
    [f'WER sau nén ({DINH_DANG})', None, wer_nen, 'hiệu'],
    ['WER tất cả', goc['WER_Tất cả'], vs['WER_Tất cả'], 'hiệu'],
    ['WER Bắc', goc['WER_Bắc'], vs['WER_Bắc'], 'hiệu'], ['WER Trung', goc['WER_Trung'], vs['WER_Trung'], 'hiệu'],
    ['WER Nam', goc['WER_Nam'], vs['WER_Nam'], 'hiệu'],
    ['BER (âm nền)', goc.BER, vs.BER, 'hiệu'], ['TER (thanh)', goc.TER, vs.TER, 'hiệu'],
    ['Gap Trung−Bắc', goc.Trung_tru_Bac, vs.Trung_tru_Bac, 'hiệu'],
    ['RTF GPU', goc.RTF, vs.RTF, 'tỉ lệ'],
], columns=['chi_so', 'PhoWhisper-small', 'ViSlim', 'kieu'])


def _so_sanh(r):
    a, b = r['PhoWhisper-small'], r['ViSlim']
    if a is None or b is None or pd.isna(a) or pd.isna(b):
        return None
    return round(b / a, 3) if r.kieu == 'tỉ lệ' and a else round(b - a, 2)


A['ViSlim_so_voi_goc'] = A.apply(_so_sanh, axis=1)
A = A.drop(columns='kieu')
giu = danh_gia.phan_tram_giu_duoc(wer_nen if wer_nen is not None else vs['WER_Tất cả'], WER_GOC)
he_so_nen = round(goc.kich_thuoc_MB / mb_nen, 1) if mb_nen else None
print(A.to_string(index=False))
print(f'% chất lượng giữ được (sau nén): {giu} % · hệ số nén (FP32 gốc / ViSlim {DINH_DANG}): {he_so_nen}×')
nhat_ky.ghi_bang('A_vs_goc', A)
da, ta, ca = (None,) * 3
d_goc, _ = diem_cua('phowhisper-small_fp32')
d_vs, _ = diem_cua(VISLIM)
if d_goc is not None and d_vs is not None:
    da, ta, ca = danh_gia.so_sanh_cap(d_goc, d_vs)
    print(f'ΔWER cùng câu (ViSlim − gốc): {da:+.2f} [{ta:+.2f}, {ca:+.2f}]')

# ── B · cùng cỡ ──────────────────────────────────────────────────────────────
nhat_ky.muc('B · cùng cỡ')
B = valid[['cau_hinh', 'nhom', 'tham_so_trieu', 'kich_thuoc_MB', 'WER_Tất cả', 'WER_Bắc', 'WER_Trung', 'WER_Nam', 'TER', 'Trung_tru_Bac']].copy()
B = B[B.cau_hinh != 'phowhisper-small_fp16'].sort_values('tham_so_trieu')
B['dWER_vs_goc'] = (B['WER_Tất cả'] - WER_GOC).round(2)
B['giu_%'] = B['WER_Tất cả'].map(lambda w: danh_gia.phan_tram_giu_duoc(w, WER_GOC))
f03 = f'{R}/03_duong_cong_danh_doi/duong_cong_khong_phuc_hoi.csv'
b03 = pd.read_csv(f03) if os.path.exists(f03) else pd.DataFrame()
print(B.to_string(index=False))
nhat_ky.ghi_bang('B_cung_co', B)

# H1: tham số × WER, mọi cấu hình
fig, ax = plt.subplots(figsize=(10, 6.5))
if len(b03):
    ax.scatter(b03.tham_so_trieu, b03.WER, c='lightgray', s=28, label='cắt mù, chưa phục hồi (03, tập con)', zorder=1)
mau = {'A·gốc': '#444444', 'B·cùng cỡ': '#1f77b4', 'B·cắt mù': '#ff7f0e', 'A·ViSlim': '#2ca02c', 'A·gốc+tv': '#999999',
       'A·gốc FT': '#000000', 'B·cùng cỡ FT': '#17becf', 'B·cùng cỡ+tv': '#aec7e8', 'B·nano': '#9467bd', 'A·thầy': '#8c564b'}
for nhom, g in B.groupby('nhom'):
    ax.scatter(g.tham_so_trieu, g['WER_Tất cả'], c=mau.get(nhom, 'purple'), s=60, label=nhom, zorder=3)
    for _, r in g.iterrows():
        ax.annotate(r.cau_hinh.replace('phowhisper-', '').replace('vislim_', 'V·'), (r.tham_so_trieu, r['WER_Tất cả']),
                    textcoords='offset points', xytext=(5, 4), fontsize=7)
ax.scatter([vs.tham_so_trieu], [vs['WER_Tất cả']], s=260, facecolors='none', edgecolors='red', lw=2, zorder=4, label='ViSlim chính')
ax.axhline(WER_GOC + NGUONG_TANG_WER, ls='--', c='gray', lw=0.8, label=f'ngưỡng ĐẠT (gốc + {NGUONG_TANG_WER})')
ax.axhline(WER_GOC, ls=':', c='black', lw=0.8)
ax.set_xlabel('Số tham số (triệu)')
ax.set_ylabel('WER (%) trên valid')
ax.set_title('H1 · Đường cong đánh đổi: tham số × WER')
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(nhat_ky.duong_dan_hinh('H1_duong_cong'), dpi=150)

# H2: cột cùng cỡ — ViSlim vs các đối thủ có tham số trong ±35 %
gan = B[(B.tham_so_trieu.between(vs.tham_so_trieu * 0.65, vs.tham_so_trieu * 1.35)) | (B.cau_hinh == VISLIM)].sort_values('WER_Tất cả')
fig, ax = plt.subplots(figsize=(9, 5))
cols = [mau.get(n, 'purple') for n in gan.nhom]
ax.bar(range(len(gan)), gan['WER_Tất cả'], color=cols)
ax.set_xticks(range(len(gan)), [f'{c.replace("phowhisper-", "").replace("vislim_", "V·")}\n{p:.0f} M' for c, p in zip(gan.cau_hinh, gan.tham_so_trieu)], fontsize=8)
ax.axhline(WER_GOC, ls=':', c='black', lw=0.8, label='gốc small')
ax.set_ylabel('WER (%) valid')
ax.set_title(f'H2 · Cùng cỡ (±35 % tham số của ViSlim = {vs.tham_so_trieu:.0f} M)')
ax.legend()
fig.tight_layout()
fig.savefig(nhat_ky.duong_dan_hinh('H2_cung_co'), dpi=150)

# ── C · tài liệu ─────────────────────────────────────────────────────────────
nhat_ky.muc('C · so với tài liệu')
tl = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tai_lieu_so_sanh.csv'))
cat_pt = round(100 * (1 - vs.tham_so_trieu / goc.tham_so_trieu), 1)
C = pd.concat([tl, pd.DataFrame([{'cong_trinh': 'ViSlim (đề tài)', 'nam': 2026, 'mo_hinh_ngon_ngu': 'PhoWhisper-small / tiếng Việt 3 miền',
                                  'phan_tram_tham_so_cat': cat_pt, 'dWER_diem': round(vs['WER_Tất cả'] - WER_GOC, 2),
                                  'ghi_chu': f'giữ {giu} %; {DINH_DANG} {mb_nen} MB'}])], ignore_index=True)
print(C.to_string(index=False))
nhat_ky.ghi_bang('C_tai_lieu', C)
fig, ax = plt.subplots(figsize=(8, 5))
for _, r in C.dropna(subset=['phan_tram_tham_so_cat']).iterrows():
    la_minh = r.cong_trinh.startswith('ViSlim')
    ax.scatter(r.phan_tram_tham_so_cat, r.dWER_diem, s=140 if la_minh else 70, c='red' if la_minh else '#1f77b4', zorder=3)
    ax.annotate(r.cong_trinh, (r.phan_tram_tham_so_cat, r.dWER_diem), textcoords='offset points', xytext=(6, 5), fontsize=8)
ax.axhline(0, c='gray', lw=0.6)
ax.set_xlabel('% tham số cắt được')
ax.set_ylabel('WER tăng (điểm) so với gốc')
ax.set_title('H6 · So với tài liệu (số liệu họ công bố, khác ngôn ngữ/dữ liệu — chỉ để định vị)')
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(nhat_ky.duong_dan_hinh('H6_tai_lieu'), dpi=150)

# ── D · phương ngữ ───────────────────────────────────────────────────────────
nhat_ky.muc('D · phương ngữ')
chon = ['phowhisper-small_fp32', VISLIM] + [c for c in ['phowhisper-base_fp32', 'phowhisper-tiny_fp32'] if (valid.cau_hinh == c).any()]
D = valid[valid.cau_hinh.isin(chon)][['cau_hinh', 'WER_Bắc', 'WER_Trung', 'WER_Nam', 'Trung_tru_Bac', 'CI95_Trung_tru_Bac']]
print(D.to_string(index=False))
nhat_ky.ghi_bang('D_phuong_ngu', D)
fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(3)
w = 0.8 / len(D)
for i, (_, r) in enumerate(D.iterrows()):
    ax.bar(x + i * w, [r['WER_Bắc'], r['WER_Trung'], r['WER_Nam']], w, label=r.cau_hinh.replace('phowhisper-', ''))
ax.set_xticks(x + w * (len(D) - 1) / 2, ['Bắc', 'Trung', 'Nam'])
ax.set_ylabel('WER (%)')
ax.set_title('H4 · WER theo vùng trước/sau nén')
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(nhat_ky.duong_dan_hinh('H4_phuong_ngu'), dpi=150)
gap_rong = vs.Trung_tru_Bac - goc.Trung_tru_Bac

# ── E · ngữ âm ───────────────────────────────────────────────────────────────
nhat_ky.muc('E · ngữ âm')
E_rows = []
for c in chon:
    d, nham = diem_cua(c)
    if d is None:
        continue
    th = danh_gia.tong_hop(d, lan=300).set_index('nhom')
    M = nham['Tất cả']
    hoi, nga = danh_gia.VI_TRI_THANH['hỏi'], danh_gia.VI_TRI_THANH['ngã']
    E_rows.append({'cau_hinh': c, 'WER': th.loc['Tất cả', 'WER'], 'BER': th.loc['Tất cả', 'BER'], 'TER': th.loc['Tất cả', 'TER'],
                   'TER/WER_%': round(100 * th.loc['Tất cả', 'TER'] / th.loc['Tất cả', 'WER'], 1),
                   'hoi->nga_%': round(100 * M[hoi, nga] / max(M[hoi].sum(), 1), 2), 'nga->hoi_%': round(100 * M[nga, hoi] / max(M[nga].sum(), 1), 2)})
    if c in ('phowhisper-small_fp32', VISLIM):
        danh_gia.ve_ma_tran_nham(nham, f'{c} · ma trận nhầm thanh (valid)', nhat_ky.duong_dan_hinh(f'H5_nham_thanh__{c}'))
E = pd.DataFrame(E_rows)
print(E.to_string(index=False))
nhat_ky.ghi_bang('E_ngu_am', E)

# ── F · thiết bị ─────────────────────────────────────────────────────────────
nhat_ky.muc('F · thiết bị: dung lượng theo định dạng × WER sau nén (06)')
if len(b06):
    F = b06.sort_values(['mo_hinh', 'MB'])
    print(F.to_string(index=False))
    nhat_ky.ghi_bang('F_thiet_bi', F)
    # H7: đường Pareto MB × WER — mọi (mô hình, định dạng)
    fig, ax = plt.subplots(figsize=(10, 6.5))
    mau_mh = {}
    for mh, g in F.groupby('mo_hinh'):
        la_vs = mh.startswith('vislim_')
        c = mau_mh.setdefault(mh, None)
        sc = ax.scatter(g.MB, g.WER, s=55 if la_vs else 45, marker='o' if la_vs else 's', alpha=0.85,
                        label=mh.replace('phowhisper-', '').replace('vislim_', 'V·'))
        ax.plot(g.sort_values('MB').MB, g.sort_values('MB').WER, lw=0.6, alpha=0.5, c=sc.get_facecolor()[0])
    if len(nen):
        ax.scatter([nen.MB], [nen.WER], s=300, facecolors='none', edgecolors='red', lw=2, zorder=5, label=f'ViSlim chính ({DINH_DANG})')
    if len(nen_60):
        ax.scatter([nen_60.MB], [nen_60.WER], s=300, facecolors='none', edgecolors='purple', lw=2, zorder=5, label=f'≤ {NGAN_SACH_PHU_MB} MB ({nen_60.dinh_dang})')
    ax.axvline(NGAN_SACH_MB, ls='--', c='gray', lw=0.8, label=f'ngân sách {NGAN_SACH_MB} MB')
    ax.axvline(NGAN_SACH_PHU_MB, ls=':', c='gray', lw=0.8)
    ax.axhline(WER_GOC + NGUONG_TANG_WER, ls='--', c='green', lw=0.8, label=f'ngưỡng ĐẠT (gốc + {NGUONG_TANG_WER})')
    ax.axhline(WER_GOC, ls=':', c='black', lw=0.8)
    ax.set_xscale('log')
    ax.set_xlabel('Dung lượng file trên thiết bị (MB, ước tính theo định dạng, thang log)')
    ax.set_ylabel('WER (%) trên valid, sau nén')
    ax.set_title('H7 · Đường Pareto dung lượng × WER (mọi mô hình × định dạng lượng tử)')
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(nhat_ky.duong_dan_hinh('H7_pareto_thiet_bi'), dpi=150)
else:
    print('chưa chạy 06')

# ── Kết luận ─────────────────────────────────────────────────────────────────
wer_cuoi = wer_nen if wer_nen is not None else vs['WER_Tất cả']     # WER của bản thật sự đem đi dùng (đã nén)
dat = wer_cuoi - WER_GOC <= NGUONG_TANG_WER
if len(b06) and mb_nen:
    # TỐT: thắng mọi đối thủ (base/tiny gốc, base/tiny đã fine-tune cùng công thức, bản nano) ở bất kỳ định dạng nào
    # có dung lượng ≥ 80 % dung lượng ViSlim
    dt = b06[~b06.mo_hinh.str.startswith('vislim_') & ~b06.mo_hinh.str.contains('small') & (b06.MB >= 0.8 * mb_nen)]
    tot = bool(len(dt)) and wer_cuoi < dt.WER.min()
    mo_ta_tot = f'đối thủ ≥ {0.8 * mb_nen:.0f} MB: WER thấp nhất {dt.WER.min():.2f} ({dt.sort_values("WER").iloc[0].mo_hinh})' if len(dt) else 'không có đối thủ cùng cỡ'
else:
    doi_thu = B[B.nhom.str.startswith('B·cùng cỡ') & (B.tham_so_trieu >= vs.tham_so_trieu * 0.8)]
    tot = bool(len(doi_thu)) and (vs['WER_Tất cả'] < doi_thu['WER_Tất cả'].min())
    mo_ta_tot = 'so theo tham số (chưa có 06)'
xuat_sac = gap_rong <= 0.5
# Đối chứng công bằng: small KHÔNG cắt, fine-tune trên ViMD cùng công thức -> phần WER mất do NÉN (không lẫn lợi ích học ViMD)
ft_small = valid[valid.cau_hinh.str.startswith('ft_phowhisper-small') & ~valid.cau_hinh.str.endswith('_tv')]
dong_ft = ''
if len(ft_small):
    fs = ft_small.sort_values('WER_Tất cả').iloc[0]
    dong_ft = (f'  so với small fine-tune cùng công thức, không cắt ({fs.cau_hinh}: WER {fs["WER_Tất cả"]:.2f}): '
               f'ViSlim sau nén {wer_cuoi - fs["WER_Tất cả"]:+.2f} điểm = cái giá thật của việc nén\n')
nhat_ky.ket_thuc(
    f'ViSlim chính: {VISLIM} · định dạng {DINH_DANG}\n'
    f'  {vs.tham_so_trieu:.0f} M tham số (cắt {cat_pt} %) · FP32 {vs.kich_thuoc_MB:.0f} MB · trên thiết bị {mb_nen} MB · nén {he_so_nen}× so với gốc FP32\n'
    f'  WER fp16 {vs["WER_Tất cả"]:.2f} · sau nén {wer_cuoi:.2f} vs gốc {WER_GOC:.2f} (Δ {wer_cuoi - WER_GOC:+.2f}; cùng câu fp16 {da} [{ta}, {ca}]) · giữ {giu} %\n'
    f'  gap Trung−Bắc {vs.Trung_tru_Bac:+.2f} vs gốc {goc.Trung_tru_Bac:+.2f} (rộng thêm {gap_rong:+.2f})\n'
    f'  ĐẠT (ΔWER sau nén ≤ {NGUONG_TANG_WER}): {"CÓ" if dat else "KHÔNG"} · TỐT ({mo_ta_tot}): {"CÓ" if tot else "KHÔNG"}'
    f' · XUẤT SẮC (gap không rộng ra > 0,5): {"CÓ" if xuat_sac else "KHÔNG"}\n'
    + dong_ft
    + (f'Bản siêu nhỏ ≤ {NGAN_SACH_PHU_MB} MB: {nen_60.mo_hinh} · {nen_60.dinh_dang} · {nen_60.MB} MB · WER {nen_60.WER:.2f} (Δ {nen_60.WER - WER_GOC:+.2f})\n' if len(nen_60) else '')
    + f'Hình: H1, H2, H4, H5, H6, H7 trong {KQ}')
