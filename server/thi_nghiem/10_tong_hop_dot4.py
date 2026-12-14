"""
10 · Tổng hợp ĐỢT 4 — trả lời ba câu hỏi bằng số, so CÙNG CÂU (paired bootstrap) trên toàn bộ valid:

  CH2   Cắt có nhận biết thanh điệu ('thanh') có thắng cắt mù ('dolon', 'ngaunhien') ở CÙNG kích thước, CÙNG công thức
        học không? Và thành phần thanh điệu có đóng góp thật không ('thanh' vs 'ce')?
  CH2b  Lượng tử hoá hỗn hợp có nhận biết thanh điệu có thắng chia đều / chia mù cùng dung lượng không? (từ 09)
  SP    ViSlim v3: có bản ≤ 90 MB mà WER thấp hơn ViSlim đợt 3 (12,35 @ 93,3 MB) không? Bản ≤ 60 MB tốt nhất?
        Và so với đối chứng "chỉ lượng tử" (small fine-tune, PTQ và QAT) ở cùng cỡ.
"""
from _chung import tham_so

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vislim import danh_gia, nhat_ky
from vislim.cau_hinh import NGAN_SACH_NHO_MB, NGAN_SACH_TI_HON_MB, THU_MUC

args = tham_so('Tổng hợp đợt 4', ho=(str, 'e12f50_d4', 'họ cấu hình dùng để chứng minh CH2'),
               thay=(str, '_thay-medium', 'hậu tố thầy'))
KQ = nhat_ky.bat_dau('10_tong_hop_dot4', vars(args))
R, CK = THU_MUC['results'], THU_MUC['checkpoints']
bang = danh_gia.doc_bang_ket_qua()
valid = bang[bang.tap == 'valid'].copy()
TIEU_CHI = ['thanh', 'ce', 'dolon', 'ngaunhien']
TEN_TC = {'thanh': 'CÓ thanh điệu (đề xuất)', 'ce': 'chức năng, mù thanh', 'dolon': 'MÙ: độ lớn trọng số',
          'ngaunhien': 'MÙ: ngẫu nhiên'}
VISLIM_CU = ('vislim_e12_d3_dan_thay-medium_tv__q5_1', 12.35, 93.3)
kl = []


def diem_cua(cau_hinh):
    f = f'{R}/du_doan/{cau_hinh}__valid.csv'
    if not os.path.exists(f):
        return None
    df = pd.read_csv(f)
    df['text'], df['du_doan'] = df['text'].fillna(''), df['du_doan'].fillna('')
    return danh_gia.cham_diem(df)


def dong(cau_hinh):
    r = valid[valid.cau_hinh == cau_hinh]
    return r.iloc[0] if len(r) else None


def phan_xu(d, t, c):
    return 'THẮNG (có ý nghĩa thống kê)' if t > 0 else ('THUA (có ý nghĩa)' if c < 0 else 'nhỉnh hơn nhưng CHƯA có ý nghĩa' if d > 0 else 'không hơn')


# ═══ 1. CH2 — cắt tỉa ═══
nhat_ky.muc(f'CH2 · cắt tỉa cùng cỡ, họ {args.ho}')
DINH_DANG = ['', '__q5_1', '__q4k_emb8']
hang, diem = [], {}
for tc in TIEU_CHI:
    ck = f'vislim_{args.ho}_{tc}{args.thay}_tv'
    for dd in DINH_DANG:
        r = dong(ck + dd)
        if r is None:
            continue
        dc = diem_cua(ck + dd)
        if dc is not None:
            diem[(tc, dd)] = dc
        tv = dc[1]['Tất cả'] if dc is not None else None
        hn = int(tv[3, 4] + tv[4, 3]) if tv is not None else None     # hỏi <-> ngã
        hang.append({'tieu_chi': tc, 'mo_ta': TEN_TC[tc], 'dinh_dang': dd.strip('_') or 'f16', 'tham_so_trieu': r.tham_so_trieu,
                     'MB': r.kich_thuoc_MB, 'WER': r['WER_Tất cả'], 'WER_Bắc': r['WER_Bắc'], 'WER_Trung': r['WER_Trung'],
                     'WER_Nam': r['WER_Nam'], 'TER': r.TER, 'BER': r.BER, 'gap': r.Trung_tru_Bac, 'hoi_nga': hn})
B = pd.DataFrame(hang)
if len(B):
    print(B.to_string(index=False))
    nhat_ky.ghi_bang('CH2_cat_tia', B)
so = []
for dd in DINH_DANG:
    if ('thanh', dd) not in diem:
        continue
    for tc in TIEU_CHI[1:]:
        if (tc, dd) in diem:
            d, t, c = danh_gia.so_sanh_cap(diem[('thanh', dd)][0], diem[(tc, dd)][0])
            so.append({'dinh_dang': dd.strip('_') or 'f16', 'doi_thu': tc, 'WER_doi_thu_tru_thanh': d, 'CI95': f'{t}–{c}',
                       'ket_luan': phan_xu(d, t, c)})
S = pd.DataFrame(so)
if len(S):
    print(S.to_string(index=False))
    nhat_ky.ghi_bang('CH2_so_cung_cau', S)
    kl.append('CH2 · CẮT TỈA (cùng cỡ, cùng công thức học; dương = cách có thanh điệu tốt hơn):')
    kl += [f'  [{r.dinh_dang}] vs {TEN_TC[r.doi_thu]}: {r.WER_doi_thu_tru_thanh:+.2f} điểm WER [{r.CI95}] -> {r.ket_luan}'
           for r in S.itertuples()]
else:
    kl.append('CH2 · chưa đủ checkpoint để so (cần ít nhất thanh + một đối thủ đã qua 05).')

# lựa chọn khác nhau ra sao (tầng giữ, kênh trùng)
chon = {}
for tc in TIEU_CHI:
    f = f'{CK}/vislim_{args.ho}_{tc}{args.thay}/vislim.json'
    if os.path.exists(f):
        chon[tc] = json.load(open(f, encoding='utf-8'))
if 'thanh' in chon:
    tr = []
    for tc, t in chon.items():
        k0, k1 = chon['thanh'].get('kenh_ffn_enc_giu'), t.get('kenh_ffn_enc_giu')
        jac = (np.mean([len(set(a) & set(b)) / max(len(set(a) | set(b)), 1) for a, b in zip(k0, k1)])
               if k0 and k1 and len(k0) == len(k1) else None)
        tr.append({'tieu_chi': tc, 'dec_giu': t.get('dec_giu'), 'enc_giu': t.get('enc_giu'),
                   'kenh_trung_voi_thanh_Jaccard': None if jac is None else round(float(jac), 3),
                   'phut_hoc': t.get('phut_huan_luyen')})
    T = pd.DataFrame(tr)
    print(T.to_string(index=False))
    nhat_ky.ghi_bang('CH2_lua_chon', T)
    kl.append('  Lựa chọn: ' + ' · '.join(f"{r.tieu_chi}: dec {r.dec_giu}, kênh trùng {r.kenh_trung_voi_thanh_Jaccard}"
                                          for r in T.itertuples()))

# Hình H8
if len(B):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, cot, ten in zip(axes, ['WER', 'TER', 'gap'], ['WER (%)', 'TER — lỗi thanh (%)', 'Khoảng cách Trung − Bắc']):
        for i, dd in enumerate(B.dinh_dang.unique()):
            g = B[B.dinh_dang == dd].set_index('tieu_chi').reindex(TIEU_CHI)
            ax.bar(np.arange(len(TIEU_CHI)) + (i - 1) * 0.27, g[cot], 0.27, label=dd)
        ax.set_xticks(range(len(TIEU_CHI)), [TEN_TC[t].replace(' (đề xuất)', '\n(đề xuất)').replace(': ', ':\n') for t in TIEU_CHI],
                      fontsize=8)
        ax.set_title(ten)
        ax.grid(axis='y', alpha=.3)
    axes[0].legend()
    fig.suptitle(f'Cùng kích thước ({args.ho}), cùng công thức học — chỉ khác TIÊU CHÍ chọn phần bỏ')
    fig.tight_layout()
    fig.savefig(nhat_ky.duong_dan_hinh('H8_thanh_vs_mu'), dpi=150)

# ═══ 2. CH2b — lượng tử hỗn hợp (09) ═══
f09 = f'{R}/09_luong_tu_hon_hop_thanh/KET_LUAN.txt'
if os.path.exists(f09):
    kl.append('\nCH2b · LƯỢNG TỬ HOÁ HỖN HỢP (từ 09):')
    kl += [l.rstrip() for l in open(f09, encoding='utf-8') if l.startswith('  ')]

# ═══ 3. SP — Pareto & ViSlim v3 ═══
nhat_ky.muc('Pareto MB × WER (định dạng thiết bị, toàn valid)')
F = valid[valid.nhom.isin(['F·nén', 'F·nén hỗn hợp']) & valid.kich_thuoc_MB.notna()].copy()
F = F[F.cau_hinh.str.contains('_tv__')]
F['mo_hinh'] = F.cau_hinh.str.split('__').str[0]
F['dinh_dang'] = F.cau_hinh.str.split('__').str[1]
F['loai'] = np.select([F.mo_hinh.str.contains('_qat-') & F.mo_hinh.str.startswith('ft_'),
                       F.mo_hinh.str.startswith('ft_phowhisper-small'), F.mo_hinh.str.startswith('ft_'),
                       F.mo_hinh.str.contains(r'f\d+_d|_thanh|_ce_|_dolon|_ngaunhien', regex=True),
                       F.mo_hinh.str.startswith('vislim_')],
                      ['chỉ lượng tử + QAT (small)', 'chỉ lượng tử (small)', 'base/tiny fine-tune', 'ViSlim v3 (đợt 4)',
                       'ViSlim đợt 3'], 'khác')
F = F.sort_values('kich_thuoc_MB')
tot, bien = 1e9, []
for idx, w in zip(F.index, F['WER_Tất cả']):
    if w < tot:
        tot = w
        bien.append(idx)
P = F.loc[bien, ['cau_hinh', 'loai', 'kich_thuoc_MB', 'WER_Tất cả', 'TER', 'Trung_tru_Bac']]
print(P.to_string(index=False))
nhat_ky.ghi_bang('pareto', P)
F.to_csv(f'{KQ}/tat_ca_dinh_dang.csv', index=False, encoding='utf-8')

v3 = F[F.loai == 'ViSlim v3 (đợt 4)']
kl.append('\nSẢN PHẨM · ViSlim v3:')
for ns, ten in [(NGAN_SACH_NHO_MB, 'chính'), (NGAN_SACH_TI_HON_MB, 'tí hon')]:
    g = v3[v3.kich_thuoc_MB <= ns].sort_values('WER_Tất cả')
    if not len(g):
        kl.append(f'  ≤ {ns} MB: chưa có')
        continue
    r = g.iloc[0]
    kl.append(f"  bản {ten} ≤ {ns} MB: {r.cau_hinh} · {r.kich_thuoc_MB:.1f} MB · WER {r['WER_Tất cả']:.2f} · TER {r.TER:.2f}"
              f" · gap {r.Trung_tru_Bac:+.2f}")
    if ten == 'chính':
        dat = r['WER_Tất cả'] < VISLIM_CU[1]
        kl.append(f"    so với ViSlim đợt 3 ({VISLIM_CU[1]} @ {VISLIM_CU[2]} MB): nhỏ hơn {VISLIM_CU[2] - r.kich_thuoc_MB:.1f} MB, "
                  f"WER {r['WER_Tất cả'] - VISLIM_CU[1]:+.2f} -> {'ĐẠT mục tiêu nhỏ hơn + tốt hơn' if dat else 'CHƯA đạt'}")
        d0 = diem_cua(VISLIM_CU[0])
        d1 = diem_cua(r.cau_hinh)
        if d0 is not None and d1 is not None:
            d, t, c = danh_gia.so_sanh_cap(d1[0], d0[0])
            kl.append(f'    cùng câu: WER(đợt 3) − WER(v3) = {d:+.2f} [{t}–{c}] -> v3 {phan_xu(d, t, c)}')
    # đối chứng "chỉ lượng tử" gần cỡ nhất (±15 %)
    for loai in ['chỉ lượng tử (small)', 'chỉ lượng tử + QAT (small)', 'base/tiny fine-tune']:
        gg = F[(F.loai == loai) & (F.kich_thuoc_MB.between(r.kich_thuoc_MB * 0.85, r.kich_thuoc_MB * 1.15))]
        if len(gg):
            q = gg.sort_values('WER_Tất cả').iloc[0]
            dq, d1 = diem_cua(q.cau_hinh), diem_cua(r.cau_hinh)
            ss = ''
            if dq is not None and d1 is not None:
                d, t, c = danh_gia.so_sanh_cap(d1[0], dq[0])
                ss = f' · cùng câu {d:+.2f} [{t}–{c}] -> v3 {phan_xu(d, t, c)}'
            kl.append(f"    vs {loai} cùng cỡ: {q.cau_hinh} {q.kich_thuoc_MB:.1f} MB WER {q['WER_Tất cả']:.2f}{ss}")

# Hình H10
fig, ax = plt.subplots(figsize=(10, 6))
mau = {'ViSlim v3 (đợt 4)': 'tab:red', 'ViSlim đợt 3': 'tab:orange', 'chỉ lượng tử (small)': 'tab:blue',
       'chỉ lượng tử + QAT (small)': 'tab:purple', 'base/tiny fine-tune': 'tab:gray', 'khác': 'lightgray'}
for loai, g in F.groupby('loai'):
    ax.scatter(g.kich_thuoc_MB, g['WER_Tất cả'], s=22, alpha=.75, label=loai, color=mau.get(loai, 'k'))
ax.plot(P.kich_thuoc_MB, P['WER_Tất cả'], 'k--', lw=1, label='biên Pareto')
ax.axvline(NGAN_SACH_NHO_MB, color='tab:red', ls=':', lw=1)
ax.axvline(NGAN_SACH_TI_HON_MB, color='tab:red', ls=':', lw=1)
ax.set_xlabel('Dung lượng trên thiết bị (MB)')
ax.set_ylabel('WER valid (%)')
ax.set_ylim(9, 20)
ax.set_xlim(0, 240)
ax.grid(alpha=.3)
ax.legend(fontsize=8)
ax.set_title('Dung lượng × WER — mọi mô hình × mọi định dạng lượng tử')
fig.tight_layout()
fig.savefig(nhat_ky.duong_dan_hinh('H10_pareto_dot4'), dpi=150)

kl.append('\nBiên Pareto (MB tăng dần): ' + ' · '.join(f"{r.kich_thuoc_MB:.0f} MB {r['WER_Tất cả']:.2f} [{r.loai}]"
                                                      for _, r in P.iterrows()))
nhat_ky.ghi_van_ban('KET_LUAN_DOT4', '\n'.join(kl))
nhat_ky.ket_thuc('\n'.join(kl))
