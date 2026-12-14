"""
09 · Lượng tử hoá HỖN HỢP có nhận biết thanh điệu — mỗi tầng một số bit, phân theo độ nhạy, trong cùng ngân sách MB.

Câu hỏi: với CÙNG dung lượng file, chia bit theo độ nhạy thanh điệu có tốt hơn (a) chia đều, (b) chia theo tiêu chí
MÙ (sai số lượng tử của trọng số — không nhìn chức năng; hoặc ngẫu nhiên) không?

Cách làm (không cần huấn luyện):
  1. Đơn vị = mỗi tầng encoder, mỗi tầng decoder, embed. Mức bit: q8_0 > q5_1 > q4_k > q3_k.
     (q2_k bị loại sau lần chạy thử 2026-10-06: TF chỉ thấy ΔCE ~0,006 nhưng sinh câu thì sập — giới hạn của thước đo TF.)
  2. Độ nhạy của (đơn vị u, mức b) = thay đổi hàm mục tiêu L khi CHỈ nén u ở mức b (còn lại f16), đo bằng teacher forcing
     trên tập con TRAIN (vislim/do_nhay_tf.py). Tiêu chí:
        thanh      L = CE/CE0 + λ_T·TCE/TCE0 + λ_G·CE_Trung/CE_Trung0      (đề xuất)
        ce         L = CE/CE0                                              (bỏ phần thanh)
        mse        sai số tương đối ||W − Q(W)||² / ||W||²                 (MÙ, chỉ nhìn trọng số — kiểu HAWQ không dữ liệu)
        ngaunhien  mỗi đơn vị một hệ số ngẫu nhiên                         (MÙ, mốc sàn)
  3. Tham lam: bắt đầu mọi đơn vị ở q8_0, mỗi bước hạ một bậc cho đơn vị có (tăng độ nhạy / MB tiết kiệm) nhỏ nhất,
     tới khi ≤ ngân sách. Ngân sách mặc định = cỡ nén ĐỀU q4_k (để so cùng cỡ) + 3 điểm giữa q4_k và q3_k.
  4. Đo WER toàn bộ valid (sinh câu thật), so cùng câu (paired bootstrap) với chia đều và giữa các tiêu chí.
"""
from _chung import tham_so, tap_nhanh

import gc
import json
import os

import numpy as np
import pandas as pd
import torch

from vislim import danh_gia, do_nhay_tf, luong_tu, mo_hinh, nhat_ky
from vislim.cat_tia import TuVung
from vislim.cau_hinh import THU_MUC

args = tham_so('Lượng tử hoá hỗn hợp có nhận biết thanh điệu',
               checkpoint=(str, 'vislim_e12_d3_dan_thay-medium_tv,ft_phowhisper-small_thay-medium_tv', 'các checkpoint (phẩy)'),
               muc=(str, 'q8_0,q5_1,q4_k,q3_k', 'các mức bit, từ cao xuống thấp (q2_k bị loại sau chạy thử: làm sập khi sinh câu mà TF không bắt được)'),
               tieu_chi=(str, 'thanh,ce,mse,ngaunhien', 'các tiêu chí phân bit'),
               ngan_sach=(str, '', 'ngân sách MB (phẩy); trống = cỡ đều q4_k, q3_k và điểm giữa'),
               so_cau_do=(int, 60, 'số câu/vùng của tập đo teacher forcing (train)'))
KQ = nhat_ky.bat_dau('09_luong_tu_hon_hop_thanh', vars(args))
MUC = [m.strip() for m in args.muc.split(',')]
TIEU_CHI = [t.strip() for t in args.tieu_chi.split(',')]
kieu = torch.float16 if torch.cuda.is_available() else torch.float32


def kich_thuoc_don_vi(model):
    """{đơn vị: số trọng số} của các ma trận được nén."""
    d = {}
    for ten, p, phan in luong_tu._cac_ma_tran(model):
        u = luong_tu.don_vi(ten)
        d[u] = d.get(u, 0) + p.numel()
    return d


@torch.no_grad()
def sai_so_tuong_doi(model, u, muc):
    tu = mau = 0.0
    bit, khoi, bdx, _ = luong_tu.DINH_DANG[muc]
    for ten, p, phan in luong_tu._cac_ma_tran(model):
        if luong_tu.don_vi(ten) != u:
            continue
        W = p.data.float()
        tu += float(((W - luong_tu._nen_giai_nen(W, bit, khoi, bdx)) ** 2).sum())
        mau += float((W ** 2).sum())
    return tu / max(mau, 1e-12)


def phan_bit(do_nhay, so_tw, ngan_sach_mb, model):
    """Tham lam. do_nhay[(u, muc)] -> điểm (càng lớn càng hại). Trả về dict cấu hình {u: muc}."""
    cfg = {u: MUC[0] for u in so_tw}
    while luong_tu.kich_thuoc_uoc_tinh(model, cfg) > ngan_sach_mb:
        tot, chon = None, None
        for u in so_tw:
            i = MUC.index(cfg[u])
            if i + 1 >= len(MUC):
                continue
            a, b = MUC[i], MUC[i + 1]
            tiet_kiem = so_tw[u] * (luong_tu.DINH_DANG[a][3] - luong_tu.DINH_DANG[b][3]) / 8 / 1e6
            gia = (do_nhay[(u, b)] - do_nhay[(u, a)]) / max(tiet_kiem, 1e-9)
            if tot is None or gia < tot:
                tot, chon = gia, (u, b)
        if chon is None:
            break
        cfg[chon[0]] = chon[1]
    return cfg


def diem_du_doan(ten_cau_hinh):
    f = f"{THU_MUC['results']}/du_doan/{ten_cau_hinh}__valid.csv"
    if not os.path.exists(f):
        return None
    df = pd.read_csv(f)
    df['text'], df['du_doan'] = df['text'].fillna(''), df['du_doan'].fillna('')
    return danh_gia.cham_diem(df)[0]


hang = []
for ck in [c.strip() for c in args.checkpoint.split(',') if c.strip()]:
    if not os.path.exists(f"{THU_MUC['checkpoints']}/{ck}/model.safetensors"):
        print(f'bỏ qua {ck}: chưa có checkpoint')
        continue
    nhat_ky.muc(f'{ck}')
    p, m, tt = mo_hinh.tai_mo_hinh_da_luu(ck, dtype=kieu)
    tv = TuVung.tai(tt['tu_vung']) if 'tu_vung' in tt else None
    giai_ma = tv.bo_giai_ma(p) if tv else None
    nhom = do_nhay_tf.nhom_thanh(p, m.config.vocab_size, tv)
    lo = do_nhay_tf.tap_do(p, 3 if args.nhanh else args.so_cau_do, seed=7, split='valid' if args.nhanh else 'train',
                           batch=8, tu_vung=tv)
    so_tw = kich_thuoc_don_vi(m)
    print(f'  {len(so_tw)} đơn vị · {sum(so_tw.values()) / 1e6:.1f} M trọng số được nén · {len(nhom[1])} nhóm thanh')

    # ── 1. độ nhạy từng (đơn vị, mức) ──
    moc = do_nhay_tf.do_tf(m, lo, nhom)
    print(f"  mốc f16 (TF): CE {moc['CE']:.4f} · TCE {moc['TCE']:.4f} · CE_Trung {moc['CE_Trung']:.4f}")
    tho = {}
    for u in so_tw:
        for muc in MUC:
            mq, _ = luong_tu.gia_lap(m, {u: muc})
            tho[(u, muc)] = do_nhay_tf.do_tf(mq, lo, nhom)
            del mq
        print(f"  {u:12s} " + ' · '.join(f"{muc} ΔCE {tho[(u, muc)]['CE'] - moc['CE']:+.4f} ΔTCE {tho[(u, muc)]['TCE'] - moc['TCE']:+.4f}"
                                        for muc in MUC[2:]), flush=True)
    rng = np.random.default_rng(0)
    he_so = {u: float(rng.random()) for u in so_tw}
    do_nhay = {}
    for tc in TIEU_CHI:
        d = {}
        for u in so_tw:
            for i, muc in enumerate(MUC):
                if tc in ('thanh', 'ce'):
                    d[(u, muc)] = do_nhay_tf.gia_tri_L(tho[(u, muc)], moc, tc) - do_nhay_tf.gia_tri_L(moc, moc, tc)
                elif tc == 'mse':
                    d[(u, muc)] = sai_so_tuong_doi(m, u, muc)
                else:   # ngaunhien: tăng theo bậc, hệ số ngẫu nhiên mỗi đơn vị
                    d[(u, muc)] = he_so[u] * i
        do_nhay[tc] = d
    nhat_ky.ghi_json(f'do_nhay__{ck}', {f'{u}|{muc}': {k: round(v - moc[k], 6) for k, v in tho[(u, muc)].items()}
                                        for (u, muc) in tho})

    # ── 2. ngân sách ──
    if args.ngan_sach:
        ns = [float(x) for x in args.ngan_sach.split(',')]
    else:
        # cỡ q4 đều + ba điểm giữa q4 và q3 (đúng bằng cỡ q3 đều thì mọi tiêu chí buộc ra toàn q3 — vô nghĩa, đã bỏ)
        a, b = luong_tu.kich_thuoc_uoc_tinh(m, 'q4_k'), luong_tu.kich_thuoc_uoc_tinh(m, 'q3_k')
        ns = [round(a - t * (a - b), 1) for t in (0.0, 0.25, 0.5, 0.75)]
    print('  ngân sách MB:', ns)

    # ── 3. mốc đều (cùng tên với 06 -> dùng lại dự đoán nếu đã có) ──
    deu = {}
    for muc in ('q4_k', 'q3_k'):
        mq, mb = luong_tu.gia_lap(m, muc)
        kq = danh_gia.danh_gia_day_du(mq, p, 'valid', f'{ck}__{muc}', nhom='F·nén', kich_thuoc_mb=mb,
                                      so_tham_so=mo_hinh.dem_tham_so(m), giai_ma=giai_ma, batch_size=args.batch,
                                      ghi_de=args.ghi_de, ghi_chu=f'chỉ trọng số {muc}', **tap_nhanh(args))
        deu[round(mb, 1)] = (muc, kq['diem'], kq['tong_hop'].set_index('nhom').loc['Tất cả', 'WER'])
        hang.append({'checkpoint': ck, 'ngan_sach_MB': round(mb, 1), 'tieu_chi': f'đều {muc}', 'MB': round(mb, 1),
                     'WER': kq['tong_hop'].set_index('nhom').loc['Tất cả', 'WER'],
                     'TER': kq['tong_hop'].set_index('nhom').loc['Tất cả', 'TER'], 'gap': kq['khoang_cach'][0],
                     'bit': muc})
        del mq
        torch.cuda.empty_cache()

    # ── 4. phân bit theo từng tiêu chí ──
    for B in ns:
        diem_tc = {}
        for tc in TIEU_CHI:
            cfg = phan_bit(do_nhay[tc], so_tw, B, m)
            mq, mb = luong_tu.gia_lap(m, cfg)
            ten = f'{ck}__mp-{tc}-{B:g}'
            kq = danh_gia.danh_gia_day_du(mq, p, 'valid', ten, nhom='F·nén hỗn hợp', kich_thuoc_mb=mb,
                                          so_tham_so=mo_hinh.dem_tham_so(m), giai_ma=giai_ma, batch_size=args.batch,
                                          ghi_de=args.ghi_de, ghi_chu=f'hỗn hợp {tc}: ' + json.dumps(cfg), **tap_nhanh(args))
            th = kq['tong_hop'].set_index('nhom')
            diem_tc[tc] = kq['diem']
            dem = pd.Series(cfg).value_counts().to_dict()
            hang.append({'checkpoint': ck, 'ngan_sach_MB': B, 'tieu_chi': tc, 'MB': round(mb, 1), 'WER': th.loc['Tất cả', 'WER'],
                         'TER': th.loc['Tất cả', 'TER'], 'gap': kq['khoang_cach'][0],
                         'bit': ' '.join(f'{k}×{v}' for k, v in dem.items()), 'cau_hinh': json.dumps(cfg)})
            print(f"  B={B:g} {tc:10s} {mb:6.1f} MB · WER {th.loc['Tất cả', 'WER']:.2f} · TER {th.loc['Tất cả', 'TER']:.2f} · {hang[-1]['bit']}",
                  flush=True)
            del mq
            torch.cuda.empty_cache()
        # so cùng câu: đề xuất vs từng tiêu chí khác, và vs nén đều cùng cỡ (nếu có)
        if 'thanh' in diem_tc:
            for tc, dd in diem_tc.items():
                if tc == 'thanh':
                    continue
                d, t, c = danh_gia.so_sanh_cap(diem_tc['thanh'], dd)
                hang.append({'checkpoint': ck, 'ngan_sach_MB': B, 'tieu_chi': f'Δ {tc} − thanh', 'WER': d, 'CI95': f'{t}–{c}'})
            gan = [k for k in deu if abs(k - B) <= 0.5]
            if gan:
                d, t, c = danh_gia.so_sanh_cap(diem_tc['thanh'], deu[gan[0]][1])
                hang.append({'checkpoint': ck, 'ngan_sach_MB': B, 'tieu_chi': f'Δ đều {deu[gan[0]][0]} − thanh', 'WER': d,
                             'CI95': f'{t}–{c}'})
    del m
    gc.collect()
    torch.cuda.empty_cache()

bang = pd.DataFrame(hang)
print('\n' + bang.drop(columns=[c for c in ['cau_hinh'] if c in bang.columns]).to_string(index=False))
nhat_ky.ghi_bang('tong_ket_hon_hop', bang)

# Hình H9: WER × MB theo tiêu chí
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, max(1, bang.checkpoint.nunique()), figsize=(7 * max(1, bang.checkpoint.nunique()), 5), squeeze=False)
for ax, (ck, g) in zip(axes[0], bang[bang.MB.notna()].groupby('checkpoint')):
    for tc, gg in g.groupby('tieu_chi'):
        ax.plot(gg.MB, gg.WER, 'o-' if not tc.startswith('đều') else 's', label=tc, ms=7)
    ax.set_title(ck)
    ax.set_xlabel('MB (định dạng thiết bị)')
    ax.set_ylabel('WER valid (%)')
    ax.legend()
    ax.grid(alpha=.3)
fig.tight_layout()
fig.savefig(nhat_ky.duong_dan_hinh('H9_luong_tu_hon_hop'), dpi=150)

kl = []
for (ck, B), g in bang[bang.tieu_chi.str.startswith('Δ')].groupby(['checkpoint', 'ngan_sach_MB']):
    for r in g.itertuples():
        t, c = (float(x) for x in r.CI95.replace('–', ' ').split()) if isinstance(r.CI95, str) else (np.nan, np.nan)
        ket = 'THẮNG (có ý nghĩa)' if t > 0 else ('THUA (có ý nghĩa)' if c < 0 else 'chưa phân thắng thua')
        kl.append(f'  {ck} @ {B:g} MB · {r.tieu_chi}: {r.WER:+.2f} [{r.CI95}] -> thanh {ket}')
nhat_ky.ket_thuc('Lượng tử hoá hỗn hợp — WER(đối thủ) − WER(thanh), cùng câu; dương = thanh tốt hơn:\n' + '\n'.join(kl))
