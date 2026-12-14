"""
Bộ đo của đề tài — MỌI cấu hình (gốc, cắt tỉa, lượng tử...) đều đo bằng đúng file này.

  1. Chuẩn hoá văn bản      viết thường, bỏ dấu câu (giống bài báo ViMD, mục 5.4)
  2. Tách thanh điệu        "được" -> ("đươc", "nặng")
  3. Căn chỉnh & đếm lỗi    WER bằng quy hoạch động; BER (lỗi âm nền), TER (lỗi thanh)
  4. Tổng hợp               theo vùng / tỉnh, khoảng tin cậy bootstrap, ma trận nhầm thanh, khoảng cách vùng
  5. Chạy mô hình           trên một split (hoặc tập con), lưu dự đoán, ghi vào bảng kết quả chung
"""
import json
import os
import re
import time
import unicodedata
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd

from .cau_hinh import SR, TEN_VUNG, THU_MUC, VUNG
from .du_lieu import cat_doan, lay_audio, tai_audio, tap_con_can_bang

# ═══════════════════════════════════════════════════════════════════════════
# 1. Chuẩn hoá văn bản
# ═══════════════════════════════════════════════════════════════════════════
_KY_TU_LA = re.compile(r'[^\w\s]|_')


def _tach_tu(cau):
    """Viết thường, bỏ dấu câu, NFC (hai cách gõ 'ế' thành một) -> danh sách từ. CHƯA chuẩn vị trí dấu thanh."""
    if not isinstance(cau, str):
        return []
    return _KY_TU_LA.sub(' ', unicodedata.normalize('NFC', cau).lower()).split()


def chuan_hoa_van_ban(cau):
    """'Chúng tôi, rất MONG muốn!' -> 'chúng tôi rất mong muốn'.

    Cũng đưa dấu thanh về một vị trí thống nhất (kiểu mới: hoà, khoẻ, thuý), vì nhãn ViMD và mô hình dùng lẫn
    hai kiểu bỏ dấu ('hóa'/'hoá', 'ủy'/'uỷ') — cùng một từ, không được tính là lỗi.
    """
    return ' '.join(chuan_dau(t) for t in _tach_tu(cau))


# ═══════════════════════════════════════════════════════════════════════════
# 2. Tách thanh điệu
# ═══════════════════════════════════════════════════════════════════════════
THANH = ['ngang', 'huyền', 'sắc', 'hỏi', 'ngã', 'nặng']
VI_TRI_THANH = {t: i for i, t in enumerate(THANH)}
DAU_THANH = {'\u0300': 'huyền', '\u0301': 'sắc', '\u0309': 'hỏi', '\u0303': 'ngã', '\u0323': 'nặng'}


def tach_thanh(am_tiet):
    """('đươc', 'nặng'). NFD tách chữ thành chữ gốc + dấu rời; chỉ bỏ 5 dấu thanh, giữ mũ/móc/trăng (khác âm)."""
    thanh, giu = 'ngang', []
    for c in unicodedata.normalize('NFD', am_tiet):
        if c in DAU_THANH:
            if thanh == 'ngang':
                thanh = DAU_THANH[c]
        else:
            giu.append(c)
    return unicodedata.normalize('NFC', ''.join(giu)), thanh


_MA_THANH = {v: k for k, v in DAU_THANH.items()}
_NGUYEN_AM = set('aeiouy')
_DAU_PHU = {'̂', '̆', '̛'}   # mũ, trăng, móc — đi liền sau nguyên âm trong NFD
_HAI_NGUYEN_AM_DAU_SAU = {'oa', 'oe', 'uy'}  # kiểu mới: hoà, khoẻ, thuý (kiểu cũ đặt lên chữ trước)


def chuan_dau(tu):
    """Đặt lại dấu thanh đúng một chỗ theo quy tắc kiểu mới: 'hóa' và 'hoá' -> 'hoá', 'ủy' và 'uỷ' -> 'uỷ'.

    Quy tắc: có nguyên âm mang dấu phụ (ă â ê ô ơ ư) -> dấu thanh lên nguyên âm mang dấu phụ cuối cùng;
    không thì (bỏ 'qu'/'gi' đứng đầu) lên nguyên âm cuối nếu có phụ âm cuối, nếu không: oa/oe/uy lên chữ sau,
    ba nguyên âm lên chữ giữa, còn lại lên chữ đầu. Từ không có nguyên âm (số, viết tắt) giữ nguyên.
    """
    goc, thanh = tach_thanh(tu)
    if thanh == 'ngang':
        return goc
    if sum(c in DAU_THANH for c in unicodedata.normalize('NFD', tu)) > 1:   # hai từ dính nhau (lỗi nhãn): để nguyên
        return tu
    nfd = unicodedata.normalize('NFD', goc)
    # vị trí (trong nfd) của từng nguyên âm + có dấu phụ hay không
    na = [(k, k + 1 < len(nfd) and nfd[k + 1] in _DAU_PHU) for k, c in enumerate(nfd) if c in _NGUYEN_AM]
    if nfd[:2] == 'qu' and len(na) > 1 and na[0][0] == 1:        # 'u' của 'qu' không mang dấu
        na = na[1:]
    elif nfd[:2] == 'gi' and len(na) > 1 and na[0][0] == 1 and na[1][0] == 2:   # 'gi' + nguyên âm: 'i' là phụ âm
        na = na[1:]
    if not na:
        return tu
    co_phu = [k for k, p in na if p]
    if co_phu:
        vi_tri = co_phu[-1]
    else:
        cuoi = na[-1][0]
        # phụ âm cuối: còn chữ cái sau nguyên âm cuối (không tính dấu phụ)
        co_phu_am_cuoi = any(c not in _DAU_PHU for c in nfd[cuoi + 1:])
        cum = ''.join(nfd[k] for k, _ in na)
        if co_phu_am_cuoi or (len(cum) == 2 and cum in _HAI_NGUYEN_AM_DAU_SAU):
            vi_tri = cuoi
        elif len(cum) == 3:
            vi_tri = na[1][0]
        else:
            vi_tri = na[0][0]
    k = vi_tri + 1
    while k < len(nfd) and nfd[k] in _DAU_PHU:
        k += 1
    return unicodedata.normalize('NFC', nfd[:k] + _MA_THANH[thanh] + nfd[k:])


# ═══════════════════════════════════════════════════════════════════════════
# 3. Căn chỉnh & đếm lỗi
# ═══════════════════════════════════════════════════════════════════════════
def can_chinh(that, may):
    """Levenshtein bằng quy hoạch động. Trả về [(loai, i, j)], loai ∈ dung | thay | xoa | chen."""
    n, m = len(that), len(may)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i
    for j in range(1, m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        t, h, ht = that[i - 1], d[i], d[i - 1]
        for j in range(1, m + 1):
            h[j] = ht[j - 1] if t == may[j - 1] else 1 + min(ht[j - 1], ht[j], h[j - 1])
    buoc, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and that[i - 1] == may[j - 1] and d[i][j] == d[i - 1][j - 1]:
            buoc.append(('dung', i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + 1:
            buoc.append(('thay', i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            buoc.append(('xoa', i - 1, None)); i -= 1
        else:
            buoc.append(('chen', None, j - 1)); j -= 1
    buoc.reverse()
    return buoc


def dem_loi(that, may):
    dem = Counter(l for l, _, _ in can_chinh(that, may))
    return dem['thay'], dem['xoa'], dem['chen']


def wer_mot_cau(that, may):
    r, h = chuan_hoa_van_ban(that).split(), chuan_hoa_van_ban(may).split()
    return sum(dem_loi(r, h)) / max(len(r), 1)


def cham_mot_cau(that, may):
    """N, S, D, I, loi_am_nen (BER), loi_thanh (TER), loi_kieu_dau (hoà/hòa — chỉ thống kê, KHÔNG tính vào WER), nham_thanh 6×6."""
    r_tho, h_tho = _tach_tu(that), _tach_tu(may)
    r, h = [chuan_dau(t) for t in r_tho], [chuan_dau(t) for t in h_tho]
    S, D, I = dem_loi(r, h)
    r_t, h_t = [tach_thanh(w) for w in r], [tach_thanh(w) for w in h]
    nham = np.zeros((6, 6), dtype=np.int64)
    am_nen = thanh = kieu_dau = 0
    for loai, i, j in can_chinh([a for a, _ in r_t], [a for a, _ in h_t]):
        if loai != 'dung':
            am_nen += 1
            continue
        tt, tm = r_t[i][1], h_t[j][1]
        nham[VI_TRI_THANH[tt], VI_TRI_THANH[tm]] += 1
        if tt != tm:
            thanh += 1
        elif r_tho[i] != h_tho[j]:
            kieu_dau += 1
    return dict(N=len(r), S=S, D=D, I=I, loi_am_nen=am_nen, loi_thanh=thanh, loi_kieu_dau=kieu_dau, nham_thanh=nham)


# ═══════════════════════════════════════════════════════════════════════════
# 4. Tổng hợp
# ═══════════════════════════════════════════════════════════════════════════
def cham_diem(df):
    """df cần cột text, du_doan, region, province_name, filename -> (bảng điểm từng câu, {vùng: ma trận 6×6})."""
    hang, nham = [], {}
    for d in df.itertuples(index=False):
        kq = cham_mot_cau(d.text, d.du_doan)
        M = kq.pop('nham_thanh')
        nham[d.region] = nham.get(d.region, 0) + M
        hang.append({'filename': d.filename, 'region': d.region, 'province_name': d.province_name, **kq})
    nham['Tất cả'] = sum(list(nham.values()))
    return pd.DataFrame(hang), nham


def khoang_tin_cay(loi, n, lan=1000, seed=0):
    """Bootstrap 95% cho tỉ lệ lỗi: bốc lại các câu có hoàn lại `lan` lần."""
    loi, n = np.asarray(loi, dtype=np.int64), np.asarray(n, dtype=np.int64)
    cs = np.random.default_rng(seed).integers(0, len(loi), size=(lan, len(loi)))
    mau = loi[cs].sum(1) / np.maximum(n[cs].sum(1), 1)
    t, c = np.percentile(mau, [2.5, 97.5])
    return float(t), float(c)


def tong_hop(df_diem, theo='region', lan=1000):
    """WER/BER/TER (%) theo nhóm + CI95 của WER. theo='region' -> Tất cả, Bắc, Trung, Nam."""
    if theo == 'region':
        nhom = [('Tất cả', df_diem)] + [(TEN_VUNG[v], df_diem[df_diem.region == v])
                                        for v in VUNG if (df_diem.region == v).any()]
    else:
        nhom = list(df_diem.groupby(theo))
    hang = []
    for ten, g in nhom:
        N = int(g.N.sum())
        loi = (g.S + g.D + g.I).to_numpy()
        t, c = khoang_tin_cay(loi, g.N.to_numpy(), lan)
        d = {'nhom': ten}
        if theo != 'region':
            d['vung'] = TEN_VUNG.get(g.region.iloc[0], g.region.iloc[0])
        d.update(so_cau=len(g), so_tu=N, WER=100 * loi.sum() / N, WER_thap=100 * t, WER_cao=100 * c,
                 BER=100 * g.loi_am_nen.sum() / N, TER=100 * g.loi_thanh.sum() / N,
                 kieu_dau=100 * g.loi_kieu_dau.sum() / N,
                 thay=100 * g.S.sum() / N, xoa=100 * g.D.sum() / N, chen=100 * g.I.sum() / N)
        hang.append(d)
    return pd.DataFrame(hang).round(2)


def khoang_cach_vung(df_diem, a='Central', b='North', lan=1000, seed=0):
    """WER(a) − WER(b) (điểm) + CI95. CI không chứa 0 -> khoảng cách là thật."""
    rng = np.random.default_rng(seed)
    if not ((df_diem.region == a).any() and (df_diem.region == b).any()):
        return float('nan'), float('nan'), float('nan')   # thiếu một vùng (tập con quá nhỏ)

    def boc(v):
        g = df_diem[df_diem.region == v]
        loi, n = (g.S + g.D + g.I).to_numpy(), g.N.to_numpy()
        cs = rng.integers(0, len(g), size=(lan, len(g)))
        return loi[cs].sum(1) / n[cs].sum(1), loi.sum() / n.sum()

    ma, xa = boc(a)
    mb, xb = boc(b)
    t, c = np.percentile(ma - mb, [2.5, 97.5])
    return round(float(100 * (xa - xb)), 2), round(float(100 * t), 2), round(float(100 * c), 2)


def so_sanh_cap(diem_a, diem_b, lan=2000, seed=0):
    """So sánh CÙNG CÂU (paired bootstrap): WER(b) − WER(a) và CI95. Mạnh hơn so hai CI riêng lẻ."""
    m = diem_a.merge(diem_b, on='filename', suffixes=('_a', '_b'))
    la, lb = (m.S_a + m.D_a + m.I_a).to_numpy(), (m.S_b + m.D_b + m.I_b).to_numpy()
    n = m.N_a.to_numpy()
    cs = np.random.default_rng(seed).integers(0, len(m), size=(lan, len(m)))
    mau = (lb[cs].sum(1) - la[cs].sum(1)) / n[cs].sum(1)
    t, c = np.percentile(mau, [2.5, 97.5])
    return round(float(100 * (lb.sum() - la.sum()) / n.sum()), 2), round(float(100 * t), 2), round(float(100 * c), 2)


def cap_nham_nhieu_nhat(df, k=20):
    dem = Counter()
    for that, may in zip(df.text, df.du_doan):
        r, h = chuan_hoa_van_ban(that).split(), chuan_hoa_van_ban(may).split()
        for loai, i, j in can_chinh(r, h):
            if loai == 'thay':
                dem[(r[i], h[j])] += 1
    return pd.DataFrame([(a, b, c) for (a, b), c in dem.most_common(k)], columns=['tu_that', 'may_nghe_thanh', 'so_lan'])


def ve_ma_tran_nham(nham, tieu_de='', duong_dan_png=None):
    """Ma trận nhầm thanh (mỗi hàng = 100 %) cho Tất cả / Bắc / Trung / Nam."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    khoa = [k for k in ['Tất cả'] + VUNG if k in nham]
    fig, o = plt.subplots(2, 2, figsize=(12, 10.5))
    for ax, k in zip(o.flat, khoa):
        M = np.asarray(nham[k], dtype=float)
        tong = M.sum(1, keepdims=True)
        P = np.divide(M, tong, out=np.zeros_like(M), where=tong > 0) * 100
        mau = P.copy()
        np.fill_diagonal(mau, np.nan)
        tran = max(np.nanmax(mau), 1.0)
        ax.imshow(mau, cmap='Reds', vmin=0, vmax=tran)
        ax.set_xticks(range(6), THANH)
        ax.set_yticks(range(6), THANH)
        ax.set_xlabel('Máy nghe thành')
        ax.set_ylabel('Thanh thật')
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f'{P[i, j]:.1f}', ha='center', va='center', fontsize=9,
                        color='white' if (i != j and P[i, j] > 0.6 * tran) else 'black',
                        fontweight='bold' if i == j else 'normal')
        ax.set_title(f'{TEN_VUNG.get(k, k)}  ({int(M.sum()):,} âm tiết)')
    for ax in list(o.flat)[len(khoa):]:
        ax.axis('off')
    fig.suptitle(tieu_de)
    fig.tight_layout()
    if duong_dan_png:
        fig.savefig(duong_dan_png, dpi=150)
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# 5. Chạy mô hình
# ═══════════════════════════════════════════════════════════════════════════
def _thu_muc_du_doan():
    d = f"{THU_MUC['results']}/du_doan"
    os.makedirs(d, exist_ok=True)
    return d


def chay_mo_hinh(model, processor, split, ten_cau_hinh, *, device=None, batch_size=16,
                 so_cau_moi_vung=None, seed=0, ghi_de=False, giai_ma=None, so_luong=None):
    """Nhận dạng cả split (hoặc n câu/vùng), lưu dự đoán -> (df dự đoán, thông tin lần chạy).

    Gọi lại cùng tên cấu hình + cùng tập thì đọc lại kết quả cũ (ghi_de=True để chạy lại).
    giai_ma: hàm (ids tensor) -> list[str] thay cho processor.batch_decode — dùng khi từ vựng đã cắt.
    """
    import torch
    from tqdm import tqdm

    tap = split + (f'__{so_cau_moi_vung}moivung_s{seed}' if so_cau_moi_vung else '')
    goc = f'{_thu_muc_du_doan()}/{ten_cau_hinh}__{tap}'
    if os.path.exists(goc + '.csv') and os.path.exists(goc + '.json') and not ghi_de:
        df = pd.read_csv(goc + '.csv')
        df['text'], df['du_doan'] = df['text'].fillna(''), df['du_doan'].fillna('')
        with open(goc + '.json', encoding='utf-8') as f:
            return df, json.load(f)

    audio, bang = tai_audio(split)
    if so_cau_moi_vung:
        bang = tap_con_can_bang(bang, so_cau_moi_vung, seed)
    bang = bang.reset_index(drop=True)
    if so_luong:
        bang = bang.head(so_luong)

    doan = [(k, d) for k, dong in enumerate(bang.itertuples(index=False)) for d in cat_doan(lay_audio(audio, dong))]
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    kieu_so = next(model.parameters()).dtype
    if getattr(model.generation_config, 'forced_decoder_ids', None) is not None:
        model.generation_config.forced_decoder_ids = None
    model.eval()
    giai_ma = giai_ma or (lambda ids: processor.batch_decode(ids, skip_special_tokens=True))

    ket_qua = [[] for _ in range(len(bang))]
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for dau in tqdm(range(0, len(doan), batch_size), desc=ten_cau_hinh, mininterval=5):
        lo = doan[dau:dau + batch_size]
        x = processor.feature_extractor([d for _, d in lo], sampling_rate=SR, return_tensors='pt').input_features
        with torch.inference_mode():
            ids = model.generate(input_features=x.to(device, kieu_so), language='vi', task='transcribe')
        for (k, _), cau in zip(lo, giai_ma(ids)):
            ket_qua[k].append(cau.strip())
    if device.type == 'cuda':
        torch.cuda.synchronize()
    tg = time.perf_counter() - t0

    bang['du_doan'] = [' '.join(x) for x in ket_qua]
    giay = float(bang.thoi_luong.sum())
    thong_tin = {'cau_hinh': ten_cau_hinh, 'tap': tap, 'so_cau': len(bang), 'so_doan': len(doan),
                 'thiet_bi': torch.cuda.get_device_name(0) if device.type == 'cuda' else f'cpu×{torch.get_num_threads()}',
                 'kieu_so': str(kieu_so).replace('torch.', ''), 'batch_size': batch_size,
                 'thoi_gian_giay': round(tg, 1), 'gio_audio': round(giay / 3600, 2), 'RTF': round(tg / giay, 4),
                 'ngay_chay': datetime.now().strftime('%Y-%m-%d %H:%M')}
    cot = ['filename', 'region', 'province_code', 'province_name', 'speakerID', 'gender', 'thoi_luong', 'text', 'du_doan']
    df = bang[[c for c in cot if c in bang.columns]]
    df.to_csv(goc + '.csv', index=False, encoding='utf-8')
    with open(goc + '.json', 'w', encoding='utf-8') as f:
        json.dump(thong_tin, f, ensure_ascii=False, indent=2)
    print(f'{ten_cau_hinh} · {tap}: {len(bang)} câu, {tg / 60:.1f} phút, RTF {thong_tin["RTF"]}')
    return df, thong_tin


BANG_KET_QUA = f"{THU_MUC['results']}/bang_ket_qua.csv"


def ghi_bang_ket_qua(hang):
    """Ghi/cập nhật một dòng (khoá: cau_hinh + tap) vào bảng kết quả chung của cả đề tài."""
    moi = pd.DataFrame([hang])
    if os.path.exists(BANG_KET_QUA):
        cu = pd.read_csv(BANG_KET_QUA)
        cu = cu[~((cu.cau_hinh == hang['cau_hinh']) & (cu.tap == hang['tap']))]
        moi = pd.concat([cu, moi], ignore_index=True)
    moi.to_csv(BANG_KET_QUA, index=False, encoding='utf-8')
    return moi


def doc_bang_ket_qua():
    return pd.read_csv(BANG_KET_QUA) if os.path.exists(BANG_KET_QUA) else pd.DataFrame()


def danh_gia_day_du(model, processor, split, ten_cau_hinh, *, kich_thuoc_mb=None, so_tham_so=None,
                    nhom='', ghi_chu='', **tuy_chon):
    """Chạy -> chấm -> tổng hợp -> ghi bảng chung. Trả về dict: du_doan, diem, nham_thanh, tong_hop, khoang_cach, thong_tin."""
    df, tt = chay_mo_hinh(model, processor, split, ten_cau_hinh, **tuy_chon)
    diem, nham = cham_diem(df)
    bang = tong_hop(diem)
    kc = khoang_cach_vung(diem)
    tc = bang.set_index('nhom')

    def lay(n, c):
        return float(tc.loc[n, c]) if n in tc.index else float('nan')

    hang = {'cau_hinh': ten_cau_hinh, 'tap': tt['tap'], 'nhom': nhom,
            'kich_thuoc_MB': None if kich_thuoc_mb is None else round(kich_thuoc_mb, 1),
            'tham_so_trieu': None if so_tham_so is None else round(so_tham_so / 1e6, 1)}
    for _, r in bang.iterrows():
        hang[f'WER_{r.nhom}'] = r.WER
        hang[f'CI95_{r.nhom}'] = f'{r.WER_thap:.2f}–{r.WER_cao:.2f}'
    hang.update(BER=lay('Tất cả', 'BER'), TER=lay('Tất cả', 'TER'),
                Trung_tru_Bac=kc[0], CI95_Trung_tru_Bac=f'{kc[1]:.2f}–{kc[2]:.2f}',
                RTF=tt['RTF'], thiet_bi=tt['thiet_bi'], kieu_so=tt['kieu_so'], ngay=tt['ngay_chay'], ghi_chu=ghi_chu)
    ghi_bang_ket_qua(hang)
    print(f'  WER tất cả {lay("Tất cả", "WER"):.2f} · Bắc {lay("Bắc", "WER"):.2f} · Trung {lay("Trung", "WER"):.2f}'
          f' · Nam {lay("Nam", "WER"):.2f} · TER {lay("Tất cả", "TER"):.2f} · gap {kc[0]:+.2f}')
    return dict(du_doan=df, diem=diem, nham_thanh=nham, tong_hop=bang, khoang_cach=kc, thong_tin=tt)


def phan_tram_giu_duoc(wer_moi, wer_goc):
    """% chất lượng giữ lại so với gốc (cách BaldWhisper báo cáo): (100−WER_mới)/(100−WER_gốc)×100."""
    if wer_goc >= 100:
        return float('nan')
    return round(100 * (100 - wer_moi) / (100 - wer_goc), 1)
