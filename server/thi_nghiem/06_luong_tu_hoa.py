"""
06 · Lượng tử hoá CHỈ TRỌNG SỐ theo định dạng thiết bị (GGML / ONNX) — đo trên toàn bộ valid bằng mô phỏng trên GPU.

Vì sao không đo INT8 động của PyTorch trên CPU như trước: cách đó nén cả KÍCH HOẠT (lúc chạy) nên mất 2–10 điểm WER,
trong khi định dạng thật trên điện thoại (whisper.cpp Q8_0/Q5_1/Q4_K, ONNX Runtime int8 per-channel / MatMulNBits 4 bit)
chỉ nén trọng số và giữ kích hoạt fp16 -> gần như không mất. Mô phỏng "nén rồi giải nén" trọng số trên GPU cho đúng
WER của file thật (chỉ khác làm tròn fp16) và quét được cả valid (1900 câu) trong vài phút mỗi cấu hình.

Với mỗi mô hình (gốc, base, tiny — bản _tv nếu có — và mọi vislim_*_tv) và mỗi định dạng:
    q8_0 · q5_1 · q4_k · q4_0                 cùng một định dạng cho cả mô hình
    enc4k_dec8  = encoder Q4_K, decoder+embed Q8_0     (decoder nhạy hơn encoder -> giữ 8 bit)
    enc4k_dec5  = encoder Q4_K, decoder Q5_1, embed Q8_0
Kết quả: bảng kích thước ước tính × WER (toàn valid) -> đường Pareto, cấu hình tốt nhất trong ngân sách 120 MB và 60 MB.
--doi_chung_cpu: chạy thêm INT8 động PyTorch trên CPU (cách cũ) trên tập con để có số đối chứng cho báo cáo.
"""
from _chung import tham_so, tap_nhanh

import gc
import os

import pandas as pd
import torch

from vislim import danh_gia, luong_tu, mo_hinh, nhat_ky
from vislim.cau_hinh import MO_HINH_CUNG_CO, MO_HINH_GOC, NGAN_SACH_MB, THU_MUC
from vislim.cat_tia import TuVung

HON_HOP = {
    'enc4k_dec8': {'encoder': 'q4_k', 'decoder': 'q8_0', 'embed': 'q8_0'},
    'enc4k_dec5': {'encoder': 'q4_k', 'decoder': 'q5_1', 'embed': 'q8_0'},
    'enc4_dec5':  {'encoder': 'q4_0', 'decoder': 'q5_1', 'embed': 'q8_0'},
    # đợt 4: cùng một mức cho mọi tầng, chừa embed (rất nhỏ sau khi cắt từ vựng) ở Q8_0 — đúng định dạng QAT đã học
    'q4k_emb8':   {'encoder': 'q4_k', 'decoder': 'q4_k', 'embed': 'q8_0'},
    'q3k_emb8':   {'encoder': 'q3_k', 'decoder': 'q3_k', 'embed': 'q8_0'},
    'enc3k_dec4k': {'encoder': 'q3_k', 'decoder': 'q4_k', 'embed': 'q8_0'},
}
NGAN_SACH_PHU_MB = 60

args = tham_so('Lượng tử hoá chỉ trọng số (mô phỏng định dạng thiết bị)',
               dinh_dang=(str, 'q8_0,q5_1,q4_k,q4_0,enc4k_dec8,enc4k_dec5', 'các định dạng (phẩy)'),
               checkpoint=(str, '', 'chỉ các checkpoint này (phẩy); trống = gốc/base/tiny(_tv) + mọi vislim_*_tv'),
               doi_chung_cpu=(bool, False, 'đo thêm INT8 động PyTorch trên CPU (cách cũ, nén cả kích hoạt) làm đối chứng'),
               so_cau_cpu=(int, 15, 'số câu mỗi vùng cho đối chứng CPU'),
               luong=(int, 8, 'số luồng CPU cho đối chứng'))
KQ = nhat_ky.bat_dau('06_luong_tu_hoa', vars(args))
dinh_dang = [d.strip() for d in args.dinh_dang.split(',') if d.strip()]
if args.nhanh:
    dinh_dang = dinh_dang[:2]
kieu = torch.float16 if torch.cuda.is_available() else torch.float32
CK = THU_MUC['checkpoints']


def co_ck(ten):
    return os.path.exists(f'{CK}/{ten}/model.safetensors')


# ── danh sách mô hình: (tên cấu hình, checkpoint hoặc None, tên HF) ──────────
ds = []
if args.checkpoint:
    ds = [(c.strip(), c.strip(), None) for c in args.checkpoint.split(',') if c.strip()]
else:
    for ten, hf in [('phowhisper-small_fp32', MO_HINH_GOC)] + [(f'phowhisper-{k[len("phowhisper-"):]}_fp32', v) for k, v in MO_HINH_CUNG_CO.items()]:
        ds.append((ten + '_tv', ten + '_tv', None) if co_ck(ten + '_tv') else (ten, None, hf))
    ds += [(d, d, None) for d in sorted(os.listdir(CK)) if d.startswith(('vislim_', 'ft_', 'nano-')) and d.endswith('_tv') and co_ck(d)]
if args.nhanh:
    ds = ds[:1] + ds[-1:]
print('mô hình:', [d[0] for d in ds], '· định dạng:', dinh_dang)


def tai(ten, ck, hf):
    giai_ma = None
    if ck:
        p, m, tt = mo_hinh.tai_mo_hinh_da_luu(ck, dtype=kieu)
        if 'tu_vung' in tt:
            giai_ma = TuVung.tai(tt['tu_vung']).bo_giai_ma(p)
    else:
        p, m = mo_hinh.tai_mo_hinh(hf, dtype=kieu)
    return p, m, giai_ma


hang = []
for ten, ck, hf in ds:
    nhat_ky.muc(ten)
    p, m, giai_ma = tai(ten, ck, hf)
    so_ts = mo_hinh.dem_tham_so(m)
    # mốc f16 (nếu bảng chung đã có kết quả fp16/fp32 toàn valid thì đọc lại — cùng câu, cùng cách chấm)
    kq0 = danh_gia.danh_gia_day_du(m, p, 'valid', f'{ten}__f16', nhom='F·nén', kich_thuoc_mb=luong_tu.kich_thuoc_uoc_tinh(m, 'f16'),
                                   so_tham_so=so_ts, giai_ma=giai_ma, batch_size=args.batch, ghi_de=args.ghi_de,
                                   ghi_chu='mốc f16 cho 06', **tap_nhanh(args))
    diem0 = kq0['diem']
    w0 = kq0['tong_hop'].set_index('nhom').loc['Tất cả', 'WER']
    hang.append({'mo_hinh': ten, 'dinh_dang': 'f16', 'MB': round(luong_tu.kich_thuoc_uoc_tinh(m, 'f16'), 1), 'WER': w0,
                 'dWER_vs_f16': 0.0, 'CI95_dWER': '0–0', 'TER': kq0['tong_hop'].set_index('nhom').loc['Tất cả', 'TER'],
                 'gap': kq0['khoang_cach'][0], 'tham_so_trieu': round(so_ts / 1e6, 1)})
    for dd in dinh_dang:
        ch = HON_HOP.get(dd, dd)
        mq, mb = luong_tu.gia_lap(m, ch)
        kq = danh_gia.danh_gia_day_du(mq, p, 'valid', f'{ten}__{dd}', nhom='F·nén', kich_thuoc_mb=mb, so_tham_so=so_ts,
                                      giai_ma=giai_ma, batch_size=args.batch, ghi_de=args.ghi_de,
                                      ghi_chu=f'chỉ trọng số {ch}', **tap_nhanh(args))
        d, t, c = danh_gia.so_sanh_cap(diem0, kq['diem'])
        tc = kq['tong_hop'].set_index('nhom')
        hang.append({'mo_hinh': ten, 'dinh_dang': dd, 'MB': round(mb, 1), 'WER': tc.loc['Tất cả', 'WER'], 'dWER_vs_f16': d,
                     'CI95_dWER': f'{t}–{c}', 'TER': tc.loc['Tất cả', 'TER'], 'gap': kq['khoang_cach'][0],
                     'tham_so_trieu': round(so_ts / 1e6, 1)})
        print(f"  {dd:12s} {mb:7.1f} MB · WER {tc.loc['Tất cả', 'WER']:6.2f} (Δ{d:+.2f} [{t:+.2f}, {c:+.2f}]) · TER {tc.loc['Tất cả', 'TER']:.2f}")
        del mq
        torch.cuda.empty_cache()
    del m
    gc.collect()
    torch.cuda.empty_cache()

bang = pd.DataFrame(hang)
bang['trong_ngan_sach'] = bang.MB <= NGAN_SACH_MB
bang['trong_60MB'] = bang.MB <= NGAN_SACH_PHU_MB
print('\n' + bang.to_string(index=False))
# GỘP với bảng cũ (chạy riêng vài checkpoint không được làm mất kết quả các mô hình khác)
f_cu = f"{THU_MUC['results']}/06_luong_tu_hoa/tong_ket_luong_tu.csv"
if os.path.exists(f_cu) and not args.nhanh:
    cu = pd.read_csv(f_cu)
    if 'dinh_dang' in cu.columns:
        khoa = set(zip(bang.mo_hinh, bang.dinh_dang))
        cu = cu[[(a, b) not in khoa for a, b in zip(cu.mo_hinh, cu.dinh_dang)]]
        bang = pd.concat([cu, bang], ignore_index=True)
nhat_ky.ghi_bang('tong_ket_luong_tu', bang)

# ── Đối chứng: INT8 động PyTorch trên CPU (nén cả kích hoạt) ─────────────────
if args.doi_chung_cpu:
    nhat_ky.muc(f'Đối chứng: INT8 động PyTorch trên CPU ({args.luong} luồng, {args.so_cau_cpu} câu/vùng)')
    torch.set_num_threads(args.luong)
    dc = []
    for ten, ck, hf in ds[:1] + [d for d in ds if d[0].startswith('vislim_')][:2]:
        p, m, giai_ma = tai(ten, ck, hf)
        m = m.float().cpu()
        for hau_to, mx in [('fp32_cpu', m), ('int8_dong', luong_tu.int8_dong(m))]:
            kq = danh_gia.danh_gia_day_du(mx, p, 'valid', f'{ten}__{hau_to}', nhom='F·CPU', kich_thuoc_mb=mo_hinh.kich_thuoc_mb(mx),
                                          so_tham_so=mo_hinh.dem_tham_so(m), so_cau_moi_vung=3 if args.nhanh else args.so_cau_cpu,
                                          seed=3, device='cpu', batch_size=4, giai_ma=giai_ma, ghi_de=args.ghi_de,
                                          ghi_chu=f'{args.luong} luồng · nén cả kích hoạt')
            dc.append({'mo_hinh': ten, 'bien_the': hau_to, 'MB': round(mo_hinh.kich_thuoc_mb(mx), 1),
                       'WER': kq['tong_hop'].set_index('nhom').loc['Tất cả', 'WER'], 'RTF_cpu': kq['thong_tin']['RTF']})
        del m
        gc.collect()
    dc = pd.DataFrame(dc)
    print('\n' + dc.to_string(index=False))
    nhat_ky.ghi_bang('doi_chung_pytorch_int8_cpu', dc)

# ── Kết luận ──────────────────────────────────────────────────────────────────
dong = []
for ten in bang.mo_hinh.unique():
    g = bang[(bang.mo_hinh == ten) & (bang.dinh_dang != 'f16')]
    ok = g[g.dWER_vs_f16 <= 1.0].sort_values('MB')
    dong.append(f'  {ten}: ' + (f"nhỏ nhất mà mất ≤ 1 điểm = {ok.iloc[0].dinh_dang} ({ok.iloc[0].MB:.0f} MB, Δ{ok.iloc[0].dWER_vs_f16:+.2f})"
                                if len(ok) else 'mọi định dạng đều mất > 1 điểm'))
vs = bang[bang.mo_hinh.str.startswith('vislim_')]
tot_120 = vs[vs.trong_ngan_sach].sort_values('WER').head(3)
tot_60 = vs[vs.trong_60MB].sort_values('WER').head(3)
nhat_ky.ket_thuc('Định dạng nhỏ nhất còn "gần như không mất" (ΔWER ≤ 1 so với f16, toàn valid):\n' + '\n'.join(dong)
                 + f'\n\nViSlim trong ngân sách {NGAN_SACH_MB} MB, WER thấp nhất:\n'
                 + (tot_120[['mo_hinh', 'dinh_dang', 'MB', 'WER', 'dWER_vs_f16', 'gap']].to_string(index=False) if len(tot_120) else '  (chưa có)')
                 + f'\n\nViSlim trong mốc phụ {NGAN_SACH_PHU_MB} MB, WER thấp nhất:\n'
                 + (tot_60[['mo_hinh', 'dinh_dang', 'MB', 'WER', 'dWER_vs_f16', 'gap']].to_string(index=False) if len(tot_60) else '  (chưa có)'))
