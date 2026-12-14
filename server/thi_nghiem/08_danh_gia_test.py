"""
08 · Đánh giá cuối trên tập TEST — mở MỘT LẦN, với cấu hình đã chốt ở valid.

Quy tắc: không chọn cấu hình dựa trên test. Script từ chối chạy nếu thiếu --xac_nhan.
Đo trên GPU (fp32) toàn bộ test cho: gốc small, base, tiny, ViSlim chính (fp32) ; và INT8 của ViSlim trên CPU
với tập con test cân bằng vùng (toàn bộ test trên CPU quá lâu).
"""
from _chung import tham_so, tap_nhanh

import gc
import os

import pandas as pd
import torch

from vislim import danh_gia, du_lieu, luong_tu, mo_hinh, nhat_ky
from vislim.cau_hinh import MO_HINH_CUNG_CO, MO_HINH_GOC, NGUONG_TANG_WER, THU_MUC
from vislim.cat_tia import TuVung

args = tham_so('Đánh giá cuối trên test', vislim=(str, '', 'checkpoint ViSlim chính (mặc định: lấy từ 07)'),
               xac_nhan=(bool, False, 'BẮT BUỘC: xác nhận đây là lần mở test duy nhất'),
               so_cau_cpu=(int, 30, 'số câu mỗi vùng cho INT8 trên CPU'), luong=(int, 8, 'số luồng CPU'))
assert args.xac_nhan or args.nhanh, 'Thiếu --xac_nhan. Test chỉ mở một lần, với cấu hình đã chốt trên valid.'
KQ = nhat_ky.bat_dau('08_danh_gia_test', vars(args))

VISLIM = args.vislim
if not VISLIM:
    f = f"{THU_MUC['results']}/07_so_sanh_tong_hop/KET_LUAN.txt"
    assert os.path.exists(f), 'chưa chạy 07 — hoặc chỉ định --vislim'
    VISLIM = open(f, encoding='utf-8').readline().split(':', 1)[1].strip()
print('ViSlim chính:', VISLIM)

nhat_ky.muc('Gói audio test')
du_lieu.dong_goi_audio('test')
tuy = dict(ghi_de=args.ghi_de, batch_size=args.batch, **tap_nhanh(args))

ket_qua = {}
nhat_ky.muc('GPU fp32 — toàn bộ test')
for ten, ten_hf, ck in [('phowhisper-small_fp32', MO_HINH_GOC, None), ('phowhisper-base_fp32', MO_HINH_CUNG_CO['phowhisper-base'], None),
                        ('phowhisper-tiny_fp32', MO_HINH_CUNG_CO['phowhisper-tiny'], None), (VISLIM, None, VISLIM)]:
    giai_ma = None
    if ck:
        p, m, tt = mo_hinh.tai_mo_hinh_da_luu(ck)
        if 'tu_vung' in tt:
            giai_ma = TuVung.tai(tt['tu_vung']).bo_giai_ma(p)
    else:
        p, m = mo_hinh.tai_mo_hinh(ten_hf)
    print(f'\n{ten}: {mo_hinh.mo_ta(m)}')
    ket_qua[ten] = danh_gia.danh_gia_day_du(m, p, 'test', ten, nhom='TEST', kich_thuoc_mb=mo_hinh.kich_thuoc_mb(m),
                                            so_tham_so=mo_hinh.dem_tham_so(m), giai_ma=giai_ma, **tuy)
    nhat_ky.ghi_bang(f'tong_hop_test__{ten}', ket_qua[ten]['tong_hop'])
    if ck:
        nhat_ky.muc('INT8 trên CPU — tập con test')
        torch.set_num_threads(args.luong)
        m8 = luong_tu.int8_dong(m.cpu())
        mb8 = mo_hinh.kich_thuoc_mb(m8)
        n = 3 if args.nhanh else args.so_cau_cpu
        for hau_to, mx in [('int8', m8), ('fp32', m.cpu().float())]:
            ket_qua[f'{ten}__{hau_to}_cpu'] = danh_gia.danh_gia_day_du(
                mx, p, 'test', f'{ten}__{hau_to}_cpu', nhom='TEST·CPU', kich_thuoc_mb=mo_hinh.kich_thuoc_mb(mx),
                so_tham_so=mo_hinh.dem_tham_so(m), so_cau_moi_vung=n, seed=5, device='cpu', batch_size=4, giai_ma=giai_ma,
                ghi_de=args.ghi_de, ghi_chu=f'{args.luong} luồng')
        danh_gia.ve_ma_tran_nham(ket_qua[ten]['nham_thanh'], f'{ten} · nhầm thanh (TEST)', nhat_ky.duong_dan_hinh(f'H5_test__{ten}'))
    del m
    gc.collect()
    torch.cuda.empty_cache()

nhat_ky.muc('Bảng cuối (TEST)')
bang = danh_gia.doc_bang_ket_qua()
t = bang[bang.tap.str.startswith('test')][['cau_hinh', 'tap', 'kich_thuoc_MB', 'tham_so_trieu', 'WER_Tất cả', 'CI95_Tất cả',
                                          'WER_Bắc', 'WER_Trung', 'WER_Nam', 'BER', 'TER', 'Trung_tru_Bac', 'CI95_Trung_tru_Bac', 'RTF', 'thiet_bi']]
print(t.to_string(index=False))
nhat_ky.ghi_bang('bang_test', t)
g = ket_qua['phowhisper-small_fp32']['tong_hop'].set_index('nhom')
v = ket_qua[VISLIM]['tong_hop'].set_index('nhom')
d, lo, hi = danh_gia.so_sanh_cap(ket_qua['phowhisper-small_fp32']['diem'], ket_qua[VISLIM]['diem'])
danh_gia.ve_ma_tran_nham(ket_qua['phowhisper-small_fp32']['nham_thanh'], 'PhoWhisper-small · nhầm thanh (TEST)', nhat_ky.duong_dan_hinh('H5_test__goc'))
giu = danh_gia.phan_tram_giu_duoc(v.loc['Tất cả', 'WER'], g.loc['Tất cả', 'WER'])
nhat_ky.ket_thuc(
    f'TEST — gốc small: WER {g.loc["Tất cả", "WER"]:.2f} (Bắc {g.loc["Bắc", "WER"]:.2f} · Trung {g.loc["Trung", "WER"]:.2f} · Nam {g.loc["Nam", "WER"]:.2f})\n'
    f'TEST — {VISLIM}: WER {v.loc["Tất cả", "WER"]:.2f} (Bắc {v.loc["Bắc", "WER"]:.2f} · Trung {v.loc["Trung", "WER"]:.2f} · Nam {v.loc["Nam", "WER"]:.2f})\n'
    f'ΔWER cùng câu: {d:+.2f} [{lo:+.2f}, {hi:+.2f}] · giữ {giu} % · '
    f'{"ĐẠT" if d <= NGUONG_TANG_WER else "KHÔNG ĐẠT"} ngưỡng +{NGUONG_TANG_WER}\n'
    f'gap Trung−Bắc: gốc {ket_qua["phowhisper-small_fp32"]["khoang_cach"][0]:+.2f} · ViSlim {ket_qua[VISLIM]["khoang_cach"][0]:+.2f}\n'
    f'INT8 CPU: xem bảng dòng {VISLIM}__int8_cpu')
