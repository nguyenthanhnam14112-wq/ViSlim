"""
Đánh giá cuối trên tập TEST bằng CPU (server không còn GPU) — mở MỘT LẦN, với các cấu hình đã chốt trên valid.

Đo các mốc của báo cáo rồi so CÙNG CÂU (bootstrap ghép cặp), đúng như trên valid:
  - gốc PhoWhisper-small, PhoWhisper-small cùng quy trình không nén
  - bốn tiêu chí cắt một lần (CH2): thanh, ce, dolon, ngaunhien
File 4 bit của app đo riêng bằng app_model/do_wer_app.py (TAP=test), rồi so cặp ở bước --tong_hop.

    python scripts/do_test_cpu.py --xac_nhan --chi goc,ft,thanh,ce,dolon,ngaunhien
    python scripts/do_test_cpu.py --tong_hop --app <du_doan__app_..._test.csv>
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'thi_nghiem'))
from _chung import tham_so  # noqa: E402

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from vislim import danh_gia, mo_hinh, nhat_ky  # noqa: E402
from vislim.cat_tia import TuVung  # noqa: E402
from vislim.cau_hinh import MO_HINH_GOC  # noqa: E402

MO_HINH = {'goc': ('phowhisper-small_fp32', None), 'ft': ('ft_phowhisper-small_thay-medium', 'ft_phowhisper-small_thay-medium'),
           **{tc: (f'phuchoi_e12f50_d4_{tc}', f'phuchoi_e12f50_d4_{tc}') for tc in ['thanh', 'ce', 'dolon', 'ngaunhien']}}
args = tham_so('Đánh giá cuối trên test (CPU)', xac_nhan=(bool, False, 'BẮT BUỘC: test chỉ mở một lần'),
               chi=(str, ','.join(MO_HINH), 'các mô hình cần đo'), luong=(int, 24, 'số luồng CPU'),
               tong_hop=(bool, False, 'chỉ so cặp từ dự đoán đã có'), app=(str, '', 'csv dự đoán của file app trên test'))
assert args.xac_nhan or args.tong_hop, 'Thiếu --xac_nhan. Test chỉ mở một lần, với cấu hình đã chốt trên valid.'
torch.set_num_threads(args.luong)
KQ = nhat_ky.bat_dau('13_test_cpu', vars(args))

if not args.tong_hop:
    for k in args.chi.split(','):
        ten, ck = MO_HINH[k]
        nhat_ky.muc(ten)
        giai_ma = None
        if ck:
            p, m, tt = mo_hinh.tai_mo_hinh_da_luu(ck, device='cpu')
            if 'tu_vung' in tt:
                giai_ma = TuVung.tai(tt['tu_vung']).bo_giai_ma(p)
        else:
            p, m = mo_hinh.tai_mo_hinh(MO_HINH_GOC, dtype=torch.float32)
            m = m.cpu()
        print(mo_hinh.mo_ta(m), flush=True)
        danh_gia.danh_gia_day_du(m, p, 'test', ten, nhom='TEST·CPU', kich_thuoc_mb=mo_hinh.kich_thuoc_mb(m),
                                 so_tham_so=mo_hinh.dem_tham_so(m), device='cpu', batch_size=8, giai_ma=giai_ma,
                                 ghi_chu=f'test, CPU {args.luong} luồng')
        del m

# So cặp trên cùng câu test
diem = {}
for k, (ten, _) in MO_HINH.items():
    f = f'{danh_gia._thu_muc_du_doan()}/{ten}__test.csv'
    if os.path.exists(f):
        diem[k] = danh_gia.cham_diem(pd.read_csv(f).fillna({'text': '', 'du_doan': ''}))[0]
if args.app:
    diem['app'] = danh_gia.cham_diem(pd.read_csv(args.app).fillna({'text': '', 'du_doan': ''}))[0]
dong = []
for k, d in diem.items():
    th = danh_gia.tong_hop(d).set_index('nhom')
    kc = danh_gia.khoang_cach_vung(d)
    dong.append(f"{k:10s} WER {th.loc['Tất cả', 'WER']:.2f} [{th.loc['Tất cả', 'WER_thap']}; {th.loc['Tất cả', 'WER_cao']}]"
                f" · Bắc {th.loc['Bắc', 'WER']:.2f} · Trung {th.loc['Trung', 'WER']:.2f} · Nam {th.loc['Nam', 'WER']:.2f}"
                f" · TER {th.loc['Tất cả', 'TER']:.2f} · gap {kc[0]:+.2f}")
for a, b in [('app', 'goc'), ('app', 'ft'), ('thanh', 'dolon'), ('thanh', 'ngaunhien'), ('thanh', 'ce')]:
    if a in diem and b in diem:
        d, lo, hi = danh_gia.so_sanh_cap(diem[a], diem[b])
        dong.append(f'WER({b}) − WER({a}) cùng câu = {d:+.2f} [{lo:+.2f}; {hi:+.2f}]')
nhat_ky.ket_thuc('TEST\n' + '\n'.join(dong))
