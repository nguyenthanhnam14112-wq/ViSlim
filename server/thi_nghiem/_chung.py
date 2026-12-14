"""Dùng chung cho mọi script thí nghiệm: thêm gốc dự án vào sys.path, tham số dòng lệnh, hàm đo nhanh."""
import argparse
import os
import sys

_GOC_DU_AN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _GOC_DU_AN not in sys.path:
    sys.path.insert(0, _GOC_DU_AN)

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')   # giảm phân mảnh bộ nhớ GPU

import matplotlib  # noqa: E402
matplotlib.use('Agg')


def tham_so(mo_ta, **them):
    """argparse chung. them: {'ten': (kieu, mac_dinh, giai_thich)}."""
    p = argparse.ArgumentParser(description=mo_ta)
    p.add_argument('--ghi_de', action='store_true', help='chạy lại dù đã có kết quả')
    p.add_argument('--nhanh', action='store_true', help='chạy thử rất ít dữ liệu để bắt lỗi (không dùng để báo cáo)')
    p.add_argument('--batch', type=int, default=24, help='batch size khi nhận dạng trên GPU')
    for ten, (kieu, mac_dinh, giai_thich) in them.items():
        if kieu is bool:
            p.add_argument(f'--{ten}', action='store_true', help=giai_thich)
        else:
            p.add_argument(f'--{ten}', type=kieu, default=mac_dinh, help=giai_thich)
    return p.parse_args()


def tap_nhanh(args):
    """--nhanh: đo trên 10 câu/vùng (cân bằng, cố định) thay vì cả split. Tên tập khi đó = <split>__10moivung_s1,
    KHÁC tên tập thật nên kết quả chạy thử không bị lần chạy thật đọc nhầm."""
    return {'so_cau_moi_vung': 10, 'seed': 1} if args.nhanh else {}


def ten_tap(args, split='valid'):
    return f'{split}__10moivung_s1' if args.nhanh else split


def wer_nhanh(model, processor, so_cau_moi_vung=40, seed=1, giai_ma=None, ten='nhanh', device=None, batch=24):
    """WER (%) trên tập con cân bằng vùng của valid — để so sánh nhanh nhiều cấu hình. Không lưu bảng chung."""
    from vislim import danh_gia
    df, _ = danh_gia.chay_mo_hinh(model, processor, 'valid', ten, so_cau_moi_vung=so_cau_moi_vung, seed=seed,
                                  ghi_de=True, giai_ma=giai_ma, device=device, batch_size=batch)
    diem, _ = danh_gia.cham_diem(df)
    tc = danh_gia.tong_hop(diem, lan=200).set_index('nhom')
    return {'WER': tc.loc['Tất cả', 'WER'], 'TER': tc.loc['Tất cả', 'TER'], 'BER': tc.loc['Tất cả', 'BER'],
            'Bắc': tc.loc['Bắc', 'WER'], 'Trung': tc.loc['Trung', 'WER'], 'Nam': tc.loc['Nam', 'WER'],
            'gap': round(tc.loc['Trung', 'WER'] - tc.loc['Bắc', 'WER'], 2), 'diem': diem}
