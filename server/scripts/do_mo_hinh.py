"""
Đo một mô hình Hugging Face bất kỳ trên toàn bộ valid bằng đúng bộ đo của đề tài, ghi vào bảng kết quả chung.
Dùng cho mốc tham chiếu không nằm trong 01 (vd thầy PhoWhisper-medium).

    python scripts/do_mo_hinh.py vinai/PhoWhisper-medium --ten phowhisper-medium_fp16 --nhom A·thầy
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from vislim import danh_gia, mo_hinh

p = argparse.ArgumentParser()
p.add_argument('ten_hf')
p.add_argument('--ten', required=True, help='tên cấu hình trong bảng kết quả')
p.add_argument('--nhom', default='A·thầy')
p.add_argument('--split', default='valid')
p.add_argument('--batch', type=int, default=16)
p.add_argument('--ghi_de', action='store_true')
a = p.parse_args()

kieu = torch.float16 if torch.cuda.is_available() else torch.float32
processor, model = mo_hinh.tai_mo_hinh(a.ten_hf, dtype=kieu)
print(mo_hinh.mo_ta(model))
danh_gia.danh_gia_day_du(model, processor, a.split, a.ten, nhom=a.nhom, kich_thuoc_mb=mo_hinh.kich_thuoc_mb(model),
                         so_tham_so=mo_hinh.dem_tham_so(model), batch_size=a.batch, ghi_de=a.ghi_de, ghi_chu=a.ten_hf)
