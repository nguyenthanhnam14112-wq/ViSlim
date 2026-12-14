"""
00 · Tải ViMD thẳng từ Hugging Face (nguyendv02/ViMD_Dataset) về server và gói sẵn 16 kHz mono.

Nhanh hơn Drive rất nhiều (CDN của Hugging Face, tải song song). Không tạo 19.000 file wav rời:
từng shard parquet được tải -> giải mã -> ghi thẳng vào ViMD_16k/<split>_16k.pcm -> xoá shard.
Kích thước trên Hub (wav 44,1 kHz stereo): valid 5,9 GB · test 6,2 GB · train 47,7 GB.
Sau khi gói (16 kHz mono int16): valid ~1,2 GB · test ~1,3 GB · train ~9,4 GB.

    python thi_nghiem/00_tai_du_lieu.py                     # valid + test + train
    python thi_nghiem/00_tai_du_lieu.py --split valid,test  # trước mắt chỉ cần cho bước 00–03
Đã gói rồi thì bỏ qua. Giấy phép ViMD: CC BY-NC-ND 4.0 — chỉ dùng nghiên cứu, không phát hành lại audio.
"""
from _chung import tham_so

import os
import shutil

import pandas as pd

from vislim import du_lieu, nhat_ky
from vislim.cau_hinh import TEN_VUNG, THU_MUC, VUNG

args = tham_so('Tải ViMD từ Hugging Face',
               split=(str, 'valid,test,train', 'các split cần tải, cách nhau bằng dấu phẩy'),
               giu_parquet=(bool, False, 'giữ lại file parquet sau khi gói (mặc định xoá để tiết kiệm đĩa)'),
               luong=(int, 16, 'số luồng giải mã audio'))
KQ = nhat_ky.bat_dau('00_tai_du_lieu', vars(args))

cac_split = [s.strip() for s in args.split.split(',') if s.strip()]
can_gb = {'valid': 6, 'test': 6.5, 'train': 48}
con = shutil.disk_usage(THU_MUC['data']).free / 1e9
lon_nhat = max(can_gb.get(s, 6) for s in cac_split)
print(f'Ổ đĩa còn trống {con:.0f} GB · cần tối đa ~{lon_nhat + 12:.0f} GB tại một thời điểm (shard lớn nhất + bản gói)')
assert con > lon_nhat + 12 or args.nhanh, 'không đủ chỗ trống'

tong = []
for split in cac_split:
    nhat_ky.muc(f'{split}')
    if args.nhanh:
        print('(--nhanh: chỉ kiểm tra kết nối, không tải)')
        from huggingface_hub import HfApi
        n = len([f for f in HfApi().list_repo_files('nguyendv02/ViMD_Dataset', repo_type='dataset') if f.startswith(f'data/{split}-')])
        print(f'{split}: thấy {n} shard trên Hugging Face')
        continue
    b = du_lieu.tai_tu_huggingface(split, xoa_parquet=not args.giu_parquet, so_luong=args.luong)
    tong.append({'split': split, 'so_cau': len(b), 'gio': round(b.thoi_luong.sum() / 3600, 2),
                 'sr_goc': b.sr_goc.value_counts().to_dict(), 'kenh_goc': b.kenh_goc.value_counts().to_dict(),
                 'cau_tren_30s': int((b.thoi_luong > 30).sum()), 'nguoi_noi': b.speakerID.nunique(),
                 **{f'cau_{TEN_VUNG[v]}': int((b.region == v).sum()) for v in VUNG},
                 'GB_goi': round(os.path.getsize(f"{THU_MUC['data']}/ViMD_16k/{split}_16k.pcm") / 1e9, 2)})
    print(tong[-1])

if tong:
    bang = pd.DataFrame(tong)
    print('\n' + bang.to_string(index=False))
    nhat_ky.ghi_bang('tong_ket_tai', bang)
    print('ViMD công bố: train 15023 câu / 81,43 giờ · valid 1900 / 10,26 · test 2026 / 10,87')
nhat_ky.ket_thuc(('CHẠY THỬ — chỉ kiểm tra kết nối, chưa tải: ' if args.nhanh else 'Đã tải và gói: ') + ', '.join(cac_split)
                 + f'\nBản gói ở {THU_MUC["data"]}/ViMD_16k · manifest ở {THU_MUC["data"]}/ViMD_Data/<split>/manifest_day_du.csv')
