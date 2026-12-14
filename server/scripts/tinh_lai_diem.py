"""
Chấm lại toàn bộ dự đoán đã lưu (results/du_doan/*.csv) bằng bộ đo hiện tại và cập nhật results/bang_ket_qua.csv.

Dùng khi sửa bộ đo (chuẩn hoá, cách đếm) mà không muốn chạy lại mô hình. Các cột không phụ thuộc bộ đo
(kích thước, tham số, RTF, thiết bị...) giữ nguyên từ bảng cũ. Bảng cũ được sao lưu thành bang_ket_qua__truoc_<giờ>.csv.

    python scripts/tinh_lai_diem.py
"""
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd

from vislim import danh_gia
from vislim.cau_hinh import THU_MUC

du_doan = f"{THU_MUC['results']}/du_doan"
bang = danh_gia.doc_bang_ket_qua()
if len(bang):
    sao_luu = danh_gia.BANG_KET_QUA.replace('.csv', f'__truoc_{datetime.now():%Y%m%d_%H%M%S}.csv')
    bang.to_csv(sao_luu, index=False, encoding='utf-8')
    print('sao lưu bảng cũ ->', sao_luu)

doi = []
for _, hang in bang.iterrows():
    f = f'{du_doan}/{hang.cau_hinh}__{hang.tap}.csv'
    if not os.path.exists(f):
        print(f'  bỏ qua {hang.cau_hinh} / {hang.tap}: không còn file dự đoán')
        continue
    df = pd.read_csv(f)
    df['text'], df['du_doan'] = df['text'].fillna(''), df['du_doan'].fillna('')
    diem, _ = danh_gia.cham_diem(df)
    th = danh_gia.tong_hop(diem)
    kc = danh_gia.khoang_cach_vung(diem)
    moi = hang.to_dict()
    cu_wer = moi.get('WER_Tất cả')
    for _, r in th.iterrows():
        moi[f'WER_{r.nhom}'] = r.WER
        moi[f'CI95_{r.nhom}'] = f'{r.WER_thap:.2f}–{r.WER_cao:.2f}'
    tc = th.set_index('nhom')
    moi.update(BER=float(tc.loc['Tất cả', 'BER']), TER=float(tc.loc['Tất cả', 'TER']),
               Trung_tru_Bac=kc[0], CI95_Trung_tru_Bac=f'{kc[1]:.2f}–{kc[2]:.2f}')
    danh_gia.ghi_bang_ket_qua(moi)
    doi.append((hang.cau_hinh, hang.tap, cu_wer, moi['WER_Tất cả']))
    print(f"  {hang.cau_hinh:45s} {hang.tap:22s} WER {cu_wer:6.2f} -> {moi['WER_Tất cả']:6.2f}")
print(f'đã chấm lại {len(doi)} dòng -> {danh_gia.BANG_KET_QUA}')
