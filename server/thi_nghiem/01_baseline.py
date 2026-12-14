"""
01 · Baseline: PhoWhisper-small (gốc) + base + tiny (đối thủ cùng cỡ) trên toàn bộ tập valid.

- FP32 và FP16 của mô hình gốc (FP16 gần như miễn phí — điểm đầu tiên của đường cong)
- Đối chiếu PhoWhisper-base với số ViMD công bố (bảng 7, chưa fine-tune): pipeline có đo đúng không
- Ma trận nhầm thanh + WER theo tỉnh của mô hình gốc (bản "trước khi nén")
"""
from _chung import tham_so, tap_nhanh, ten_tap

import gc

import pandas as pd
import torch

from vislim import danh_gia, mo_hinh, nhat_ky
from vislim.cau_hinh import CONG_BO_PHOWHISPER_BASE, MO_HINH_CUNG_CO, MO_HINH_GOC

args = tham_so('Baseline gốc + đối thủ cùng cỡ')
KQ = nhat_ky.bat_dau('01_baseline', vars(args))
tuy_chon = dict(ghi_de=args.ghi_de, batch_size=args.batch, **tap_nhanh(args))

ket_qua = {}
cau_hinh_chay = [(MO_HINH_GOC, 'phowhisper-small_fp32', torch.float32, 'A·gốc'),
                 (MO_HINH_GOC, 'phowhisper-small_fp16', torch.float16, 'A·gốc'),
                 (MO_HINH_CUNG_CO['phowhisper-base'], 'phowhisper-base_fp32', torch.float32, 'B·cùng cỡ'),
                 (MO_HINH_CUNG_CO['phowhisper-tiny'], 'phowhisper-tiny_fp32', torch.float32, 'B·cùng cỡ')]
for ten_hf, ten, dtype, nhom in cau_hinh_chay:
    if dtype == torch.float16 and not torch.cuda.is_available():
        continue
    nhat_ky.muc(f'{ten}  ({ten_hf})')
    processor, model = mo_hinh.tai_mo_hinh(ten_hf, dtype=dtype)
    print(mo_hinh.mo_ta(model))
    ket_qua[ten] = danh_gia.danh_gia_day_du(model, processor, 'valid', ten, nhom=nhom,
                                            kich_thuoc_mb=mo_hinh.kich_thuoc_mb(model),
                                            so_tham_so=mo_hinh.dem_tham_so(model), **tuy_chon)
    print(ket_qua[ten]['tong_hop'].to_string())
    nhat_ky.ghi_bang(f'tong_hop__{ten}', ket_qua[ten]['tong_hop'])
    del model
    gc.collect()
    torch.cuda.empty_cache()

nhat_ky.muc('Đối chiếu PhoWhisper-base với số ViMD công bố (bảng 7, chưa fine-tune, tập TEST)')
bb = ket_qua['phowhisper-base_fp32']['tong_hop'].set_index('nhom')
doi_chieu = pd.DataFrame({'ViMD công bố (test)': pd.Series(CONG_BO_PHOWHISPER_BASE), 'mình đo (valid)': bb['WER'],
                          'CI95': bb.WER_thap.map('{:.1f}'.format) + '–' + bb.WER_cao.map('{:.1f}'.format)}
                         ).reindex(list(CONG_BO_PHOWHISPER_BASE))
doi_chieu['lệch'] = (doi_chieu['mình đo (valid)'] - doi_chieu['ViMD công bố (test)']).round(2)
print(doi_chieu.to_string())
nhat_ky.ghi_bang('doi_chieu_vimd', doi_chieu.reset_index().rename(columns={'index': 'nhom'}))
lech = doi_chieu['lệch'].abs().max()
danh_gia_pipeline = ('KHỚP — pipeline đo đúng' if lech <= 2.5 else
                     'LỆCH VỪA — có thể do valid≠test hoặc chuẩn hoá; xem cặp nhầm bên dưới' if lech <= 4.5 else
                     'LỆCH XA — nghi pipeline có lỗi, KIỂM TRA TRƯỚC KHI ĐI TIẾP')

nhat_ky.muc('Mô hình gốc: ma trận nhầm thanh, theo tỉnh, cặp nhầm')
goc = ket_qua['phowhisper-small_fp32']
danh_gia.ve_ma_tran_nham(goc['nham_thanh'], 'PhoWhisper-small FP32 · ma trận nhầm thanh (valid)', nhat_ky.duong_dan_hinh('H5_nham_thanh_goc'))
theo_tinh = danh_gia.tong_hop(goc['diem'], theo='province_name').sort_values('WER', ascending=False)
nhat_ky.ghi_bang('theo_tinh__phowhisper-small_fp32', theo_tinh)
print('5 tỉnh WER cao nhất:\n' + theo_tinh.head(5)[['nhom', 'vung', 'so_cau', 'WER', 'WER_thap', 'WER_cao', 'TER']].to_string())
cap = danh_gia.cap_nham_nhieu_nhat(goc['du_doan'], 30)
nhat_ky.ghi_bang('cap_nham__phowhisper-small_fp32', cap)
print('15 cặp thay thế hay gặp nhất:\n' + cap.head(15).to_string())
df = goc['du_doan']
so_tu_that = df.text.map(lambda s: len(danh_gia.chuan_hoa_van_ban(s).split()))
so_tu_may = df.du_doan.map(lambda s: len(danh_gia.chuan_hoa_van_ban(s).split()))
print(f'câu nghi ảo giác (máy dài > 1,5× thật + 5): {(so_tu_may > 1.5 * so_tu_that + 5).sum()} · rỗng: {(so_tu_may == 0).sum()}')

d = t = c = float('nan')
if 'phowhisper-small_fp16' in ket_qua:
    nhat_ky.muc('So sánh cùng câu FP16 vs FP32 (paired bootstrap)')
    d, t, c = danh_gia.so_sanh_cap(goc['diem'], ket_qua['phowhisper-small_fp16']['diem'])
    print(f'WER(fp16) − WER(fp32) = {d:+.2f} điểm, CI95 [{t:+.2f}, {c:+.2f}]')

bang = danh_gia.doc_bang_ket_qua()
cot = ['cau_hinh', 'kich_thuoc_MB', 'tham_so_trieu', 'WER_Tất cả', 'WER_Bắc', 'WER_Trung', 'WER_Nam', 'BER', 'TER', 'Trung_tru_Bac', 'RTF']
bang_in = bang[bang.tap == ten_tap(args)][cot].sort_values('kich_thuoc_MB')
print('\n' + bang_in.to_string(index=False))
nhat_ky.ghi_bang('bang_baseline', bang_in)

g = bang_in.set_index('cau_hinh')
nhat_ky.ket_thuc(
    f'Pipeline vs ViMD: {danh_gia_pipeline} (lệch lớn nhất {lech:.2f} điểm).\n'
    f'Gốc small FP32: WER {g.loc["phowhisper-small_fp32", "WER_Tất cả"]:.2f} · {g.loc["phowhisper-small_fp32", "kich_thuoc_MB"]:.0f} MB '
    f'· gap Trung−Bắc {g.loc["phowhisper-small_fp32", "Trung_tru_Bac"]:+.2f}.\n'
    + (f'FP16: WER {g.loc["phowhisper-small_fp16", "WER_Tất cả"]:.2f} ({d:+.2f} so với FP32) · {g.loc["phowhisper-small_fp16", "kich_thuoc_MB"]:.0f} MB.\n' if 'phowhisper-small_fp16' in g.index else '') +
    f'Đối thủ cùng cỡ: base WER {g.loc["phowhisper-base_fp32", "WER_Tất cả"]:.2f} ({g.loc["phowhisper-base_fp32", "kich_thuoc_MB"]:.0f} MB) · '
    f'tiny WER {g.loc["phowhisper-tiny_fp32", "WER_Tất cả"]:.2f} ({g.loc["phowhisper-tiny_fp32", "kich_thuoc_MB"]:.0f} MB).\n'
    f'=> ViSlim phải nhỏ hơn base mà WER thấp hơn base thì mới "TỐT".')
