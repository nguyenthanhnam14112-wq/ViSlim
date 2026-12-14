"""
Đo WER toàn bộ valid trên CPU (server đã tháo GPU) cho các checkpoint đợt 4, rồi so CÙNG CÂU.

Phép so sánh công bằng còn làm được sau khi server sập: ở NẤC 1 (dec 8, FFN 75 %) và NẤC 2 (dec 6, FFN 50 %), cả
'thanh' lẫn 'dolon' đều đã học xong đúng cùng số bước (3000 + 3000), cùng thầy, cùng dữ liệu — chỉ khác tiêu chí chọn
phần bỏ. Checkpoint __tot_nhat của mỗi nấc là trạng thái tốt nhất trên tập kiểm tra nhanh (cùng quy tắc cho cả hai).

    python scripts/do_cpu_dot4.py --cap nac2            # thanh vs dolon ở nấc 2
    python scripts/do_cpu_dot4.py --cap nac1
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'thi_nghiem'))
from _chung import tham_so  # noqa: E402

import torch  # noqa: E402
from transformers import WhisperForConditionalGeneration  # noqa: E402

from vislim import danh_gia, mo_hinh, nhat_ky  # noqa: E402
from vislim.cau_hinh import MO_HINH_GOC, THU_MUC  # noqa: E402

NAC = {'nac1': 'nac_e12_d8_k2304', 'nac2': 'nac_e12_d6_k1536'}
args = tham_so('Đo CPU đợt 4', cap=(str, 'nac2', 'nac1 | nac2'), luong=(int, 28, 'số luồng CPU'))
torch.set_num_threads(args.luong)
KQ = nhat_ky.bat_dau(f'11_cpu_{args.cap}', vars(args))

diem, hang = {}, []
for tc in ['thanh', 'dolon']:
    ten = f'vislim_e12f50_d4_{tc}_thay-medium__{NAC[args.cap]}__tot_nhat'
    d = f"{THU_MUC['checkpoints']}/{ten}"
    nhat_ky.muc(ten)
    p = mo_hinh.tai_processor(d if os.path.exists(f'{d}/preprocessor_config.json') else MO_HINH_GOC)
    m = WhisperForConditionalGeneration.from_pretrained(d, torch_dtype=torch.float32).eval()
    m.generation_config.forced_decoder_ids = None
    print(mo_hinh.mo_ta(m), flush=True)
    kq = danh_gia.danh_gia_day_du(m, p, 'valid', ten, nhom=f'CH2·{args.cap}', kich_thuoc_mb=mo_hinh.kich_thuoc_mb(m),
                                  so_tham_so=mo_hinh.dem_tham_so(m), device='cpu', batch_size=8,
                                  ghi_chu=f'đo CPU sau khi tháo GPU · tiêu chí {tc}')
    diem[tc] = kq['diem']
    tc_ = kq['tong_hop'].set_index('nhom')
    hang.append(f"  {tc:6s} WER {tc_.loc['Tất cả', 'WER']:.2f} · Bắc {tc_.loc['Bắc', 'WER']:.2f} · Trung {tc_.loc['Trung', 'WER']:.2f}"
                f" · Nam {tc_.loc['Nam', 'WER']:.2f} · TER {tc_.loc['Tất cả', 'TER']:.2f} · BER {tc_.loc['Tất cả', 'BER']:.2f}"
                f" · gap {kq['khoang_cach'][0]:+.2f} · RTF CPU {kq['thong_tin']['RTF']}")
    del m

d, t, c = danh_gia.so_sanh_cap(diem['thanh'], diem['dolon'])
ket = 'THẮNG (có ý nghĩa)' if t > 0 else ('THUA (có ý nghĩa)' if c < 0 else 'chưa phân thắng thua')
nhat_ky.ket_thuc(f'{args.cap}: thanh vs dolon (cùng cỡ, cùng số bước)\n' + '\n'.join(hang)
                 + f'\n  WER(dolon) − WER(thanh) cùng câu = {d:+.2f} [{t}, {c}] -> thanh {ket}')
