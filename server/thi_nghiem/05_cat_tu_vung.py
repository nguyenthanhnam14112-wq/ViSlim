"""
05 · Cắt từ vựng: giữ đúng các token tiếng Việt xuất hiện trong transcript TRAIN (+ token điều khiển).

Whisper mang 51.865 token cho 99 thứ tiếng; ma trận từ vựng chiếm 16,5 % tham số PhoWhisper-small.
Cắt là phép biến đổi CHÍNH XÁC trên các token còn giữ (logits không đổi) — chỉ mất khi câu cần token
chưa từng thấy trong train. Đo trên valid để biết cái giá thật.

Áp dụng cho: mô hình gốc (để tách riêng tác dụng), đối thủ base/tiny (để so cùng điều kiện) và mọi checkpoint
vislim_* đã có (từ 04).
"""
from _chung import tham_so, tap_nhanh

import copy
import gc
import os

import pandas as pd
import torch

from vislim import cat_tia, danh_gia, du_lieu, mo_hinh, nhat_ky
from vislim.cau_hinh import MO_HINH_CUNG_CO, MO_HINH_GOC, THU_MUC

args = tham_so('Cắt từ vựng', checkpoint=(str, '', 'chỉ áp dụng cho các checkpoint này (phẩy); trống = tất cả vislim_*'))
KQ = nhat_ky.bat_dau('05_cat_tu_vung', vars(args))

nhat_ky.muc('Chọn token giữ lại từ transcript TRAIN')
processor, goc = mo_hinh.tai_mo_hinh(MO_HINH_GOC)
train = du_lieu.tai_manifest('valid' if args.nhanh else 'train')   # --nhanh: chưa cần tải train
cau_train = train.text.tolist()
giu = cat_tia.chon_token_giu(processor, goc, cau_train)
tu_vung = cat_tia.TuVung(giu, goc.config.vocab_size)
print(f'token giữ: {len(tu_vung):,} / {goc.config.vocab_size:,} ({100 * len(tu_vung) / goc.config.vocab_size:.1f} %)')

# Độ phủ trên valid / test: câu nào cần token ngoài tập giữ?
phu = {}
for split in ['valid', 'test']:
    df = du_lieu.tai_manifest(split)
    thieu_cau = 0
    thieu_token = set()
    for cau in df.text:
        ids = processor.tokenizer(cau).input_ids
        ngoai = [i for i in ids if tu_vung.cu_sang_moi[i] < 0]
        if ngoai:
            thieu_cau += 1
            thieu_token.update(ngoai)
    phu[split] = {'so_cau': len(df), 'cau_co_token_ngoai': thieu_cau, 'so_token_ngoai_khac_nhau': len(thieu_token),
                  'vi_du_token_ngoai': [processor.tokenizer.decode([t]) for t in list(thieu_token)[:15]]}
    print(f'{split}: {thieu_cau}/{len(df)} câu chứa token ngoài tập giữ ({len(thieu_token)} token khác nhau) '
          f'— ví dụ: {phu[split]["vi_du_token_ngoai"]}')
nhat_ky.ghi_json('do_phu_tu_vung', {'so_token_giu': len(tu_vung), 'kich_thuoc_goc': goc.config.vocab_size, **phu})
with open(f'{KQ}/tu_vung.json', 'w', encoding='utf-8') as f:
    import json
    json.dump(tu_vung.luu(), f)
print(f'  đã ghi {KQ}/tu_vung.json')

# Các mô hình cần áp dụng: (tên cấu hình, checkpoint vislim hoặc None, tên HF nếu là mô hình sẵn)
ds = [('phowhisper-small_fp32', None, MO_HINH_GOC)]
if args.checkpoint:
    ds += [(c.strip(), c.strip(), None) for c in args.checkpoint.split(',') if c.strip()]
else:
    ds += [(f'phowhisper-{k[len("phowhisper-"):]}_fp32', None, v) for k, v in MO_HINH_CUNG_CO.items()]
    ds += [(d, d, None) for d in sorted(os.listdir(THU_MUC['checkpoints']))
           if d.startswith(('vislim_', 'ft_', 'nano-')) and not d.endswith('__tot_nhat') and not d.endswith('_tv')
           and '__nac' not in d and not d.endswith('_nhanh')
           and os.path.exists(f"{THU_MUC['checkpoints']}/{d}/model.safetensors")]
print('áp dụng cho:', [d[0] for d in ds])   # bản _tv đã có vẫn được cắt lại (rẻ) và đọc lại kết quả đo cũ nếu có

tong = []
for ten, ck, ten_hf in ds:
    nhat_ky.muc(f'Cắt từ vựng: {ten}')
    tt = {}
    if ck is not None:
        p, m, tt = mo_hinh.tai_mo_hinh_da_luu(ck)
    elif ten_hf == MO_HINH_GOC:
        p, m = processor, copy.deepcopy(goc)   # không sửa goc tại chỗ
    else:
        p, m = mo_hinh.tai_mo_hinh(ten_hf)
        assert m.config.vocab_size == goc.config.vocab_size
    truoc_mb, truoc_ts = mo_hinh.kich_thuoc_mb(m), mo_hinh.dem_tham_so(m)
    m = cat_tia.cat_tu_vung(m, tu_vung)
    sau_mb, sau_ts = mo_hinh.kich_thuoc_mb(m), mo_hinh.dem_tham_so(m)
    print(f'  {truoc_ts / 1e6:.1f} M -> {sau_ts / 1e6:.1f} M tham số · {truoc_mb:.1f} -> {sau_mb:.1f} MB (fp32)')
    ten_moi = f'{ten}_tv' + ('_nhanh' if args.nhanh else '')   # --nhanh: từ vựng lấy từ valid, không được đè bản thật
    tt = {**tt, 'tu_vung': tu_vung.luu(), 'goc_cua_tv': ten}
    mo_hinh.luu_mo_hinh(m, p, ten_moi, tt)
    if ck:
        nhom = 'A·ViSlim' if ck.startswith('vislim_') else 'B·nano' if ck.startswith('nano-') else \
            'A·gốc FT' if 'small' in ck else 'B·cùng cỡ FT'
    else:
        nhom = 'A·gốc+tv' if ten_hf == MO_HINH_GOC else 'B·cùng cỡ+tv'
    kq = danh_gia.danh_gia_day_du(m, p, 'valid', ten_moi, nhom=nhom, kich_thuoc_mb=sau_mb,
                                  so_tham_so=sau_ts, giai_ma=tu_vung.bo_giai_ma(p), ghi_de=args.ghi_de,
                                  batch_size=args.batch, ghi_chu=f'từ vựng {len(tu_vung)}',
                                  **tap_nhanh(args))
    # so sánh cùng câu với bản chưa cắt (nếu có dự đoán của nó)
    bang = danh_gia.doc_bang_ket_qua()
    goc_row = bang[(bang.cau_hinh == ten) & (bang.tap == kq['thong_tin']['tap'])]
    d = t = c = None
    duong_dan_goc = f"{THU_MUC['results']}/du_doan/{ten}__{kq['thong_tin']['tap']}.csv"
    if os.path.exists(duong_dan_goc):
        df_goc = pd.read_csv(duong_dan_goc)
        df_goc['text'], df_goc['du_doan'] = df_goc['text'].fillna(''), df_goc['du_doan'].fillna('')
        diem_goc, _ = danh_gia.cham_diem(df_goc)
        d, t, c = danh_gia.so_sanh_cap(diem_goc, kq['diem'])
        print(f'  ΔWER cùng câu (sau − trước cắt từ vựng): {d:+.2f} [{t:+.2f}, {c:+.2f}]')
    tong.append({'mo_hinh': ten, 'tham_so_truoc_M': round(truoc_ts / 1e6, 1), 'tham_so_sau_M': round(sau_ts / 1e6, 1),
                 'MB_truoc': round(truoc_mb, 1), 'MB_sau': round(sau_mb, 1),
                 'WER_truoc': float(goc_row['WER_Tất cả'].iloc[0]) if len(goc_row) else None,
                 'WER_sau': kq['tong_hop'].set_index('nhom').loc['Tất cả', 'WER'], 'dWER_cung_cau': d, 'CI95': f'{t}–{c}'})
    del m
    gc.collect()
    torch.cuda.empty_cache()

bang = pd.DataFrame(tong)
print('\n' + bang.to_string(index=False))
nhat_ky.ghi_bang('tong_ket_cat_tu_vung', bang)
nhat_ky.ket_thuc(f'Giữ {len(tu_vung):,}/{goc.config.vocab_size:,} token. Độ phủ valid: {phu["valid"]["cau_co_token_ngoai"]} câu có token ngoài.\n'
                 + bang.to_string(index=False))
