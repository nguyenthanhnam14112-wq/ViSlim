"""
00 · Kiểm tra môi trường + chuẩn bị dữ liệu.

- GPU, thư viện, engine INT8
- Dữ liệu ViMD: đủ 3 split, manifest đầy đủ, gói audio 16 kHz cho valid (và test, train nếu --tat_ca)
- Tải sẵn 3 mô hình PhoWhisper vào hf_cache
- Đặc trưng từng vùng (độ dài, tốc độ nói, SNR thô, tỉ lệ thanh)
"""
from _chung import tham_so  # noqa: F401  (đặt sys.path)

import os
from collections import Counter

import pandas as pd
import torch

from vislim import cau_hinh, danh_gia, du_lieu, nhat_ky
from vislim.cau_hinh import MO_HINH_CUNG_CO, MO_HINH_GOC, TEN_VUNG, THU_MUC, VUNG

args = tham_so('Kiểm tra môi trường và chuẩn bị dữ liệu', tat_ca=(bool, False, 'gói cả train và test (train ~9 GB)'))
KQ = nhat_ky.bat_dau('00_kiem_tra_moi_truong', vars(args))

nhat_ky.muc('Thiết bị & thư viện')
cau_hinh.in_thiet_bi()
assert torch.cuda.is_available() or args.nhanh, 'Không thấy GPU — kiểm tra driver / bản torch (cần bản CUDA, xem README)'
print('engine INT8 của PyTorch:', torch.backends.quantized.supported_engines)
import transformers, peft, librosa, soundfile, jiwer  # noqa: E401,F401
print(f'transformers {transformers.__version__} · peft {peft.__version__} · librosa {librosa.__version__}')
ram = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9
print(f'RAM {ram:.0f} GB · CPU {os.cpu_count()} luồng')
import shutil
print(f"Ổ đĩa chứa {cau_hinh.GOC}: còn trống {shutil.disk_usage(cau_hinh.GOC).free / 1e9:.0f} GB")

nhat_ky.muc('Dữ liệu ViMD')
manifest = {}
for s in ['valid', 'test', 'train']:
    try:
        manifest[s] = du_lieu.tai_manifest(s)
    except FileNotFoundError as e:
        if s == 'valid' or not args.nhanh:   # chạy thử chỉ cần valid; chạy thật cần đủ ba
            raise
        print(f'{s:6s}: chưa tải — bỏ qua vì đang chạy thử ({e})')
tong_ket = []
for s, df in manifest.items():
    da_goi = os.path.exists(f"{THU_MUC['data']}/ViMD_16k/{s}_16k.pcm")
    thieu = [] if da_goi else [f for f in df.filename.head(50) if not os.path.exists(f"{THU_MUC['data']}/ViMD_Data/{s}/{f}")]
    print(f'{s:6s}: {len(df):6d} câu · {df.speakerID.nunique():5d} người nói · {df.province_code.nunique()} tỉnh · '
          f'vùng {df.region.value_counts().to_dict()} · ' + ('đã gói 16 kHz' if da_goi else f'wav rời, thiếu (kiểm 50 đầu): {len(thieu)}'))
    assert not thieu, f'thiếu file wav trong {s}: {thieu[:3]} — chạy 00_tai_du_lieu.py'
    tong_ket.append({'split': s, 'so_cau': len(df), 'so_nguoi_noi': df.speakerID.nunique(),
                     **{f'so_cau_{TEN_VUNG[v]}': int((df.region == v).sum()) for v in VUNG}})
nhat_ky.ghi_bang('tong_ket_split', pd.DataFrame(tong_ket))
if not (len(manifest['valid']) == 1900 and len(manifest.get('test', [])) in (0, 2026)):
    print('CẢNH BÁO: số câu valid/test không khớp ViMD (1900/2026)' + ('' if args.nhanh else ' — kiểm tra dữ liệu!'))
    assert args.nhanh

nhat_ky.muc('Gói audio 16 kHz')
cac_split = ['valid'] + (['test', 'train'] if args.tat_ca else [])
if args.nhanh:
    cac_split = ['valid']
for s in cac_split:
    b = du_lieu.dong_goi_audio(s)
    print(f'{s}: {len(b)} câu · {b.thoi_luong.sum() / 3600:.2f} giờ · sr gốc {b.sr_goc.value_counts().to_dict()} · '
          f'kênh {b.kenh_goc.value_counts().to_dict()} · >30 s: {(b.thoi_luong > 30).sum()} câu · '
          f'dài nhất {b.thoi_luong.max():.1f} s')
print('ViMD công bố: valid 10,26 giờ · test 10,87 giờ · train 81,43 giờ')

nhat_ky.muc('Đặc trưng từng vùng (tập valid)')
b = du_lieu.dong_goi_audio('valid').copy()
b['so_am_tiet'] = b.text.map(lambda s: len(danh_gia.chuan_hoa_van_ban(s).split()))
b['toc_do'] = b.so_am_tiet / b.thoi_luong
dac_trung = (b.groupby('region').agg(so_cau=('filename', 'size'), gio=('thoi_luong', lambda x: x.sum() / 3600),
                                      nguoi_noi=('speakerID', 'nunique'), tinh=('province_code', 'nunique'),
                                      do_dai_tb=('thoi_luong', 'mean'), am_tiet_moi_cau=('so_am_tiet', 'mean'),
                                      am_tiet_moi_giay=('toc_do', 'mean'), snr_tho_dB=('snr_tho', 'median'))
             .reindex(VUNG).rename(index=TEN_VUNG).round(2))
print(dac_trung.to_string())
nhat_ky.ghi_bang('dac_trung_theo_vung', dac_trung.reset_index().rename(columns={'region': 'vung'}))
phan_bo = {}
for v in VUNG:
    dem = Counter(danh_gia.tach_thanh(w)[1] for s in b[b.region == v].text for w in danh_gia.chuan_hoa_van_ban(s).split())
    tong = sum(dem.values())
    phan_bo[TEN_VUNG[v]] = {t: round(100 * dem[t] / tong, 2) for t in danh_gia.THANH}
print('\nTỉ lệ thanh trong transcript (%):')
print(pd.DataFrame(phan_bo).T.to_string())
nhat_ky.ghi_bang('ti_le_thanh', pd.DataFrame(phan_bo).T.reset_index().rename(columns={'index': 'vung'}))

nhat_ky.muc('Tải sẵn mô hình')
from vislim import mo_hinh
for ten_hf in [MO_HINH_GOC] + list(MO_HINH_CUNG_CO.values()):
    p, m = mo_hinh.tai_mo_hinh(ten_hf, device='cpu')
    print(f'{ten_hf:28s} {mo_hinh.mo_ta(m)}')
    del m

nhat_ky.muc('Kiểm tra bộ đo')
import jiwer, random
rng = random.Random(0)
cau = manifest['valid'].text.sample(min(30, len(manifest['valid'])), random_state=0).map(danh_gia.chuan_hoa_van_ban).tolist()
kho = ' '.join(cau).split()
lech = 0.0
for r in cau:
    h = ' '.join(w for w in r.split() if rng.random() > 0.1) + ' ' + ' '.join(rng.choice(kho) for _ in range(2))
    lech = max(lech, abs(danh_gia.wer_mot_cau(r, h) - jiwer.wer(r, h)))
print(f'WER tự viết vs jiwer trên 30 câu: lệch tối đa {lech:.2e}')
assert lech < 1e-9
for w, kq in [('được', ('đươc', 'nặng')), ('hoà', ('hoa', 'huyền')), ('nghĩa', ('nghia', 'ngã')), ('người', ('ngươi', 'huyền'))]:
    assert danh_gia.tach_thanh(w) == kq, (w, danh_gia.tach_thanh(w))
print('tách thanh: OK')
for a, b in [('hóa', 'hoá'), ('ủy', 'uỷ'), ('thúy', 'thuý'), ('khỏe', 'khoẻ'), ('qúa', 'quá'), ('gía', 'giá')]:
    assert danh_gia.chuan_hoa_van_ban(a) == danh_gia.chuan_hoa_van_ban(b) == b, (a, b, danh_gia.chuan_hoa_van_ban(a))
for w in ['được', 'người', 'mùa', 'bài', 'toán', 'ngoài', 'gì', 'quý', 'tôi', 'cứu', 'nói', 'kìa', '2024', 'abc']:
    assert danh_gia.chuan_hoa_van_ban(w) == w, (w, danh_gia.chuan_hoa_van_ban(w))
print('chuẩn vị trí dấu thanh: OK')

nhat_ky.ket_thuc('Môi trường sẵn sàng. Dữ liệu đủ, audio valid đã gói, 3 mô hình đã tải, bộ đo khớp jiwer.')
