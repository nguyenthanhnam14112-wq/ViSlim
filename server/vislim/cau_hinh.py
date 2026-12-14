"""
Cấu hình chung: đường dẫn, thiết bị, hằng số của đề tài.

Thư mục gốc dữ liệu lấy từ biến môi trường VISLIM_ROOT; mặc định là thư mục `khkt` nằm CẠNH thư mục mã
(mã ở ~/vislim/server -> dữ liệu ở ~/vislim/khkt). Cùng cấu trúc với thư mục khkt trên Drive:
data/, hf_cache/, checkpoints/, results/, logs/. Trên Colab tự nhận ra và dùng Drive.
"""
import os
import random

import numpy as np


def _duong_dan_goc():
    try:
        from google.colab import drive  # noqa: F401
        drive.mount('/content/drive')
        return '/content/drive/MyDrive/khkt'
    except ImportError:
        if os.environ.get('VISLIM_ROOT'):
            return os.path.expanduser(os.environ['VISLIM_ROOT'])
        thu_muc_ma = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # .../vislim/server
        return os.path.join(os.path.dirname(thu_muc_ma), 'khkt')                    # .../vislim/khkt


GOC = _duong_dan_goc()

THU_MUC = {
    'data':        f'{GOC}/data',
    'model':       f'{GOC}/model',
    'hf_cache':    f'{GOC}/hf_cache',
    'checkpoints': f'{GOC}/checkpoints',
    'results':     f'{GOC}/results',
    'logs':        f'{GOC}/logs',
}
for _d in THU_MUC.values():
    os.makedirs(_d, exist_ok=True)

os.environ.setdefault('HF_HOME', THU_MUC['hf_cache'])
os.environ.setdefault('HF_DATASETS_CACHE', THU_MUC['hf_cache'])
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

# ── Mô hình ───────────────────────────────────────────────────────────────────
# Có thể ghi đè bằng biến môi trường (chỉ để chạy thử pipeline bằng mô hình tí hon, KHÔNG dùng để báo cáo)
MO_HINH_GOC = os.environ.get('VISLIM_MO_HINH', 'vinai/PhoWhisper-small')
MO_HINH_CUNG_CO = {           # đối thủ "cùng cỡ" đã được huấn luyện sẵn
    'phowhisper-base': os.environ.get('VISLIM_MO_HINH_BASE', 'vinai/PhoWhisper-base'),
    'phowhisper-tiny': os.environ.get('VISLIM_MO_HINH_TINY', 'vinai/PhoWhisper-tiny'),
}

# ── Dữ liệu ───────────────────────────────────────────────────────────────────
SR = 16000
VUNG = ['North', 'Central', 'South']
TEN_VUNG = {'North': 'Bắc', 'Central': 'Trung', 'South': 'Nam'}

# Số ViMD công bố (bảng 7, PhoWhisper-base CHƯA fine-tune, tập test) — để đối chiếu pipeline
CONG_BO_PHOWHISPER_BASE = {'Tất cả': 18.61, 'Bắc': 14.96, 'Trung': 24.15, 'Nam': 17.87}

# ── Tiêu chí thành công (đặt trước khi chạy, không đổi sau khi thấy kết quả) ──
NGAN_SACH_MB = 120            # kích thước tối đa của ViSlim khi lưu (INT8, đã cắt từ vựng)
NGAN_SACH_NHO_MB = 90         # đợt 4: ViSlim v3 phải ≤ 90 MB VÀ WER thấp hơn ViSlim đợt 3 (12,35 @ 93,3 MB)
NGAN_SACH_TI_HON_MB = 60      # đợt 4: bản tí hon ≤ 60 MB
NGUONG_TANG_WER = 3.0         # ĐẠT: WER tăng không quá 3 điểm so với mô hình gốc trên valid
# TỐT: thắng mọi đối thủ cùng kích thước · XUẤT SẮC: khoảng cách Trung−Bắc không rộng ra

# ── Đợt 4: tiêu chí cắt có nhận biết thanh điệu (chốt 2026-10-06, TRƯỚC khi chạy) ──
# L = CE/CE0 + LAMBDA_THANH·TCE/TCE0 + LAMBDA_TRUNG·CE_Trung/CE_Trung0   (xem vislim/do_nhay_tf.py)
LAMBDA_THANH = 1.0            # thanh điệu nặng ngang nhận dạng chung
LAMBDA_TRUNG = 0.5            # thêm một nửa trọng số cho giọng miền Trung (vùng khó nhất)


def dat_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def thiet_bi():
    import torch
    if torch.cuda.is_available():
        return 'cuda'
    return 'cpu'


def in_thiet_bi():
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f'GPU: {p.name} · {p.total_memory / 1e9:.1f} GB · torch {torch.__version__} · CUDA {torch.version.cuda}')
    else:
        print(f'KHÔNG thấy GPU — chạy CPU · torch {torch.__version__}')
    print(f'Thư mục gốc: {GOC}')
