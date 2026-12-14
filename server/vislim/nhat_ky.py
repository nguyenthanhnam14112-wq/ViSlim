"""
Lưu vết: mọi script thí nghiệm gọi bat_dau(ten) ở đầu -> toàn bộ những gì in ra màn hình
đồng thời được ghi vào logs/<ten>__<ngày giờ>.log; kết quả có cấu trúc ghi vào results/<ten>/.
"""
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime

from .cau_hinh import GOC, THU_MUC


class _GhiHaiNoi:
    def __init__(self, *dich):
        self.dich = dich

    def write(self, s):
        for d in self.dich:
            d.write(s)
            d.flush()

    def flush(self):
        for d in self.dich:
            d.flush()

    def isatty(self):
        return False


_HIEN_TAI = {}


def bat_dau(ten, tham_so=None):
    """Mở log, in tiêu đề + môi trường. Trả về thư mục results/<ten>/ để script ghi kết quả."""
    luc = datetime.now().strftime('%Y%m%d_%H%M%S')
    duong_dan_log = f"{THU_MUC['logs']}/{ten}__{luc}.log"
    f = open(duong_dan_log, 'a', encoding='utf-8')
    sys.stdout = _GhiHaiNoi(sys.__stdout__, f)
    sys.stderr = _GhiHaiNoi(sys.__stderr__, f)
    thu_muc_kq = f"{THU_MUC['results']}/{ten}"
    os.makedirs(thu_muc_kq, exist_ok=True)
    _HIEN_TAI.update(ten=ten, log=duong_dan_log, f=f, t0=time.perf_counter(), kq=thu_muc_kq, luc=luc)

    print('═' * 100)
    print(f'{ten}  ·  {datetime.now():%Y-%m-%d %H:%M:%S}')
    print('═' * 100)
    print(f'log      : {duong_dan_log}')
    print(f'kết quả  : {thu_muc_kq}')
    print(f'gốc      : {GOC}')
    print(f'python   : {platform.python_version()} · {platform.node()} · {platform.platform()}')
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'KHÔNG CÓ GPU'
        print(f'torch    : {torch.__version__} · CUDA {torch.version.cuda} · {gpu}')
    except ImportError:
        pass
    try:
        import transformers
        print(f'transformers {transformers.__version__}')
    except ImportError:
        pass
    try:
        gh = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True, timeout=5,
                            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if gh.returncode == 0:
            print(f'git      : {gh.stdout.strip()}')
    except Exception:
        pass
    print(f'lệnh     : {" ".join(sys.argv)}')
    if tham_so:
        print('tham số  :', json.dumps(tham_so, ensure_ascii=False))
    print('─' * 100, flush=True)
    return thu_muc_kq


def muc(tieu_de):
    print(f'\n{"─" * 100}\n▶ {tieu_de}   ({(time.perf_counter() - _HIEN_TAI["t0"]) / 60:.1f} phút)\n{"─" * 100}', flush=True)


def ghi_json(ten_file, du_lieu):
    """Ghi dict/list ra results/<ten>/<ten_file>.json (số numpy tự chuyển)."""
    import numpy as np

    def chuyen(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    d = f'{_HIEN_TAI["kq"]}/{ten_file}.json'
    with open(d, 'w', encoding='utf-8') as f:
        json.dump(du_lieu, f, ensure_ascii=False, indent=2, default=chuyen)
    print(f'  đã ghi {d}')
    return d


def ghi_bang(ten_file, df):
    d = f'{_HIEN_TAI["kq"]}/{ten_file}.csv'
    df.to_csv(d, index=False, encoding='utf-8')
    print(f'  đã ghi {d}')
    return d


def ghi_van_ban(ten_file, noi_dung):
    d = f'{_HIEN_TAI["kq"]}/{ten_file}.txt'
    with open(d, 'w', encoding='utf-8') as f:
        f.write(noi_dung)
    print(f'  đã ghi {d}')
    return d


def duong_dan_hinh(ten_file):
    return f'{_HIEN_TAI["kq"]}/{ten_file}.png'


def ket_thuc(ket_luan=None):
    phut = (time.perf_counter() - _HIEN_TAI['t0']) / 60
    print('\n' + '═' * 100)
    if ket_luan:
        print('KẾT LUẬN:')
        print(ket_luan)
    print(f'Xong {_HIEN_TAI["ten"]} sau {phut:.1f} phút · log: {_HIEN_TAI["log"]}')
    print('═' * 100, flush=True)
    if ket_luan:
        duoi = ket_luan + f'\n\n(chạy {phut:.1f} phút · {datetime.now():%Y-%m-%d %H:%M})\n'
        ghi_van_ban('KET_LUAN', duoi)                       # bản mới nhất (bị lần chạy sau ghi đè)
        ghi_van_ban(f'KET_LUAN__{_HIEN_TAI["luc"]}', duoi)  # bản có mốc thời gian, không bao giờ mất
        # và nối vào một file lịch sử chung cho cả đề tài
        with open(f"{THU_MUC['results']}/lich_su_ket_luan.md", 'a', encoding='utf-8') as f:
            f.write(f'\n\n## {_HIEN_TAI["ten"]} · {datetime.now():%Y-%m-%d %H:%M}\n'
                    f'lệnh: `{" ".join(sys.argv)}`\n\n```\n{duoi}```\n')
    sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    _HIEN_TAI['f'].close()
