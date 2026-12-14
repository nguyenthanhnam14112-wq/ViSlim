"""
Dữ liệu ViMD: manifest, gói audio 16 kHz, tập con hiệu chuẩn, Dataset cho fine-tune.

Cấu trúc trên đĩa (dưới THU_MUC['data']):
    ViMD_Data/{train,valid,test}/*.wav
    ViMD_Data/{split}/metadata.csv            file_name, transcription           (gốc)
    ViMD_Data/{split}/metadata_day_du.csv     region, province_*, filename, speakerID, gender
    ViMD_Data/{split}/manifest_day_du.csv     = hai file trên ghép lại, thêm cột text
    ViMD_16k/{split}_16k.pcm + {split}_bang.csv   toàn bộ audio một split nối thành 1 file int16
"""
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .cau_hinh import SR, THU_MUC, VUNG

_THU_MUC_VIMD = f"{THU_MUC['data']}/ViMD_Data"
_THU_MUC_16K = f"{THU_MUC['data']}/ViMD_16k"


# ═══════════════════════════════════════════════════════════════════════════
# Manifest
# ═══════════════════════════════════════════════════════════════════════════
def tai_manifest(split):
    """DataFrame một split, đủ cột: filename, region, province_code, province_name, speakerID, gender, text."""
    day_du = f'{_THU_MUC_VIMD}/{split}/manifest_day_du.csv'
    if os.path.exists(day_du):
        df = pd.read_csv(day_du)
        if 'text' in df.columns:
            df['text'] = df['text'].fillna('')
            return df

    rut_gon = f'{_THU_MUC_VIMD}/{split}/metadata_day_du.csv'
    goc = f'{_THU_MUC_VIMD}/{split}/metadata.csv'
    if not (os.path.exists(rut_gon) and os.path.exists(goc)):
        raise FileNotFoundError(f'Chưa có dữ liệu {split} ({day_du}) — chạy: python thi_nghiem/00_tai_du_lieu.py')
    df = (pd.read_csv(rut_gon)
          .merge(pd.read_csv(goc), left_on='filename', right_on='file_name', how='inner')
          .drop(columns=['file_name']).rename(columns={'transcription': 'text'}))
    df['text'] = df['text'].fillna('')
    df.to_csv(day_du, index=False, encoding='utf-8')
    print(f'{split}: ghép manifest đầy đủ ({len(df)} dòng) -> {day_du}')
    return df


def tai_moi_manifest():
    return {s: tai_manifest(s) for s in ['train', 'valid', 'test']}


# ═══════════════════════════════════════════════════════════════════════════
# Gói audio: mọi wav của một split -> 16 kHz mono int16 nối tiếp trong 1 file
# ═══════════════════════════════════════════════════════════════════════════
def _doc_mot_file(duong_dan):
    """-> (float32 16 kHz mono, sr gốc, số kênh gốc)."""
    import soundfile as sf
    y, sr = sf.read(duong_dan, dtype='float32', always_2d=True)
    kenh = y.shape[1]
    y = y.mean(axis=1)
    if sr != SR:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type='soxr_hq')
    return y.astype(np.float32), sr, kenh


def _snr_tho(y):
    """Ước lượng THÔ SNR (dB): khung 20 ms to (phân vị 95) so với khung lặng (phân vị 10)."""
    khung = 320
    m = len(y) // khung
    if m < 10:
        return float('nan')
    db = 10 * np.log10((y[:m * khung].reshape(m, khung) ** 2).mean(1) + 1e-10)
    return float(np.percentile(db, 95) - np.percentile(db, 10))


def _ghi_goi(split, manifest, nguon, so_luong=16, moi_dot=256, tong=None, mo_ta=''):
    """Ghi file gói cho một split từ `nguon`: iterable các (đối số) mà _doc_mot_file/_doc_bytes nhận.

    nguon: iterable của (hàm_đọc, đối_số) -> hàm_đọc(đối_số) trả (float32 16 kHz mono, sr gốc, số kênh gốc).
    manifest phải theo ĐÚNG thứ tự với nguon.
    """
    from tqdm import tqdm

    os.makedirs(_THU_MUC_16K, exist_ok=True)
    pcm, bang_csv = f'{_THU_MUC_16K}/{split}_16k.pcm', f'{_THU_MUC_16K}/{split}_bang.csv'
    tam = os.path.join(tempfile.gettempdir(), f'_tam_{split}_16k.pcm')
    thong_tin, vi_tri = [], 0
    nguon = list(nguon)
    with open(tam, 'wb') as f, ThreadPoolExecutor(so_luong) as ex, \
            tqdm(total=len(nguon), desc=f'Đóng gói {split} {mo_ta}', mininterval=2) as tien_do:
        for dau in range(0, len(nguon), moi_dot):
            lo = nguon[dau:dau + moi_dot]
            for y, sr, kenh in ex.map(lambda a: a[0](a[1]), lo):
                x = (np.clip(y, -1, 1) * 32767).astype(np.int16)
                f.write(x.tobytes())
                thong_tin.append({'bat_dau': vi_tri, 'so_mau': len(x), 'thoi_luong': len(x) / SR,
                                  'sr_goc': sr, 'kenh_goc': kenh,
                                  'bien_do_dinh': float(np.abs(y).max()) if len(y) else 0.0,
                                  'snr_tho': _snr_tho(y)})
                vi_tri += len(x)
                tien_do.update(1)
    bang = pd.concat([manifest.reset_index(drop=True), pd.DataFrame(thong_tin)], axis=1)
    shutil.move(tam, pcm)
    bang.to_csv(bang_csv, index=False, encoding='utf-8')
    print(f'{split}: {len(bang)} câu · {vi_tri / SR / 3600:.2f} giờ · {os.path.getsize(pcm) / 1e9:.2f} GB -> {pcm}')
    return bang


def dong_goi_audio(split, so_luong=16, moi_dot=256):
    """Đóng gói một split từ các file wav rời (chỉ làm lần đầu). Trả về bảng: manifest + bat_dau, so_mau, thoi_luong..."""
    pcm, bang_csv = f'{_THU_MUC_16K}/{split}_16k.pcm', f'{_THU_MUC_16K}/{split}_bang.csv'
    if os.path.exists(pcm) and os.path.exists(bang_csv):
        return _doc_bang(bang_csv)
    manifest = tai_manifest(split)
    nguon = [(_doc_mot_file, f'{_THU_MUC_VIMD}/{split}/{ten}') for ten in manifest['filename']]
    return _ghi_goi(split, manifest, nguon, so_luong, moi_dot)


def _doc_bytes(b):
    """Đọc audio từ bytes (wav/flac trong parquet) -> (float32 16 kHz mono, sr gốc, số kênh gốc)."""
    import io
    import soundfile as sf
    y, sr = sf.read(io.BytesIO(b), dtype='float32', always_2d=True)
    kenh = y.shape[1]
    y = y.mean(axis=1)
    if sr != SR:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type='soxr_hq')
    return y.astype(np.float32), sr, kenh


COT_MANIFEST = ['filename', 'region', 'province_code', 'province_name', 'speakerID', 'gender', 'text']


def _tai_shard(repo, shard, thu_muc_hf, so_lan=10):
    """hf_hub_download, thử lại tới ~6 phút — mạng/DNS chập chờn không làm hỏng cả lượt tải train."""
    from huggingface_hub import hf_hub_download
    for lan in range(so_lan):
        try:
            return hf_hub_download(repo, shard, repo_type='dataset', local_dir=thu_muc_hf)
        except Exception as e:
            if lan == so_lan - 1:
                raise
            cho = min(60, 5 * 2 ** lan)
            print(f'  lỗi tải {shard} ({type(e).__name__}) — thử lại sau {cho}s [{lan + 1}/{so_lan - 1}]', flush=True)
            time.sleep(cho)


def tai_tu_huggingface(split, repo='nguyendv02/ViMD_Dataset', xoa_parquet=True, so_luong=16):
    """Tải các shard parquet của một split từ Hugging Face, chuyển thẳng sang gói 16 kHz + manifest.

    Không tạo file wav rời. Từng shard: tải -> giải mã -> ghi -> (xoá shard) để đỉnh dung lượng thấp.
    Trả về bảng như dong_goi_audio.
    """
    import io
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    pcm, bang_csv = f'{_THU_MUC_16K}/{split}_16k.pcm', f'{_THU_MUC_16K}/{split}_bang.csv'
    if os.path.exists(pcm) and os.path.exists(bang_csv):
        print(f'{split}: đã có bản gói — bỏ qua tải')
        return _doc_bang(bang_csv)

    shards = sorted(f for f in HfApi().list_repo_files(repo, repo_type='dataset') if f.startswith(f'data/{split}-'))
    assert shards, f'không thấy shard nào cho {split} trong {repo}'
    thu_muc_hf = f"{THU_MUC['data']}/ViMD_hf"
    print(f'{split}: {len(shards)} shard trên Hugging Face -> {thu_muc_hf}')

    from tqdm import tqdm
    os.makedirs(_THU_MUC_16K, exist_ok=True)
    tam = os.path.join(tempfile.gettempdir(), f'_tam_{split}_16k.pcm')
    hang_manifest, thong_tin, vi_tri = [], [], 0
    with open(tam, 'wb') as f, ThreadPoolExecutor(so_luong) as ex:
        for k, shard in enumerate(shards):
            duong_dan = _tai_shard(repo, shard, thu_muc_hf)
            pf = pq.ParquetFile(duong_dan)
            tien_do = tqdm(total=pf.metadata.num_rows, desc=f'{split} shard {k + 1}/{len(shards)}', mininterval=2, leave=False)
            for rg in range(pf.metadata.num_row_groups):
                t = pf.read_row_group(rg)
                cot = {c: t.column(c).to_pylist() for c in COT_MANIFEST if c in t.column_names}
                audio = [a['bytes'] for a in t.column('audio').to_pylist()]
                for i, (y, sr, kenh) in enumerate(ex.map(_doc_bytes, audio)):
                    x = (np.clip(y, -1, 1) * 32767).astype(np.int16)
                    f.write(x.tobytes())
                    hang_manifest.append({c: cot[c][i] for c in cot})
                    thong_tin.append({'bat_dau': vi_tri, 'so_mau': len(x), 'thoi_luong': len(x) / SR, 'sr_goc': sr,
                                      'kenh_goc': kenh, 'bien_do_dinh': float(np.abs(y).max()) if len(y) else 0.0,
                                      'snr_tho': _snr_tho(y)})
                    vi_tri += len(x)
                    tien_do.update(1)
            tien_do.close()
            del pf
            if xoa_parquet:
                os.remove(duong_dan)
            print(f'  {split} shard {k + 1}/{len(shards)} xong · {vi_tri / SR / 3600:.2f} giờ audio tích luỹ', flush=True)

    manifest = pd.DataFrame(hang_manifest)
    manifest['text'] = manifest['text'].fillna('')
    d = f'{_THU_MUC_VIMD}/{split}'
    os.makedirs(d, exist_ok=True)
    manifest[COT_MANIFEST].to_csv(f'{d}/manifest_day_du.csv', index=False, encoding='utf-8')
    bang = pd.concat([manifest[COT_MANIFEST].reset_index(drop=True), pd.DataFrame(thong_tin)], axis=1)
    shutil.move(tam, pcm)
    bang.to_csv(bang_csv, index=False, encoding='utf-8')
    print(f'{split}: {len(bang)} câu · {vi_tri / SR / 3600:.2f} giờ · {os.path.getsize(pcm) / 1e9:.2f} GB -> {pcm}')
    return bang


def _doc_bang(duong_dan):
    bang = pd.read_csv(duong_dan)
    bang['text'] = bang['text'].fillna('')
    return bang


_BO_NHO = {}


def tai_audio(split):
    """(mảng int16 toàn split, bảng). Giữ trong RAM cho cả phiên."""
    if split not in _BO_NHO:
        bang = dong_goi_audio(split)
        # memmap: không nạp cả file (train ~9 GB) vào RAM, hệ điều hành tự cache phần đang đọc
        audio = np.memmap(f'{_THU_MUC_16K}/{split}_16k.pcm', dtype=np.int16, mode='r')
        assert len(audio) == int(bang.so_mau.sum()), f'file audio {split} không khớp bảng — gói lại'
        print(f'Audio {split}: {len(bang)} câu · {audio.nbytes / 1e9:.2f} GB (memmap)')
        _BO_NHO[split] = (audio, bang)
    return _BO_NHO[split]


def lay_audio(audio, dong):
    """float32 của một câu (dong = một hàng của bảng, có bat_dau/so_mau)."""
    return np.asarray(audio[dong.bat_dau: dong.bat_dau + dong.so_mau], dtype=np.float32) / 32768.0


def cat_doan(y, toi_da=30.0, tim_tu=20.0):
    """Whisper nghe tối đa 30 s/lần. Câu dài hơn thì cắt ở chỗ lặng nhất trong khoảng giây 20–30."""
    doan, dau, toi_da_mau, khung = [], 0, int(toi_da * SR), int(0.1 * SR)
    while len(y) - dau > toi_da_mau:
        a, b = dau + int(tim_tu * SR), dau + toi_da_mau
        so_khung = (b - a) // khung
        nang_luong = (y[a:a + so_khung * khung].reshape(so_khung, khung) ** 2).mean(1)
        cat = a + int(np.argmin(nang_luong)) * khung + khung // 2
        doan.append(y[dau:cat])
        dau = cat
    doan.append(y[dau:])
    return doan


# ═══════════════════════════════════════════════════════════════════════════
# Tập con
# ═══════════════════════════════════════════════════════════════════════════
def tap_con_can_bang(bang, so_cau_moi_vung, seed=0):
    """n câu mỗi vùng, ngẫu nhiên nhưng cố định theo seed. Dùng cho hiệu chuẩn / bản đồ độ nhạy."""
    phan = [g.sample(n=min(so_cau_moi_vung, len(g)), random_state=seed) for _, g in bang.groupby('region', sort=True)]
    return pd.concat(phan).reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════════════
# Dataset cho fine-tune phục hồi
# ═══════════════════════════════════════════════════════════════════════════
class TapHuanLuyen:
    """Dataset PyTorch: (input_features 80×3000, labels). Câu > 30 s bị cắt bớt phần sau (chỉ dùng để học).

    toc_do: danh sách hệ số tốc độ để chọn ngẫu nhiên mỗi lần lấy mẫu (speed perturbation kiểu Kaldi: 0.9 / 1.0 / 1.1,
    đổi cả cao độ) — tăng cường dữ liệu rẻ nhất cho tập nhỏ. Trống/None = không đổi.
    """

    def __init__(self, split, processor, bang=None, toi_da_giay=30.0, toc_do=None):
        import torch  # noqa: F401
        self.audio, bang_day_du = tai_audio(split)
        self.bang = (bang if bang is not None else bang_day_du).reset_index(drop=True)
        self.processor = processor
        self.toi_da_mau = int(toi_da_giay * SR)
        self.toc_do = [float(t) for t in toc_do] if toc_do else None

    def __len__(self):
        return len(self.bang)

    def __getitem__(self, i):
        import random   # DataLoader gieo hạt riêng cho từng worker (numpy thì không chắc) -> dùng random
        dong = self.bang.iloc[i]
        y = lay_audio(self.audio, dong)
        if self.toc_do:
            t = random.choice(self.toc_do)
            if t != 1.0:
                import librosa
                # coi audio gốc như được ghi ở SR·t rồi đưa về SR: dài ra 1/t lần, cao độ đổi theo
                y = librosa.resample(y, orig_sr=int(SR * t), target_sr=SR, res_type='soxr_hq')
        y = y[: self.toi_da_mau]
        dac_trung = self.processor.feature_extractor(y, sampling_rate=SR, return_tensors='np').input_features[0]
        nhan = self.processor.tokenizer(dong.text).input_ids
        return {'input_features': dac_trung, 'labels': nhan}


class GomLo:
    """Gom batch: pad nhãn bằng -100 (bỏ qua khi tính loss), bỏ token bắt đầu vì mô hình tự thêm."""

    def __init__(self, processor, decoder_start_token_id, anh_xa_nhan=None):
        self.processor = processor
        self.bat_dau = decoder_start_token_id
        self.anh_xa_nhan = anh_xa_nhan   # dùng khi từ vựng đã cắt: id cũ -> id mới

    def __call__(self, lo):
        import torch
        x = torch.tensor(np.stack([m['input_features'] for m in lo]))
        nhan = self.processor.tokenizer.pad([{'input_ids': m['labels']} for m in lo], return_tensors='pt')
        y = nhan['input_ids'].masked_fill(nhan['attention_mask'].ne(1), -100)
        if (y[:, 0] == self.bat_dau).all():
            y = y[:, 1:]
        if self.anh_xa_nhan is not None:
            mask = y != -100
            y = torch.where(mask, torch.as_tensor(self.anh_xa_nhan)[y.clamp(min=0)], y)
        return {'input_features': x, 'labels': y}
