"""Tải / lưu / đo mô hình Whisper."""
import io
import json
import os

import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from .cau_hinh import THU_MUC, thiet_bi


def tai_processor(ten_hf):
    p = WhisperProcessor.from_pretrained(ten_hf)
    p.tokenizer.set_prefix_tokens(language='vi', task='transcribe')   # nhãn huấn luyện = đúng prompt lúc nhận dạng
    return p


def tai_mo_hinh(ten_hf, device=None, dtype=torch.float32):
    """(processor, model) đã .eval() trên device (mặc định: GPU nếu có)."""
    device = device or thiet_bi()
    processor = tai_processor(ten_hf)
    model = WhisperForConditionalGeneration.from_pretrained(ten_hf, torch_dtype=dtype).to(device).eval()
    model.generation_config.forced_decoder_ids = None
    return processor, model


def dem_tham_so(model):
    return sum(p.numel() for p in model.parameters())


def kich_thuoc_mb(model):
    """Dung lượng THẬT khi lưu state_dict (MB). Với INT8 động của PyTorch cũng đúng vì lưu tensor đã nén."""
    b = io.BytesIO()
    torch.save(model.state_dict(), b)
    return b.getbuffer().nbytes / 1e6


def mo_ta(model):
    c = model.config
    return (f'enc {c.encoder_layers} tầng · dec {c.decoder_layers} tầng · d_model {c.d_model} · '
            f'vocab {c.vocab_size:,} · {dem_tham_so(model) / 1e6:.1f} M tham số · {kich_thuoc_mb(model):.1f} MB')


def luu_mo_hinh(model, processor, ten, thong_tin=None):
    """Lưu vào checkpoints/<ten>/ (an toàn để tải lại bằng from_pretrained)."""
    d = f"{THU_MUC['checkpoints']}/{ten}"
    # Nếu cờ này = True, lúc tải lại transformers sẽ dựng lại generation_config từ config.json
    # và làm mất lang_to_id / task_to_id đã ánh xạ -> tắt hẳn
    model.generation_config._from_model_config = False
    model.save_pretrained(d, safe_serialization=True)
    processor.save_pretrained(d)
    if thong_tin:
        with open(f'{d}/vislim.json', 'w', encoding='utf-8') as f:
            json.dump(thong_tin, f, ensure_ascii=False, indent=2)
    return d


def tai_mo_hinh_da_luu(ten, device=None, dtype=torch.float32):
    device = device or thiet_bi()
    d = f"{THU_MUC['checkpoints']}/{ten}" if not os.path.isabs(ten) else ten
    processor = tai_processor(d)
    model = WhisperForConditionalGeneration.from_pretrained(d, torch_dtype=dtype).to(device).eval()
    model.generation_config.forced_decoder_ids = None
    tt = {}
    if os.path.exists(f'{d}/vislim.json'):
        with open(f'{d}/vislim.json', encoding='utf-8') as f:
            tt = json.load(f)
    return processor, model, tt
