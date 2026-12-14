"""
Phục hồi sau khi cắt: fine-tune LoRA trên tập train, có thể kèm chưng cất từ mô hình gốc (thầy).

loss = CE(học_sinh, nhãn) + lambda_kd · KL(thầy ‖ học_sinh)      (Distil-Whisper / BaldWhisper)
Với từ vựng đã cắt, logits của thầy được lấy đúng các token còn giữ rồi chuẩn hoá lại.
"""
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .cau_hinh import THU_MUC, thiet_bi
from .du_lieu import GomLo, TapHuanLuyen

MODULE_LORA = ['q_proj', 'k_proj', 'v_proj', 'out_proj', 'fc1', 'fc2']


def gan_lora(model, r=32, alpha=64, dropout=0.05, chi_decoder=False):
    """Gắn LoRA vào các tầng chiếu attention + FFN. chi_decoder=True: chỉ decoder (encoder giữ nguyên)."""
    from peft import LoraConfig, get_peft_model
    if chi_decoder:   # chuỗi = biểu thức chính quy khớp tên module đầy đủ
        muc_tieu = r'.*decoder\.layers\.\d+\.((self_attn|encoder_attn)\.(q_proj|k_proj|v_proj|out_proj)|fc1|fc2)'
    else:
        muc_tieu = MODULE_LORA
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, bias='none', target_modules=muc_tieu)
    m = get_peft_model(model, cfg)
    m.print_trainable_parameters()
    return m


def _kd_loss(logits_hs, logits_thay, labels, T=2.0, chon=None, khoi=2048):
    """KL(thầy ‖ học sinh) trung bình trên các vị trí có nhãn. chon: chỉ số token giữ lại (khi từ vựng đã cắt).

    Tiết kiệm bộ nhớ: chỉ lấy các vị trí thật (bỏ padding) rồi tính theo khối `khoi` token — logits [16 × 400 × 51.865]
    ở fp32 là 1,3 GB mỗi bản sao, làm cả lúc thì tràn GPU 24 GB.
    """
    mask = labels != -100
    hs = logits_hs[mask]                       # [N, V]
    th = logits_thay[mask]                     # [N, V_thầy]
    if chon is not None:
        th = th[:, chon]
    tong = hs.new_zeros((), dtype=torch.float32)
    for i in range(0, hs.shape[0], khoi):
        with torch.no_grad():
            p_th = F.log_softmax(th[i:i + khoi].float() / T, dim=-1)
        p_hs = F.log_softmax(hs[i:i + khoi].float() / T, dim=-1)
        tong = tong + F.kl_div(p_hs, p_th, log_target=True, reduction='sum')
    return tong / mask.sum().clamp(min=1) * T * T


def bat_spec_augment(model, bat=True, mask_time_prob=0.05, mask_time_length=10, mask_feature_prob=0.05, mask_feature_length=10):
    """SpecAugment có sẵn trong Whisper của transformers (che khoảng thời gian / dải tần trên log-mel, chỉ khi .train()).
    Gọi bat=False trước khi lưu để checkpoint không mang cờ này."""
    goc = model.get_base_model() if hasattr(model, 'get_base_model') else model
    c = goc.config
    c.apply_spec_augment = bat
    c.mask_time_prob, c.mask_time_length, c.mask_time_min_masks = mask_time_prob, mask_time_length, 2
    c.mask_feature_prob, c.mask_feature_length, c.mask_feature_min_masks = mask_feature_prob, mask_feature_length, 0


def dong_bang_encoder(model):
    """Distil-Whisper: encoder giữ nguyên (không học), chỉ decoder học. Trả về số tham số còn học."""
    goc = model.get_base_model() if hasattr(model, 'get_base_model') else model
    for p in goc.model.encoder.parameters():
        p.requires_grad_(False)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def huan_luyen(model, processor, *, ten, thay=None, tu_vung=None, so_buoc=1500, batch_size=16, tich_luy=1,
               lr=1e-4, warmup=100, lambda_kd=1.0, lambda_ce=1.0, T=2.0, danh_gia_moi=300, ham_danh_gia=None,
               tap='train', so_cau=None, seed=0, device=None, fp16=True, checkpoint_hoat=True,
               tang_cuong=False, toc_do=(0.9, 1.0, 1.1), luu_tot_nhat=True, nap_tot_nhat=True):
    """Vòng huấn luyện gọn. model có thể là PeftModel (LoRA) hoặc mô hình thường (full fine-tune).

    loss = lambda_ce · CE + lambda_kd · KL(thầy ‖ học sinh)   (Distil-Whisper dùng 0.8 / 1.0, T = 2)
    tang_cuong: SpecAugment (trên học sinh; thầy nhìn đặc trưng sạch) + biến đổi tốc độ 0.9/1.0/1.1.
    ham_danh_gia(model) -> WER (float) — gọi mỗi `danh_gia_moi` bước, giữ lại trạng thái tốt nhất.
    Trả về dict lịch sử.
    """
    torch.manual_seed(seed)
    device = device or thiet_bi()
    from .du_lieu import tai_audio, tap_con_can_bang
    _, bang = tai_audio(tap)
    bang = bang[bang.thoi_luong <= 30.0]   # câu dài hơn 30 s: audio bị cắt mà nhãn thì không -> bỏ khỏi tập học
    if so_cau:
        bang = tap_con_can_bang(bang, so_cau // 3, seed)
    if len(bang) == 0:
        raise ValueError(f'tập {tap} không có câu nào ≤ 30 s để học')
    batch_size = max(1, min(batch_size, len(bang)))   # tập nhỏ hơn batch (khi chạy thử) thì thu batch lại
    print(f'  tập học: {len(bang)} câu ({bang.thoi_luong.sum() / 3600:.1f} giờ) · {so_buoc} bước × batch {batch_size}×{tich_luy}'
          f' ≈ {so_buoc * batch_size * tich_luy / len(bang):.1f} epoch'
          + (f' · tăng cường: SpecAugment + tốc độ {list(toc_do)}' if tang_cuong else ''))
    if tang_cuong:
        bat_spec_augment(model, True)
    ds = TapHuanLuyen(tap, processor, bang, toc_do=toc_do if tang_cuong else None)
    # Nhãn do tokenizer GỐC sinh ra (id cũ). Bỏ token bắt đầu (id cũ) rồi mới ánh xạ sang id mới nếu đã cắt từ vựng.
    sot_cu = processor.tokenizer.convert_tokens_to_ids('<|startoftranscript|>')
    gom = GomLo(processor, sot_cu, anh_xa_nhan=None if tu_vung is None else tu_vung.cu_sang_moi)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=gom, num_workers=4 if device == 'cuda' else 0,
                    drop_last=len(ds) >= 2 * batch_size,      # bỏ batch lẻ cuối, trừ khi tập quá nhỏ
                    persistent_workers=device == 'cuda')

    # Gradient checkpointing: không giữ toàn bộ kích hoạt của encoder (1500 khung × batch) cho lượt lùi — đổi ~30 % thời gian
    # lấy vài GB bộ nhớ. Bắt buộc với batch 16 trên GPU 24 GB khi LoRA gắn cả encoder.
    goc = model.get_base_model() if hasattr(model, 'get_base_model') else model
    if checkpoint_hoat and hasattr(goc, 'gradient_checkpointing_enable'):
        goc.config.use_cache = False
        goc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    tham_so = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(tham_so, lr=lr, weight_decay=0.01)
    lich = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda b: min(1.0, (b + 1) / warmup) * max(0.0, 0.5 * (1 + math.cos(math.pi * min(1.0, b / so_buoc)))))
    scaler = torch.amp.GradScaler('cuda', enabled=fp16 and device == 'cuda')
    chon = None if tu_vung is None else torch.as_tensor(tu_vung.moi_sang_cu, device=device)
    if thay is not None:
        thay.eval()

    model.train()
    lich_su, buoc, tot_nhat, t0 = [], 0, float('inf'), time.perf_counter()
    thu_muc_tot = f"{THU_MUC['checkpoints']}/{ten}__tot_nhat"
    ten_hoc = {n for n, p in model.named_parameters() if p.requires_grad}
    trang_thai_tot = None
    it = iter(dl)
    while buoc < so_buoc:
        tong_loss = tong_ce = tong_kd = 0.0
        for _ in range(tich_luy):
            try:
                lo = next(it)
            except StopIteration:
                it = iter(dl)
                lo = next(it)
            x, y = lo['input_features'].to(device), lo['labels'].to(device)
            with torch.autocast('cuda', dtype=torch.float16, enabled=fp16 and device == 'cuda'):
                ra = model(input_features=x, labels=y)
                ce = ra.loss
                loss = lambda_ce * ce
                if thay is not None and lambda_kd > 0:
                    with torch.no_grad():
                        lt = thay(input_features=x, labels=y).logits   # cùng cách dịch nhãn với học sinh
                    kd = _kd_loss(ra.logits, lt, y, T, chon)
                    loss = loss + lambda_kd * kd
                    tong_kd += kd.item()
            scaler.scale(loss / tich_luy).backward()
            tong_loss += loss.item()
            tong_ce += ce.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(tham_so, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        lich.step()
        buoc += 1
        if buoc % 20 == 0:
            print(f'  bước {buoc}/{so_buoc} · loss {tong_loss / tich_luy:.3f} (ce {tong_ce / tich_luy:.3f}'
                  + (f', kd {tong_kd / tich_luy:.3f}' if thay is not None else '')
                  + f') · lr {lich.get_last_lr()[0]:.2e} · {(time.perf_counter() - t0) / 60:.1f} phút', flush=True)
        if ham_danh_gia is not None and (buoc % danh_gia_moi == 0 or buoc == so_buoc):
            model.eval()
            if checkpoint_hoat and hasattr(goc, 'gradient_checkpointing_disable'):   # generate cần cache KV
                goc.gradient_checkpointing_disable()
                goc.config.use_cache = True
            wer = ham_danh_gia(model)
            if checkpoint_hoat and hasattr(goc, 'gradient_checkpointing_enable'):
                goc.config.use_cache = False
                goc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            model.train()
            lich_su.append({'buoc': buoc, 'WER': wer, 'loss': tong_loss / tich_luy})
            print(f'  >> bước {buoc}: WER kiểm tra nhanh = {wer:.2f}' + (' (tốt nhất)' if wer < tot_nhat else ''), flush=True)
            if wer < tot_nhat:
                tot_nhat = wer
                trang_thai_tot = {n: p.detach().to('cpu', copy=True) for n, p in model.named_parameters() if n in ten_hoc}
                if luu_tot_nhat and hasattr(model, 'save_pretrained'):
                    model.save_pretrained(thu_muc_tot)   # lưu vết adapter tốt nhất
    model.eval()
    if checkpoint_hoat and hasattr(goc, 'gradient_checkpointing_disable'):
        goc.gradient_checkpointing_disable()
        goc.config.use_cache = True
    if tang_cuong:
        bat_spec_augment(model, False)
    if trang_thai_tot is not None and nap_tot_nhat:   # trả mô hình về trạng thái có WER nhanh tốt nhất
        ket = model.load_state_dict(trang_thai_tot, strict=False)
        assert not ket.unexpected_keys, ket.unexpected_keys
        print(f'  đã nạp lại trạng thái tốt nhất (WER nhanh {tot_nhat:.2f})')
    return {'lich_su': lich_su, 'tot_nhat': tot_nhat, 'thu_muc_tot': thu_muc_tot,
            'phut': round((time.perf_counter() - t0) / 60, 1)}


def gop_lora(model_peft):
    """Trộn LoRA vào trọng số gốc -> mô hình thường (để lượng tử / lưu / xuất)."""
    return model_peft.merge_and_unload().eval()


def tai_lora_tot_nhat(model_goc, thu_muc):
    from peft import PeftModel
    return PeftModel.from_pretrained(model_goc, thu_muc).eval()
