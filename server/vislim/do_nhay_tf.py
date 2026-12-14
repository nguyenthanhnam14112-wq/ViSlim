"""
Đo độ nhạy bằng teacher forcing (TF) — nhanh, liên tục, KHÔNG bão hoà như WER khi sinh câu.

Vì sao: ở các nấc cắt sâu, bỏ bất kỳ tầng nào cũng làm mô hình "sập" khi sinh câu (WER 80–290), nên xếp hạng theo
WER chỉ còn là nhiễu (xem log đợt 3). TF đưa nhãn thật vào decoder và đo xác suất mô hình gán cho từng token đúng:
không cần sinh câu, không sập, đo được cả thay đổi rất nhỏ.

Ba đại lượng trên một tập con cố định (lấy từ TRAIN, cân bằng vùng — valid để dành cho đánh giá):
  CE        cross-entropy trung bình mỗi token                                  -> nhận dạng nói chung
  TCE       CE THANH ĐIỆU CÓ ĐIỀU KIỆN: với token có "anh em cùng âm khác thanh"   -> riêng khả năng nghe thanh
            (vd ' bảo' ~ ' bao', ' bào', ' báo', ' bạo'), TCE = −log P(đúng thanh | đúng âm nền)
            = −log softmax trên riêng nhóm đó. 45 % token nhãn ViMD thuộc một nhóm như vậy.
  CE_Trung  CE riêng giọng miền Trung (vùng khó nhất)                          -> công bằng phương ngữ

Tiêu chí (đặt TRƯỚC khi chạy đợt 4, không đổi sau khi thấy kết quả — xem cau_hinh.py):
  'thanh'  L = CE/CE0 + LAMBDA_THANH·TCE/TCE0 + LAMBDA_TRUNG·CE_Trung/CE_Trung0      (đề xuất)
  'ce'     L = CE/CE0                                                                  (bỏ phần thanh — ablation)
Độ nhạy của một khối = L(sau khi bỏ khối) − L(trước). Độ quan trọng của một kênh FFN = khai triển Taylor bậc 1
|Σ a·∂L/∂a| (Molchanov 2019) với cùng hàm L.
Tiêu chí MÙ (không nhìn chức năng): 'dolon' (độ lớn trọng số) · 'ngaunhien' (ngẫu nhiên).
"""
import re
from collections import defaultdict

import numpy as np
import torch

from .cau_hinh import LAMBDA_THANH, LAMBDA_TRUNG, SR  # noqa: F401
from .danh_gia import tach_thanh

TIEU_CHI_CHUC_NANG = ('thanh', 'ce')
TIEU_CHI_MU = ('dolon', 'ngaunhien')


# ═══════════════════════════════════════════════════════════════════════════
# Nhóm token "cùng âm nền, khác thanh"
# ═══════════════════════════════════════════════════════════════════════════
def nhom_thanh(processor, so_token, tu_vung=None):
    """-> (grp [so_token] id nhóm hoặc −1, G [số nhóm, tối đa] id thành viên (đệm 0), M mask thành viên).
    tu_vung: TuVung khi mô hình đã cắt từ vựng (id mới -> id cũ để giải mã)."""
    tok = processor.tokenizer
    ids_cu = tu_vung.moi_sang_cu if tu_vung is not None else np.arange(so_token)
    nhom = defaultdict(list)
    for moi, cu in enumerate(ids_cu[:so_token]):
        s = tok.decode([int(cu)])
        m = re.fullmatch(r'( ?)([^\W\d_]+)', s)
        if not m:
            continue
        goc, _ = tach_thanh(m.group(2))
        nhom[(m.group(1), goc)].append(moi)
    ds = [v for v in nhom.values() if len(v) >= 2]
    grp = torch.full((so_token,), -1, dtype=torch.long)
    toi_da = max((len(v) for v in ds), default=1)
    G = torch.zeros((max(len(ds), 1), toi_da), dtype=torch.long)
    M = torch.zeros_like(G, dtype=torch.bool)
    for g, v in enumerate(ds):
        grp[v] = g
        G[g, :len(v)] = torch.as_tensor(v)
        M[g, :len(v)] = True
    return grp, G, M


# ═══════════════════════════════════════════════════════════════════════════
# Tập đo cố định
# ═══════════════════════════════════════════════════════════════════════════
def tap_do(processor, so_cau_moi_vung=40, seed=7, split='train', batch=8, tu_vung=None):
    """Danh sách lô [(input_features, labels, region[])] cố định, cân bằng vùng, câu ≤ 30 s."""
    from .du_lieu import GomLo, TapHuanLuyen, tai_audio, tap_con_can_bang
    _, bang = tai_audio(split)
    bang = bang[bang.thoi_luong <= 30.0]
    bang = tap_con_can_bang(bang, so_cau_moi_vung, seed).reset_index(drop=True)
    ds = TapHuanLuyen(split, processor, bang)
    sot = processor.tokenizer.convert_tokens_to_ids('<|startoftranscript|>')
    gom = GomLo(processor, sot, anh_xa_nhan=None if tu_vung is None else tu_vung.cu_sang_moi)
    lo = []
    for i in range(0, len(ds), batch):
        mau = [ds[k] for k in range(i, min(i + batch, len(ds)))]
        g = gom(mau)
        lo.append((g['input_features'], g['labels'], list(bang.region.iloc[i:i + len(mau)])))
    return lo


# ═══════════════════════════════════════════════════════════════════════════
# Đại lượng TF
# ═══════════════════════════════════════════════════════════════════════════
def _tong_lo(logits, y, vung, nhom):
    """Tổng (chưa chia) trên một lô: ce, n, tce, n_t, ce_trung, n_trung (tensor, giữ gradient)."""
    grp, G, M = nhom
    mask = y != -100
    lp = torch.log_softmax(logits.float(), dim=-1)
    yy = y.clamp(min=0)
    nll = -lp.gather(-1, yy.unsqueeze(-1)).squeeze(-1) * mask          # [B, T]
    ce, n = nll.sum(), mask.sum()
    g = grp.to(y.device)[yy]
    co = mask & (g >= 0)
    if co.any():
        lg = logits[co].float()                                         # [N, V]
        gi = g[co]
        thanh_vien = G.to(y.device)[gi]                                  # [N, K]
        lnh = lg.gather(-1, thanh_vien).masked_fill(~M.to(y.device)[gi], float('-inf'))
        tce = (torch.logsumexp(lnh, -1) - lg.gather(-1, yy[co].unsqueeze(-1)).squeeze(-1)).sum()
        n_t = co.sum()
    else:
        tce, n_t = logits.new_zeros((), dtype=torch.float32), torch.zeros((), dtype=torch.long, device=y.device)
    la_trung = torch.as_tensor([v == 'Central' for v in vung], device=y.device)
    ce_tr = (nll.sum(1) * la_trung).sum()
    n_tr = (mask.sum(1) * la_trung).sum()
    return {'ce': ce, 'n': n, 'tce': tce, 'n_t': n_t, 'ce_trung': ce_tr, 'n_trung': n_tr}


@torch.no_grad()
def do_tf(model, lo, nhom, device=None):
    """{'CE','TCE','CE_Trung'} trung bình trên cả tập đo."""
    device = device or next(model.parameters()).device
    model.eval()
    tong = defaultdict(float)
    for x, y, vung in lo:
        x, y = x.to(device, next(model.parameters()).dtype), y.to(device)
        with torch.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
            logits = model(input_features=x, labels=y).logits
        for k, v in _tong_lo(logits, y, vung, nhom).items():
            tong[k] += float(v)
    return {'CE': tong['ce'] / max(tong['n'], 1), 'TCE': tong['tce'] / max(tong['n_t'], 1),
            'CE_Trung': tong['ce_trung'] / max(tong['n_trung'], 1)}


def gia_tri_L(chi_so, moc, tieu_chi):
    """Hàm mục tiêu L (không thứ nguyên) của một tiêu chí chức năng, chuẩn hoá theo mốc."""
    L = chi_so['CE'] / moc['CE']
    if tieu_chi == 'thanh':
        L += LAMBDA_THANH * chi_so['TCE'] / moc['TCE'] + LAMBDA_TRUNG * chi_so['CE_Trung'] / moc['CE_Trung']
    return L


# ═══════════════════════════════════════════════════════════════════════════
# Độ nhạy TẦNG
# ═══════════════════════════════════════════════════════════════════════════
def _tang(model, phan):
    return (model.model.encoder if phan == 'enc' else model.model.decoder).layers


def diem_tang(model, phan, tieu_chi, lo=None, nhom=None, seed=0):
    """{chỉ số hiện tại: điểm} cho các tầng 1..L−2 (luôn giữ tầng đầu, cuối). Điểm nhỏ = bỏ trước.
    Chức năng: điểm = L(bỏ tầng) − L(gốc). dolon: |W| trung bình của tầng. ngaunhien: số ngẫu nhiên cố định."""
    from .cat_tia import tam_bo_tang
    L = len(_tang(model, phan))
    ung = list(range(1, L - 1))
    if tieu_chi == 'ngaunhien':
        r = np.random.default_rng(seed).random(len(ung))
        return {j: round(float(v), 4) for j, v in zip(ung, r)}, None
    if tieu_chi == 'dolon':
        kq = {}
        for j in ung:
            w = [p.detach().abs().float().mean() for p in _tang(model, phan)[j].parameters() if p.dim() == 2]
            kq[j] = round(float(torch.stack(w).mean()), 6)
        return kq, None
    moc = do_tf(model, lo, nhom)
    L0 = gia_tri_L(moc, moc, tieu_chi)
    kq, chi_tiet = {}, {}
    for j in ung:
        with tam_bo_tang(model, **{phan: [j]}):
            c = do_tf(model, lo, nhom)
        kq[j] = round(gia_tri_L(c, moc, tieu_chi) - L0, 5)
        chi_tiet[j] = {k: round(c[k] - moc[k], 5) for k in c}
    return kq, {'moc': moc, 'delta': chi_tiet}


# ═══════════════════════════════════════════════════════════════════════════
# Độ quan trọng KÊNH FFN
# ═══════════════════════════════════════════════════════════════════════════
def diem_kenh(model, phan, tieu_chi, lo=None, nhom=None, seed=0):
    """[số tầng] × tensor [số kênh] độ quan trọng của từng kênh ẩn FFN (đầu vào fc2). Lớn = giữ."""
    tang = _tang(model, phan)
    if tieu_chi == 'ngaunhien':
        rng = np.random.default_rng(seed)
        return [torch.as_tensor(rng.random(t.fc1.out_features)) for t in tang]
    if tieu_chi == 'dolon':     # chuẩn công nghiệp: ||hàng fc1|| · ||cột fc2||
        return [(t.fc1.weight.detach().float().norm(dim=1) * t.fc2.weight.detach().float().norm(dim=0)).cpu() for t in tang]
    device = next(model.parameters()).device
    moc = do_tf(model, lo, nhom)
    n_tok = sum(int((y != -100).sum()) for _, y, _ in lo)
    grp = nhom[0]
    n_t = sum(int(((y != -100) & (grp[y.clamp(min=0)] >= 0)).sum()) for _, y, _ in lo)
    n_tr = sum(int((y[[v == 'Central' for v in vg]] != -100).sum()) for _, y, vg in lo if any(v == 'Central' for v in vg))
    luu, hook = {}, []

    def bat(li):
        def f(mod, inp):
            a = inp[0]
            if a.requires_grad:
                a.retain_grad()
            luu[li] = a
        return f
    for li, t in enumerate(tang):
        hook.append(t.fc2.register_forward_pre_hook(bat(li)))
    can_grad = [p for p in model.parameters() if not p.requires_grad]
    for p in can_grad:
        p.requires_grad_(True)
    imp = [torch.zeros(t.fc1.out_features, dtype=torch.float64) for t in tang]
    model.eval()
    try:
        for x, y, vung in lo:
            x, y = x.to(device, next(model.parameters()).dtype), y.to(device)
            with torch.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
                logits = model(input_features=x, labels=y).logits
            s = _tong_lo(logits, y, vung, nhom)
            # tổng theo lô / mẫu số toàn tập -> cộng các lô lại = đúng L của cả tập
            Lb = s['ce'] / n_tok / moc['CE']
            if tieu_chi == 'thanh':
                Lb = Lb + LAMBDA_THANH * s['tce'] / max(n_t, 1) / moc['TCE'] \
                        + LAMBDA_TRUNG * s['ce_trung'] / max(n_tr, 1) / moc['CE_Trung']
            model.zero_grad(set_to_none=True)
            Lb.backward()
            for li, a in luu.items():
                if a.grad is not None:
                    imp[li] += (a.grad.float() * a.detach().float()).sum(dim=(0, 1)).abs().double().cpu()
            luu.clear()
    finally:
        for h in hook:
            h.remove()
        for p in can_grad:
            p.requires_grad_(False)
        model.zero_grad(set_to_none=True)
    return imp
