"""
04 · Cắt tỉa có hướng dẫn + phục hồi (fine-tune, kèm chưng cất từ thầy) -> các ứng viên ViSlim.

Bài học từ 02/03: bỏ gần như bất kỳ tầng nào ngoài enc 1–4 / dec 4–6 là mô hình sập (WER ~100) nếu không phục hồi.
=> Phục hồi phải gánh phần chính. Tài liệu (Distil-Whisper, BaldWhisper, TSPAR) đều cần 10–25 epoch; 2 epoch (lần chạy
đầu, 2000 bước) là quá ít. Mặc định giờ: 12000 bước (~12 epoch trên 80 h train) + SpecAugment + biến đổi tốc độ,
loss = 0.8·CE + 1.0·KL (T = 2) như Distil-Whisper.

Quy tắc chọn tầng giữ (Distil-Whisper + bản đồ 02): LUÔN giữ tầng đầu và tầng cuối của cả encoder lẫn decoder,
phần còn lại lấy theo độ nhạy giảm dần.

Cú pháp ứng viên (--ung_vien, cách nhau bằng dấu phẩy):
    e12_d4          12 enc + 4 dec: {đầu, cuối} + nhạy nhất (cần 02)
    e12_d4_dau      {đầu, cuối} + các tầng đầu tiên (không cần 02)
    e12_d4_gop      gộp cặp decoder kề nhau (BaldWhisper) rồi giữ đầu+cuối+nhạy
    e12_d4_dan      CẮT DẦN: decoder 12 -> 8 -> 6 -> 4 (và encoder nếu cần: 12 -> 10 -> 8), mỗi nấc đo lại độ nhạy trên
                    mô hình hiện tại, bỏ tầng rẻ nhất, học một phần ngân sách bước rồi mới cắt tiếp
                    (iterative importance-guided pruning)
    e12_d2          Distil-Whisper: chỉ tầng đầu và cuối của decoder
    e12_d12         không cắt (đủ tầng của small) — đối chứng "fine-tune không nén" cùng công thức
  ĐỢT 4 — cắt dần (tầng + kênh FFN encoder), chỉ khác nhau ở TIÊU CHÍ chọn cái bỏ (cùng lịch, cùng công thức học):
    e12f50_d4_thanh     giữ 50 % kênh FFN encoder, decoder 12 -> 4; tiêu chí CÓ NHẬN BIẾT THANH ĐIỆU (đề xuất)
    e12f50_d4_ce        cùng như trên nhưng chỉ CE (mù thanh) — tách riêng đóng góp của thành phần thanh điệu
    e12f50_d4_dolon     MÙ: độ lớn trọng số (chuẩn công nghiệp)
    e12f50_d4_ngaunhien MÙ: ngẫu nhiên (mốc sàn)
    (f bỏ trống = giữ đủ kênh; đo độ nhạy bằng teacher forcing trên tập con TRAIN — vislim/do_nhay_tf.py)
  --qat q4_k: sau khi học xong, học thêm --buoc_qat bước với lượng tử giả (QAT) -> checkpoint <tên>_qat-q4k
  --tu_checkpoint <tên>: không cắt/học lại, chỉ chạy QAT trên checkpoint có sẵn (vd đối chứng "chỉ lượng tử" + QAT)
Thầy: mặc định là mô hình gốc (small). --thay vinai/PhoWhisper-medium để chưng cất từ thầy lớn hơn; tên checkpoint
được thêm hậu tố _thay-medium.
Học sinh: mặc định small. --hoc_sinh vinai/PhoWhisper-base (hoặc tiny, medium) để làm đối chứng cùng công thức:
    không cắt (đủ tầng)  -> checkpoints/ft_<mô hình>_thay-...     (đối thủ đã fine-tune trên ViMD, cho tiêu chí TỐT)
    có cắt               -> checkpoints/nano-<cỡ>_<ứng viên>_...   (vd nén thẳng medium xuống cỡ ViSlim)
Bản đồ độ nhạy 02 chỉ đúng cho small; với học sinh khác chỉ nên dùng kiểu _dan (tự đo độ nhạy) hoặc _dau.
"""
from _chung import tham_so, wer_nhanh, tap_nhanh, ten_tap

import copy
import gc
import os
import re

import pandas as pd
import torch

from vislim import cat_tia, danh_gia, do_nhay_tf, luong_tu, mo_hinh, nhat_ky, phuc_hoi
from vislim.cau_hinh import MO_HINH_GOC, NGUONG_TANG_WER, THU_MUC

args = tham_so('Cắt tỉa + phục hồi',
               ung_vien=(str, 'e12_d6,e12_d4,e12_d3,e10_d4', 'danh sách ứng viên'),
               so_buoc=(int, 12000, 'số bước huấn luyện mỗi ứng viên (mỗi bước = batch_hl × tich_luy câu)'),
               batch_hl=(int, 8, 'batch size huấn luyện'),
               tich_luy=(int, 2, 'số batch tích luỹ gradient trước mỗi lần cập nhật'),
               lr=(float, 0.0, 'learning rate (0 = tự chọn: 5e-5 fine-tune toàn bộ, 1e-4 khi đóng băng encoder / LoRA)'),
               lora=(bool, False, 'phục hồi bằng LoRA thay vì fine-tune toàn bộ (nhẹ hơn, thường yếu hơn)'),
               r=(int, 32, 'hạng LoRA (khi --lora)'),
               lambda_kd=(float, 1.0, 'trọng số chưng cất KL (0 = tắt)'),
               lambda_ce=(float, 0.8, 'trọng số CE với nhãn thật'),
               thay=(str, '', 'mô hình thầy trên Hugging Face (trống = chính mô hình học sinh chưa cắt)'),
               hoc_sinh=(str, '', 'mô hình học sinh trên Hugging Face (trống = PhoWhisper-small gốc)'),
               dong_bang_encoder=(bool, False, 'không học encoder (Distil-Whisper); chỉ decoder học'),
               khong_tang_cuong=(bool, False, 'tắt SpecAugment + biến đổi tốc độ'),
               chi_decoder=(bool, False, 'LoRA chỉ ở decoder (khi --lora)'),
               khong_phuc_hoi=(bool, False, 'chỉ cắt, không huấn luyện (đối chứng "cắt mù")'),
               qat=(str, '', 'định dạng cho QAT sau khi học (vd q4_k, q3_k); trống = không QAT'),
               buoc_qat=(int, 2000, 'số bước QAT'),
               lr_qat=(float, 2e-5, 'learning rate QAT'),
               tu_checkpoint=(str, '', 'chỉ chạy QAT trên checkpoint có sẵn (bỏ qua --ung_vien)'),
               so_cau_do=(int, 40, 'số câu/vùng của tập đo độ nhạy teacher forcing (lấy từ train)'),
               seed_mu=(int, 0, 'hạt giống cho tiêu chí ngẫu nhiên'))
KQ = nhat_ky.bat_dau('04_cat_va_phuc_hoi', vars(args))
so_buoc = 30 if args.nhanh else args.so_buoc
lr = args.lr or (1e-4 if (args.lora or args.dong_bang_encoder) else 5e-5)
n_nhanh = 5 if args.nhanh else 30
tang_cuong = not args.khong_tang_cuong
hau_to_thay = (f"_thay-{args.thay.split('/')[-1].split('-')[-1].lower()}" if args.thay else '') + ('_nhanh' if args.nhanh else '')
HOC_SINH = args.hoc_sinh or MO_HINH_GOC
TEN_HS = HOC_SINH.split('/')[-1].lower()          # 'phowhisper-base'

f02 = f"{THU_MUC['results']}/02_ban_do_do_nhay/ban_do_do_nhay.csv"
thu_tu = {}
if HOC_SINH != MO_HINH_GOC:
    print(f'học sinh {HOC_SINH}: KHÔNG dùng bản đồ độ nhạy 02 (đo trên small)')
elif os.path.exists(f02):
    b02 = pd.read_csv(f02)
    thu_tu = {p: b02[b02.phan == p].sort_values('dWER').tang.tolist() for p in ['encoder', 'decoder']}
    print('thứ tự bỏ (rẻ trước) — encoder:', thu_tu['encoder'], '· decoder:', thu_tu['decoder'])


def chon_giu(k, so_tang, thu_tu_nhay=None):
    """k tầng giữ lại (chỉ số gốc): luôn có tầng đầu (0) và tầng cuối; phần còn lại theo độ nhạy giảm dần
    (thu_tu_nhay: rẻ -> đắt) hoặc theo thứ tự tầng nếu không có bản đồ."""
    giu = {0, so_tang - 1} if k >= 2 else {0}
    ung = list(reversed(thu_tu_nhay)) if thu_tu_nhay else list(range(so_tang))   # đắt nhất trước
    for t in ung:
        if len(giu) >= k:
            break
        giu.add(int(t))
    return sorted(giu)


def dung_ung_vien(ten, goc):
    """Trả về (model đã cắt, mô tả dict) theo tên ứng viên. Kiểu 'dan' chỉ cắt encoder ở đây; decoder cắt dần lúc học."""
    m = re.fullmatch(r'e(\d+)(?:f(\d+))?_d(\d+)(?:_(dau|gop|dan|thanh|ce|dolon|ngaunhien))?', ten)
    assert m, f'tên ứng viên không hợp lệ: {ten}'
    ke, kf, kd, kieu = int(m.group(1)), int(m.group(2) or 100), int(m.group(3)), m.group(4)
    assert kf == 100 or kieu in TIEU_CHI_MOI, 'cắt kênh FFN (fNN) chỉ dùng với tiêu chí đợt 4'
    model = copy.deepcopy(goc)
    E, D = model.config.encoder_layers, model.config.decoder_layers
    if kieu in TIEU_CHI_MOI:
        enc, dec = list(range(E)), list(range(D))
        cach = (f'cắt dần theo tiêu chí "{kieu}": encoder {E} -> {ke} tầng, FFN encoder giữ {kf} %, decoder {D} -> {kd}'
                f' (độ nhạy teacher forcing, đo lại mỗi nấc)')
    elif kieu == 'gop':
        model = cat_tia.gop_tang(model, 'decoder', [(i, i + 1) for i in range(0, D - 1, 2)])
        # sau khi gộp còn D/2 tầng (chỉ số mới 0..D/2-1); độ nhạy của cặp lấy theo tầng đầu cặp
        nhay_cap = sorted(range(D // 2), key=lambda c: thu_tu['decoder'].index(2 * c)) if thu_tu else None
        dec = chon_giu(kd, D // 2, nhay_cap)
        enc = chon_giu(ke, E, thu_tu.get('encoder'))
        cach = 'gộp cặp decoder rồi giữ đầu+cuối+nhạy'
    elif kieu == 'dan':
        enc, dec = list(range(E)), list(range(D))      # cắt trong lúc học
        cach = f'cắt dần encoder {E} -> {ke}, decoder {D} -> {kd} (đo lại độ nhạy mỗi nấc)'
    elif kieu == 'dau' or not thu_tu:
        enc, dec = chon_giu(ke, E), chon_giu(kd, D)
        cach = 'giữ đầu + cuối + các tầng đầu tiên'
    else:
        enc, dec = chon_giu(ke, E, thu_tu['encoder']), chon_giu(kd, D, thu_tu['decoder'])
        cach = 'giữ đầu + cuối + nhạy nhất (bản đồ 02)'
    model = cat_tia.giu_tang(model, enc=enc, dec=dec)
    return model, {'ung_vien': ten, 'enc_giu': enc, 'dec_giu': dec, 'enc_muc_tieu': ke, 'dec_muc_tieu': kd, 'kieu': kieu,
                   'ffn_phan_tram': kf,
                   'cach': cach, 'tham_so_trieu': round(mo_hinh.dem_tham_so(model) / 1e6, 1)}


def ten_checkpoint(ten, E, D):
    """vislim_<ứng viên> (học sinh small) · ft_<mô hình> (không cắt) · nano-<cỡ>_<ứng viên> (học sinh khác, có cắt)."""
    m = re.fullmatch(r'e(\d+)(f\d+)?_d(\d+)(?:_\w+)?', ten)
    khong_cat = m and int(m.group(1)) >= E and int(m.group(3)) >= D and not m.group(2)
    if khong_cat:
        goc = f'ft_{TEN_HS}'
    elif HOC_SINH == MO_HINH_GOC:
        goc = f'vislim_{ten}'
    else:
        goc = f'nano-{TEN_HS.split("-")[-1]}_{ten}'
    return goc + ('_cat_mu' if args.khong_phuc_hoi else '') + hau_to_thay


def nhom_cua(ten_ck):
    if args.khong_phuc_hoi:
        return 'B·cắt mù'
    if ten_ck.startswith('ft_') and '_qat-' in ten_ck:
        return 'B·chỉ lượng tử QAT'
    if ten_ck.startswith('ft_'):
        return 'A·gốc FT' if 'small' in ten_ck else 'B·cùng cỡ FT'
    return 'B·nano' if ten_ck.startswith('nano-') else 'A·ViSlim'


def cac_nac(E, ke, D, kd):
    """Các nấc (encoder, decoder) khi cắt dần. Decoder 24/12 -> 12 -> 8 -> 6 -> 4 -> 3 -> 2, encoder -> 16 -> 12 -> 10
    -> 8 -> 6, mỗi phần dừng ở mục tiêu; phần hết nấc sớm thì giữ nguyên ở các nấc sau."""
    em = [l for l in (16, 12, 10, 8, 6) if ke < l < E] + ([ke] if ke < E else [])
    dm = [l for l in (12, 8, 6, 4, 3, 2) if kd < l < D] + ([kd] if kd < D else [])
    n = max(len(em), len(dm), 1)
    em += [em[-1] if em else E] * (n - len(em))
    dm += [dm[-1] if dm else D] * (n - len(dm))
    return list(zip(em, dm))


TIEU_CHI_MOI = do_nhay_tf.TIEU_CHI_CHUC_NANG + do_nhay_tf.TIEU_CHI_MU


def cac_nac_moi(E, ke, D, kd, F, kf):
    """Các nấc (encoder tầng, decoder tầng, số kênh FFN encoder) khi cắt dần tầng + kênh. Kênh: F -> 75 % -> mục tiêu."""
    em = [l for l in (16, 12, 10, 8, 6) if ke < l < E] + ([ke] if ke < E else [])
    dm = [l for l in (12, 8, 6, 4, 3, 2) if kd < l < D] + ([kd] if kd < D else [])
    fm = [x for x in (int(0.75 * F),) if kf < x < F] + ([kf] if kf < F else [])
    n = max(len(em), len(dm), len(fm), 1)
    em += [em[-1] if em else E] * (n - len(em))
    dm += [dm[-1] if dm else D] * (n - len(dm))
    fm += [fm[-1] if fm else F] * (n - len(fm))
    return list(zip(em, dm, fm))


_TAP_DO = {}


def tap_do_tf(processor, so_token):
    """Tập đo teacher forcing + nhóm thanh (dựng một lần)."""
    if not _TAP_DO:
        _TAP_DO['lo'] = do_nhay_tf.tap_do(processor, 3 if args.nhanh else args.so_cau_do, seed=7,
                                          split='valid' if args.nhanh else 'train', batch=8)
        _TAP_DO['nhom'] = do_nhay_tf.nhom_thanh(processor, so_token)
        print(f"  tập đo TF: {sum(len(v) for _, _, v in _TAP_DO['lo'])} câu · {len(_TAP_DO['nhom'][1])} nhóm thanh")
    return _TAP_DO['lo'], _TAP_DO['nhom']


def chay_qat(model, ten_qat):
    """Học thêm với lượng tử giả (STE), cùng thầy + tăng cường. Trả về (model đã gỡ lượng tử giả, lịch sử)."""
    for p in model.parameters():
        p.requires_grad_(True)
    so = luong_tu.gan_qat(model, args.qat)
    print(f'  QAT {args.qat}: {so} ma trận · {args.buoc_qat} bước · lr {args.lr_qat:.0e}', flush=True)
    sb = 20 if args.nhanh else args.buoc_qat
    ham = lambda m: wer_nhanh(m, processor, n_nhanh, ten='04_qat', batch=args.batch)['WER']
    ls = phuc_hoi.huan_luyen(model, processor, ten=ten_qat, thay=thay, so_buoc=sb, batch_size=args.batch_hl,
                             tich_luy=args.tich_luy, lr=args.lr_qat, warmup=max(20, sb // 20),
                             lambda_kd=args.lambda_kd, lambda_ce=args.lambda_ce, danh_gia_moi=max(20, sb // 8),
                             ham_danh_gia=ham, so_cau=300 if args.nhanh else None, tap='valid' if args.nhanh else 'train',
                             tang_cuong=tang_cuong, luu_tot_nhat=False)
    luong_tu.go_qat(model)
    return model.eval(), ls


def do_nhay(model, processor, phan, n):
    """ΔWER (tập con n câu/vùng) khi bỏ từng tầng hiện tại của 'enc' hoặc 'dec', trừ tầng đầu và cuối.
    Trả về {chỉ số hiện tại: ΔWER}."""
    model.eval()
    goc = wer_nhanh(model, processor, n, ten='04_nhay', batch=args.batch)['WER']
    L = len((model.model.encoder if phan == 'enc' else model.model.decoder).layers)
    kq = {}
    for j in range(1, L - 1):
        with cat_tia.tam_bo_tang(model, **{phan: [j]}):
            kq[j] = round(float(wer_nhanh(model, processor, n, ten='04_nhay', batch=args.batch)['WER'] - goc), 2)
    return kq


def chuan_bi_hoc(model):
    """Bật/tắt gradient theo tuỳ chọn; trả về (đối tượng học, mô tả)."""
    if args.lora:
        hs = phuc_hoi.gan_lora(model, r=args.r, alpha=2 * args.r, chi_decoder=args.chi_decoder)
        return hs, f'LoRA r={args.r}'
    for p in model.parameters():
        p.requires_grad_(True)
    if args.dong_bang_encoder:
        so = phuc_hoi.dong_bang_encoder(model)
        return model, f'fine-tune decoder ({so / 1e6:.1f} M tham số, encoder đóng băng)'
    return model, f'fine-tune toàn bộ {mo_hinh.dem_tham_so(model) / 1e6:.1f} M tham số'


def hoc(hs, ten_ck, so_buoc_giai_doan):
    ham = lambda m: wer_nhanh(m, processor, n_nhanh, ten='04_trong_hl', batch=args.batch)['WER']
    return phuc_hoi.huan_luyen(hs, processor, ten=ten_ck, thay=thay, so_buoc=so_buoc_giai_doan, batch_size=args.batch_hl,
                               tich_luy=args.tich_luy, lr=lr, warmup=max(100, so_buoc_giai_doan // 20),
                               lambda_kd=args.lambda_kd, lambda_ce=args.lambda_ce,
                               danh_gia_moi=max(50, so_buoc_giai_doan // 8), ham_danh_gia=ham,
                               so_cau=300 if args.nhanh else None, tap='valid' if args.nhanh else 'train',   # --nhanh: chưa cần train
                               tang_cuong=tang_cuong)


processor, goc = mo_hinh.tai_mo_hinh(HOC_SINH, dtype=torch.float32)
print(f'học sinh: {HOC_SINH} · {mo_hinh.mo_ta(goc)}')
thay = None
if not args.khong_phuc_hoi and args.lambda_kd > 0:
    if args.thay:
        _, thay = mo_hinh.tai_mo_hinh(args.thay, dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
        assert thay.config.vocab_size == goc.config.vocab_size, 'thầy phải cùng từ vựng với học sinh'
        print(f'thầy: {args.thay} · {mo_hinh.dem_tham_so(thay) / 1e6:.0f} M tham số')
    else:
        thay = copy.deepcopy(goc).eval()
        if torch.cuda.is_available():
            thay = thay.half()
    for p in thay.parameters():
        p.requires_grad_(False)
    thay.eval()
bang_goc = danh_gia.doc_bang_ket_qua()
_g = bang_goc[(bang_goc.cau_hinh == 'phowhisper-small_fp32') & (bang_goc.tap == ten_tap(args))] if len(bang_goc) else bang_goc
wer_goc = float(_g['WER_Tất cả'].iloc[0]) if len(_g) else None
print('WER gốc trên valid (từ 01):', wer_goc)

tong_ket = []


def danh_gia_va_ghi(model, ten, ten_ck, tt):
    kq = danh_gia.danh_gia_day_du(model, processor, 'valid', ten_ck, nhom=nhom_cua(ten_ck),
                                  kich_thuoc_mb=mo_hinh.kich_thuoc_mb(model), so_tham_so=mo_hinh.dem_tham_so(model),
                                  ghi_chu=f"enc{tt.get('enc_giu')} dec{tt.get('dec_giu')} ffn{tt.get('ffn_phan_tram', 100)}% "
                                          f"thầy={tt.get('thay', '')}" + (f" qat={tt['qat']}" if tt.get('qat') else ''),
                                  ghi_de=args.ghi_de, batch_size=args.batch, **tap_nhanh(args))
    tc = kq['tong_hop'].set_index('nhom')
    tong_ket.append({'ung_vien': ten, 'checkpoint': ten_ck, 'tham_so_trieu': round(mo_hinh.dem_tham_so(model) / 1e6, 1),
                     'WER_truoc': tt.get('WER_nhanh_truoc_phuc_hoi'), 'WER_valid': tc.loc['Tất cả', 'WER'],
                     'TER': tc.loc['Tất cả', 'TER'], 'gap': kq['khoang_cach'][0],
                     'dWER_vs_goc': None if wer_goc is None else round(tc.loc['Tất cả', 'WER'] - wer_goc, 2)})
    nhat_ky.ghi_json(f'ung_vien__{ten_ck}', tt)


def qat_va_luu(model, ten, ten_ck, tt):
    """QAT trên model (đã học xong) -> lưu <ten_ck>_qat-<định dạng> + đánh giá f16."""
    ten_qat = f"{ten_ck}_qat-{args.qat.replace('_', '')}"
    if os.path.exists(f"{THU_MUC['checkpoints']}/{ten_qat}/model.safetensors") and not args.ghi_de:
        print(f'  đã có {ten_qat} — chỉ đo lại')
        _, mq, tq = mo_hinh.tai_mo_hinh_da_luu(ten_qat)
    else:
        nhat_ky.muc(f'QAT {args.qat}: {ten_ck} -> {ten_qat}')
        mq, ls = chay_qat(model, ten_qat)
        tq = {**tt, 'qat': args.qat, 'buoc_qat': args.buoc_qat, 'lr_qat': args.lr_qat, 'goc_qat': ten_ck,
              'huan_luyen_qat': ls['lich_su'], 'phut_qat': ls['phut'], 'WER_nhanh_qat_tot_nhat': ls['tot_nhat']}
        mo_hinh.luu_mo_hinh(mq, processor, ten_qat, tq)
        print(f'  đã lưu checkpoints/{ten_qat}')
    danh_gia_va_ghi(mq, ten + '+qat', ten_qat, tq)
    return mq


if args.tu_checkpoint:
    assert args.qat, '--tu_checkpoint chỉ dùng cùng --qat'
    nhat_ky.muc(f'QAT trên checkpoint có sẵn: {args.tu_checkpoint}')
    _, m0, t0 = mo_hinh.tai_mo_hinh_da_luu(args.tu_checkpoint)
    qat_va_luu(m0, args.tu_checkpoint, args.tu_checkpoint + ('_nhanh' if args.nhanh else ''), t0)
    del m0

for ten in ([] if args.tu_checkpoint else [t.strip() for t in args.ung_vien.split(',') if t.strip()]):
    nhat_ky.muc(f'Ứng viên {ten}')
    # --nhanh lưu dưới tên riêng (hậu tố _nhanh trong hau_to_thay) để không đè / không bị lần chạy thật đọc nhầm
    ten_ck = ten_checkpoint(ten, goc.config.encoder_layers, goc.config.decoder_layers)
    print(f'  checkpoint: {ten_ck}')
    if os.path.exists(f"{THU_MUC['checkpoints']}/{ten_ck}/model.safetensors") and not args.ghi_de:
        print('  đã có checkpoint — bỏ qua huấn luyện, chỉ đo lại (dùng --ghi_de để huấn luyện lại)')
        processor_x, model, tt = mo_hinh.tai_mo_hinh_da_luu(ten_ck)
    else:
        model, tt = dung_ung_vien(ten, goc)
        print(f'  {tt["cach"]} · enc {tt["enc_giu"]} · dec {tt["dec_giu"]} · {mo_hinh.mo_ta(model)}')
        tt.update({'so_buoc': so_buoc, 'lr': lr, 'lora_r': args.r if args.lora else None, 'lambda_kd': args.lambda_kd,
                   'lambda_ce': args.lambda_ce, 'thay': args.thay or MO_HINH_GOC, 'full': not args.lora,
                   'dong_bang_encoder': args.dong_bang_encoder, 'tang_cuong': tang_cuong,
                   'batch_hieu_dung': args.batch_hl * args.tich_luy})
        if tt['kieu'] in TIEU_CHI_MOI and not args.khong_phuc_hoi:
            # ── ĐỢT 4: cắt dần tầng + kênh FFN encoder; chỉ TIÊU CHÍ chọn cái bỏ là khác nhau giữa các ứng viên ──
            kieu = tt['kieu']
            lo_do, nhom = tap_do_tf(processor, model.config.vocab_size) if kieu in do_nhay_tf.TIEU_CHI_CHUC_NANG else (None, None)
            F0 = model.config.encoder_ffn_dim
            kf = int(round(F0 * tt['ffn_phan_tram'] / 100 / 64) * 64)
            nac = cac_nac_moi(model.config.encoder_layers, tt['enc_muc_tieu'], model.config.decoder_layers,
                              tt['dec_muc_tieu'], F0, kf)
            trong_so = [1] * (len(nac) - 1) + [2]
            buoc_nac = [max(1, round(so_buoc * w / sum(trong_so))) for w in trong_so]
            print(f'  các nấc (enc, dec, kênh FFN enc): {nac} · số bước mỗi nấc: {buoc_nac}')
            con = {'enc': list(range(model.config.encoder_layers)), 'dec': list(range(model.config.decoder_layers))}
            con_kenh = [list(range(F0)) for _ in con['enc']]          # kênh gốc còn lại ở mỗi tầng encoder còn lại
            tt['giai_doan'] = []
            hs, mo_ta_hoc = chuan_bi_hoc(model)
            print(f'  {mo_ta_hoc} · lr {lr:.0e}')
            for k_nac, ((me, md, mf), sb) in enumerate(zip(nac, buoc_nac)):
                m_goc = hs
                seed = args.seed_mu * 1000 + k_nac
                bo, diem, chi_tiet = {'enc': [], 'dec': []}, {}, {}
                for phan, muc in (('enc', me), ('dec', md)):
                    if muc < len(con[phan]):
                        diem[phan], chi_tiet[phan] = do_nhay_tf.diem_tang(m_goc, phan, kieu, lo_do, nhom, seed=seed)
                        bo[phan] = sorted(sorted(diem[phan], key=diem[phan].get)[: len(con[phan]) - muc])
                        print(f'  nấc e{me}_d{md}_k{mf} · {phan} [{kieu}]: điểm {dict(sorted(diem[phan].items()))} -> bỏ '
                              f'{bo[phan]} = tầng gốc {[con[phan][j] for j in bo[phan]]}', flush=True)
                cat_tia.bo_tang(m_goc, enc=bo['enc'], dec=bo['dec'])
                con_kenh = [c for j, c in enumerate(con_kenh) if j not in set(bo['enc'])]
                for phan in con:
                    con[phan] = [t for j, t in enumerate(con[phan]) if j not in set(bo[phan])]
                kenh_nac = None
                if mf < m_goc.config.encoder_ffn_dim:
                    dk = do_nhay_tf.diem_kenh(m_goc, 'enc', kieu, lo_do, nhom, seed=seed)
                    giu = cat_tia.chon_kenh(dk, mf)
                    cat_tia.cat_kenh_ffn(m_goc, 'enc', giu)
                    con_kenh = [[cl[i] for i in g] for cl, g in zip(con_kenh, giu)]
                    kenh_nac = mf
                    print(f'  nấc e{me}_d{md}_k{mf} · kênh FFN encoder [{kieu}]: giữ {mf}/{len(dk[0])} mỗi tầng', flush=True)
                truoc = wer_nhanh(m_goc, processor, n_nhanh, ten='04_truoc', batch=args.batch)['WER']
                print(f'  sau khi cắt: {mo_hinh.mo_ta(m_goc)} · WER nhanh {truoc:.2f}', flush=True)
                ls = hoc(hs, f'{ten_ck}__nac_e{me}_d{md}_k{mf}', sb)
                tt['giai_doan'].append({'enc_con': me, 'dec_con': md, 'kenh_ffn': mf, 'enc_goc': list(con['enc']),
                                        'dec_goc': list(con['dec']), 'diem': diem, 'chi_tiet_tf': chi_tiet,
                                        'cat_kenh': kenh_nac, 'WER_truoc': truoc, 'so_buoc': sb,
                                        'huan_luyen': ls['lich_su'], 'WER_nhanh_tot_nhat': ls['tot_nhat'], 'phut': ls['phut']})
                print(f'  nấc e{me}_d{md}_k{mf} xong: WER nhanh {truoc:.2f} -> {ls["tot_nhat"]:.2f} ({ls["phut"]} phút)', flush=True)
            tt.update({'enc_giu': list(con['enc']), 'dec_giu': list(con['dec']), 'kenh_ffn_enc_giu': con_kenh,
                       'tham_so_trieu': round(mo_hinh.dem_tham_so(hs) / 1e6, 1),
                       'WER_nhanh_truoc_phuc_hoi': tt['giai_doan'][0]['WER_truoc'],
                       'huan_luyen': [h for g in tt['giai_doan'] for h in g['huan_luyen']],
                       'phut_huan_luyen': sum(g['phut'] for g in tt['giai_doan']),
                       'WER_nhanh_tot_nhat': tt['giai_doan'][-1]['WER_nhanh_tot_nhat'],
                       'lambda_thanh': do_nhay_tf.LAMBDA_THANH, 'lambda_trung': do_nhay_tf.LAMBDA_TRUNG})
            model = hs.eval()
        elif tt['kieu'] == 'dan' and not args.khong_phuc_hoi:
            # ── cắt dần: mỗi nấc đo độ nhạy trên mô hình hiện tại (trước khi cắt), bỏ tầng rẻ nhất, học một phần ngân sách ──
            nac = cac_nac(model.config.encoder_layers, tt['enc_muc_tieu'], model.config.decoder_layers, tt['dec_muc_tieu'])
            trong_so = [1] * (len(nac) - 1) + [2]          # nấc cuối được gấp đôi số bước
            buoc_nac = [max(1, round(so_buoc * w / sum(trong_so))) for w in trong_so]
            print(f'  các nấc (enc, dec): {nac} · số bước mỗi nấc: {buoc_nac}')
            con = {'enc': list(range(model.config.encoder_layers)), 'dec': list(range(model.config.decoder_layers))}  # chỉ số gốc còn lại
            tt['giai_doan'] = []
            hs, mo_ta_hoc = chuan_bi_hoc(model)
            print(f'  {mo_ta_hoc} · lr {lr:.0e}')
            for (me, md), sb in zip(nac, buoc_nac):
                m_goc = hs.get_base_model() if hasattr(hs, 'get_base_model') else hs
                bo, nhay = {'enc': [], 'dec': []}, {}
                for phan, muc in (('enc', me), ('dec', md)):
                    if muc < len(con[phan]):
                        nhay[phan] = do_nhay(m_goc, processor, phan, 5 if args.nhanh else 20)
                        bo[phan] = sorted(sorted(nhay[phan], key=nhay[phan].get)[: len(con[phan]) - muc])
                        print(f'  nấc e{me}_d{md} · {phan}: độ nhạy {dict(sorted(nhay[phan].items()))} -> bỏ (chỉ số hiện tại) '
                              f'{bo[phan]} = tầng gốc {[con[phan][j] for j in bo[phan]]}', flush=True)
                cat_tia.bo_tang(m_goc, enc=bo['enc'], dec=bo['dec'])
                for phan in con:
                    con[phan] = [t for j, t in enumerate(con[phan]) if j not in set(bo[phan])]
                truoc = wer_nhanh(m_goc, processor, n_nhanh, ten='04_truoc', batch=args.batch)['WER']
                ls = hoc(hs, f'{ten_ck}__nac_e{me}_d{md}', sb)
                tt['giai_doan'].append({'enc_con': me, 'dec_con': md, 'enc_goc': list(con['enc']), 'dec_goc': list(con['dec']),
                                        'do_nhay': nhay, 'WER_truoc': truoc, 'so_buoc': sb, 'huan_luyen': ls['lich_su'],
                                        'WER_nhanh_tot_nhat': ls['tot_nhat'], 'phut': ls['phut']})
                print(f'  nấc e{me}_d{md} xong: WER nhanh {truoc:.2f} -> {ls["tot_nhat"]:.2f} ({ls["phut"]} phút)', flush=True)
            dec_goc = con['dec']
            tt.update({'enc_giu': list(con['enc']), 'dec_giu': list(dec_goc), 'tham_so_trieu': round(mo_hinh.dem_tham_so(m_goc) / 1e6, 1),
                       'WER_nhanh_truoc_phuc_hoi': tt['giai_doan'][0]['WER_truoc'],
                       'huan_luyen': [h for g in tt['giai_doan'] for h in g['huan_luyen']],
                       'phut_huan_luyen': sum(g['phut'] for g in tt['giai_doan']),
                       'WER_nhanh_tot_nhat': tt['giai_doan'][-1]['WER_nhanh_tot_nhat']})
            model = phuc_hoi.gop_lora(hs) if args.lora else hs.eval()
        else:
            truoc = wer_nhanh(model, processor, n_nhanh, ten='04_truoc', batch=args.batch)
            tt['WER_nhanh_truoc_phuc_hoi'] = truoc['WER']
            print(f'  WER nhanh TRƯỚC phục hồi: {truoc["WER"]:.2f} (TER {truoc["TER"]:.2f}, gap {truoc["gap"]:+.2f})')
            if not args.khong_phuc_hoi:
                hs, mo_ta_hoc = chuan_bi_hoc(model)
                print(f'  {mo_ta_hoc} · lr {lr:.0e}')
                ls = hoc(hs, ten_ck, so_buoc)
                tt.update({'huan_luyen': ls['lich_su'], 'phut_huan_luyen': ls['phut'], 'WER_nhanh_tot_nhat': ls['tot_nhat']})
                model = phuc_hoi.gop_lora(hs) if args.lora else hs.eval()   # đã ở trạng thái tốt nhất
        mo_hinh.luu_mo_hinh(model, processor, ten_ck, tt)
        print(f'  đã lưu checkpoints/{ten_ck}')
    danh_gia_va_ghi(model, ten, ten_ck, tt)
    if args.qat and not args.khong_phuc_hoi:
        model = qat_va_luu(model, ten, ten_ck, tt)
    del model
    gc.collect()
    torch.cuda.empty_cache()

bang = pd.DataFrame(tong_ket)
print('\n' + bang.to_string(index=False))
nhat_ky.ghi_bang('tong_ket__' + '__'.join(bang.checkpoint), bang)   # mỗi lần chạy một file, không đè nhau
dat = bang[bang.dWER_vs_goc.notna() & (bang.dWER_vs_goc <= NGUONG_TANG_WER)].sort_values('tham_so_trieu') if wer_goc else bang
nhat_ky.ket_thuc(
    f'WER gốc valid: {wer_goc}\n' + bang.to_string(index=False) +
    (f'\n\nỨng viên ĐẠT (ΔWER ≤ {NGUONG_TANG_WER}) nhỏ nhất: {dat.head(1).to_dict("records")}' if len(dat) else
     '\n\nCHƯA ứng viên nào đạt ngưỡng — cân nhắc: tăng --so_buoc, giữ nhiều tầng hơn, cắt dần (_dan), hoặc --thay lớn hơn.'))
