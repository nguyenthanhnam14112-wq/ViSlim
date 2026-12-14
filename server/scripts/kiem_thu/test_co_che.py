import torch, numpy as np, sys, copy, warnings, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
warnings.filterwarnings('ignore')
from transformers import WhisperConfig, WhisperForConditionalGeneration, WhisperProcessor, WhisperTokenizer, WhisperFeatureExtractor
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()
from vislim import cat_tia, luong_tu, mo_hinh, phuc_hoi

tok = WhisperTokenizer.from_pretrained('openai/whisper-tiny')
tok.set_prefix_tokens(language='vi', task='transcribe')
fe = WhisperFeatureExtractor.from_pretrained('openai/whisper-tiny')
processor = WhisperProcessor(feature_extractor=fe, tokenizer=tok)
cfg = WhisperConfig(vocab_size=len(tok), d_model=64, encoder_layers=4, decoder_layers=4, encoder_attention_heads=4,
                    decoder_attention_heads=4, encoder_ffn_dim=128, decoder_ffn_dim=128, max_source_positions=1500,
                    max_target_positions=448, num_mel_bins=80,
                    decoder_start_token_id=tok.convert_tokens_to_ids('<|startoftranscript|>'),
                    eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id, bos_token_id=tok.eos_token_id)
torch.manual_seed(0)
model = WhisperForConditionalGeneration(cfg).eval()
gc = model.generation_config
gc.lang_to_id = {'<|vi|>': tok.convert_tokens_to_ids('<|vi|>'), '<|en|>': tok.convert_tokens_to_ids('<|en|>')}
gc.task_to_id = {'transcribe': tok.convert_tokens_to_ids('<|transcribe|>'), 'translate': tok.convert_tokens_to_ids('<|translate|>')}
gc.no_timestamps_token_id = tok.convert_tokens_to_ids('<|notimestamps|>')
gc.is_multilingual = True
gc.begin_suppress_tokens = [220, tok.eos_token_id]
gc.suppress_tokens = [1, 2, 7, 8, 9]
gc.forced_decoder_ids = None
print('mô tả:', mo_hinh.mo_ta(model))

x = torch.randn(2, 80, 3000)
def sinh(m):
    with torch.inference_mode():
        return m.generate(input_features=x, language='vi', task='transcribe', max_new_tokens=8)

ids0 = sinh(model); print('generate gốc OK:', tuple(ids0.shape))

with cat_tia.tam_bo_tang(model, enc=[1], dec=[0, 3]):
    print('tạm bỏ:', model.config.encoder_layers, model.config.decoder_layers, tuple(sinh(model).shape))
assert model.config.encoder_layers == 4 and len(model.model.decoder.layers) == 4
assert torch.equal(sinh(model), ids0), 'sau khi trả lại phải sinh y hệt'
print('trả lại nguyên trạng OK')

m2 = cat_tia.gop_tang(copy.deepcopy(model), 'decoder', [(0, 1), (2, 3)], alpha=0.5)
m2 = cat_tia.bo_tang(m2, enc=[3])
print('gộp+bỏ:', mo_hinh.mo_ta(m2), tuple(sinh(m2).shape))
p0 = model.model.decoder.layers[0].fc1.weight; p1 = model.model.decoder.layers[1].fc1.weight
assert torch.allclose(m2.model.decoder.layers[0].fc1.weight, 0.5 * p0 + 0.5 * p1)
print('gộp = trung bình đúng')

cau = ['xin chào các bạn', 'chúng tôi rất mong muốn được xây dựng khu trường mới', 'hà nội mùa thu']
giu = cat_tia.chon_token_giu(processor, model, cau)
tv = cat_tia.TuVung(giu, cfg.vocab_size)
m3 = cat_tia.cat_tu_vung(copy.deepcopy(model), tv)
print(f'từ vựng: {cfg.vocab_size} -> {len(tv)} · {mo_hinh.mo_ta(m3)}')
assert m3.proj_out.weight.data_ptr() == m3.model.decoder.embed_tokens.weight.data_ptr(), 'phải chung trọng số'
ids3 = sinh(m3)
giai_ma = tv.bo_giai_ma(processor)
print('generate sau cắt từ vựng OK:', tuple(ids3.shape), '| decode:', giai_ma(ids3)[:1])
assert ids3.max() < len(tv)
# Tương đương chặt: logits của mô hình cắt = logits gốc tại đúng các token giữ lại
dec_in = torch.tensor([[tv.moi(t) for t in tok(cau[0]).input_ids[:6]]])
dec_in_cu = torch.tensor([tok(cau[0]).input_ids[:6]])
with torch.inference_mode():
    lg_goc = model(input_features=x[:1], decoder_input_ids=dec_in_cu).logits[..., torch.as_tensor(tv.moi_sang_cu)]
    lg_cat = m3(input_features=x[:1], decoder_input_ids=dec_in).logits
assert torch.allclose(lg_goc, lg_cat, atol=1e-5), 'logits sau cắt từ vựng phải trùng gốc trên token giữ lại'
assert [int(tv.moi_sang_cu[i]) for i in ids3[0].tolist()] == ids0[0].tolist(), 'sinh ra (ánh xạ về id cũ) phải trùng gốc'
print('cắt từ vựng tương đương gốc trên token giữ lại ✓')

d = mo_hinh.luu_mo_hinh(m3, processor, '_thu_cat', {'tu_vung': tv.luu()})
p2, m4, tt = mo_hinh.tai_mo_hinh_da_luu('_thu_cat', device='cpu')
tv2 = cat_tia.TuVung.tai(tt['tu_vung'])
assert torch.equal(sinh(m4), ids3), 'tải lại phải sinh y hệt'
assert m4.proj_out.weight.data_ptr() == m4.model.decoder.embed_tokens.weight.data_ptr(), 'tải lại vẫn phải chung trọng số'
print('lưu/tải lại OK:', mo_hinh.mo_ta(m4))

from vislim.du_lieu import GomLo
sot = tok.convert_tokens_to_ids('<|startoftranscript|>')
gom = GomLo(processor, sot, anh_xa_nhan=tv.cu_sang_moi)
lo = gom([{'input_features': np.random.randn(80, 3000).astype(np.float32), 'labels': tok(c).input_ids} for c in cau[:2]])
print('nhãn sau ánh xạ:', lo['labels'][0][:6].tolist(), '| max', lo['labels'].max().item(), '< V mới', len(tv))
assert lo['labels'].max() < len(tv) and (lo['labels'] == -100).any()
assert lo['labels'][0][0].item() == tv.moi(tok.convert_tokens_to_ids('<|vi|>')), 'nhãn phải bắt đầu bằng <|vi|> (đã bỏ sot)'
ra = m3(input_features=lo['input_features'], labels=lo['labels'])
print('loss OK:', round(ra.loss.item(), 3))

mp = phuc_hoi.gan_lora(copy.deepcopy(m3), r=4, alpha=8, chi_decoder=True)
n_lora = sum(p.numel() for n, p in mp.named_parameters() if 'lora' in n and p.requires_grad)
n_enc_lora = sum(p.numel() for n, p in mp.named_parameters() if 'lora' in n and 'encoder.layers' in n)
assert n_lora > 0 and n_enc_lora == 0, 'chi_decoder: LoRA không được dính encoder'
ra = mp(input_features=lo['input_features'], labels=lo['labels']); ra.loss.backward()
mg = phuc_hoi.gop_lora(mp); print('LoRA gắn/gộp OK:', mo_hinh.mo_ta(mg))
mp2 = phuc_hoi.gan_lora(copy.deepcopy(m3), r=4, alpha=8, chi_decoder=False)
assert sum(p.numel() for n, p in mp2.named_parameters() if 'lora' in n and 'encoder.layers' in n) > 0
thay_logits = torch.randn(2, lo['labels'].shape[1], cfg.vocab_size)
kd = phuc_hoi._kd_loss(m3(input_features=lo['input_features'], labels=lo['labels']).logits, thay_logits, lo['labels'], 2.0, torch.as_tensor(tv.moi_sang_cu))
print('KD loss OK:', round(kd.item(), 3))

if not any(e in torch.backends.quantized.supported_engines for e in ('fbgemm', 'x86', 'qnnpack')):
    print('BỎ QUA INT8: máy này không có engine lượng tử (trên server x86 sẽ có fbgemm)')
    print('\nTẤT CẢ CƠ CHẾ OK (trừ INT8 chưa thử được ở máy này)'); sys.exit(0)
q = luong_tu.int8_dong(m3, chua_proj_out=True)
mods = dict(q.named_modules())
print('int8:', f'{luong_tu.dem_tang_int8(q)} tầng INT8 · proj_out={type(mods["proj_out"]).__name__} · '
      f'{mo_hinh.kich_thuoc_mb(m3):.2f} MB -> {mo_hinh.kich_thuoc_mb(q):.2f} MB', tuple(sinh(q).shape))
assert type(mods['proj_out']) is torch.nn.Linear and luong_tu.la_int8(mods['model.decoder.layers.0.fc1'])
q2 = luong_tu.int8_dong(m3)
assert luong_tu.la_int8(dict(q2.named_modules())['proj_out']) and luong_tu.dem_tang_int8(q2) == luong_tu.dem_tang_int8(q) + 1
assert m3.proj_out.weight.data_ptr() == m3.model.decoder.embed_tokens.weight.data_ptr(), 'mô hình gốc không được bị đổi'
print('\nTẤT CẢ CƠ CHẾ OK')
