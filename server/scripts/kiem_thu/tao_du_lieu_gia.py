"""Dựng thư mục khkt giả + mô hình Whisper tí hon (12/12 tầng, d_model 64) để chạy thử pipeline trên CPU."""
import os, shutil, sys, random
import numpy as np, pandas as pd, soundfile as sf, torch
from transformers import WhisperConfig, WhisperForConditionalGeneration, WhisperProcessor, WhisperTokenizer, WhisperFeatureExtractor

GOC = sys.argv[1]
shutil.rmtree(GOC, ignore_errors=True)
rng = random.Random(0)
tu = 'chúng tôi rất mong muốn được xây dựng khu trường mới để làm sao năm học tới đây thì đầy đủ hoà nghĩa quả người việt nam hà nội đà nẵng huế cần thơ'.split()
tinh = {'North': [('01', 'HaNoi'), ('35', 'NinhBinh')], 'Central': [('43', 'DaNang'), ('73', 'QuangBinh')], 'South': [('60', 'DongNai'), ('92', 'CanTho')]}
so = {'train': 8, 'valid': 6, 'test': 6}
for split, n in so.items():
    d = f'{GOC}/data/ViMD_Data/{split}'
    os.makedirs(d, exist_ok=True)
    goc_rows, day_du_rows = [], []
    k = 0
    for vung, ds in tinh.items():
        for _ in range(n):
            ma, ten = ds[k % 2]
            fn = f'{ma}_{k:04d}.wav'
            dai = rng.uniform(1.5, 4.0) if k % 7 else 33.0   # 1 câu > 30 s để thử cắt đoạn
            sr = 16000 if k % 3 else 22050
            y = (np.random.randn(int(dai * sr)) * 0.05).astype(np.float32)
            if k % 5 == 0:
                y = np.stack([y, y], 1)   # stereo
            sf.write(f'{d}/{fn}', y, sr)
            text = ' '.join(rng.choice(tu) for _ in range(rng.randint(6, 14))).capitalize() + '.'
            goc_rows.append({'file_name': fn, 'transcription': text})
            day_du_rows.append({'region': vung, 'province_code': int(ma), 'province_name': ten, 'filename': fn,
                                'speakerID': f's{k // 2}', 'gender': ['Male', 'Female'][k % 2]})
            k += 1
    pd.DataFrame(goc_rows).to_csv(f'{d}/metadata.csv', index=False)
    pd.DataFrame(day_du_rows).to_csv(f'{d}/metadata_day_du.csv', index=False)

# mô hình tí hon với tokenizer thật
tok = WhisperTokenizer.from_pretrained('openai/whisper-tiny')
fe = WhisperFeatureExtractor.from_pretrained('openai/whisper-tiny')
processor = WhisperProcessor(feature_extractor=fe, tokenizer=tok)
for ten, E, D in [('ti_hon_small', 12, 12), ('ti_hon_base', 6, 6), ('ti_hon_tiny', 4, 4)]:
    cfg = WhisperConfig(vocab_size=len(tok), d_model=64, encoder_layers=E, decoder_layers=D, encoder_attention_heads=4,
                        decoder_attention_heads=4, encoder_ffn_dim=128, decoder_ffn_dim=128, max_source_positions=1500,
                        max_target_positions=448, num_mel_bins=80, decoder_start_token_id=tok.convert_tokens_to_ids('<|startoftranscript|>'),
                        eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id, bos_token_id=tok.eos_token_id)
    torch.manual_seed(E)
    m = WhisperForConditionalGeneration(cfg)
    gc = m.generation_config
    gc.lang_to_id = {'<|vi|>': tok.convert_tokens_to_ids('<|vi|>')}
    gc.task_to_id = {'transcribe': tok.convert_tokens_to_ids('<|transcribe|>'), 'translate': tok.convert_tokens_to_ids('<|translate|>')}
    gc.no_timestamps_token_id = tok.convert_tokens_to_ids('<|notimestamps|>')
    gc.is_multilingual = True
    gc.begin_suppress_tokens = [220, tok.eos_token_id]
    gc.suppress_tokens = [1, 2, 7, 8, 9]
    gc.max_new_tokens = 24
    gc.forced_decoder_ids = None
    gc._from_model_config = False
    d = f'{GOC}/model/{ten}'
    m.save_pretrained(d)
    processor.save_pretrained(d)
    print('đã lưu', d)
print('xong dữ liệu giả tại', GOC)
