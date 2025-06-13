from math import ceil
from pathlib import Path
import traceback

import numpy as np
import torch
import kaldiio
import soundfile
import torch.nn.functional as F
from tqdm import tqdm
from omegaconf import DictConfig

from src.build import build_model, build_pipeline
from src.utils import pad_wav
from torchaudio.functional import resample as ta_resample
from src.data.training_batch import SpeakerClassificationDataSample as SCDS

def pad_tensor(wav: torch.Tensor, tar_len):
    diff = wav.shape[-1] - tar_len
    wav.unsqueeze_(0)
    F.pad(wav, (0, diff), mode='circular')

def extract(cfg: DictConfig):
    data_folder = Path(cfg.data_folder)
    wavlist = Path(cfg.wavlist)
    sample_rate = int(cfg.sample_rate)
    resample = bool(cfg.resample)
    chunk_size = int(float(cfg.wavdur) * sample_rate)
    embedding = Path(cfg.embedding)
    keepdims = cfg.keepdims
    gpu_num = int(cfg.gpu_num)
    gpu_id = int(cfg.gpu_id)
    device = f'cuda:{gpu_id}'
    model = build_model(cfg).cuda(device=device).eval()
    ferror = open(f'{embedding}.error', 'w')

    if embedding.exists():
        return 
    elif not embedding.parent.exists():
        embedding.parent.mkdir(parents=True, exist_ok=True)
    with kaldiio.WriteHelper(f'ark,scp:{embedding}.ark,{embedding}.scp') as writer, \
         torch.no_grad():
        wavlist = [line.strip() for line in open(wavlist)]
        for utt in tqdm(wavlist[gpu_id::gpu_num], miniters=100):
            wav = data_folder / utt
            wav, sr = soundfile.read(wav)
            if sr != sample_rate and not resample:
                raise ValueError(f'wav sr {sr} != target sr {sample_rate}')
            if chunk_size < 0:
                wav = pad_wav(wav, sr*120)
                wav = torch.tensor(wav, dtype=torch.float32).reshape(1, 1, -1)
            else:
                if wav.shape[-1] < chunk_size:
                    wav = pad_wav(wav, chunk_size)
                    wav = torch.tensor(wav, dtype=torch.float32).reshape(1, 1, -1)  
                else:
                    times = min(30, ceil(wav.shape[-1] / chunk_size))
                    wav = pad_wav(wav, times*chunk_size)
                    wav = np.split(wav, times)
                    wav = np.stack(wav)
                    wav = torch.tensor(wav, dtype=torch.float32).unsqueeze_(1)
            if resample:
                wav = ta_resample(wav, sr, sample_rate)
            try:
                embedding = model.extract_embedding(wav.cuda(device=device))
                embedding = embedding.mean(0, keepdims=keepdims)
            except FileNotFoundError:
                ferror.write(f'{utt}\n')
                continue
            except Exception as e:
                raise e.with_traceback(traceback.format_exc())
            writer(utt, embedding.cpu().numpy())

def extract_mask(cfg: DictConfig):
    data_folder = Path(cfg.data_folder)
    wavlist = Path(cfg.wavlist)
    sample_rate = int(cfg.sample_rate)
    resample = bool(cfg.resample)
    chunk_size = int(float(cfg.wavdur) * sample_rate)
    embedding = Path(cfg.embedding)
    keepdims = cfg.keepdims
    gpu_num = int(cfg.gpu_num)
    gpu_id = int(cfg.gpu_id)
    device = f'cuda:{gpu_id}'
    model = build_model(cfg).cuda(device=device).eval()
    ferror = open(f'{embedding}.error', 'w')
    mask_ratio = float(cfg.mask_ratio)

    if embedding.exists():
        return 
    elif not embedding.parent.exists():
        embedding.parent.mkdir(parents=True, exist_ok=True)
    with kaldiio.WriteHelper(f'ark,scp:{embedding}.ark,{embedding}.scp') as writer, \
         torch.no_grad():
        wavlist = [line.strip() for line in open(wavlist)]
        for utt in tqdm(wavlist[gpu_id::gpu_num], miniters=100):
            wav = data_folder / utt
            wav, sr = soundfile.read(wav)
            if sr != sample_rate and not resample:
                raise ValueError(f'wav sr {sr} != target sr {sample_rate}')
            if chunk_size < 0:
                wav = pad_wav(wav, sr*120)
                wav = torch.tensor(wav, dtype=torch.float32).reshape(1, 1, -1)
            else:
                if wav.shape[-1] < chunk_size:
                    wav = pad_wav(wav, chunk_size)
                    wav = torch.tensor(wav, dtype=torch.float32).reshape(1, 1, -1)  
                else:
                    times = min(30, ceil(wav.shape[-1] / chunk_size))
                    wav = pad_wav(wav, times*chunk_size)
                    wav = np.split(wav, times)
                    wav = np.stack(wav)
                    wav = torch.tensor(wav, dtype=torch.float32).unsqueeze_(1)
            if resample:
                wav = ta_resample(wav, sr, sample_rate)
            try:
                embedding = model.extract_masked_embedding(wav.cuda(device=device), ratio=mask_ratio)
                embedding = embedding.mean(0, keepdims=keepdims)
            except FileNotFoundError:
                ferror.write(f'{utt}\n')
                continue
            except Exception as e:
                raise e.with_traceback(traceback.format_exc())
            writer(utt, embedding.cpu().numpy())

def extract_aug(cfg: DictConfig):
    data_folder = Path(cfg.data_folder)
    wavlist = Path(cfg.wavlist)
    sample_rate = int(cfg.sample_rate)
    chunk_size = int(float(cfg.wavdur) * sample_rate)
    embedding = Path(cfg.embedding)
    gpu_num = int(cfg.gpu_num)
    gpu_id = int(cfg.gpu_id)
    device = f'cuda:{gpu_id}'
    model = build_model(cfg).cuda(device=device).eval()
    pipeline = build_pipeline(cfg)
    ferror = open(f'{embedding}.error', 'w')

    if embedding.exists():
        return 
    elif not embedding.parent.exists():
        embedding.parent.mkdir(parents=True, exist_ok=True)
    with kaldiio.WriteHelper(f'ark,scp:{embedding}.ark,{embedding}.scp') as writer, \
         torch.no_grad():
        wavlist = [line.strip() for line in open(wavlist)]
        for utt in tqdm(wavlist[gpu_id::gpu_num], miniters=100):
            wav = data_folder / utt
            wav, sr = soundfile.read(wav)
            assert sr == sample_rate
            if chunk_size < 0:
                if wav.shape[-1] < sample_rate:
                    wav = pad_wav(wav, sample_rate)
                if wav.shape[-1] > sample_rate * 120:
                    wav = wav[:sample_rate*120]
                wav = torch.tensor(wav, dtype=torch.float32).reshape(1, -1)
            else:
                raise('unsupported chunksize > 0')
                if wav.shape[-1] < chunk_size:
                    wav = pad_wav(wav, chunk_size)
                    wav = torch.tensor(wav, dtype=torch.float32).reshape(1, 1, -1)  
                else:
                    times = ceil(wav.shape[-1] / chunk_size)
                    wav = pad_wav(wav, times*chunk_size)
                    wav = np.split(wav, times)
                    wav = np.stack(wav)
                    wav = torch.tensor(wav, dtype=torch.float32).unsqueeze_(1)
            wavs = [wav]
            smp = SCDS('sample', 0, wav)
            for _ in range(cfg.aug_num):
                wavs.append(pipeline[0].process(smp).network_input)
            wavs = torch.concat(wavs).unsqueeze(1)
            try:
                embedding = model.extract_embedding(wavs.cuda(device=device)).cpu().numpy()
                # embedding = embedding.mean(0, keepdims=keepdims)
            except FileNotFoundError:
                ferror.write(f'{utt}\n')
                continue
            except Exception as e:
                raise e.with_traceback(traceback.format_exc())
            suffixes = ['ori'] + [f'{i:02}' for i in range(cfg.aug_num)]
            for suf, emb in zip(suffixes, embedding):
                writer(utt.replace('.wav', f'_{suf}.wav'), emb)

def extract_dino_bottleneck(cfg: DictConfig):
    data_folder = Path(cfg.data_folder)
    wavlist = Path(cfg.wavlist)
    sample_rate = int(cfg.sample_rate)
    chunk_size = int(float(cfg.wavdur) * sample_rate)
    embedding = Path(cfg.embedding)
    gpu_num = int(cfg.gpu_num)
    gpu_id = int(cfg.gpu_id)
    device = f'cuda:{gpu_id}'
    model = build_model(cfg).cuda(device=device).eval()
    ferror = open(f'{embedding}.error', 'w')

    if embedding.exists():
        return 
    elif not embedding.parent.exists():
        embedding.parent.mkdir(parents=True, exist_ok=True)
    with kaldiio.WriteHelper(f'ark,scp:{embedding}.ark,{embedding}.scp') as writer, \
         torch.no_grad():
        wavlist = [line.strip() for line in open(wavlist)]
        for utt in tqdm(wavlist[gpu_id::gpu_num], miniters=100):
            wav = data_folder / utt
            wav, sr = soundfile.read(wav)
            assert sr == sample_rate
            if chunk_size < 0:
                if wav.shape[-1] < sample_rate:
                    wav = pad_wav(wav, sample_rate)
                if wav.shape[-1] > sample_rate * 120:
                    wav = wav[:sample_rate*120]
                wav = torch.tensor(wav, dtype=torch.float32).reshape(1, 1, -1)
            else:
                if wav.shape[-1] < chunk_size:
                    wav = pad_wav(wav, chunk_size)
                    wav = torch.tensor(wav, dtype=torch.float32).reshape(1, 1, -1)  
                else:
                    times = ceil(wav.shape[-1] / chunk_size)
                    wav = pad_wav(wav, times*chunk_size)
                    wav = np.split(wav, times)
                    wav = np.stack(wav)
                    wav = torch.tensor(wav, dtype=torch.float32).unsqueeze_(1)
            try:
                embedding = model.extract_bottleneck(wav.cuda(device=device))
                if embedding.shape[0] > 1:
                    embedding = embedding.mean(0, keepdims=True)
            except FileNotFoundError:
                ferror.write(f'{utt}\n')
                continue
            except Exception as e:
                raise e.with_traceback(traceback.format_exc())
            writer(utt, embedding.cpu().numpy())

def extract_dino_embedding_and_predict(cfg: DictConfig):
    data_folder = Path(cfg.data_folder)
    wavlist = Path(cfg.wavlist)
    sample_rate = int(cfg.sample_rate)
    chunk_size = int(float(cfg.wavdur) * sample_rate)
    keepdims = cfg.keepdims
    embedding = Path(cfg.embedding)
    prediction = embedding.replace('embedding', 'prediction')
    gpu_num = int(cfg.gpu_num)
    gpu_id = int(cfg.gpu_id)
    device = f'cuda:{gpu_id}'
    model = build_model(cfg).cuda(device=device).eval()
    ferror = open(f'{embedding}.error', 'w')

    if embedding.exists():
        return 
    elif not embedding.parent.exists():
        embedding.parent.mkdir(parents=True, exist_ok=True)
    with kaldiio.WriteHelper(f'ark,scp:{embedding}.ark,{embedding}.scp') as writer, \
         open(prediction, 'w') as writer_p, \
         torch.no_grad():
        wavlist = [line.strip() for line in open(wavlist)]
        for utt in tqdm(wavlist[gpu_id::gpu_num], miniters=100):
            wav = data_folder / utt
            wav, sr = soundfile.read(wav)
            assert sr == sample_rate
            if chunk_size < 0:
                if wav.shape[-1] < sample_rate:
                    wav = pad_wav(wav, sample_rate)
                if wav.shape[-1] > sample_rate * 120:
                    wav = wav[:sample_rate*120]
                wav = torch.tensor(wav, dtype=torch.float32).reshape(1, 1, -1)
            else:
                if wav.shape[-1] < chunk_size:
                    wav = pad_wav(wav, chunk_size)
                    wav = torch.tensor(wav, dtype=torch.float32).reshape(1, 1, -1)  
                else:
                    times = ceil(wav.shape[-1] / chunk_size)
                    wav = pad_wav(wav, times*chunk_size)
                    wav = np.split(wav, times)
                    wav = np.stack(wav)
                    wav = torch.tensor(wav, dtype=torch.float32).unsqueeze_(1)
            try:
                embedding, prediction = model.extract_embedding_and_predict(wav.cuda(device=device))
                embedding = embedding.mean(0, keepdims=keepdims)
                pred = pred.softmax(-1).argmax().item()
            except FileNotFoundError:
                ferror.write(f'{utt}\n')
                continue
            except Exception as e:
                raise e.with_traceback(traceback.format_exc())
            writer(utt, embedding.cpu().numpy())
            writer_p.write(f'{utt} {pred}\n')

def extract_dino_bottleneck_and_predict(cfg: DictConfig):
    data_folder = Path(cfg.data_folder)
    wavlist = Path(cfg.wavlist)
    sample_rate = int(cfg.sample_rate)
    chunk_size = int(float(cfg.wavdur) * sample_rate)
    keepdims = cfg.keepdims
    embedding = Path(cfg.embedding)
    prediction = str(embedding).replace('bottleneck', 'prediction')
    gpu_num = int(cfg.gpu_num)
    gpu_id = int(cfg.gpu_id)
    device = f'cuda:{gpu_id}'
    model = build_model(cfg).cuda(device=device).eval()
    ferror = open(f'{embedding}.error', 'w')

    if embedding.exists():
        return 
    elif not embedding.parent.exists():
        embedding.parent.mkdir(parents=True, exist_ok=True)
    with kaldiio.WriteHelper(f'ark,scp:{embedding}.ark,{embedding}.scp') as writer, \
         open(prediction, 'w') as writer_p, \
         torch.no_grad():
        wavlist = [line.strip() for line in open(wavlist)]
        for utt in tqdm(wavlist[gpu_id::gpu_num], miniters=100):
            wav = data_folder / utt
            wav, sr = soundfile.read(wav)
            assert sr == sample_rate
            if chunk_size < 0:
                if wav.shape[-1] < sample_rate:
                    wav = pad_wav(wav, sample_rate)
                if wav.shape[-1] > sample_rate * 120:
                    wav = wav[:sample_rate*120]
                wav = torch.tensor(wav, dtype=torch.float32).reshape(1, 1, -1)
            else:
                if wav.shape[-1] < chunk_size:
                    wav = pad_wav(wav, chunk_size)
                    wav = torch.tensor(wav, dtype=torch.float32).reshape(1, 1, -1)  
                else:
                    times = ceil(wav.shape[-1] / chunk_size)
                    wav = pad_wav(wav, times*chunk_size)
                    wav = np.split(wav, times)
                    wav = np.stack(wav)
                    wav = torch.tensor(wav, dtype=torch.float32).unsqueeze_(1)
            try:
                embedding, prediction = model.extract_bottleneck_and_predict(wav.cuda(device=device))
                embedding = embedding.mean(0, keepdims=keepdims)
                prediction = prediction.softmax(-1).argmax().item()
            except FileNotFoundError:
                ferror.write(f'{utt}\n')
                continue
            except Exception as e:
                raise e.with_traceback(traceback.format_exc())
            writer(utt, embedding.cpu().numpy())
            writer_p.write(f'{utt} {prediction}\n')