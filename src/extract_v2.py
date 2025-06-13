from pathlib import Path
import traceback
import numpy as np

import torch
import kaldiio
import soundfile
from tqdm import tqdm
from omegaconf import DictConfig

from src.build import build_model
from src.utils import pad_wav

def load_wav(file, min_dur, max_dur, chunk_dur, chunk_num, sample_rate):
    wav, sr = soundfile.read(file)
    assert sr == sample_rate
    min_chunk = int(sr * min_dur)
    max_chunk = int(sr * max_dur)
    chunk_size = int(sr * chunk_dur)
    if wav.shape[-1] < min_chunk:
        wav = pad_wav(wav, min_chunk)
    if wav.shape[-1] > max_chunk:
        wav = wav[:max_chunk]
    startframe = np.linspace(0,wav.shape[-1]-chunk_size,num=chunk_num)
    chunks = np.stack([wav[int(i):int(i)+chunk_size] for i in startframe])

    wav = torch.tensor(chunks, dtype=torch.float32).unsqueeze_(1)
    return wav

def extract(cfg: DictConfig):
    data_folder = Path(cfg.data_folder)
    wavlist = Path(cfg.wavlist)
    sample_rate = int(cfg.sample_rate)
    embedding = Path(cfg.embedding)
    wavdur = float(cfg.wavdur)
    gpu_num = int(cfg.gpu_num)
    gpu_id = int(cfg.gpu_id)
    device = f'cuda:{gpu_id}'
    model = build_model(cfg).cuda(device=device).eval()
    ferror = open(f'{embedding}.error', 'w')
    kwargs = cfg.kwargs
    print(kwargs)

    if embedding.exists():
        return 
    elif not embedding.parent.exists():
        embedding.parent.mkdir(parents=True, exist_ok=True)
    with kaldiio.WriteHelper(f'ark,scp:{embedding}.ark,{embedding}.scp') as writer, \
         torch.no_grad():
        wavlist = [line.strip() for line in open(wavlist)]
        for utt in tqdm(wavlist[gpu_id::gpu_num], miniters=100):
            wav = data_folder / utt
            try:
                wavs = load_wav(wav, 10, 120, wavdur, 10, sample_rate)
                if kwargs is None:
                    embeddings = model.extract_embedding(wavs.cuda(device=device))
                else:
                    embeddings = model.extract_bottleneck(wavs.cuda(device=device), **kwargs)

            except FileNotFoundError:
                ferror.write(f'{utt}\n')
                continue
            except Exception as e:
                raise e.with_traceback(traceback.format_exc())
            writer(utt, embeddings.cpu().numpy())
