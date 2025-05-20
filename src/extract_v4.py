from pathlib import Path
import traceback

import torch
import kaldiio
import soundfile
from tqdm import tqdm
from omegaconf import DictConfig

from src.build import build_dataset, build_model
from src.data.preprocess.base import Preprocessor
from src.utils import pad_wav
from src.data.training_batch import SpeakerClassificationDataSample as SCDS


def extract(cfg: DictConfig):
    data_folder = Path(cfg.data_folder)
    wavlist = Path(cfg.wavlist)
    pipeline: Preprocessor = build_dataset(cfg).dataset.pipeline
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
            assert sr == 16000
            if wav.shape[-1] < 16000:
                wav = pad_wav(wav, 16000)
            if wav.shape[-1] > 16000 * 120:
                wav = wav[:16000*120]
            wav = torch.tensor(wav, dtype=torch.float32).unsqueeze_(0)
            wav = pipeline[0].process(SCDS('', '', wav, '')).network_input
            wav = torch.tensor(wav, dtype=torch.float32).reshape(1, 1, -1)
            try:
                embedding = model.extract_embedding(wav.cuda(device=device))
            except FileNotFoundError:
                ferror.write(f'{utt}\n')
                continue
            except Exception as e:
                raise e.with_traceback(traceback.format_exc())
            writer(utt, embedding.cpu().numpy())
