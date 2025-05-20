from pathlib import Path

import torch
import kaldiio
import soundfile
from tqdm import tqdm
from omegaconf import DictConfig

from src.build import build_model
from src.utils import pad_wav


def predict(cfg: DictConfig):
    data_folder = Path(cfg.data_folder)
    testlist = Path(cfg.testlist)
    chunk_size = int(float(cfg.wavdur) * 16000)
    prediction = Path(cfg.prediction)
    gpu_num = int(cfg.gpu_num)
    gpu_id = int(cfg.gpu_id)
    device = f'cuda:{gpu_id}'
    model = build_model(cfg).cuda(device=device).eval()
    ferror = open(f'{prediction}.error', 'w')

    if prediction.exists():
        return 
    elif not prediction.parent.exists():
        prediction.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad(), open(prediction, 'w') as writer:
        testlist = [line.strip() for line in open(testlist)]
        for utt in tqdm(testlist[gpu_id::gpu_num], miniters=100):
            wav = data_folder / utt
            wav, sr = soundfile.read(wav)
            assert sr == 16000
            if chunk_size < 0:
                if wav.shape[-1] < 16000:
                    wav = pad_wav(wav, 16000)
                if wav.shape[-1] > 16000 * 120:
                    wav = wav[:16000*120]
            else:
                if wav.shape[-1] < chunk_size:
                    wav = pad_wav(wav, chunk_size)
                else:
                    wav = wav[:chunk_size]
            wav = torch.tensor(wav, dtype=torch.float32).reshape(1, 1, -1)
            try:
                pred = model.predict(wav.cuda(device=device))
            except RuntimeError:
                ferror.write(f'{utt}\n')
                continue
            pred = pred.softmax(-1).argmax().item()
            writer.write(f'{utt} {pred}\n')