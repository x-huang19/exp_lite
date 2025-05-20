from pathlib import Path

import torch
import kaldiio
import soundfile
from tqdm import tqdm
from omegaconf import DictConfig

from src.build import build_model
from src.utils import pad_wav


def predict(cfg: DictConfig):
    
    gpu_num = int(cfg.gpu_num)
    gpu_id = int(cfg.gpu_id)
    device = f'cuda:{gpu_id}'
    model = build_model(cfg).cuda(device=device).eval()
    x = torch.randn(1, 1, 500*2000).cuda(device=device)
    label = torch.randint(0, 2, (1, 256, 256)).float().cuda(device=device)
    loss, prediction = model(x, label)