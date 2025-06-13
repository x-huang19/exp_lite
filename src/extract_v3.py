from pathlib import Path
import traceback

import torch
import kaldiio
from tqdm import tqdm
from omegaconf import DictConfig
from hydra.utils import instantiate
from torch.utils.data import DataLoader

from src.build import build_model
from src.data.module.eval_dataset import EvalDataModule


def extract(cfg: DictConfig):
    dataset_cfg = instantiate(cfg.data.dataset)
    dataset_cfg.gpu_num = cfg.gpu_num
    dataset_cfg.gpu_id = cfg.gpu_id
    dataset = EvalDataModule(dataset_cfg)
    dataloader = DataLoader(dataset, batch_size=None, num_workers=2)
    print(f'extract {str(dataset)}, gpu_num={cfg.gpu_num}, gpu_id={cfg.gpu_id}')
    embedding = Path(cfg.embedding)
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
        for wav, utt in tqdm(dataset):
            try:
                embedding = model.extract_embedding(wav.cuda(device=device))
            except FileNotFoundError:
                ferror.write(f'{utt}\n')
                continue
            except Exception as e:
                raise e.with_traceback(traceback.format_exc())
            for e, u in zip(embedding, utt):
                writer(u, e.cpu().numpy())


def extract_cls(cfg: DictConfig):
    dataset_cfg = instantiate(cfg.data.dataset)
    dataset_cfg.gpu_num = cfg.gpu_num
    dataset_cfg.gpu_id = cfg.gpu_id
    dataset = EvalDataModule(dataset_cfg)
    dataloader = DataLoader(dataset, batch_size=None, num_workers=2)
    print(f'extract {str(dataset)}, gpu_num={cfg.gpu_num}, gpu_id={cfg.gpu_id}')
    embedding = Path(cfg.embedding)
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
        for wav, utt in tqdm(dataset):
            try:
                embedding = model.extract_cls_embedding(wav.cuda(device=device))
            except RuntimeError:
                ferror.write(f'{utt}\n')
                continue
            for e, u in zip(embedding, utt):
                writer(u, e.cpu().numpy())

