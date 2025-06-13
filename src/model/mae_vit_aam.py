from typing import Optional
from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from omegaconf import DictConfig
from src.utils import print
from hydra.utils import instantiate
from src.module.layer import AttentiveStatPool
from pytorch_lightning import LightningModule
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.module.mae_vit import MaeVitModule, MaeVitModuleConfig
from src.optim.loss.aam_softmax import AAMSoftMaxLoss, AAMSoftMaxLossConfig


def add_weight_decay(model, weight_decay=1e-5, skip_list=()):
    decay = []
    no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue  # frozen weights
        if len(param.shape) == 1 or name.endswith(".bias") or name in skip_list:
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {'params': no_decay, 'weight_decay': 0.},
        {'params': decay, 'weight_decay': weight_decay}]

@dataclass
class MaeVitAamModelConfig(
    MelSpecModuleConfig,
    MaeVitModuleConfig,
    AAMSoftMaxLossConfig
):
    mae_checkpoint: Optional[str] = None
    backend_type: int = 1 
    # 1: use last out, 
    # 2: use weighted_sum of inter output,
    # 3: inter output and multi pooling
    embedding_dim: int = 512
    freeze_encoder: bool = False
    freeze_encoder_steps: int = 0

class MaeVitAamModel(LightningModule):
    def __init__(
        self,
        cfg: MaeVitAamModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.feature = MelSpecModule(cfg)
        self.encoder = MaeVitModule(cfg)
        if cfg.backend_type == 1:
            self.pooling = AttentiveStatPool(cfg.mae_vit_embed_dim, dim=2)
            self.fc = nn.Linear(cfg.mae_vit_embed_dim*2, cfg.embedding_dim)
        elif cfg.backend_type == 2:
            self.layer_weight = nn.Parameter(
                torch.zeros(cfg.mae_vit_depth)
            )
            self.pooling = AttentiveStatPool(cfg.mae_vit_embed_dim, dim=2)
            self.fc = nn.Linear(cfg.mae_vit_embed_dim*2, cfg.embedding_dim)
        elif cfg.backend_type == 3:
            layer_pooling = [
                AttentiveStatPool(cfg.mae_vit_embed_dim, dim=2)
                    for i in range(cfg.mae_vit_depth)
            ]
            self.layer_pooling = nn.ModuleList(layer_pooling)
            self.final_pooling = AttentiveStatPool(cfg.mae_vit_embed_dim*2, dim=2)
            self.fc = nn.Linear(cfg.mae_vit_embed_dim*4, cfg.embedding_dim)
        else:
            raise ValueError(f'invalid backend type: {cfg.backend_type}')
        self.aam = AAMSoftMaxLoss(cfg)
        self.step = 0
    
    def on_train_start(self):
        if self.cfg.freeze_encoder:
            self.encoder.requires_grad_(False)
        
    def on_after_backward(self):
        self.step += 1
        if self.cfg.freeze_encoder:
            if self.step > self.cfg.freeze_encoder_steps:
                self.encoder.requires_grad_(True)

    def chunk_input(self, x: Tensor):
        div = x.shape[-1] // self.cfg.mae_vit_img_size[-1]
        mod = x.shape[-1] % self.cfg.mae_vit_img_size[-1]
        assert mod == 0
        if div == 1:
            return x, 1
        x = x.chunk(div, dim=-1)
        x = torch.cat(x)
        return x, div

    def mean_embedding(self, x: Tensor, div):
        if div == 1:
            return x
        x = torch.stack(x.chunk(div), dim=1).mean(dim=1)
        return x

    def forward(self, x: Tensor, label: Tensor):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x).unsqueeze_(1)
        x, div = self.chunk_input(x)
        
        if self.cfg.backend_type == 1:
            hidden, _, _ = self.encoder.forward_encoder(x, 0)
            hidden = self.pooling(hidden)
        elif self.cfg.backend_type == 2:
            hidden = self.encoder.forward_encoder2(x)
            norm_weights = F.softmax(self.layer_weight, dim=-1).reshape(-1, 1, 1, 1)
            hidden = torch.stack(hidden, dim=0)
            hidden = (norm_weights * hidden).sum(dim=0)
            hidden = self.pooling(hidden)
        elif self.cfg.backend_type == 3:
            hidden = self.encoder.forward_encoder2(x)
            ps = []
            for h, p in zip(hidden, self.layer_pooling):
                ps.append(p(h))
            hidden = torch.stack(ps, dim=1)
            hidden = self.final_pooling(hidden)
        embedding = self.fc(hidden)
        embedding = self.mean_embedding(embedding, div)
        loss, prediction = self.aam(embedding, label)
        return loss, prediction

    def extract_embedding(self, x: Tensor):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x).unsqueeze_(1)
        x, div = self.chunk_input(x)
        if self.cfg.backend_type == 1:
            hidden, _, _ = self.encoder.forward_encoder(x, 0)
            hidden = self.pooling(hidden)
        elif self.cfg.backend_type == 2:
            hidden = self.encoder.forward_encoder2(x)
            norm_weights = F.softmax(self.layer_weight, dim=-1).reshape(-1, 1, 1, 1)
            hidden = torch.stack(hidden, dim=0)
            hidden = (norm_weights * hidden).sum(dim=0)
            hidden = self.pooling(hidden)
        elif self.cfg.backend_type == 3:
            hidden = self.encoder.forward_encoder2(x)
            ps = []
            for h, p in zip(hidden, self.layer_pooling):
                ps.append(p(h))
            hidden = torch.stack(ps, dim=1)
            hidden = self.final_pooling(hidden)
        embedding = self.fc(hidden)
        embedding = self.mean_embedding(embedding, div)
        return embedding
    
    @staticmethod
    def build(
        cfg: MaeVitAamModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = MaeVitAamModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            keys = model.load_state_dict(sd, strict=True)
            print(f'MaeVitAamModel load checkpoint {checkpoint} with {keys}')
        elif cfg.mae_checkpoint is not None:
            mae_checkpoint = torch.load(cfg.mae_checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in mae_checkpoint['state_dict'].items():
                k = k[6:]
                if k.startswith('encoder'):
                    sd[k[8:]] = v
            model.encoder.load_state_dict(sd)
            print(f'use mae vit checkpoint: {cfg.mae_checkpoint}')
        else:
            print('start from scratch')
        return model

    def build_optimizer(
        self, 
        cfg: DictConfig
    ):
        params = add_weight_decay(self, cfg.optim.algo.weight_decay)
        optimizer = instantiate(cfg.optim.algo, params=params)
        scheduler = {
                "scheduler": instantiate(cfg.optim.schedule.scheduler, optimizer=optimizer),
                "monitor": cfg.optim.schedule.monitor,
                "interval": cfg.optim.schedule.interval,
                "frequency": cfg.optim.schedule.frequency,
                "name": cfg.optim.schedule.name,
            }
        scheduler = {k: v for k, v in scheduler.items() if v is not None}
        if cfg.load_optim and cfg.checkpoint is not None:
            ckpt = torch.load(cfg.checkpoint, map_location='cpu')
            k1 = optimizer.load_state_dict(ckpt['optimizer_states'][0])
            k2 = scheduler['scheduler'].load_state_dict(ckpt['lr_schedulers'][0])
            print(f'load optimizer checkpoint: {k1}')
            print(f'load scheduler checkpoint: {k2}')

        return optimizer, scheduler
