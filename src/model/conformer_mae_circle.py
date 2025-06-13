from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from omegaconf import DictConfig
from src.utils import print
from hydra.utils import instantiate
from src.model.utils import cosine_scheduler
from pytorch_lightning import LightningModule
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.module.conformer import (ConformerMaeModule,
                                      ConformerMaeModuleConfig)
from src.module.layer import AttentiveStatPool
from src.optim.loss.circle_loss import CircleLoss, CircleLossConfig
from src.model.mae_vit import add_weight_decay


@dataclass
class ConformerMaeCircleModelConfig(
    MelSpecModuleConfig,
    ConformerMaeModuleConfig,
    CircleLossConfig
):
    mae_checkpoint: Optional[str] = None
    backend_type: int = 1 
    # 1: use last out, 
    # 2: use weighted_sum of inter output,
    # 3: inter output and multi pooling
    embedding_dim: int = 512
    freeze_encoder: bool = False
    freeze_encoder_steps: int = 100

class ConformerMaeCircleModel(LightningModule):
    def __init__(
        self,
        cfg: ConformerMaeCircleModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.feature = MelSpecModule(cfg)
        self.encoder = ConformerMaeModule(cfg)
        if cfg.backend_type == 1:
            self.pooling = AttentiveStatPool(cfg.conformer_decoder_dim, dim=2)
            self.fc = nn.Linear(cfg.conformer_decoder_dim*2, cfg.embedding_dim)
        elif cfg.backend_type == 2:
            self.layer_weight = nn.Parameter(
                torch.zeros(cfg.conformer_decoder_num_layers)
            )
            self.pooling = AttentiveStatPool(cfg.conformer_decoder_dim, dim=2)
            self.fc = nn.Linear(cfg.conformer_decoder_dim*2, cfg.embedding_dim)
        elif cfg.backend_type == 3:
            layer_pooling = [
                AttentiveStatPool(cfg.conformer_decoder_dim, dim=2)
                    for i in range(cfg.conformer_decoder_num_layers)
            ]
            self.layer_pooling = nn.ModuleList(layer_pooling)
            self.final_pooling = AttentiveStatPool(cfg.conformer_decoder_dim*2, dim=2)
            self.fc = nn.Linear(cfg.conformer_decoder_dim*4, cfg.embedding_dim)
        else:
            raise ValueError(f'invalid backend type: {cfg.backend_type}')
        self.circle = CircleLoss(cfg)
        self.step = 0
        
    def on_train_start(self):
        if self.cfg.freeze_encoder:
            self.encoder.requires_grad_(False)
        
    def on_after_backward(self):
        self.step += 1
        if self.cfg.freeze_encoder:
            if self.step > self.cfg.freeze_encoder_steps:
                self.encoder.requires_grad_(True)

    def forward(self, x: Tensor, label: Tensor):
        embedding = self.extract_embedding(x)
        
        loss, prediction = self.circle(embedding, label)
        return loss, prediction

    def extract_embedding(self, x: Tensor):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x).transpose(1, 2)

        hidden = self.encoder.forward_encoder(x)
        if self.cfg.backend_type == 1:
            hidden = self.pooling(hidden[-1])
        elif self.cfg.backend_type == 2:
            hidden = self.encoder.forward_encoder(x)
            norm_weights = F.softmax(self.layer_weight, dim=-1).reshape(-1, 1, 1, 1)
            hidden = torch.stack(hidden, dim=0)
            hidden = (norm_weights * hidden).sum(dim=0)
            hidden = self.pooling(hidden)
        elif self.cfg.backend_type == 3:
            hidden = self.encoder.forward_encoder(x)
            ps = []
            for h, p in zip(hidden, self.layer_pooling):
                ps.append(p(h))
            hidden = torch.stack(ps, dim=1)
            hidden = self.final_pooling(hidden)
        embedding = self.fc(hidden)
        return embedding

    @staticmethod
    def build(
        cfg: ConformerMaeCircleModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = ConformerMaeCircleModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            keys = model.student.load_state_dict(sd, strict=False)
            print(f'ConformerMaeCircleModel load checkpoint {checkpoint} with {keys}')
        elif cfg.mae_checkpoint is not None:
            mae_checkpoint = torch.load(cfg.mae_checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in mae_checkpoint['state_dict'].items():
                k = k[6:]
                if k.startswith('encoder'):
                    sd[k[8:]] = v
            model.encoder.load_state_dict(sd)
            print(f'use mae checkpoint: {cfg.mae_checkpoint}')
        else:
            print('start from scratch')
        return model

    def build_optimizer(
        self, 
        cfg: DictConfig,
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