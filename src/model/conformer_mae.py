from collections import OrderedDict
from dataclasses import dataclass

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
from src.model.mae_vit import add_weight_decay


@dataclass
class ConformerMaeModelConfig(
    MelSpecModuleConfig,
    ConformerMaeModuleConfig,
):
    pass

class ConformerMaeModel(LightningModule):
    def __init__(
        self,
        cfg: ConformerMaeModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.feature = MelSpecModule(cfg)
        self.encoder = ConformerMaeModule(cfg)
        self.step = 0

    def on_after_backward(self, step):
        self.step += 1

    def forward(self, x: Tensor, *args, **kwargs):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x)
        loss, _, _ = self.encoder(x.transpose(1, 2))
        return loss

    def extract_embedding(self, x: Tensor):
        pass

    @staticmethod
    def build(
        cfg: ConformerMaeModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = ConformerMaeModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            keys = model.student.load_state_dict(sd, strict=False)
            print(f'ConformerMaeModel load checkpoint {checkpoint} with {keys}')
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