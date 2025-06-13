from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from omegaconf import DictConfig
from src.utils import print
from hydra.utils import instantiate
from src.model.utils import cosine_scheduler
from pytorch_lightning import LightningModule
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.module.ecapa_tdnn import EcapaTdnnModule, EcapaTdnnModuleConfig
from src.optim.loss.msn_loss import MsnLoss, MsnLossConfig


@dataclass
class EcapaTdnnMsnModelConfig(
    MelSpecModuleConfig,
    EcapaTdnnModuleConfig,
    MsnLossConfig
):
    head_hidden_dim: int = 2048
    head_out_dim: int = 256
    momentum_teacher: int = 0.995
    momentum_scheduler: str = 'cosine'
    manual_optim: bool = False
    max_steps: int = 10000

class Head(nn.Module):
    def __init__(
        self,
        cfg: EcapaTdnnMsnModelConfig
    ):
        super().__init__()
        self.head = nn.Sequential(*[
            nn.Linear(cfg.ecapa_embedding_dim, cfg.head_hidden_dim),
            nn.BatchNorm1d(cfg.head_hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.head_hidden_dim, cfg.head_hidden_dim),
            nn.BatchNorm1d(cfg.head_hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.head_hidden_dim, cfg.head_out_dim)
        ])
    
    def forward(self, x):
        x = self.head(x)
        return x

class EcapaTdnnMsnModel(LightningModule):
    def __init__(
        self,
        cfg: EcapaTdnnMsnModelConfig
    ):
        super().__init__()
        self.feature = MelSpecModule(cfg)
        self.encoder = EcapaTdnnModule(cfg)
        self.student = Head(cfg)
        self.teacher = Head(cfg)
        self.msn = MsnLoss(cfg)

        self.teacher_momentum = cosine_scheduler(cfg.momentum_teacher, 0.999, cfg.max_steps+1,) if cfg.momentum_scheduler == 'cosine' \
            else np.linspace(cfg.momentum_teacher, 0.999, cfg.max_steps+1) if cfg.momentum_scheduler == 'linear' else None
        assert self.teacher_momentum is not None

        self.step = 0
        self.manual_optim = cfg.manual_optim

    def on_train_start(self):
        self.teacher.load_state_dict(self.student.state_dict())
        self.teacher.requires_grad_(False)
    
    def on_after_backward(self) -> None:
        self.step += 1
    
    def on_train_batch_end(self, *args, **kwargs):
        self.update_teacher(self.step)

    def update_teacher(self, step):
        m = self.teacher_momentum[step]
        with torch.no_grad():
            for k, v in zip(self.student.parameters(), self.teacher.parameters()):
                v.data.mul_(m).add_((1 - m) * k.detach().data)

    def forward_backbone(self, x):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x)
        x = self.encoder(x.transpose(1, 2))
        return x

    def forward(self, global_x: Tensor, local_x: Tensor = None, step: int = None):
        assert local_x is not None
        assert step is not None
        # compute global
        global_x = self.forward_backbone(global_x)
        gx_1, gx_2 = global_x.chunk(2)
        teacher_global = self.teacher(gx_1)
        student_global = self.student(gx_2)
        # compute local
        local_x = self.forward_backbone(local_x)
        student_local = self.student(local_x)      
        student_out = torch.cat([student_global, student_local])
        loss = self.msn(student_out, teacher_global, step)
        return loss

    def extract_embedding(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x.transpose(1, 2))
        return embedding
    
    @staticmethod
    def build(
        cfg: EcapaTdnnMsnModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = EcapaTdnnMsnModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            if 'msn' in checkpoint:
                keys = model.load_state_dict(sd, strict=True)
            else:
                keys = model.student.load_state_dict(sd, strict=False)
                print('start from pretrained model')
            print(f'EcapaTdnnMsnModel load checkpoint {checkpoint} with {keys}')
        return model

    def build_optimizer(
        self, 
        cfg: DictConfig,
    ):
        if self.manual_optim:
            param_groups = [
                {'params': (p for n, p in self.encoder.named_parameters()
                            if ('bias' not in n) and ('bn' not in n) and len(p.shape) != 1)},
                {'params': (p for n, p in self.encoder.named_parameters()
                            if ('bias' in n) or ('bn' in n) or (len(p.shape) == 1)),
                    'weight_decay': 0}
            ]
            param_groups.append({'params': self.feature.parameters()})
            param_groups.append({
                'params': (p for n, p in self.student.named_parameters()
                            if ('bias' not in n) and ('bn' not in n) and len(p.shape) != 1)
            })
            param_groups.append({
                'params': (p for n, p in self.student.named_parameters()
                            if ('bias' in n) or ('bn' in n) or (len(p.shape) == 1)),
                'weight_decay': 0
            })
            param_groups.append({
                'params': [self.msn.prototypes],
                'weight_decay': 0
            })
            optimizer = instantiate(cfg.optim.algo, params=param_groups)
        else:
            optimizer = instantiate(cfg.optim.algo, params=self.parameters())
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
