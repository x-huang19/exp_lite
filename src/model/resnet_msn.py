from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from src.utils import print
from src.model.utils import cosine_scheduler
from pytorch_lightning import LightningModule
from src.module.resnet import ResNetModule, ResnetModuleV2, ResNetModuleConfig
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.optim.loss.msn_loss import MsnLoss, MsnLossConfig


@dataclass
class ResNetMsnModelConfig(
    MelSpecModuleConfig,
    ResNetModuleConfig,
    MsnLossConfig
):
    resnet_version: int = 1
    head_hidden_dim: int = 2048
    head_out_dim: int = 256
    momentum_teacher: int = 0.995
    momentum_scheduler: str = 'cosine'
    max_steps: int = 10000

class BackBone(nn.Module):
    def __init__(
        self,
        cfg: ResNetMsnModelConfig
    ):
        super().__init__()
        self.feature = MelSpecModule(cfg)
        self.encoder = ResNetModule(cfg) if cfg.resnet_version == 1 \
            else ResnetModuleV2(cfg) if cfg.resnet_version == 2 \
            else None
        assert self.encoder is not None
        self.head = nn.Sequential(*[
            nn.Linear(cfg.resnet_embedding_dim, cfg.head_hidden_dim),
            nn.BatchNorm1d(cfg.head_hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.head_hidden_dim, cfg.head_hidden_dim),
            nn.BatchNorm1d(cfg.head_hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.head_hidden_dim, cfg.head_out_dim)
        ])
    
    def forward(self, x):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x)
        x = self.encoder(x.unsqueeze(1))
        x = self.head(x)
        return x

    def extract_embedding(self, x):
        x = self.feature(x)
        embedding = self.encoder(x.unsqueeze(1))
        #embedding = self.head(x)
        return embedding

class ResNetMsnModel(LightningModule):
    def __init__(
        self,
        cfg: ResNetMsnModelConfig
    ):
        super().__init__()
        self.student = BackBone(cfg)
        self.teacher = BackBone(cfg)
        self.msn = MsnLoss(cfg)

        self.teacher_momentum = cosine_scheduler(cfg.momentum_teacher, 0.999, cfg.max_steps+1,) if cfg.momentum_scheduler == 'cosine' \
            else np.linspace(cfg.momentum_teacher, 0.999, cfg.max_steps+1) if cfg.momentum_scheduler == 'linear' else None
        assert self.teacher_momentum is not None

        self.step = 0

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

    def forward(self, global_x: Tensor, local_x: Tensor = None, step: int = None):
        assert local_x is not None
        assert step is not None
        # compute global
        gx_1, gx_2 = global_x.chunk(2)
        teacher_global = self.teacher(gx_1)
        student_global = self.student(gx_2)
        # compute local
        student_local = self.student(local_x)      
        student_out = torch.cat([student_global, student_local])
        loss = self.msn(student_out, teacher_global, step)
        return loss

    def extract_embedding(self, x: Tensor, mode: str = 'teacher'):
        if mode == 'teacher':
            embedding = self.teacher.extract_embedding(x)
        elif mode == 'student':
            embedding = self.student.extract_embedding(x)
        else:
            raise ValueError(f'invalid mode: {mode}')
        return embedding
    
    @staticmethod
    def build(
        cfg: ResNetMsnModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = ResNetMsnModel(cfg)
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
            print(f'ResNetMsnModel load checkpoint {checkpoint} with {keys}')
        return model
