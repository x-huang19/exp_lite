from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from src.utils import print
from src.model.utils import cosine_scheduler
from pytorch_lightning import LightningModule
from src.module.resnet import ResNetModule, ResNetModuleConfig
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.module.dino_head import DinoHead, DinoHeadConfig
from src.optim.loss.dino_loss import DinoLoss, DinoLossConfig
from src.optim.loss.aam_softmax import AAMSoftMaxLoss, AAMSoftMaxLossConfig


@dataclass
class ResNetAamDinoModelConfig(
    MelSpecModuleConfig,
    ResNetModuleConfig,
    AAMSoftMaxLossConfig,
    DinoHeadConfig,
    DinoLossConfig,
):
    margin_warmup_steps: int = 0
    momentum_teacher: int = 0.995
    max_steps: int = 10000
    freeze_last_layer_steps: int = 1000
    crop_num: int = 4
    class_loss_input: str = 'global'

class Backbone(nn.Module):
    def __init__(
        self,
        cfg: ResNetAamDinoModelConfig
    ) -> None:
        super().__init__()
        self.feature = MelSpecModule(cfg)
        self.encoder = ResNetModule(cfg)
        self.head = DinoHead(cfg)
    
    def forward(self, x: Tensor):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x)
        embedding = self.encoder(x.unsqueeze_(1))
        x = self.head(embedding)
        return embedding, x
    
    def extract_embedding(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x.unsqueeze_(1))
        return embedding

class ResNetAamDinoModel(LightningModule):
    def __init__(
        self,
        cfg: ResNetAamDinoModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.student = Backbone(cfg)
        self.teacher = Backbone(cfg)
        self.aam = AAMSoftMaxLoss(cfg)
        self.dino = DinoLoss(cfg)
        self.margin_schedule = np.linspace(0, self.aam.margin, cfg.margin_warmup_steps) if cfg.margin_warmup_steps > 0 else None
        self.teacher_momentum = cosine_scheduler(cfg.momentum_teacher, 0.999, cfg.max_steps+1,)
        self.crop_num = cfg.crop_num
        self.class_loss_input = cfg.class_loss_input
        assert self.class_loss_input in ['global', 'mean'],\
            f'invalid class loss input: {self.class_loss_input}'

        self.freeze_last_layer_steps = cfg.freeze_last_layer_steps
        self.step = 0
    
    def on_train_start(self):
        self.teacher.load_state_dict(self.student.state_dict())
        self.teacher.requires_grad_(False)

        if self.margin_schedule is not None:
            self.aam.margin = self.margin_schedule[0]
        
    def on_after_backward(self):
        self.step += 1

        if self.step < self.freeze_last_layer_steps:
            for n, p in self.student.named_parameters():
                if "last_layer" in n:
                    p.grad = None

        if self.margin_schedule is not None:
            if self.step < self.cfg.margin_warmup_steps:
                self.aam.margin = self.margin_schedule[self.step]
            else:
                self.aam.margin = self.margin_schedule[-1]

    def on_train_batch_end(self, *args, **kwargs):
        self.update_teacher(self.step)

    def update_teacher(self, step):
        m = self.teacher_momentum[step]
        with torch.no_grad():
            for k, v in zip(self.student.parameters(), self.teacher.parameters()):
                v.data.mul_(m).add_((1 - m) * k.detach().data)

    def forward(
        self, 
        global_x: Tensor, 
        local_x: Tensor = None, 
        step: int = None,
        label: Tensor = None
    ):
        assert local_x is not None
        assert step is not None
        assert label is not None
        e_s_g, student_global = self.student(global_x)
        _, teacher_global = self.teacher(global_x)
        # compute local
        e_s_l, student_local = self.student(local_x)

        student_out = torch.cat([student_global, student_local])
        loss_d = self.dino(student_out, teacher_global, step)
        if self.class_loss_input == 'global':
            mask = (label != -1)
            loss_c, prediction = self.aam(e_s_g[mask], label[mask])
        elif self.class_loss_input == 'mean':
            label = label[:len(label) // 2]
            mask = (label != -1)
            e_s = torch.cat([e_s_g, e_s_l]).reshape(
                    self.crop_num, -1, e_s_g.shape[-1]
                ).mean(0)
            loss_c, prediction = self.aam(e_s[mask], label[mask])
        return loss_d, loss_c, prediction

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
        cfg: ResNetAamDinoModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = ResNetAamDinoModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            if 'dino' in checkpoint:
                keys = model.load_state_dict(sd, strict=True)
            else:
                keys = model.student.load_state_dict(sd, strict=False)
                print('start from pretrained model')
            print(f'ResNetAamDinoModel load checkpoint {checkpoint} with {keys}')
        return model
