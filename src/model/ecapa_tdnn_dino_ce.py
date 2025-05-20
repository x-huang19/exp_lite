from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor
from src.utils import print
from src.model.utils import cosine_scheduler
from pytorch_lightning import LightningModule
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.module.dino_head import DinoHead, DinoHeadConfig
from src.module.ecapa_tdnn import EcapaTdnnModule, EcapaTdnnModuleConfig
from src.optim.loss.dino_loss import DinoLoss, DinoLossConfig
from src.optim.loss.cross_entropy import (CrossEntropyLoss,
                                          CrossEntropyLossConfig)


@dataclass
class EcapaTdnnDinoCeModelConfig(
    MelSpecModuleConfig,
    EcapaTdnnModuleConfig,
    DinoHeadConfig,
    DinoLossConfig,
    CrossEntropyLossConfig
):
    momentum_teacher: int = 0.995
    max_steps: int = 10000
    freeze_last_layer_steps: int = 1000
    crop_num: int = 4
    class_loss_input: str = 'global'

class BackBone(nn.Module):
    def __init__(
        self,
        cfg: EcapaTdnnDinoCeModelConfig
    ):
        super().__init__()
        self.feature = MelSpecModule(cfg)
        self.encoder = EcapaTdnnModule(cfg)
        self.head = DinoHead(cfg)
    
    def forward(self, x):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x)
        embedding = self.encoder(x.transpose(1, 2))
        x = self.head(embedding)
        return embedding, x

    def extract_embedding(self, x):
        x = self.feature(x)
        embedding = self.encoder(x.transpose(1, 2))
        return embedding

class EcapaTdnnDinoCeModel(LightningModule):
    def __init__(
        self,
        cfg: EcapaTdnnDinoCeModelConfig
    ):
        super().__init__()
        self.student = BackBone(cfg)
        self.teacher = BackBone(cfg)
        self.dino = DinoLoss(cfg)
        self.ce = CrossEntropyLoss(cfg)
        self.teacher_momentum = cosine_scheduler(cfg.momentum_teacher, 1, cfg.max_steps+1,)
        self.crop_num = cfg.crop_num
        self.class_loss_input = cfg.class_loss_input
        assert self.class_loss_input in ['global', 'mean'],\
            f'invalid class loss input: {self.class_loss_input}'

        self.freeze_last_layer_steps = cfg.freeze_last_layer_steps
        self.step = 0

    def on_train_start(self):
        self.teacher.load_state_dict(self.student.state_dict())
        self.teacher.requires_grad_(False)
    
    def on_after_backward(self) -> None:
        self.step += 1
        if self.step < self.freeze_last_layer_steps:
            for n, p in self.student.named_parameters():
                if "last_layer" in n:
                    p.grad = None
    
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
        label: Tensor = None):
        assert local_x is not None
        assert step is not None
        assert label is not None
        # compute global
        e_s_g, student_global = self.student(global_x)
        _, teacher_global = self.teacher(global_x)
        # compute local
        e_s_l, student_local = self.student(local_x)

        student_out = torch.cat([student_global, student_local])
        loss_d = self.dino(student_out, teacher_global, step)
        if self.class_loss_input == 'global':
            loss_c, prediction = self.ce(e_s_g, label)
        elif self.class_loss_input == 'mean':
            e_s = torch.cat([e_s_g, e_s_l]).reshape(
                    self.crop_num, -1, e_s_g.shape[-1]
                ).mean(0)
            loss_c, prediction = self.ce(e_s, label[:len(label)//2])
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
        cfg: EcapaTdnnDinoCeModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = EcapaTdnnDinoCeModel(cfg)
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
            print(f'EcapaTdnnDinoCeModel load checkpoint {checkpoint} with {keys}')
        return model
