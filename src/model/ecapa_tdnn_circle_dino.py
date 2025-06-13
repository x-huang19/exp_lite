from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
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
from src.module.dino_head import DinoHead, DinoHeadConfig
from src.module.ecapa_tdnn import EcapaTdnnModule, EcapaTdnnModuleConfig
from src.optim.loss.dino_loss import DinoLoss, DinoLossConfig
from src.optim.loss.circle_loss import CircleLoss, CircleLossConfig


@dataclass
class EcapaTdnnCircleDinoModelConfig(
    MelSpecModuleConfig,
    EcapaTdnnModuleConfig,
    CircleLossConfig,
    DinoHeadConfig,
    DinoLossConfig,
):
    momentum_teacher: int = 0.995
    max_steps: int = 10000
    freeze_last_layer_steps: int = 1000
    crop_num: int = 4
    class_loss_input: str = 'global'
    manual_optim: bool = False

class Backbone(nn.Module):
    def __init__(
        self,
        cfg: EcapaTdnnCircleDinoModelConfig
    ) -> None:
        super().__init__()
        self.feature = MelSpecModule(cfg)
        self.encoder = EcapaTdnnModule(cfg)
        self.head = DinoHead(cfg)
    
    def forward(self, x: Tensor):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x)
        embedding = self.encoder(x.transpose_(1, 2))
        x = self.head(embedding)
        return embedding, x
    
    def extract_embedding(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x.transpose_(1, 2))
        return embedding

class EcapaTdnnCircleDinoModel(LightningModule):
    def __init__(
        self,
        cfg: EcapaTdnnCircleDinoModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.student = Backbone(cfg)
        self.teacher = Backbone(cfg)
        self.circle = CircleLoss(cfg)
        self.dino = DinoLoss(cfg)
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
        
    def on_after_backward(self):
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
            loss_c, prediction = self.circle(e_s_g[mask], label[mask])
        elif self.class_loss_input == 'mean':
            label = label[:len(label) // 2]
            mask = (label != -1)
            e_s = torch.cat([e_s_g, e_s_l]).reshape(
                    self.crop_num, -1, e_s_g.shape[-1]
                ).mean(0)
            loss_c, prediction = self.circle(e_s[mask], label[mask])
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
        cfg: EcapaTdnnCircleDinoModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = EcapaTdnnCircleDinoModel(cfg)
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
            print(f'EcapaTdnnCircleDinoModel load checkpoint {checkpoint} with {keys}')
        return model

    
    def build_optimizer(
        self, 
        cfg: DictConfig,
    ):
        if self.cfg.manual_optim:
            print('only optimize student parameters')
            
            regularized = []
            not_regularized = []
            for name, param in self.student.named_parameters():
                if not param.requires_grad:
                    continue
                # we do not regularize biases nor Norm parameters
                if name.endswith(".bias") or len(param.shape) == 1:
                    not_regularized.append(param)
                else:
                    regularized.append(param)
            param_groups = [{'params': regularized}, {'params': not_regularized, 'weight_decay': 0.}]
            # param_groups = [
            #     {'params': (p for n, p in self.student.named_parameters()
            #                 if ('bias' not in n) and ('bn' not in n) and len(p.shape) != 1)},
            #     {'params': (p for n, p in self.student.named_parameters()
            #                 if ('bias' in n) or ('bn' in n) or (len(p.shape) == 1)),
            #         'weight_decay': 0}
            # ]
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