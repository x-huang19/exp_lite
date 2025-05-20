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
from src.model.utils import cosine_scheduler, cosine_scheduler_v2
from pytorch_lightning import LightningModule
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.module.dino_head import RegDynamicDinoHead, RegDynamicDinoHeadConfig
from src.module.ecapa_tdnn import EcapaTdnnModule, EcapaTdnnModuleConfig
from src.optim.loss.dino_loss import DinoLoss, DinoLossConfig
from src.optim.loss.reg_loss import RegLoss, RegLossConfig


@dataclass
class EcapaTdnnRDDinoModelConfig(
    MelSpecModuleConfig,
    EcapaTdnnModuleConfig,
    RegDynamicDinoHeadConfig,
    DinoLossConfig,
    RegLossConfig
):
    momentum_version: int = 1
    momentum_teacher: float = 0.995
    momentum_teacher_final: float = 0.999
    stage1_steps: int = 1000
    stage2_steps: int = 1000
    max_steps: int = 10000
    freeze_last_layer_steps: int = 1000
    manual_optim: bool = False
    reg_lamb_warmup: int = 10
    reg_lamb_start: float = 0.05
    reg_lamb_final: float = 0.2
    reg_lamb_step: int = 4300
    reg_lamb_epoch: int = 60
    reset_buffer: bool = False

class BackBone(nn.Module):
    def __init__(
        self,
        cfg: EcapaTdnnRDDinoModelConfig
    ):
        super().__init__()
        self.feature = MelSpecModule(cfg)
        self.encoder = EcapaTdnnModule(cfg)
        self.head = RegDynamicDinoHead(cfg)
    
    def forward(self, x: Tensor, step=-1):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x)
        x = self.encoder(x.transpose(1, 2))
        reg, x, tar_idx, tar_weight = self.head(x, step)
        return reg, x, tar_idx, tar_weight

    def extract_embedding(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x.transpose_(1, 2))
        return embedding

    def extract_bottleneck(self, x: Tensor):
        embedding = self.extract_embedding(x)
        reg_out = self.head.mlp(embedding)
        bottleneck = self.head.add_layer(reg_out)
        bottleneck = F.normalize(bottleneck, dim=-1, p=2)
        return bottleneck
    
    def predict(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x.transpose_(1, 2))
        _, prediction, _, _ = self.head(embedding)
        return prediction
    
    def extract_embedding_and_predict(self, x: Tensor):
        embedding = self.extract_embedding(x)
        _, prediction, _, _ = self.head(embedding)
        return embedding, prediction
    
    def extract_bottleneck_and_predict(self, x: Tensor):
        bottleneck = self.extract_bottleneck(x)
        prediction = self.head.last_layer(bottleneck)
        return bottleneck, prediction

class EcapaTdnnRDDinoModel(LightningModule):
    def __init__(
        self,
        cfg: EcapaTdnnRDDinoModelConfig
    ):
        super().__init__()
        self.student = BackBone(cfg)
        self.teacher = BackBone(cfg)
        self.dino = DinoLoss(cfg)
        self.reg = RegLoss(cfg)
        self.teacher_momentum = cosine_scheduler(
            cfg.momentum_teacher, cfg.momentum_teacher_final, cfg.max_steps+1,
        ) if cfg.momentum_version == 1 else cosine_scheduler_v2(
            cfg.momentum_teacher, cfg.momentum_teacher_final, cfg.max_steps+1, cfg.stage1_steps, cfg.stage2_steps
        ) if cfg.momentum_version == 2 else None
        assert self.teacher_momentum is not None, f'invalid teacher momentum {self.teacher_momentum}'

        self.reg_step = cfg.reg_lamb_step
        self.reg_lambda = np.concatenate(
            [
                np.linspace(cfg.reg_lamb_start, cfg.reg_lamb_final, cfg.reg_lamb_warmup),
                np.linspace(cfg.reg_lamb_final, cfg.reg_lamb_final, cfg.reg_lamb_epoch - cfg.reg_lamb_warmup + 1)
            ],
            axis=0 
        )

        self.freeze_last_layer_steps = cfg.freeze_last_layer_steps
        self.manual_optim = cfg.manual_optim
        self.step: Tensor
        self.register_buffer('step', torch.zeros(1, dtype=torch.int))

    def reset_buffer(self):
        self.step = torch.zeros(1, dtype=torch.int)
        self.teacher.head.reset_buffer()
        self.student.head.reset_buffer()
        print('reset buffer')

    def on_train_start(self):
        self.teacher.load_state_dict(self.student.state_dict())
        self.teacher.requires_grad_(False)
    
    def on_after_backward(self, step) -> None:
        self.step += 1
        if step < self.freeze_last_layer_steps:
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

    def forward(self, global_x: Tensor, local_x: Tensor = None, step: int = None):
        assert local_x is not None
        assert step is not None
        # compute global
        student_reg, student_global, _, _ = self.student(global_x)
        with torch.no_grad():
            teacher_reg, teacher_global, tar_idx, tar_weight = self.teacher(global_x, step)
        # compute local
        _, student_local, _, _ = self.student(local_x)
        student_out = torch.cat([student_global, student_local])

        dino_loss = self.dino(student_out, teacher_global, step)
        reg_loss = self.reg(teacher_reg, student_reg)
        loss = dino_loss + self.reg_lambda[step // self.reg_step] * reg_loss
        if tar_idx is not None:
            self.teacher.head.update_weight(tar_idx, tar_weight)
            self.student.head.update_weight(tar_idx, tar_weight)
        return loss

    def extract_embedding(self, x: Tensor, mode: str = 'teacher'):
        if mode == 'teacher':
            embedding = self.teacher.extract_embedding(x)
        elif mode == 'student':
            embedding = self.student.extract_embedding(x)
        else:
            raise ValueError(f'invalid mode: {mode}')
        return embedding

    def extract_bottleneck(self, x: Tensor, mode: str = 'teacher'):
        if mode == 'teacher':
            embedding = self.teacher.extract_bottleneck(x)
        elif mode == 'student':
            embedding = self.student.extract_bottleneck(x)
        else:
            raise ValueError(f'invalid mode: {mode}')
        return embedding

    def predict(self, x: Tensor, mode: str = 'teacher'):
        if mode == 'teacher':
            prediction = self.teacher.predict(x)
        else:
            prediction = self.student.predict(x)
        return prediction
    
    def extract_embedding_and_predict(self, x: Tensor, mode: str = 'teacher'):
        if mode == 'teacher':
            embedding, prediction = self.teacher.extract_embedding_and_predict(x)
        else:
            embedding, prediction = self.student.extract_embedding_and_predict(x)
        return embedding, prediction

    def extract_bottleneck_and_predict(self, x: Tensor, mode: str = 'teacher'):
        if mode == 'teacher':
            bottleneck, prediction = self.teacher.extract_bottleneck_and_predict(x)
        else:
            bottleneck, prediction = self.student.extract_bottleneck_and_predict(x)
        return bottleneck, prediction
    
    @staticmethod
    def build(
        cfg: EcapaTdnnRDDinoModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = EcapaTdnnRDDinoModel(cfg)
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
            print(f'EcapaTdnnRDDinoModel load checkpoint {checkpoint} with {keys}')
        return model

    def build_optimizer(
        self, 
        cfg: DictConfig,
    ):
        if self.manual_optim:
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