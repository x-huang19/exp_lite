from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor
from omegaconf import DictConfig
from src.utils import print
from hydra.utils import instantiate
from src.model.utils import cosine_scheduler
from pytorch_lightning import LightningModule
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.module.pcf_tdnn import PcfTdnnModule, PcfTdnnModuleConfig
from src.module.dino_head import DynamicDinoHead, DynamicDinoHeadConfig
from src.optim.loss.dino_loss import DinoLoss, DinoLossConfig


@dataclass
class PcfTdnnDynamicDinoModelConfig(
    MelSpecModuleConfig,
    PcfTdnnModuleConfig,
    DynamicDinoHeadConfig,
    DinoLossConfig
):
    momentum_teacher: float = 0.995
    momentum_teacher_final: float = 0.999
    max_steps: int = 10000
    freeze_encoder_steps: int = 0
    freeze_last_layer_steps: int = 1000
    manual_optim: bool = False

class BackBone(nn.Module):
    def __init__(
        self,
        cfg: PcfTdnnDynamicDinoModelConfig,
    ):
        super().__init__()
        self.feature = MelSpecModule(cfg)
        self.encoder = PcfTdnnModule(cfg)
        self.head = DynamicDinoHead(cfg)
    
    def forward(self, x, transition=False):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x)
        x = self.encoder(x.transpose(1, 2))
        x, hidden = self.head(x)
        return x, hidden

    def extract_embedding(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x.transpose_(1, 2))
        return embedding
    
    def extract_bottleneck(self, x: Tensor):
        embedding = self.extract_embedding(x)
        bottleneck = self.head.mlp(embedding)
        bottleneck = F.normalize(bottleneck, dim=-1, p=2)
        return bottleneck

    def predict(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x.transpose_(1, 2))
        prediction, _ = self.head(embedding)
        return prediction

class PcfTdnnDynamicDinoModel(LightningModule):
    def __init__(
        self,
        cfg: PcfTdnnDynamicDinoModelConfig
    ):
        super().__init__()
        self.student = BackBone(cfg)
        self.teacher = BackBone(cfg)
        self.dino = DinoLoss(cfg)
        self.teacher_momentum = cosine_scheduler(cfg.momentum_teacher, cfg.momentum_teacher_final, cfg.max_steps+1,)

        self.freeze_encoder_steps = cfg.freeze_encoder_steps
        self.freeze_last_layer_steps = cfg.freeze_last_layer_steps
        self.manual_optim = cfg.manual_optim
        self.step = 0


    def on_train_start(self):
        self.teacher.load_state_dict(self.student.state_dict())
        self.teacher.requires_grad_(False)
        
        # print(f'dist: {dist.is_initialized()}')
        # if dist.is_initialized():
        #     print(f'rank: {dist.get_rank()}')
        self.actlogger = open('act_counter', 'w') if (dist.is_initialized() and dist.get_rank() == 0) else None
    
    def on_after_backward(self) -> None:
        self.step += 1
        if self.step < self.freeze_encoder_steps:
            self.student.encoder.zero_grad()
        if self.step < self.freeze_last_layer_steps:
            # self.teacher.head.clear_buffer()
            self.student.head.last_layer.zero_grad()
            # for n, p in self.student.named_parameters():
            #     if "last_layer" in n:
            #         p.grad = None
    
    def on_train_batch_end(self, *args, **kwargs):
        # idxs = self.teacher.head.update_layer()
        # if idxs is not None:
        #     self.teacher.head.clear_buffer()
        #     with torch.no_grad():
        #         for i, j in idxs:
        #             self.student.head.last_layer.weight_v[[i,j]] = self.teacher.head.last_layer.weight_v[[i,j]]
        self.update_teacher(self.step)
        if self.actlogger is not None:
            # print('write down')
            self.actlogger.write(' '.join([str(i.item()) for i in self.teacher.head.act_counter]) + '\n')
            self.actlogger.flush()
        self.teacher.head.clear_buffer()

    def update_teacher(self, step):
        m = self.teacher_momentum[step]
        with torch.no_grad():
            for k, v in zip(self.student.parameters(), self.teacher.parameters()):
                v.data.mul_(m).add_((1 - m) * k.detach().data)

    def forward(self, global_x: Tensor, local_x: Tensor = None, step: int = None):
        assert local_x is not None
        assert step is not None
        # compute global
        student_global, _ = self.student(global_x)
        with torch.no_grad():
            teacher_global, hidden = self.teacher(global_x)
            self.teacher.head.update_buffer(teacher_global-self.dino.center, hidden)
        # compute local
        student_local, _ = self.student(local_x)
        student_out = torch.cat([student_global, student_local])

        loss = self.dino(student_out, teacher_global, step)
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
        backbone = getattr(self, mode)
        prediction = backbone.predict(x)
        return prediction
    
    @staticmethod
    def build(
        cfg: PcfTdnnDynamicDinoModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = PcfTdnnDynamicDinoModel(cfg)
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
            print(f'PcfTdnnDynamicDinoModel load checkpoint {checkpoint} with {keys}')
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