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
from src.optim.loss.info_nce_loss import InfoNceLoss, InfoNceLossConfig


@dataclass
class EcapaTdnnDinoInfoNceModelConfig(
    MelSpecModuleConfig,
    EcapaTdnnModuleConfig,
    DinoHeadConfig,
    DinoLossConfig,
    InfoNceLossConfig
):
    momentum_teacher: int = 0.995
    infonce_global_only: bool = False
    max_steps: int = 10000

class BackBone(nn.Module):
    def __init__(
        self,
        cfg: EcapaTdnnDinoInfoNceModelConfig
    ):
        super().__init__()
        self.feature = MelSpecModule(cfg)
        self.encoder = EcapaTdnnModule(cfg)
        self.head = DinoHead(cfg)
    
    def forward(self, x):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x)
        x = self.encoder(x.transpose_(1, 2))
        x = self.head(x)
        return x

    def extract_embedding(self, x):
        x = self.feature(x)
        embedding = self.encoder(x.transpose_(1, 2))
        return embedding

class EcapaTdnnDinoInfoNceModel(LightningModule):
    def __init__(
        self,
        cfg: EcapaTdnnDinoInfoNceModelConfig
    ):
        super().__init__()
        self.student = BackBone(cfg)
        self.teacher = BackBone(cfg)
        self.dino = DinoLoss(cfg)
        self.info_nce = InfoNceLoss(cfg)
        self.teacher_momentum = cosine_scheduler(cfg.momentum_teacher, 1, cfg.max_steps+1,)
        self.infonce_global_only = cfg.infonce_global_only
        self.step = 0

    def on_train_start(self):
        self.teacher.load_state_dict(self.student.state_dict())
        self.teacher.requires_grad_(False)
    
    def on_after_backward(self) -> None:
        self.step += 1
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
        student_global = self.student(global_x)
        teacher_global = self.teacher(global_x)
        # compute local
        student_local = self.student(local_x)
        student_out = torch.cat([student_global, student_local])

        dino_loss = self.dino(student_out, teacher_global, step)
        infonce_in = student_global if self.infonce_global_only \
            else student_out
        info_nce_loss = self.info_nce(infonce_in)
        loss = dino_loss + info_nce_loss
        self.log('dino_loss', dino_loss.item(), on_step=True)
        self.log('info_nce_loss', info_nce_loss.item(), on_step=True)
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
        cfg: EcapaTdnnDinoInfoNceModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = EcapaTdnnDinoInfoNceModel(cfg)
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
            print(f'EcapaTdnnDinoInfoNceModel load checkpoint {checkpoint} with {keys}')
        return model
