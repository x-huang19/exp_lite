from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from src.utils import print
from src.model.utils import cosine_scheduler
from pytorch_lightning import LightningModule
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.module.dino_head import DinoHead, DinoHeadConfig
from src.module.ecapa_tdnn import EcapaTdnnModule, EcapaTdnnModuleConfig
from src.optim.loss.info_nce_sp_loss import InfoNceSpLoss, InfoNceSpLossConfig


@dataclass
class EcapaTdnnSslSpV2ModelConfig(
    MelSpecModuleConfig,
    EcapaTdnnModuleConfig,
    DinoHeadConfig, 
    InfoNceSpLossConfig
):
    use_dino_head: bool = True
    use_ema: bool = False
    momentum_teacher: float = 0.999
    max_steps: int = 1000

class Backbone(nn.Module):
    def __init__(
        self,
        cfg: EcapaTdnnSslSpV2ModelConfig
    ):
        super().__init__()
        self.feature = MelSpecModule(cfg)
        self.encoder = EcapaTdnnModule(cfg)
        self.head = DinoHead(cfg) if cfg.use_dino_head else nn.Identity()
    
    def forward(self, x: Tensor):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x)
        x = self.encoder(x.transpose_(1, 2))
        x = self.head(x)
        return x
    
    def extract_embedding(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x.transpose_(1, 2))
        return embedding

class EcapaTdnnSslSpV2Model(LightningModule):
    def __init__(
        self,
        cfg: EcapaTdnnSslSpV2ModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.student = Backbone(cfg)
        self.teacher = Backbone(cfg) if cfg.use_ema else None
        self.loss = InfoNceSpLoss(cfg)

        self.teacher_momentum = cosine_scheduler(cfg.momentum_teacher, 1, cfg.max_steps+1,)

        self.step = 0
        
    def on_train_start(self):
        self.teacher.load_state_dict(self.student.state_dict())
        self.teacher.requires_grad_(False)
    
    def on_train_batch_end(self, *args, **kwargs):
        self.update_teacher(self.step)

    def update_teacher(self, step):
        m = self.teacher_momentum[step]
        with torch.no_grad():
            for k, v in zip(self.student.parameters(), self.teacher.parameters()):
                v.data.mul_(m).add_((1 - m) * k.detach().data)

    def forward(self, x: Tensor):
        x_student = self.student(x)
        with torch.no_grad():
            x_teacher = self.teacher(x)
        loss = self.loss(x_student, x_teacher.detach())
        return loss

    def extract_embedding(self, x: Tensor, mode='teacher'):
        arch = getattr(self, mode)
        embedding = arch.extract_embedding(x)
        return embedding
    
    @staticmethod
    def build(
        cfg: EcapaTdnnSslSpV2ModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = EcapaTdnnSslSpV2Model(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            if 'infonce_sp' in checkpoint:
                keys = model.load_state_dict(sd, strict=True)
            else:
                keys = model.student.load_state_dict(sd, strict=False)
                print('start from pretrained model')
            print(f'EcapaTdnnSslSpV2Model load checkpoint {checkpoint} with {keys}')
        return model
