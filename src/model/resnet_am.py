from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from src.utils import print
from pytorch_lightning import LightningModule
from src.module.resnet import ResNetModule, ResNetModuleConfig
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.optim.loss.am_softmax import AmSoftmaxLoss, AmSoftmaxLossConfig


@dataclass
class ResNetAmModelConfig(
    MelSpecModuleConfig,
    ResNetModuleConfig,
    AmSoftmaxLossConfig
):
    margin_warmup_steps: int = 0
    freeze_encoder: bool = False
    freeze_encoder_steps: int = 0

class ResNetAmModel(LightningModule):
    def __init__(
        self,
        cfg: ResNetAmModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.feature = MelSpecModule(cfg)
        self.encoder = ResNetModule(cfg)
        self.am = AmSoftmaxLoss(cfg)
        self.margin_schedule = np.linspace(0, self.am.margin, cfg.margin_warmup_steps) if cfg.margin_warmup_steps > 0 else None
        
        self.step = 0
    
    def on_train_start(self):
        if self.cfg.freeze_encoder:
            self.encoder.requires_grad_(False)
        if self.margin_schedule is not None:
            self.am.margin = self.margin_schedule[0]
        
    def on_after_backward(self):
        self.step += 1
        if self.cfg.freeze_encoder:
            if self.step > self.cfg.freeze_encoder_steps:
                self.encoder.requires_grad_(True)
        if self.margin_schedule is not None:
            if self.step < self.cfg.margin_warmup_steps:
                self.am.margin = self.margin_schedule[self.step]
            else:
                self.am.margin = self.margin_schedule[-1]

    def forward(self, x: Tensor, label: Tensor):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x)
        embedding = self.encoder(x.unsqueeze_(1))
        loss, prediction = self.am(embedding, label)
        return loss, prediction

    def extract_embedding(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x.unsqueeze_(1))
        return embedding
    
    def extract_cls_embedding(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x.unsqueeze_(1))
        cls = F.linear(
            F.normalize(embedding), 
            F.normalize(self.am.fc_weights)
        )
        return cls

    @staticmethod
    def build(
        cfg: ResNetAmModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = ResNetAmModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            if sd['am.fc_weights'].shape != model.am.fc_weights.shape:
                assert sd['am.fc_weights'].shape[1] == model.am.fc_weights.shape[1]
                offset = kwargs['offset']
                if offset < 0:
                    print(f"checkpoint classes {sd['am.fc_weights'].shape[0]} != model classes {model.am.fc_weights.shape[0]}, omit pretrained weight, make sure in finetune stage")
                    sd.pop('am.fc_weights')
                else:
                    target_spk_num = model.am.fc_weights.shape[0]
                    new_weights = sd['am.fc_weights'][offset:offset+target_spk_num, :]
                    sd['am.fc_weights'] = new_weights
                    print(f'use {offset}-{offset+target_spk_num} weights')
            keys = model.load_state_dict(sd, strict=False)
            print(f'ResNetAmModel load checkpoint {checkpoint} with {keys}')
        return model
