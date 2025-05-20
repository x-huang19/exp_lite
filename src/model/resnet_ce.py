from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from src.utils import print
from pytorch_lightning import LightningModule
from src.module.resnet import ResNetModule, ResnetModuleV2, ResNetModuleConfig
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.optim.loss.cross_entropy import (CrossEntropyLoss,
                                          CrossEntropyLossConfig)


@dataclass
class ResNetCeModelConfig(
    MelSpecModuleConfig,
    ResNetModuleConfig,
    CrossEntropyLossConfig
):
    resnet_version: int = 1
    freeze_encoder: bool = False
    freeze_encoder_steps: int = 0

class ResNetCeModel(LightningModule):
    def __init__(
        self,
        cfg: ResNetCeModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.feature = MelSpecModule(cfg)
        self.encoder = ResNetModule(cfg) if cfg.resnet_version == 1 \
            else ResnetModuleV2(cfg) if cfg.resnet_version == 2 \
            else None
        assert self.encoder is not None
        self.ce = CrossEntropyLoss(cfg)
        
        self.step = 0
    
    def on_train_start(self):
        if self.cfg.freeze_encoder:
            self.encoder.requires_grad_(False)
        
    def on_after_backward(self):
        self.step += 1
        if self.cfg.freeze_encoder:
            if self.step > self.cfg.freeze_encoder_steps:
                self.encoder.requires_grad_(True)

    def forward(self, x: Tensor, label: Tensor):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x)
        embedding = self.encoder(x.unsqueeze_(1))
        loss, prediction = self.ce(embedding, label)
        return loss, prediction

    def extract_embedding(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x.unsqueeze_(1))
        return embedding
    
    def predict(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x.unsqueeze_(1))
        cls = F.linear(
            F.normalize(embedding), 
            F.normalize(self.ce.fc)
        )
        return cls

    @staticmethod
    def build(
        cfg: ResNetCeModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = ResNetCeModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            if sd['ce.fc'].shape != model.ce.fc.shape:
                assert sd['ce.fc'].shape[1] == model.ce.fc.shape[1]
                offset = kwargs['offset']
                if offset < 0:
                    print(f"checkpoint classes {sd['ce.fc'].shape[0]} != model classes {model.ce.fc.shape[0]}, omit pretrained weight, make sure in finetune stage")
                    sd.pop('ce.fc')
                else:
                    target_spk_num = model.ce.fc.shape[0]
                    new_weights = sd['ce.fc'][offset:offset+target_spk_num, :]
                    sd['ce.fc'] = new_weights
                    print(f'use {offset}-{offset+target_spk_num} weights')
            keys = model.load_state_dict(sd, strict=False)
            print(f'ResNetCeModel load checkpoint {checkpoint} with {keys}')
        return model
