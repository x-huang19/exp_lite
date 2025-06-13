from typing import Tuple
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from src.utils import print
from pytorch_lightning import LightningModule
from src.module.resnet import ResNetModule, ResnetModuleV2, ResNetModuleConfig
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.optim.loss.am_softmax2 import AmSoftmaxLoss2, AmSoftmaxLoss2Config
from src.optim.loss.aam_softmax2 import AAMSoftMaxLoss2, AAMSoftMaxLoss2Config
from src.optim.loss.cross_entropy2 import (CrossEntropyLoss,
                                           CrossEntropyLossConfig)


@dataclass
class ResNetAmModel2Config(
    MelSpecModuleConfig,
    ResNetModuleConfig,
    CrossEntropyLossConfig,
    AmSoftmaxLoss2Config,
    AAMSoftMaxLoss2Config
):
    resnet_version: int = 1
    classes_num: Tuple[int] = (5994, )
    subcenter_k: int = 1

    loss1: str = 'ce'
    loss2: str = 'am'
    reset_step: bool = False
    lambda_0: float = 0
    lambda_b: float = 1000
    gamma: float = 1e-4 # 1e-5 for aam
    alpha: float = 5

    freeze_encoder: bool = False
    freeze_encoder_steps: int = 0

class ResNetAmModel2(LightningModule):
    def __init__(
        self,
        cfg: ResNetAmModel2Config
    ):
        super().__init__()
        self.cfg = cfg
        self.classes_num = sum(cfg.classes_num)
        self.feature = MelSpecModule(cfg)
        self.encoder = ResNetModule(cfg) if cfg.resnet_version == 1 \
            else ResnetModuleV2(cfg) if cfg.resnet_version == 2 \
            else None
        assert self.encoder is not None
        self.classifier = torch.nn.Parameter(
            torch.FloatTensor(
                self.classes_num*cfg.subcenter_k, 
                cfg.resnet_embedding_dim
            )
        )
        assert ((cfg.loss1 == 'ce' and cfg.loss2 == 'am') or
            (cfg.loss1 == 'am' and cfg.loss2 == 'aam'))
        self.loss1 = CrossEntropyLoss(cfg) if cfg.loss1 == 'ce' \
            else AmSoftmaxLoss2(cfg) if cfg.loss1 == 'am' \
            else None
        self.loss2 = AmSoftmaxLoss2(cfg) if cfg.loss2 == 'am' \
            else AAMSoftMaxLoss2(cfg) if cfg.loss2 == 'aam' \
            else None
        assert self.loss1 and self.loss2
        
        self.step = nn.Parameter(
            torch.zeros(1, dtype=torch.long),
            requires_grad=False
        )
    
    def on_train_start(self):
        if self.cfg.reset_step:
            self.step = 0
        if self.cfg.freeze_encoder:
            self.encoder.requires_grad_(False)
        
    def on_after_backward(self):
        self.step += 1
        if self.cfg.freeze_encoder:
            if self.step > self.cfg.freeze_encoder_steps:
                self.encoder.requires_grad_(True)

    def get_lambda(self):
        return max(
            self.cfg.lambda_0, 
            self.cfg.lambda_b * pow(
                (1 + self.cfg.gamma*self.step), -self.cfg.alpha
            )
        )

    def w_sum(self, x1, x2, lambd):
        return (lambd/(1+lambd))*x1 + (1/(1+lambd))*x2

    def forward(self, x: Tensor, label: Tensor):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x)
        embedding = self.encoder(x.unsqueeze_(1))
        cosine = F.linear(
            F.normalize(embedding), 
            F.normalize(self.classifier)
        )
        if self.cfg.subcenter_k > 1:
            cosine = cosine.reshape(
                -1, self.classes_num, self.cfg.subcenter_k
            ).max(2)[0]
        loss1, pred1 = self.loss1(cosine, label)
        loss2, pred2 = self.loss2(cosine, label)
        lambd = self.get_lambda()
        loss = self.w_sum(loss1, loss2, lambd)
        pred = self.w_sum(pred1, pred2, lambd)
        return loss, pred

    def extract_embedding(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x.unsqueeze_(1))
        return embedding
    
    def extract_cls_embedding(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x.unsqueeze_(1))
        cosine = F.linear(
            F.normalize(embedding), 
            F.normalize(self.classifier)
        )
        return cosine

    @staticmethod
    def build(
        cfg: ResNetAmModel2Config,
        checkpoint: str,
        **kwargs
    ):
        model = ResNetAmModel2(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            if sd['classifier'].shape != model.classifier.shape:
                assert sd['classifier'].shape[1] == model.classifier.shape[1]
                offset = kwargs['offset']
                if offset < 0:
                    print(f"checkpoint classes {sd['classifier'].shape[0]} != model classes {model.classifier.shape[0]}, omit pretrained weight, make sure in finetune stage")
                    sd.pop('classifier')
                else:
                    target_spk_num = model.classifier.shape[0]
                    new_weights = sd['classifier'][offset:offset+target_spk_num, :]
                    sd['classifier'] = new_weights
                    print(f'use {offset}-{offset+target_spk_num} weights')
            keys = model.load_state_dict(sd, strict=False)
            print(f'ResNetAmModel2 load checkpoint {checkpoint} with {keys}')
        return model
