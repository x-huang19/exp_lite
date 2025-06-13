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
from src.optim.loss.aam_softmax import AAMSoftMaxLoss, AAMSoftMaxLossConfig


@dataclass
class ResNetAamModelConfig(
    MelSpecModuleConfig,
    ResNetModuleConfig,
    AAMSoftMaxLossConfig
):
    resnet_version: int = 1
    margin_start: float = 0
    margin_warmup_steps: int = 0
    freeze_encoder: bool = False
    freeze_encoder_steps: int = 0

class ResNetAamModel(LightningModule):
    def __init__(
        self,
        cfg: ResNetAamModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.feature = MelSpecModule(cfg)
        self.encoder = ResNetModule(cfg) if cfg.resnet_version == 1 \
            else ResnetModuleV2(cfg) if cfg.resnet_version == 2 \
            else None
        assert self.encoder is not None
        self.aam = AAMSoftMaxLoss(cfg)
        self.margin_schedule = np.linspace(cfg.margin_start, self.aam.margin, cfg.margin_warmup_steps) if cfg.margin_warmup_steps > 0 else None
        
        self.step = 0
    
    def on_train_start(self):
        if self.cfg.freeze_encoder:
            self.encoder.requires_grad_(False)
        if self.margin_schedule is not None:
            self.aam.set_margin(self.margin_schedule[0])
        
    def on_after_backward(self, step):
        self.step += 1
        if self.cfg.freeze_encoder:
            if step > self.cfg.freeze_encoder_steps:
                self.encoder.requires_grad_(True)
        if self.margin_schedule is not None:
            if step < self.cfg.margin_warmup_steps:
                self.aam.set_margin(self.margin_schedule[self.step])
            else:
                self.aam.set_margin(self.margin_schedule[-1])

    def forward(self, x: Tensor, label: Tensor):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x)
        if len(x.shape) == 3:
            ebd2, ebd1 = self.encoder(x.unsqueeze_(1))
        else:
            ebd2, ebd1 = self.encoder(x)
        loss, prediction = self.aam(ebd2, label)
        return loss, prediction

    def extract_embedding(self, x: Tensor, option=2):
        x = self.feature(x)
        if len(x.shape) == 3:
            ebd2, ebd1 = self.encoder(x.unsqueeze_(1))
        else:
            ebd2, ebd1 = self.encoder(x)
        if option == 1:
            return ebd1
        else:
            return ebd2
    
    def predict(self, x: Tensor):
        x = self.feature(x)
        ebd2, ebd1 = self.encoder(x.unsqueeze_(1))
        cls = F.linear(
            F.normalize(ebd2), 
            F.normalize(self.aam.fc_weights)
        )
        return cls

    @staticmethod
    def build(
        cfg: ResNetAamModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = ResNetAamModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            if sd['aam.fc_weights'].shape != model.aam.fc_weights.shape:
                assert sd['aam.fc_weights'].shape[1] == model.aam.fc_weights.shape[1]
                offset = kwargs['offset']
                if offset < 0:
                    print(f"checkpoint classes {sd['aam.fc_weights'].shape[0]} != model classes {model.aam.fc_weights.shape[0]}, omit pretrained weight, make sure in finetune stage")
                    sd.pop('aam.fc_weights')
                else:
                    target_spk_num = model.aam.fc_weights.shape[0]
                    new_weights = sd['aam.fc_weights'][offset:offset+target_spk_num, :]
                    sd['aam.fc_weights'] = new_weights
                    print(f'use {offset}-{offset+target_spk_num} weights')
            keys = model.load_state_dict(sd, strict=False)
            print(f'ResNetAamModel load checkpoint {checkpoint} with {keys}')
        return model
