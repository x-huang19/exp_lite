from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from src.utils import print
from pytorch_lightning import LightningModule
from src.module.repvgg import RepVggModuleConfig, get_repvgg
from src.optim.loss.aam_softmax import AAMSoftMaxLoss, AAMSoftMaxLossConfig


@dataclass
class RepVggAamOfflineModelConfig(
    RepVggModuleConfig,
    AAMSoftMaxLossConfig
):
    repvgg_config: str = 'a0'
    margin_start: float = 0
    margin_warmup_steps: int = 0
    freeze_encoder: bool = False
    freeze_encoder_steps: int = 100

class RepVggAamOfflineModel(LightningModule):
    def __init__(
        self,
        cfg: RepVggAamOfflineModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.encoder = get_repvgg(cfg)
        self.aam = AAMSoftMaxLoss(cfg)
        self.margin_schedule = np.linspace(cfg.margin_start, self.aam.margin, cfg.margin_warmup_steps) if cfg.margin_warmup_steps > 0 else None
        
        self.step = 0

    def on_train_start(self):
        if self.cfg.freeze_encoder:
            self.encoder.requires_grad_(False)
        if self.margin_schedule is not None:
            self.aam.set_margin(self.margin_schedule[0])
        
    def on_after_backward(self):
        self.step += 1
        if self.cfg.freeze_encoder:
            if self.step > self.cfg.freeze_encoder_steps:
                self.encoder.requires_grad_(True)
        if self.margin_schedule is not None:
            if self.step < self.cfg.margin_warmup_steps:
                self.aam.set_margin(self.margin_schedule[self.step])
            else:
                self.aam.set_margin(self.margin_schedule[-1])

    def forward(self, x: Tensor, label: Tensor):
        embedding = self.encoder(x.unsqueeze_(1))
        loss, prediction = self.aam(embedding, label)
        return loss, prediction

    def extract_embedding(self, x: Tensor):
        embedding = self.encoder(x.unsqueeze_(1))
        return embedding
    
    @staticmethod
    def build(
        cfg: RepVggAamOfflineModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = RepVggAamOfflineModel(cfg)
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
            print(f'RepVggAamOfflineModel load checkpoint {checkpoint} with {keys}')
        return model
