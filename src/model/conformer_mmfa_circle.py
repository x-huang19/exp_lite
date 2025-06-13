from collections import OrderedDict
from dataclasses import dataclass

import torch
from torch import Tensor
from src.utils import print
from pytorch_lightning import LightningModule
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.module.conformer_mmfa import (ConformerMmfaModule,
                                       ConformerMmfaModuleConfig)
from src.optim.loss.circle_loss import CircleLoss, CircleLossConfig


@dataclass
class ConformerMmfaCircleModelConfig(
    MelSpecModuleConfig,
    ConformerMmfaModuleConfig,
    CircleLossConfig
):
    freeze_encoder: bool = False
    freeze_encoder_steps: int = 100

class ConformerMmfaCircleModel(LightningModule):
    def __init__(
        self,
        cfg: ConformerMmfaCircleModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.feature = MelSpecModule(cfg)
        self.encoder = ConformerMmfaModule(cfg)
        self.circle_1 = CircleLoss(cfg)
        self.circle_2 = CircleLoss(cfg)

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
        embedding_1, embedding_2 = self.encoder(x.transpose(1, 2))
        loss_1, _ = self.circle_1(embedding_1, label)
        loss_2, prediction = self.circle_2(embedding_2, label)
        loss = loss_1 + loss_2
        return loss, prediction

    def extract_embedding(self, x: Tensor, branch: int = 1):
        x = self.feature(x)
        embedding_1, embedding_2 = self.encoder(x.transpose(1, 2))
        if branch == 1:
            return embedding_1
        else:
            return embedding_2
    
    @staticmethod
    def build(
        cfg: ConformerMmfaCircleModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = ConformerMmfaCircleModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            if 'circle.fc_weights' not in sd:
                print('checkpoint do not have circle.fc_weights')
            elif sd['circle.fc_weights'].shape != model.circle.fc_weights.shape:
                assert sd['circle.fc_weights'].shape[1] == model.circle.fc_weights.shape[1]
                offset = kwargs['offset']
                if offset < 0:
                    print(f"checkpoint classes {sd['circle.fc_weights'].shape[0]} != model classes {model.circle.fc_weights.shape[0]}, omit pretrained weight, make sure in finetune stage")
                    sd.pop('circle.fc_weights')
                else:
                    target_spk_num = model.circle.fc_weights.shape[0]
                    new_weights = sd['circle.fc_weights'][offset:offset+target_spk_num, :]
                    sd['circle.fc_weights'] = new_weights
                    print(f'use {offset}-{offset+target_spk_num} weights')
            keys = model.load_state_dict(sd, strict=False)
            print(f'ConformerMmfaCircleModel load checkpoint {checkpoint} with {keys}')
        return model
