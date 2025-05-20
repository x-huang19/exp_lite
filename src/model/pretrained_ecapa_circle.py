from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from src.utils import print
from pytorch_lightning import LightningModule
from src.module.ecapa_tdnn import EcapaTdnnModule, EcapaTdnnModuleConfig
from src.module.pretrained import PretrainedModule, PretrainedModuleConfig
from src.optim.loss.circle_loss import CircleLoss, CircleLossConfig


@dataclass
class PretrainedEcapaCircleModelConfig(
    PretrainedModuleConfig,
    EcapaTdnnModuleConfig,
    CircleLossConfig
):
    freeze_pretrain: bool = False
    freeze_pretrain_steps: int = -1
    freeze_encoder: bool = False
    freeze_encoder_steps: int = -1
    freeze_circle: bool = False
    freeze_circle_steps: int = -1
    
class PretrainedEcapaCircleModel(LightningModule):
    def __init__(
        self,
        cfg: PretrainedEcapaCircleModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.pretrained = PretrainedModule(cfg)
        self.encoder = EcapaTdnnModule(cfg)
        self.circle = CircleLoss(cfg)

        if self.cfg.pretrained_return_inter_layer:
            self.layer_weight = nn.Parameter(
                torch.zeros(cfg.pretrained_inter_layer_stop - cfg.pretrained_inter_layer_start)
            )
        
        self.step = 0

    def on_train_start(self):
        if self.cfg.freeze_pretrain:
            self.pretrained.requires_grad_(False)
        if self.cfg.freeze_encoder:
            self.encoder.requires_grad_(False)
        if self.cfg.freeze_circle:
            self.circle.requires_grad_(False)

    def on_after_backward(self, global_step):
        if self.cfg.freeze_pretrain and self.cfg.freeze_pretrain_steps > 0:
            if global_step > self.cfg.freeze_pretrain_steps:
                self.pretrained.requires_grad_(True)
        if self.cfg.freeze_encoder and self.cfg.freeze_encoder_steps > 0:
            if global_step > self.cfg.freeze_encoder_steps:
                self.encoder.requires_grad_(True)
        if self.cfg.freeze_circle and self.cfg.freeze_circle_steps > 0:
            if global_step > self.cfg.freeze_circle_steps:
                self.circle.requires_grad_(True)

    def forward(self, x: Tensor, label: Tensor):
        x = self.pretrained(x.squeeze_(1))
        if self.cfg.pretrained_return_inter_layer:
            norm_weights = F.softmax(self.layer_weight, dim=-1).reshape(-1, 1, 1, 1)
            x = torch.stack(x, dim=0)
            x = (norm_weights * x).sum(dim=0)
        embedding = self.encoder(x.transpose(1, 2))
        loss, prediction = self.circle(embedding, label)
        return loss, prediction

    def extract_embedding(self, x: Tensor):
        x = self.pretrained(x.squeeze_(1))
        if self.cfg.pretrained_return_inter_layer:
            norm_weights = F.softmax(self.layer_weight, dim=-1).reshape(-1, 1, 1, 1)
            x = torch.stack(x, dim=0)
            x = (norm_weights * x).sum(dim=0)
        embedding = self.encoder(x.transpose(1, 2))
        return embedding

    @staticmethod
    def build(
        cfg: PretrainedEcapaCircleModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = PretrainedEcapaCircleModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            if sd['circle.fc_weights'].shape != model.circle.fc_weights.shape:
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
            print(f'PretrainedEcapaCircleModel load checkpoint {checkpoint} with {keys}')
        return model
