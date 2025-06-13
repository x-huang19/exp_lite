from logging import getLogger
from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from src.utils import print
from src.module.wavlm import WavLMModule, WavLMModuleConfig
from pytorch_lightning import LightningModule
from src.module.ecapa_tdnn import EcapaTdnnModule, EcapaTdnnModuleConfig
from src.optim.loss.circle_loss import CircleLoss, CircleLossConfig

logger = getLogger()

@dataclass
class WavLMEcapaCircleModelConfig(
    WavLMModuleConfig,
    EcapaTdnnModuleConfig,
    CircleLossConfig
):
    wavlm_checkpoint: str = ''
    wavlm_target_layer: int = -1
    freeze_wavlm: bool = False
    freeze_wavlm_steps: int = -1
    
class WavLMEcapaCircleModel(LightningModule):
    def __init__(
        self,
        cfg: WavLMEcapaCircleModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.wavlm = WavLMModule(cfg)
        self.encoder = EcapaTdnnModule(cfg)
        self.circle = CircleLoss(cfg)

        self.layer_num = cfg.wavlm_target_layer + 1 if cfg.wavlm_target_layer != -1 \
            else cfg.wavlm_encoder_layers + 1
        self.layer_weight = nn.Parameter(torch.zeros(self.layer_num))
        
        self.step = 0

    def on_train_start(self):
        if self.cfg.freeze_wavlm:
            self.wavlm.requires_grad_(False)

    def on_after_backward(self):
        self.step += 1
        if self.cfg.freeze_wavlm and self.cfg.freeze_wavlm_steps > 0:
            if self.step > self.cfg.freeze_wavlm_steps:
                self.wavlm.requires_grad_(True)

    def forward(self, x: Tensor, label: Tensor):
        x = self.wavlm(x.squeeze_(1), self.layer_num-1)
        norm_weights = F.softmax(self.layer_weight, dim=-1).reshape(-1, 1, 1, 1)
        x = torch.stack(x, dim=0)
        x = (norm_weights * x).sum(dim=0)
        embedding = self.encoder(x)
        loss, prediction = self.circle(embedding, label)
        return loss, prediction

    def extract_embedding(self, x: Tensor):
        x = self.wavlm(x.squeeze_(1))
        norm_weights = F.softmax(self.layer_weight, dim=-1).reshape(-1, 1, 1, 1)
        x = torch.stack(x, dim=0)
        x = (norm_weights * x).sum(dim=0)
        embedding = self.encoder(x.transpose(1, 2))
        return embedding

    @staticmethod
    def build(
        cfg: WavLMEcapaCircleModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = WavLMEcapaCircleModel(cfg)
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
            print(f'WavLMEcapaCircleModel load checkpoint {checkpoint} with {keys}')
        else:
            ckpt = torch.load(cfg.wavlm_checkpoint)
            model.wavlm.load_state_dict(ckpt['model'])
            logger.info(f'WavLMEcapaCircleModel start from scratch, use wavlm checkpoint {cfg.wavlm_checkpoint}')
        return model
