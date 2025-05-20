from logging import getLogger
from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from omegaconf import DictConfig
from src.utils import print
from hydra.utils import instantiate
from src.module.wavlm import WavLMModule, WavLMModuleConfig
from pytorch_lightning import LightningModule
from src.module.ecapa_tdnn import EcapaTdnnModule, EcapaTdnnModuleConfig
from src.optim.loss.aam_softmax import AAMSoftMaxLoss, AAMSoftMaxLossConfig

logger = getLogger()

@dataclass
class WavLMEcapaAamModelConfig(
    WavLMModuleConfig,
    EcapaTdnnModuleConfig,
    AAMSoftMaxLossConfig
):
    wavlm_checkpoint: str = ''
    wavlm_target_layer: int = -1
    wavlm_lr_scale: float = 1.
    wavlm_wd: float = 0.
    freeze_wavlm: bool = False
    freeze_wavlm_steps: int = -1
    
class WavLMEcapaAamModel(LightningModule):
    def __init__(
        self,
        cfg: WavLMEcapaAamModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.wavlm = WavLMModule(cfg)
        self.encoder = EcapaTdnnModule(cfg)
        self.aam = AAMSoftMaxLoss(cfg)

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
        loss, prediction = self.aam(embedding, label)
        return loss, prediction

    def extract_embedding(self, x: Tensor):
        x = self.wavlm(x.squeeze_(1), self.layer_num-1)
        norm_weights = F.softmax(self.layer_weight, dim=-1).reshape(-1, 1, 1, 1)
        x = torch.stack(x, dim=0)
        x = (norm_weights * x).sum(dim=0)
        embedding = self.encoder(x)
        return embedding

    @staticmethod
    def build(
        cfg: WavLMEcapaAamModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = WavLMEcapaAamModel(cfg)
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
            print(f'WavLMEcapaAamModel load checkpoint {checkpoint} with {keys}')
        else:
            ckpt = torch.load(cfg.wavlm_checkpoint)
            model.wavlm.load_state_dict(ckpt['model'])
            logger.info(f'WavLMEcapaAamModel start from scratch, use wavlm checkpoint {cfg.wavlm_checkpoint}')
        return model

    def build_optimizer(
        self, 
        cfg: DictConfig,
    ):
        param_groups = [
            {
                'params': self.wavlm.parameters(), 
                'lr': cfg.optim.algo.lr*self.cfg.wavlm_lr_scale,
                'weight_decay': self.cfg.wavlm_wd
            },
            {'params': self.encoder.parameters()},
            {'params': self.aam.parameters()}
        ]
        optimizer = instantiate(cfg.optim.algo, params=param_groups)
        scheduler = {
                "scheduler": instantiate(cfg.optim.schedule.scheduler, optimizer=optimizer),
                "monitor": cfg.optim.schedule.monitor,
                "interval": cfg.optim.schedule.interval,
                "frequency": cfg.optim.schedule.frequency,
                "name": cfg.optim.schedule.name,
            }
        scheduler = {k: v for k, v in scheduler.items() if v is not None}
        if cfg.load_optim and cfg.checkpoint is not None:
            ckpt = torch.load(cfg.checkpoint, map_location='cpu')
            k1 = optimizer.load_state_dict(ckpt['optimizer_states'][0])
            k2 = scheduler['scheduler'].load_state_dict(ckpt['lr_schedulers'][0])
            print(f'load optimizer checkpoint: {k1}')
            print(f'load scheduler checkpoint: {k2}')

        return optimizer, scheduler
