from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from omegaconf import DictConfig
from src.utils import print
from hydra.utils import instantiate
from pytorch_lightning import LightningModule
from src.module.ecapa_tdnn import EcapaTdnnModule, EcapaTdnnModuleConfig
from src.module.pretrained import PretrainedModule, PretrainedModuleConfig
from src.optim.loss.aam_softmax import AAMSoftMaxLoss, AAMSoftMaxLossConfig


@dataclass
class PretrainedEcapaAamModelConfig(
    PretrainedModuleConfig,
    EcapaTdnnModuleConfig,
    AAMSoftMaxLossConfig
):
    pretrain_lr_scale: float = 1
    freeze_pretrain: bool = False
    freeze_pretrain_steps: int = -1
    freeze_encoder: bool = False
    freeze_encoder_steps: int = -1
    freeze_aam: bool = False
    freeze_aam_steps: int = -1
    
class PretrainedEcapaAamModel(LightningModule):
    def __init__(
        self,
        cfg: PretrainedEcapaAamModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.pretrained = PretrainedModule(cfg)
        self.encoder = EcapaTdnnModule(cfg)
        self.aam = AAMSoftMaxLoss(cfg)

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
        if self.cfg.freeze_aam:
            self.aam.requires_grad_(False)

    def on_after_backward(self, global_step):
        if self.cfg.freeze_pretrain and self.cfg.freeze_pretrain_steps > 0:
            if global_step > self.cfg.freeze_pretrain_steps:
                self.pretrained.requires_grad_(True)
        if self.cfg.freeze_encoder and self.cfg.freeze_encoder_steps > 0:
            if global_step > self.cfg.freeze_encoder_steps:
                self.encoder.requires_grad_(True)
        if self.cfg.freeze_aam and self.cfg.freeze_aam_steps > 0:
            if global_step > self.cfg.freeze_aam_steps:
                self.aam.requires_grad_(True)

    def forward(self, x: Tensor, label: Tensor):
        x = self.pretrained(x.squeeze_(1))
        if self.cfg.pretrained_return_inter_layer:
            norm_weights = F.softmax(self.layer_weight, dim=-1).reshape(-1, 1, 1, 1)
            x = torch.stack(x, dim=0)
            x = (norm_weights * x).sum(dim=0)
        embedding = self.encoder(x.transpose(1, 2))
        loss, prediction = self.aam(embedding, label)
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
        cfg: PretrainedEcapaAamModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = PretrainedEcapaAamModel(cfg)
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
            print(f'PretrainedEcapaAamModel load checkpoint {checkpoint} with {keys}')
        return model

    def build_optimizer(
        self, 
        cfg: DictConfig,
    ):
        if self.cfg.pretrain_lr_scale == 1:
            optimizer = instantiate(cfg.optim.algo, params=self.parameters())
        else:
            param_groups = [
                {
                    'params': self.pretrained.parameters(), 
                    'lr': cfg.optim.algo.lr * self.cfg.pretrain_lr_scale,
                },
                {
                    'params': list(self.encoder.parameters()) + list(self.aam.parameters())
                }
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