from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor
from omegaconf import DictConfig
from src.utils import print
from hydra.utils import instantiate
from pytorch_lightning import LightningModule
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.module.pcf_tdnn import (PcfTdnnModule, PcfTdnnV2Module,
                                 PcfTdnnV3Module, PcfTdnnV4Module,
                                 PcfTdnnV5Module, PcfTdnnV6Module,
                                 PcfTdnnV7Module, PcfTdnnModuleConfig)
from src.optim.loss.aam_softmax import AAMSoftMaxLoss, AAMSoftMaxLossConfig


@dataclass
class PcfTdnnAamModelConfig(
    MelSpecModuleConfig,
    PcfTdnnModuleConfig,
    AAMSoftMaxLossConfig
):
    freeze_encoder: bool = False
    freeze_encoder_steps: int = 100

class PcfTdnnAamModel(LightningModule):
    def __init__(
        self,
        cfg: PcfTdnnAamModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.feature = MelSpecModule(cfg)
        self.encoder = PcfTdnnModule(cfg) if cfg.pcf_version == 1 \
            else PcfTdnnV2Module(cfg) if cfg.pcf_version == 2 \
            else PcfTdnnV3Module(cfg) if cfg.pcf_version == 3 \
            else PcfTdnnV4Module(cfg) if cfg.pcf_version == 4 \
            else PcfTdnnV5Module(cfg) if cfg.pcf_version == 5 \
            else PcfTdnnV6Module(cfg) if cfg.pcf_version == 6 \
            else PcfTdnnV7Module(cfg) if cfg.pcf_version == 7 \
            else None
        assert self.encoder is not None, f"invalid pcf_version:{cfg.pcf_version}"
        self.aam = AAMSoftMaxLoss(cfg)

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
        embedding = self.encoder(x.transpose_(1, 2))
        loss, prediction = self.aam(embedding, label)
        return loss, prediction

    def extract_embedding(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x.transpose_(1, 2))
        return embedding
    
    def predict(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x.transpose_(1, 2))
        prediction = F.linear(
            F.normalize(embedding), 
            F.normalize(self.aam.fc_weights)
        )
        return prediction
    
    @staticmethod
    def build(
        cfg: PcfTdnnAamModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = PcfTdnnAamModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            if 'aam.fc_weights' not in sd:
                print('checkpoint do not have aam.fc_weights')
            elif sd['aam.fc_weights'].shape != model.aam.fc_weights.shape:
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
            print(f'PcfTdnnAamModel load checkpoint {checkpoint} with {keys}')
        return model

    def build_optimizer(
        self, 
        cfg: DictConfig,
    ):
        optimizer = instantiate(cfg.optim.algo, params=self.parameters())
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
