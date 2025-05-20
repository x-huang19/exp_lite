from random import choice
from collections import OrderedDict
from dataclasses import dataclass

import torch
from torch import Tensor
from src.utils import print
from pytorch_lightning import LightningModule
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.module.mae_vit import MaeVitModule, MaeVitModuleConfig
from src.module.ecapa_tdnn import EcapaTdnnModule, EcapaTdnnModuleConfig
from src.optim.loss.circle_loss import CircleLoss, CircleLossConfig


@dataclass
class MaeEcapaTdnnCircleModelConfig(
    MelSpecModuleConfig,
    MaeVitModuleConfig,
    EcapaTdnnModuleConfig,
    CircleLossConfig
):
    aug_type: int = 0
    mae_aug_checkpoint: str = None
    freeze_encoder: bool = False
    freeze_encoder_steps: int = 100

class MaeEcapaTdnnCircleModel(LightningModule):
    def __init__(
        self,
        cfg: MaeEcapaTdnnCircleModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.feature = MelSpecModule(cfg)
        self.mae_aug = MaeVitModule(cfg)
        self.encoder = EcapaTdnnModule(cfg)
        self.circle = CircleLoss(cfg)

        self.step = 0

    def on_train_start(self):
        self.feature.requires_grad_(False)
        self.mae_aug.requires_grad_(False)
        if self.cfg.freeze_encoder:
            self.encoder.requires_grad_(False)
        
    def on_after_backward(self):
        self.step += 1
        if self.cfg.freeze_encoder:
            if self.step > self.cfg.freeze_encoder_steps:
                self.encoder.requires_grad_(True)
    
    def chunk_input(self, x: Tensor):
        div = x.shape[-1] // self.cfg.mae_vit_img_size[-1]
        mod = x.shape[-1] % self.cfg.mae_vit_img_size[-1]
        assert mod == 0
        if div == 1:
            return x, 1
        x = x.chunk(div, dim=-1)
        x = torch.cat(x)
        return x, div

    def mean_embedding(self, x: Tensor, div):
        if div == 1:
            return x
        x = torch.stack(x.chunk(div), dim=1).mean(dim=1)
        return x

    def forward(self, x: Tensor, label: Tensor):
        with torch.cuda.amp.autocast(False), torch.no_grad():
            x = self.feature(x)
            x, div = self.chunk_input(x)
            if self.cfg.aug_type == 0:
                x = self.mae_aug.forward_aug(x.unsqueeze_(1))
                chunk_num=1
            elif self.cfg.aug_type == 1:
                x_mae = self.mae_aug.forward_aug(x.unsqueeze_(1))
                x = torch.cat([x, x_mae])
                label = torch.cat([label]*2)
                chunk_num = 2
        embedding = self.encoder(x.squeeze_(1).transpose_(1, 2))
        embedding = self.mean_embedding(embedding, div)
        loss, prediction = self.circle(embedding, label)
        prediction = choice(prediction.chunk(chunk_num))
        return loss, prediction

    def extract_embedding(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x.transpose_(1, 2))
        return embedding
    
    @staticmethod
    def build(
        cfg: MaeEcapaTdnnCircleModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = MaeEcapaTdnnCircleModel(cfg)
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
            print(f'MaeEcapaTdnnCircleModel load checkpoint {checkpoint} with {keys}')
        else:
            assert cfg.mae_aug_checkpoint is not None
            mae_checkpoint = torch.load(cfg.mae_aug_checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in mae_checkpoint['state_dict'].items():
                k = k[6:]
                if k.startswith('encoder'):
                    sd[k[8:]] = v
            model.mae_aug.load_state_dict(sd)
            print(f'use mae aug checkpoint: {cfg.mae_aug_checkpoint}')
        return model
