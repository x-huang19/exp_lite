from collections import OrderedDict
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import MSELoss
from src.utils import print
from pytorch_lightning import LightningModule
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.optim.loss.circle_loss import CircleLoss, CircleLossConfig
from src.module.masked_transformer import (MaskedTransformerModule,
                                           MaskedTransformerModuleConfig)


@dataclass
class MaskedTransformerCircleModelConfig(
    MelSpecModuleConfig,
    MaskedTransformerModuleConfig,
    CircleLossConfig
):
    use_mse: bool = True
    mse_weight: float = 0.5
    freeze_encoder: bool = False
    freeze_encoder_steps: int = 100

class MaskedTransformerCircleModel(LightningModule):
    def __init__(
        self,
        cfg: MaskedTransformerCircleModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.feature = MelSpecModule(cfg)
        self.encoder = MaskedTransformerModule(cfg)
        self.circle = CircleLoss(cfg)
        self.mse = MSELoss() if cfg.use_mse else None
        self.mse_weight = cfg.mse_weight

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
        embedding_mask, embedding_ori = self.encoder(x.transpose(1, 2))
        loss, prediction = self.circle(embedding_mask, label)
        if self.mse is not None:
            loss_mse = self.mse(embedding_mask, embedding_ori)
            loss = loss * (1-self.mse_weight) + loss_mse * self.mse_weight
        return loss, prediction

    def extract_embedding(self, x: Tensor):
        x = self.feature(x)
        _, embedding = self.encoder(x.transpose(1, 2))
        return embedding
    
    @staticmethod
    def build(
        cfg: MaskedTransformerCircleModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = MaskedTransformerCircleModel(cfg)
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
            print(f'MaskedTransformerCircleModel load checkpoint {checkpoint} with {keys}')
        return model
