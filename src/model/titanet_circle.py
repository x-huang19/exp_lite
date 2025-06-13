from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor
from src.utils import print
from pytorch_lightning import LightningModule
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.module.titanet import TitaNetModule, TitaNetModuleConfig
from src.optim.loss.circle_loss import CircleLoss, CircleLossConfig


@dataclass
class TitaNetCircleModelConfig(
    MelSpecModuleConfig,
    TitaNetModuleConfig,
    CircleLossConfig
): 
    freeze_encoder: bool = False
    freeze_encoder_steps: int = 0

class TitaNetCircleModel(LightningModule):
    def __init__(
        self,
        cfg: TitaNetCircleModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.feature = MelSpecModule(cfg)
        self.encoder = TitaNetModule.get_titanet(
            model_size=cfg.titanet_model_size,
            n_mels=cfg.titanet_n_mels,
            embedding_size=cfg.titanet_embedding_dim)
        self.circle = CircleLoss(cfg)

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
        embedding = self.encoder(x)
        loss, prediction = self.circle(embedding, label)
        return loss, prediction

    def extract_embedding(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x)
        return embedding
    
    def extract_cls_embedding(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x)
        cls = F.linear(F.normalize(embedding), F.normalize(self.circle.fc_weights))
        return cls

    @staticmethod
    def build(
        cfg: TitaNetCircleModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = TitaNetCircleModel(cfg)
        offset = kwargs['offset']
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            if 'circle.fc_weights' not in sd:
                print('checkpoint do not have circle.fc_weights')
            elif sd['circle.fc_weights'].shape != model.circle.fc_weights.shape:
                assert sd['circle.fc_weights'].shape[1] == model.circle.fc_weights.shape[1]
                if offset < 0:
                    print(f"checkpoint classes {sd['circle.fc_weights'].shape[0]} != model classes {model.circle.fc_weights.shape[0]}, omit pretrained weight, make sure in finetune stage")
                    sd.pop('circle.fc_weights')
                else:
                    target_spk_num = model.circle.fc_weights.shape[0]
                    new_weights = sd['circle.fc_weights'][offset:offset+target_spk_num, :]
                    sd['circle.fc_weights'] = new_weights
                    print(f'use {offset}-{offset+target_spk_num} weights')
            keys = model.load_state_dict(sd, strict=False)
            print(f'TitaNetCircleModel load checkpoint {checkpoint} with {keys}')
        return model
