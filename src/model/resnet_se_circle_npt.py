from collections import OrderedDict
from dataclasses import dataclass

import torch
from torch import Tensor
from src.utils import print
from pytorch_lightning import LightningModule
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.module.resnet_se import ResNetSeModuleConfig, get_resnet_se
from src.optim.loss.circle_npt_loss import CircleNptLoss, CircleNptLossConfig


@dataclass
class ResNetSeCircleNptModelConfig(
    MelSpecModuleConfig,
    ResNetSeModuleConfig,
    CircleNptLossConfig
):
    version: int = 1
    freeze_encoder: bool = False
    freeze_encoder_steps: int = 0

class ResNetSeCircleNptModel(LightningModule):
    def __init__(
        self,
        cfg: ResNetSeCircleNptModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.feature = MelSpecModule(cfg)
        self.encoder = get_resnet_se(cfg)
        assert self.encoder is not None, 'invalid resnet se model version'
        self.circle_npt = CircleNptLoss(cfg)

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
        embedding = self.encoder(x.unsqueeze_(1).transpose_(2, 3))
        loss, prediction = self.circle_npt(embedding, label)
        return loss, prediction

    def extract_embedding(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x.unsqueeze_(1).transpose(2, 3))
        return embedding

    @staticmethod
    def build(
        cfg: ResNetSeCircleNptModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = ResNetSeCircleNptModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            if sd['circle_npt.fc_weights'].shape != model.circle_npt.fc_weights.shape:
                assert sd['circle_npt.fc_weights'].shape[1] == model.circle_npt.fc_weights.shape[1]
                print(f"checkpoint classes {sd['circle_npt.fc_weights'].shape[0]} != model classes {model.circle_npt.fc_weights.shape[0]}, omit pretrained weight, make sure in finetune stage")
                sd.pop('circle_npt.fc_weights')
            keys = model.load_state_dict(sd, strict=False)
            print(f'ResNetSeCircleNptModel load checkpoint {checkpoint} with {keys}')
        return model
