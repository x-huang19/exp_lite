from collections import OrderedDict
from dataclasses import dataclass

import torch
from torch import Tensor
from src.utils import print
from pytorch_lightning import LightningModule
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.module.ecapa_tdnn import EcapaTdnnModule, EcapaTdnnModuleConfig
from src.optim.loss.aam_softmax import AAMSoftMaxLoss, AAMSoftMaxLossConfig


@dataclass
class EcapaTdnnAamModelConfig(
    MelSpecModuleConfig,
    EcapaTdnnModuleConfig,
    AAMSoftMaxLossConfig
):
    freeze_encoder: bool = False
    freeze_encoder_steps: int = 100

class EcapaTdnnAamModel(LightningModule):
    def __init__(
        self,
        cfg: EcapaTdnnAamModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.feature = MelSpecModule(cfg)
        self.encoder = EcapaTdnnModule(cfg)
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
        embedding = self.encoder(x.transpose(1, 2))
        loss, prediction = self.aam(embedding, label)
        return loss, prediction

    def extract_embedding(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x.transpose(1, 2))
        return embedding
    
    @staticmethod
    def build(
        cfg: EcapaTdnnAamModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = EcapaTdnnAamModel(cfg)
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
            print(f'EcapaTdnnAamModel load checkpoint {checkpoint} with {keys}')
        return model