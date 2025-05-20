from collections import OrderedDict
from dataclasses import dataclass

import torch
from torch import Tensor
from src.utils import print
from pytorch_lightning import LightningModule
from src.module.feature import MelSpecModule, MelSpecModuleConfig
from src.module.ecapa_tdnn import EcapaTdnnModule, EcapaTdnnModuleConfig
from src.optim.loss.vicreg_loss import VicRegLoss, VicRegLossConfig


@dataclass
class EcapaTdnnVicRegModelConfig(
    MelSpecModuleConfig,
    EcapaTdnnModuleConfig,
    VicRegLossConfig
):
    pass

class EcapaTdnnVicRegModel(LightningModule):
    def __init__(
        self,
        cfg: EcapaTdnnVicRegModelConfig
    ):
        super().__init__()
        self.feature = MelSpecModule(cfg)
        self.encoder = EcapaTdnnModule(cfg)
        self.vicreg = VicRegLoss(cfg)

    def _forward(self, x: Tensor):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x)
        x = self.encoder(x)
        return x

    def forward(self, x_1: Tensor, x_2: Tensor = None):
        assert x_2 is not None
        x_1 = self._forward(x_1)
        x_2 = self._forward(x_2)
        loss = self.vicreg(x_1, x_2)
        return loss

    def extract_embedding(self, x: Tensor):
        x = self.feature(x)
        embedding = self.encoder(x)
        return embedding
    
    @staticmethod
    def build(
        cfg: EcapaTdnnVicRegModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = EcapaTdnnVicRegModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            if 'vicreg' in checkpoint:
                keys = model.load_state_dict(sd, strict=True)
            else:
                keys = model.student.load_state_dict(sd, strict=False)
                print('start from pretrained model')
            print(f'EcapaTdnnVicRegModel load checkpoint {checkpoint} with {keys}')
        return model
