from collections import OrderedDict
from dataclasses import dataclass
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from src.utils import print
from pytorch_lightning import LightningModule
from src.module.lstm import LSTMModuleConfig, SpectrogramLSTM
from src.module.feature import MelSpecModule, MelSpecModuleConfig, SpecModuleConfig, SpecModule

@dataclass
class LSTMModelConfig(
    LSTMModuleConfig,
    SpecModuleConfig
):
    alpha: float = 0.5
    feat_flip: bool = True
    
class LSTMModel(LightningModule):
    def __init__(
        self,
        cfg: LSTMModuleConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.feature = SpecModule(cfg)
        self.encoder = SpectrogramLSTM(cfg)
        self.loss_fn = nn.BCEWithLogitsLoss()
        self.sigmoid = nn.Sigmoid()
        self.flip = cfg.feat_flip
        self.p_flip = 0.5

    def preprocess_feat(self, x: Tensor, label: Tensor):
        '''
            inpur shape:
            x : B F T
            label: B 1 T F
        '''
        # 取随机时长
        frame_start = random.randint(0, 240)
        x = x[:, 0:256, frame_start:frame_start + 256]
        x = x.transpose(1,2) # B T F 每一列是频率

        label = label.squeeze(dim=1)
        label = label[:, frame_start:frame_start + 256, :]
        # 随机进行水平或垂直翻转
        if self.flip:
            if torch.rand(1) < self.p_flip:
                x = torch.flip(x, dims=[2])  # 水平翻转图像
                label = torch.flip(label, dims=[2])  # 水平翻转标签
            if torch.rand(1) < self.p_flip:
                x = torch.flip(x, dims=[1])  # 垂直翻转图像
                label = torch.flip(label, dims=[1])  # 垂直翻转标签
            
        return x, label

    def forward(self, x: Tensor, label: Tensor):
        """
            x : wav B, 1, T
            label: label_matrix B, T, F
        """
        with torch.cuda.amp.autocast(False):
            x = self.feature(x) # B F T 256*500
        x, label = self.preprocess_feat(x, label)
        x = self.encoder(x) # B S M
        pred = self.sigmoid(x)
        loss = self.loss_fn(x, label)
        return pred, loss, label
    
    def inference(self, x: Tensor):

        # TODO 流式推理 每次保留隐状态

        with torch.cuda.amp.autocast(False):
            feat = self.feature(x)

        feat = feat[:, 0:256, 0:256]
        x = feat.transpose(1,2)
        x = self.encoder(x)# B 256 256
        return self.sigmoid(x), feat

    @staticmethod
    def build(
        cfg: LSTMModuleConfig,
        checkpoint: str,
        **kwargs
    ):
        model = LSTMModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            keys = model.load_state_dict(sd, strict=False)
            print(f'LSTMLineSpecDetecModel load checkpoint {checkpoint} with {keys}')
        return model
