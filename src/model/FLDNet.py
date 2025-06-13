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
from src.module.FLDNet import FLDNetModule, FLDNetModuleConfig, CompositeLoss
from src.module.feature import MelSpecModule, MelSpecModuleConfig, SpecModuleConfig, SpecModule

@dataclass
class FLDNetModelConfig(
    FLDNetModuleConfig,
    SpecModuleConfig
):
    alpha: float = 0.5
    feat_flip: bool = True
    
class FLDNetModel(LightningModule):
    def __init__(
        self,
        cfg: FLDNetModelConfig
    ):
        super().__init__()
        self.cfg = cfg
        self.feature = SpecModule(cfg)
        self.encoder = FLDNetModule(cfg)
        self.loss_fn = CompositeLoss(cfg.alpha)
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
        x_new, label_new = self.preprocess_feat(x, label)
        
        x = self.encoder(x_new.unsqueeze_(1)) # B 1 256 256
        pred_map = torch.squeeze(x, dim=1)
        ce_loss, ls_loss = self.loss_fn(pred_map, label_new)
        return ce_loss, ls_loss, self.sigmoid(pred_map), label_new
    
    def inference(self, x: Tensor):
        with torch.cuda.amp.autocast(False):
            feat = self.feature(x)

        feat = feat[:, 0:256, 0:256]
        x = feat.transpose(1,2)
        x = torch.squeeze(self.encoder(x.unsqueeze_(1)), dim=1) # B 256 256
        return self.sigmoid(x), feat

    @staticmethod
    def build(
        cfg: FLDNetModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = FLDNetModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            keys = model.load_state_dict(sd, strict=False)
            print(f'FLDNetModel load checkpoint {checkpoint} with {keys}')
        return model
