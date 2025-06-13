from dataclasses import dataclass
from collections import OrderedDict
import random
from typing import Dict, Tuple

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from omegaconf import DictConfig
from hydra.utils import instantiate

from src.module.feature import SpecModuleConfig, SpecModule
from src.model.mae_vit import MaeVitModule, MaeVitModuleConfig
from src.model.lstm import SpectrogramLSTM, LSTMModuleConfig

@dataclass
class MaeVitLstmModelConfig(SpecModuleConfig, 
                            MaeVitModuleConfig, 
                            LSTMModuleConfig):
    flip: bool = True
    fre_num: int = 256
    time_length: int = 150
    alpha: float = 0.5
    feat_flip: bool = True
    stage: str = 'pretrain' # fine_tune inference


class MaeVitLstmModel(pl.LightningModule):
    def __init__(self, cfg: MaeVitLstmModelConfig):
        super().__init__()
        self.cfg = cfg
        self.feature = SpecModule(cfg)
        self.encoder = MaeVitModule(cfg)
        self.lstm_encoder = SpectrogramLSTM(cfg)
        self.loss_fn = nn.BCEWithLogitsLoss()
        self.sigmoid = nn.Sigmoid()
        self.flip = cfg.feat_flip
        self.stage = cfg.stage
        self.p_flip = 0.5
        self.step = 0

    def on_after_backward(self) -> None:
        self.step += 1

    def preprocess_feat(self, x: Tensor, label: Tensor):
        '''
            input shape:
            x : B F T
            label: B 1 T F
        '''
        # 取随机时长
        frame_start = random.randint(0, 240)
        x = x[:, 0:self.cfg.fre_num, frame_start:frame_start + self.cfg.time_length]
        x = x.transpose(1, 2)  # B T F 每一列是频率

        label = label.squeeze(dim=1)
        label = label[:, frame_start:frame_start + self.cfg.time_length, :]
        
        # 随机进行水平或垂直翻转
        if self.flip:
            if torch.rand(1) < self.p_flip:
                x = torch.flip(x, dims=[2])  # 水平翻转图像
                label = torch.flip(label, dims=[2])  # 水平翻转标签
            if torch.rand(1) < self.p_flip:
                x = torch.flip(x, dims=[1])  # 垂直翻转图像
                label = torch.flip(label, dims=[1])  # 垂直翻转标签
            
        return x, label

    def forward(self, x: Tensor, label: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
            x : wav B, 1, T
            label: label_matrix B, T, F
        """
        with torch.cuda.amp.autocast(False):
            feat = self.feature(x)
        
        if self.cfg.stage == 'pretrain':
            # Pretrain only MaeVitModule, freeze other parts.
            for param in self.encoder.parameters():
                param.requires_grad = True
            for param in self.lstm_encoder.parameters():
                param.requires_grad = False

            loss = self.encoder(feat.unsqueeze(1))
            return None, loss, label  # No prediction needed during pretrain
        
        else:
            # Fine-tune the downstream LSTM on top of the frozen MaeVitModule.
            for param in self.encoder.parameters():
                param.requires_grad = False
            for param in self.lstm_encoder.parameters():
                param.requires_grad = True

            feat, _, _ = self.encoder.forward_encoder(feat.unsqueeze(1))  # Get features from MaeVitModule and pass to LSTM
            pred = self.lstm_encoder(feat)  # B S M
            pred = self.sigmoid(pred)
            loss = self.loss_fn(pred, label)

            return loss

    def inference(self, x: Tensor):
        with torch.cuda.amp.autocast(False):
            feat = self.feature_extractor(x)

        feat = feat[:, 0:self.cfg.fre_num, 0:self.cfg.time_length]
        feat = feat.transpose(1, 2)
        feat = self.encoder(feat.unsqueeze(1))[1]  # Get features from MaeVitModule
        pred = self.lstm_encoder(feat)  # B S M
        
        return self.sigmoid(pred), feat

    @staticmethod
    def build(cfg: MaeVitLstmModelConfig, checkpoint: str = None, **kwargs):
        model = MaeVitLstmModel(cfg)
        
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
        
            if cfg.stage == 'downstream':
                # Filter out the state_dict to only include keys related to the encoder (MaeVitModule)
                encoder_state_dict = {k: v for k, v in mae_vit_state_dict.items() if k.startswith('encoder.')}
                mae_vit_state_dict = ckpt['state_dict']
                # Load the pre-trained MAE-ViT model weights
                model.encoder.load_state_dict(encoder_state_dict, strict=False)
                print(f'MaeVitLstmModel loaded encoder from checkpoint {checkpoint}')

            # elif cfg.stage == 'inference':

                
        return model

    def build_optimizer(self, cfg: DictConfig):
        params = add_weight_decay(self, cfg.optim.algo.weight_decay)
        optimizer = instantiate(cfg.optim.algo, params=params)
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
            k2 = scheduler['schedu1ler'].load_state_dict(ckpt['lr_schedulers'][0])
            print(f'load optimizer checkpoint: {k1}')
            print(f'load scheduler checkpoint: {k2}')

        return optimizer, scheduler