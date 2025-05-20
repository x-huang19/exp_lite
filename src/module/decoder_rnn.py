from typing import Tuple
from dataclasses import dataclass

import torch.nn as nn
from torch import Tensor

@dataclass
class DecRnnModuleConfig:
    decrnn_type: str = 'lstm'
    decrnn_input_dim: int = 128
    decrnn_hidden_dim: int = 128
    decrnn_layer_num: int = 2
    decrnn_bias: bool = True
    decrnn_dropout: float = 0.0
    decrnn_bidirect: bool = True
    decrnn_proj_dim: int = 80

class DecRnnModule(nn.Module):
    def __init__(
        self,
        cfg: DecRnnModuleConfig
    ):
        super().__init__()
        self.cfg = cfg
        dec_class = nn.LSTM if cfg.decrnn_type == 'lstm' \
            else nn.GRU if cfg.decrnn_type == 'gru' \
            else None
        assert dec_class is not None, f'invalid dec type: {cfg.decrnn_type}'
        self.decoder = nn.LSTM(
            cfg.decrnn_input_dim,
            cfg.decrnn_hidden_dim,
            cfg.decrnn_layer_num,
            cfg.decrnn_bias,
            batch_first=True,
            dropout=cfg.decrnn_dropout,
            bidirectional=cfg.decrnn_bidirect
        )
        rnn_out_dim = cfg.decrnn_hidden_dim * 2 if cfg.decrnn_bidirect \
            else cfg.decrnn_hidden_dim
        self.proj = nn.Linear(rnn_out_dim, cfg.decrnn_proj_dim)

    def forward(self, x: Tensor) -> Tensor:
        x, *_ = self.decoder(x.transpose(1, 2))
        x = self.proj(x).transpose(1, 2)
        return x