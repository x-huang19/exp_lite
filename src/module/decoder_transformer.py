from dataclasses import dataclass
from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

@dataclass
class TransformerDecoderModuleConfig:

    Transformer_hidden_dim: int = 256
    Transformer_num_layers: int = 4
    Transformer_num_heads: int = 8
    Transformer_ffn_dim: int = 1024
    Transformer_dropout: float = 0.1
    Transformer_max_seq_len: int = 1000     # 位置编码参数
    Transformer_use_causal_mask: bool = True  # 启用因果掩码


class PositionalEncoding(nn.Module):
    """
    标准的正弦位置编码
    """
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [batch_size, seq_len, d_model]
        return x + self.pe[:, :x.size(1), :]


def generate_causal_mask(seq_len, device):
    """
    生成因果掩码，确保位置i只能关注位置j，其中j≤i
    """
    # 创建下三角矩阵（包括对角线）
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
    # 转换为布尔掩码，True表示需要屏蔽的位置
    mask = mask.bool()
    # 转换为float掩码，-inf表示需要屏蔽的位置
    mask = mask.float().masked_fill(mask, float('-inf'))
    return mask


class TransformerDecoderLayer(nn.Module):
    """
    自定义的Transformer解码器层，支持因果掩码，专为线谱检测任务优化
    """
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.1):
        super().__init__()
        # 自注意力层
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        # 前馈网络
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        
        # 归一化层
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        
        # 激活函数
        self.activation = nn.GELU()  # 使用GELU替代ReLU，通常在现代Transformer中表现更好

    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        
        # 自注意力
        src2 = self.norm1(src)
        src2, _ = self.self_attn(src2, src2, src2, attn_mask=src_mask,
                                 key_padding_mask=src_key_padding_mask)
        src = src + self.dropout1(src2)
        
        # 前馈网络
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout2(self.activation(self.linear1(src2))))
        src = src + self.dropout3(src2)
        
        return src
    
class TransformerDecoderModule(nn.Module):
    """
    完整的Transformer解码器，用于线谱检测中的时序建模，支持因果性约束
    """
    def __init__(self, cfg):
        super().__init__()
        
        # 配置参数
        self.hidden_dim = cfg.Transformer_hidden_dim
        self.num_layers = cfg.Transformer_num_layers
        self.use_causal_mask = cfg.Transformer_use_causal_mask
        
        # 位置编码
        self.pos_encoder = PositionalEncoding(cfg.Transformer_hidden_dim, cfg.Transformer_max_seq_len)
        
        # 解码器层
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(
                d_model=cfg.Transformer_hidden_dim,
                nhead=cfg.Transformer_num_heads,
                dim_feedforward=cfg.Transformer_ffn_dim,
                dropout=cfg.Transformer_dropout
            ) for _ in range(cfg.Transformer_num_layers)
        ])
        
        # 输出投影层
        self.output_projection = nn.Linear(cfg.Transformer_hidden_dim, cfg.Transformer_hidden_dim)
        
        # 初始化参数
        self._init_parameters()
    
    def _init_parameters(self):
        """初始化模型参数"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, encoder_features, mask=None):
        """
        前向传播函数
        
        Args:
            encoder_features: 编码器输出的特征，形状为 [B, T, D]
            mask: 可选的自定义注意力掩码
            
        Returns:
            output: 解码器输出，形状与输入一致
            temporal_loss: 如果启用时序一致性则返回损失，否则为None
        """
        # 获取序列长度
        seq_len = encoder_features.size(1)
        
        # 如果启用因果掩码且未提供自定义掩码，则生成因果掩码
        if self.use_causal_mask and mask is None:
            causal_mask = generate_causal_mask(seq_len, encoder_features.device)
        else:
            causal_mask = mask
            
        # 添加位置编码
        x = self.pos_encoder(encoder_features)
        
        # 通过解码器层
        for layer in self.decoder_layers:
            x = layer(x, src_mask=causal_mask)
        
        # 输出投影
        output = self.output_projection(x)
    
        return output