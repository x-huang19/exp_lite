from dataclasses import dataclass, field
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class Conv1dEncoderDecoderModuleConfig:

    Conv1D_input_channels: int = 1
    Conv1D_initial_conv_out_channels: int = 16
    Conv1D_res_block_encoder_channels: Tuple[int, ...] = (16, 32)
    Conv1D_res_block_decoder_channels: Tuple[int, ...] = (16, 16)
    Conv1D_sequence_length: int = 10
    Conv1D_use_attention_encoder_stages: Tuple[bool, ...] = (True, False)
    Conv1D_num_attention_heads: int = 4
    
class SelfAttention1D(nn.Module):
    """
    1D 自注意力机制模块 (Multi-Head Attention)。
    对输入序列 (Batch, Channels, SeqLen) 在 SeqLen 维度上进行自注意力计算。
    Channels 被视为 embedding_dim。
    """
    def __init__(self, channels, num_heads=4):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"通道数 ({channels}) 必须能被注意力头数 ({num_heads}) 整除。")
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        # 使用 Conv1D 实现线性投影 (等效于 Linear 层作用于每个位置)
        self.query = nn.Conv1d(channels, channels, kernel_size=1) # 输出总维度为 channels
        self.key = nn.Conv1d(channels, channels, kernel_size=1)
        self.value = nn.Conv1d(channels, channels, kernel_size=1)

        self.out_proj = nn.Conv1d(channels, channels, kernel_size=1) # 最终输出投影

    def forward(self, x):
        # x 的形状: (batch_size, channels, seq_len)
        B, C, L = x.shape

        # 1. 线性投影并切分多头
        # (B, C, L) -> (B, num_heads, head_dim, L)
        q = self.query(x).view(B, self.num_heads, self.head_dim, L)
        k = self.key(x).view(B, self.num_heads, self.head_dim, L)
        v = self.value(x).view(B, self.num_heads, self.head_dim, L)

        # 2. 计算注意力分数 (Scaled Dot-Product Attention)
        # q: (B, num_heads, L, head_dim) - 需要转置为 (B, num_heads, L, head_dim)
        # k: (B, num_heads, head_dim, L) - 保持不变
        q_permuted = q.permute(0, 1, 3, 2) # (B, num_heads, L, head_dim)

        # (B, num_heads, L, head_dim) @ (B, num_heads, head_dim, L) -> (B, num_heads, L, L)
        attn_scores = torch.matmul(q_permuted, k) / (self.head_dim ** 0.5)
        attn_probs = F.softmax(attn_scores, dim=-1)

        # 3. 加权求和
        # attn_probs: (B, num_heads, L, L)
        # v: (B, num_heads, head_dim, L) - 需要转置为 (B, num_heads, L, head_dim)
        v_permuted = v.permute(0, 1, 3, 2) # (B, num_heads, L, head_dim)
        
        # (B, num_heads, L, L) @ (B, num_heads, L, head_dim) -> (B, num_heads, L, head_dim)
        context = torch.matmul(attn_probs, v_permuted)

        # 4. 合并多头并进行最终投影
        # (B, num_heads, L, head_dim) -> (B, C, L)
        context = context.permute(0, 1, 3, 2).contiguous().view(B, C, L)
        
        out = self.out_proj(context)
        
        # 残差连接 (注意力模块内部的残差)
        return x + out


class ResidualBlock1D(nn.Module):
    """
    1D 残差块。
    包含两个1D卷积层，一个可选的自注意力模块，以及一个跳跃连接。
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=None,
                 attention_module_class=None, num_attention_heads=4):
        super().__init__()
        if padding is None:
            padding = (kernel_size - 1) // 2 # 保证 stride=1 时序列长度不变

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.attention = None
        if attention_module_class:
            # 注意力模块作用在 conv1 的输出上
            self.attention = attention_module_class(out_channels, num_heads=num_attention_heads)

        # 第二个卷积层，stride 通常为1
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, 1, padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)

        # 跳跃连接的投影层，用于匹配维度
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        if self.attention:
            out = self.attention(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity # 加上跳跃连接
        out = self.relu(out) # 最后的激活函数
        return out


class Conv1dEncoderDecoderModule(nn.Module):
    """
    增强版的1D卷积编解码网络。
    使用 ResidualBlock1D (可集成Attention) 构建编码器和解码器。
    输入和输出维度保持为 (B, T, N, sequence_length)。
    """
    def __init__(self, cfg):
        super().__init__()
        self.sequence_length = cfg.Conv1D_sequence_length
        # input_channels 指的是reshape后送入1D卷积的通道数，通常为1
        self.internal_input_channels = cfg.Conv1D_input_channels 

        # 初始卷积层：将通道数从 internal_input_channels 提升
        self.initial_conv = nn.Sequential(
            nn.Conv1d(self.internal_input_channels, cfg.Conv1D_initial_conv_out_channels, 
                      kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(cfg.Conv1D_initial_conv_out_channels),
            nn.ReLU(inplace=True)
        )
        current_channels = cfg.Conv1D_initial_conv_out_channels

        # --- 编码器 --- inputshape B 1 D -> B 32 D/8
        self.encoder_blocks = nn.ModuleList()
        
        attn_class_stage1 = SelfAttention1D if cfg.Conv1D_use_attention_encoder_stages[0] else None
        self.encoder_blocks.append(
            ResidualBlock1D(
                in_channels=current_channels,
                out_channels=cfg.Conv1D_res_block_encoder_channels[0],
                stride=2,
                attention_module_class=attn_class_stage1,
                num_attention_heads=cfg.Conv1D_num_attention_heads
            )
        )
        current_channels = cfg.Conv1D_res_block_encoder_channels[0]

        attn_class_stage2 = SelfAttention1D if len(cfg.Conv1D_use_attention_encoder_stages) > 1 and cfg.Conv1D_use_attention_encoder_stages[1] else None
        self.encoder_blocks.append(
            ResidualBlock1D(
                in_channels=current_channels,
                out_channels=cfg.Conv1D_res_block_encoder_channels[1],
                stride=2, # 降采样
                attention_module_class=attn_class_stage2,
                num_attention_heads=cfg.Conv1D_num_attention_heads
            )
        )
        current_channels = cfg.Conv1D_res_block_encoder_channels[1]
    
        attn_class_stage3 = SelfAttention1D if len(cfg.Conv1D_use_attention_encoder_stages) > 1 and cfg.Conv1D_use_attention_encoder_stages[1] else None
        self.encoder_blocks.append(
            ResidualBlock1D(
                in_channels=current_channels,
                out_channels=cfg.Conv1D_res_block_encoder_channels[2],
                stride=2, # 降采样
                attention_module_class=attn_class_stage3,
                num_attention_heads=cfg.Conv1D_num_attention_heads
            )
        )
        current_channels = cfg.Conv1D_res_block_encoder_channels[2]

        # --- 解码器 ---
        self.decoder_blocks = nn.ModuleList()
        
        # 第一个解码器反卷积/上采样层 + 残差块
        # 从编码器的最后一个块的通道 (res_block_encoder_channels[1]) 提升/转换为 res_block_decoder_channels[0]
        self.decoder_blocks.append(
            nn.Sequential(
                nn.ConvTranspose1d(current_channels, cfg.Conv1D_res_block_decoder_channels[0],
                                    kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
                nn.BatchNorm1d(cfg.Conv1D_res_block_decoder_channels[0]),
                nn.ReLU(inplace=True)
            )
        )
        current_channels = cfg.Conv1D_res_block_decoder_channels[0]
        self.decoder_blocks.append(
            ResidualBlock1D( # 残差块在相同序列长度和通道数下操作
                in_channels=current_channels,
                out_channels=current_channels, # 通常解码器残差块不改变通道数
                stride=1
            )
        )

        # 第二个解码器反卷积/上采样层 (如果需要) + 残差块
        # 从 res_block_decoder_channels[0] 转换为 res_block_decoder_channels[1] (通常等于 initial_conv_out_channels)
        self.decoder_blocks.append(
            nn.Sequential(
                nn.ConvTranspose1d(current_channels, cfg.Conv1D_res_block_decoder_channels[1],
                                   kernel_size=3, stride=1, padding=1, bias=False), # 若上一步已恢复长度，则stride=1
                nn.BatchNorm1d(cfg.Conv1D_res_block_decoder_channels[1]),
                nn.ReLU(inplace=True)
            )
        )
        current_channels = cfg.Conv1D_res_block_decoder_channels[1]
        self.decoder_blocks.append(
            ResidualBlock1D(
                in_channels=current_channels,
                out_channels=current_channels,
                stride=1
            )
        )
        
        # 最终卷积层：将通道数映射回 internal_input_channels (通常是1)
        self.final_conv = nn.Conv1d(current_channels, self.internal_input_channels, 
                                    kernel_size=3, stride=1, padding=1)

    def forward_encoder(self, x):

        B, T, N, L = x.shape
        if L != self.sequence_length:
            raise ValueError(f"输入张量的最后一个维度应为 {self.sequence_length}, 得到 {L}")
        
        # 处理 B*T*N = 0 的情况 (例如，在模型导出或空批次时)
        if B * T * N == 0:
            return torch.zeros_like(x) # 返回正确形状的零张量

        # 1. Reshape for Conv1D: (B, T, N, L) -> (B*T*N, internal_input_channels, L)
        x_reshaped = x.reshape(B * T * N, self.internal_input_channels, L)

        encoded = self.initial_conv(x_reshaped)
        encoded = self.encoder_blocks[0](encoded)
        print(f'Encoded shape after encoder1 block: {encoded.shape}')
        encoded = self.encoder_blocks[1](encoded) # 经过降采样
        print(f'Encoded shape after encoder2 block: {encoded.shape}')
        encoded = self.encoder_blocks[2](encoded) # 经过降采样
        print(f'Encoded shape after encoder3 block: {encoded.shape}')        
        encoded = encoded.reshape(B, T, -1)
        print(f'Encoded shape after reshaping: {encoded.shape}')
        return x

    def forward(self, x):

        B, T, N, L = x.shape
        if L != self.sequence_length:
            raise ValueError(f"输入张量的最后一个维度应为 {self.sequence_length}, 得到 {L}")
        
        # 处理 B*T*N = 0 的情况 (例如，在模型导出或空批次时)
        if B * T * N == 0:
            return torch.zeros_like(x) # 返回正确形状的零张量

        # 1. Reshape for Conv1D: (B, T, N, L) -> (B*T*N, internal_input_channels, L)
        x_reshaped = x.reshape(B * T * N, self.internal_input_channels, L)

        # 2. 初始卷积
        encoded = self.initial_conv(x_reshaped)

        # 3. 编码器残差块
        # 跳跃连接信息可以存储起来用于解码器 (类似U-Net)，但这里简化为串行
        encoded = self.encoder_blocks[0](encoded)
        print(f'Encoded shape after encoder1 block: {encoded.shape}')
        encoded = self.encoder_blocks[1](encoded) # 经过降采样
        print(f'Encoded shape after encoder2 block: {encoded.shape}')
        encoded = self.encoder_blocks[2](encoded) # 经过降采样
        print(f'Encoded shape after encoder3 block: {encoded.shape}')
        encoded = encoded.reshape(B, T, -1)
        print(f'Encoded shape after reshaping: {encoded.shape}')
        # 4. 解码器
        decoded = self.decoder_blocks[0](encoded) # ConvTranspose1d + BN + ReLU
        decoded = self.decoder_blocks[1](decoded) # ResidualBlock1D
        decoded = self.decoder_blocks[2](decoded) # ConvTranspose1d + BN + ReLU
        decoded = self.decoder_blocks[3](decoded) # ResidualBlock1D
        
        # 5. 最终卷积层
        output_conv1d = self.final_conv(decoded)

        # 6. Reshape back: (B*T*N, internal_input_channels, L) -> (B, T, N, L)
        output = output_conv1d.reshape(B, T, N, L)
        return output
