import torch
import torch.nn as nn
from dataclasses import dataclass

@dataclass
class LSTMModuleConfig:
    lstm_feature_size: int = 256
    lstm_hidden_size: int = 512
    lstm_num_layers: int = 1
    lstm_dropout: float = 0.0
    lstm_bidirectional: bool = False

class SpectrogramLSTM(nn.Module):
    def __init__(self, cfg):
        """
        初始化LSTM模型。
        参数:
            feature_size (int): 输入特征的维度 (例如，时频图中每一帧的频点数)。
                                同时也是输出特征的维度。
            hidden_size (int): LSTM隐藏层单元的数量。
            num_layers (int): LSTM的层数。默认为1。
            dropout (float): 如果num_layers > 1，则在LSTM层之间应用的dropout概率。默认为0.0。
            bidirectional (bool): 是否使用双向LSTM。默认为False。
        """
        super(SpectrogramLSTM, self).__init__()
        self.feature_size = cfg.lstm_feature_size
        self.hidden_size = cfg.lstm_hidden_size
        self.num_layers = cfg.lstm_num_layers
        self.bidirectional = cfg.lstm_bidirectional

        # LSTM层
        # batch_first=True 表示输入和输出张量的维度格式为 (batch, seq, feature)
        self.lstm = nn.LSTM(
            input_size=cfg.feature_size,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
            bidirectional=cfg.bidirectional
        )

        # 全连接层，将LSTM的输出映射回原始的 feature_size
        # 如果是双向LSTM，则其输出维度是 hidden_size * 2
        fc_input_features = cfg.hidden_size * 2 if cfg.bidirectional else cfg.hidden_size
        self.fc = nn.Linear(fc_input_features, cfg.feature_size)

    def forward(self, x):
        """
        模型的前向传播。
        参数:
            x (torch.Tensor): 输入张量，形状为 (batch_size, seq_len, feature_size)。
                              batch_size: 批处理大小
                              seq_len: 序列长度 (时频图中的帧数)
                              feature_size: 每帧的特征维度 (频点数)
        返回:
            torch.Tensor: 输出张量，形状为 (batch_size, seq_len, feature_size)。
                          每一输入帧对应一个相同大小的输出帧。
        """
        # LSTM前向传播
        # lstm_out 形状: (batch_size, seq_len, num_directions * hidden_size)
        # h_n 形状: (num_layers * num_directions, batch_size, hidden_size) (最后一个时间步的隐藏状态)
        # c_n 形状: (num_layers * num_directions, batch_size, hidden_size) (最后一个时间步的细胞状态)
        lstm_out, (h_n, c_n) = self.lstm(x)

        # 将LSTM在每个时间步的输出通过全连接层
        # lstm_out: (batch_size, seq_len, hidden_size * num_directions)
        # self.fc 期望输入 (N, *, H_in)，输出 (N, *, H_out)
        # 因此可以直接将 lstm_out 传递给 self.fc，它会作用于序列的每个时间步
        output = self.fc(lstm_out)

        return output