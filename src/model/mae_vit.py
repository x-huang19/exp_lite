from collections import OrderedDict
from dataclasses import dataclass

import torch
from torch import Tensor
from omegaconf import DictConfig
from src.utils import print
from hydra.utils import instantiate
from pytorch_lightning import LightningModule
from src.module.feature import MelSpecModule, MelSpecModuleConfig, SpecModuleConfig, SpecModule
from src.module.mae_vit import MaeVitModule, MaeVitModuleConfig


def add_weight_decay(model, weight_decay=1e-5, skip_list=()):
    decay = []
    no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue  # frozen weights
        if len(param.shape) == 1 or name.endswith(".bias") or name in skip_list:
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {'params': no_decay, 'weight_decay': 0.},
        {'params': decay, 'weight_decay': weight_decay}]

def OTA_smooth(p: torch.Tensor):

    """
    去除连续谱
    参数:
        p: 输入频谱矩阵，形状为 [B, nf, nt]
    返回:
        out: 平滑后的频谱矩阵，与输入 p 形状相同 [B, nf, nt]
    """
    p_t = p.permute(0, 2, 1) # B T F
    B, nt, nf = p_t.shape
    M = 2  # 窗口大小
    alpha = 1.3  # 阈值系数

    pad_val_start = p_t[:, :, 0:1].expand(-1, -1, M) # p_t[:, :, 0:1] 形状为 [B, nt, 1]。将其扩展为 [B, nt, M]
    pad_val_end = p_t[:, :, -1:].expand(-1, -1, M) # p_t[:, :, -1:] 形状为 [B, nt, 1]。将其扩展为 [B, nt, M]
    padded_p = torch.cat((pad_val_start, p_t, pad_val_end), dim=2)  # 形状为 [B, nt, M + nf + M] 沿维度2（nf 维度）拼接

    out = torch.zeros_like(p_t, device=p.device, dtype=p.dtype) # 形状为 [B, nt, nf]

    for k_col_padded in range(M, M + nf):  # k_col_padded 遍历 padded_p 中的中心列的原始索引范围 (对应 nf 维度)
        
        window = padded_p[:, :, k_col_padded - M : k_col_padded + M + 1]  # 获取窗口数据; 形状 [B, nt, 2*M+1]
        tmp_sorted, _ = torch.sort(window, dim=2)  # 对窗口内的值进行排序 (沿维度2, 即窗口维度)
        
        tmp_mean = torch.mean(tmp_sorted.float(), dim=2, keepdim=True)  # 计算窗口内的平均值; 形状 [B, nt, 1]
        tmp_flag = tmp_sorted < (alpha * tmp_mean)  # 标记小于阈值(alpha*平均值)的点; BoolTensor, 形状 [B, nt, 2*M+1]
        
        denominator = torch.sum(tmp_flag, dim=2, dtype=p.dtype) # [B, nt]
        numerator = torch.sum(tmp_sorted * tmp_flag, dim=2)  # [B, nt]
        
        final_mean = torch.zeros(B, nt, device=p.device, dtype=p.dtype) # 形状 [B, nt]
        nonzero_idx = torch.abs(denominator) > 1e-9 # 选择分母不为零的索引, 形状 [B, nt]
        
        final_mean[nonzero_idx] = numerator[nonzero_idx] / denominator[nonzero_idx]
        
        # out 的列索引对应于 p_t 的列索引
        out[:, :, k_col_padded - M] = final_mean

    return out.permute(0, 2, 1) # 转置回原始形状 [B, nf, nt]

def extract_compensated_spectrum(P: torch.Tensor, eps=1e-9):
    """
    背景均衡，包含连续谱估计、减去连续谱并进行补偿和归一化
    
    参数:
        P: 输入频谱矩阵，形状为 [B, nf, nt]
        eps: 用于避免除零的小常数
    返回:
        compensated_spectrum: 补偿后的频谱矩阵 (torch.Tensor)，形状为 [B, nf, nt]
    """
    continuous_spectrum = OTA_smooth(P)  # P 是张量, 返回张量, 形状 [B, nf, nt]
    sf = P
    sf_smooth = continuous_spectrum  # 形状 [B, nf, nt]
    y_before_compensate = sf - sf_smooth  # 形状 [B, nf, nt]
    
    sf_smooth_min_vals = torch.min(sf_smooth, dim=1, keepdim=True).values  # 形状 [B, 1, nt]
    sf_smooth_max_vals = torch.max(sf_smooth, dim=1, keepdim=True).values  # 形状 [B, 1, nt]
    sf_smooth_range = sf_smooth_max_vals - sf_smooth_min_vals  # 形状 [B, 1, nt] 
    sf_compensate = (sf_smooth - sf_smooth_min_vals) / (sf_smooth_range + eps)  # 形状 [B, nf, nt] # 补偿因子
    
    y = y_before_compensate / (1 + sf_compensate + eps)  # 形状 [B, nf, nt], 为分母也添加eps
    y_min_vals = torch.min(y, dim=1, keepdim=True).values  # 形状 [B, 1, nt] 计算 y 每列的最小值和最大值 (沿维度1，频率轴)
    y_max_vals = torch.max(y, dim=1, keepdim=True).values  # 形状 [B, 1, nt]
    y_range = y_max_vals - y_min_vals  # 形状 [B, 1, nt]
    y_normalized = (y - y_min_vals) / (y_range + eps)  # 形状 [B, nf, nt] 归一化
    
    compensated_spectrum = y_normalized

    return compensated_spectrum

@dataclass
class MaeVitModelConfig(
    SpecModuleConfig,
    MaeVitModuleConfig
):
    flip: bool = True
    fre_num: int = 256
    time_length: int = 150
    pass

class MaeVitModel(LightningModule):
    def __init__(
        self,
        cfg: MaeVitModelConfig
    ):
        super().__init__()
        self.feature = SpecModule(cfg)
        self.encoder = MaeVitModule(cfg)
        self.flip = cfg.flip
        self.fre_num = cfg.fre_num
        self.time_length = cfg.time_length
        self.p_flip = 0.5
        self.step = 0
    
    def on_after_backward(self) -> None:
        self.step += 1

    def preprocess(self, x):
        """
        x: B F T
        add OTA filter
        add data augmetation
        """
        B, F, T = x.shape
        x = extract_compensated_spectrum(x) # 背景均衡

        frame_start = torch.randint(0, T - self.time_length, (1,), device=x.device).item()
        x = x[:, 0:self.fre_num, frame_start:frame_start + self.time_length]
        x = x.transpose(1,2) # B T F 每一列是频率

        # no need label
        # 随机进行水平或垂直翻转
        if self.flip:
            if torch.rand(1) < self.p_flip:
                x = torch.flip(x, dims=[2])  # 水平翻转图像
            if torch.rand(1) < self.p_flip:
                x = torch.flip(x, dims=[1])  # 垂直翻转图像       

        return x


    def forward(self, x: Tensor, *args, **kwargs):
        with torch.cuda.amp.autocast(False):
            x = self.feature(x)

        x = self.preprocess(x)
        loss, _, _ = self.encoder(x.unsqueeze_(1))
        return loss

    def forward_viz(self, x: Tensor, *args, **kwargs):

        with torch.cuda.amp.autocast(False):
            x = self.feature(x)

        x = self.preprocess(x)
        x_copy = x.clone()
        loss, recons, errormap, mask = self.encoder.forward_viz(x.unsqueeze(1))
        return x_copy, loss, recons, errormap, mask       

    def extract_embedding(self, x: Tensor): # TODO
        pass
    
    @staticmethod
    def build(
        cfg: MaeVitModelConfig,
        checkpoint: str,
        **kwargs
    ):
        model = MaeVitModel(cfg)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            keys = model.load_state_dict(sd, strict=True)
            print(f'MaeVitModel load checkpoint {checkpoint} with {keys}')
        return model

    def build_optimizer(
        self, 
        cfg: DictConfig
    ):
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
            k2 = scheduler['scheduler'].load_state_dict(ckpt['lr_schedulers'][0])
            print(f'load optimizer checkpoint: {k1}')
            print(f'load scheduler checkpoint: {k2}')

        return optimizer, scheduler
