from importlib import import_module

import torch
import torch.nn as nn
from omegaconf import DictConfig
from hydra.utils import instantiate
from pytorch_lightning import Trainer
from omegaconf import OmegaConf
import soundfile

from src.utils import dino_get_params_groups
from src.utils import rich_print as print
from src.task.ssl import SslTask
from src.task.base import BaseTask
from src.task.classification import ClassificationTask
from src.task.Rebuild import RebuildTask
from src.task.LineSpecDetec import LineSpecDetecTask
from src.task.ssl_line_detection import SslSpTask
# from pytorch_lightning.strategies import DDPStrategy, DataParallelStrategy
from pytorch_lightning.strategies import DDPStrategy

import matplotlib.pyplot as plt
import numpy as np
import os

device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
model_package = 'src.model.mae_vit'
cfg = OmegaConf.load('/workplace/exp_lite/config/model/mae_'
                     'vit.yaml')
cfg.flip=False
name = 'MaeVitModel'
model_class = getattr(import_module(model_package), name)
print(f'{model_class}')
model_cfg = instantiate(cfg)
model = model_class.build(
        model_cfg, checkpoint='/workplace/exp_lite/log/ssl_mix_dataset_0515/mae_vit/ssl_line_dataset_cycv1/train/lightning_logs/version_1/checkpoints/global_step=299.0-train_loss=0.008.ckpt')

model.to(device)
model.eval()

# test_wav_file = 

# test_npy_path = '/workplace/data/simulate_line_data/fs5000_snr-20_interFalse/signal__122.npy'
# wav = np.load(test_npy_path)
# x = torch.tensor(wav, dtype=torch.float32).unsqueeze_(0).unsqueeze_(0).to(device)

precess_x, loss, recons, errormap, mask = model.forward_viz(x)
print(loss.item())

# 计算mask中的重建的平均误差和方差
# Visualize errormap
errormap_np = errormap.detach().cpu().numpy()
errormap_np = np.squeeze(errormap_np)  # 假设 errormap 是一个通道数为1的图像

plt.figure(figsize=(12, 4))  # 创建一个新的图形，设置大小

plt.subplot(131)  # 在第一个子图中显示 process_x
process_x_np = precess_x.detach().cpu().numpy()
process_x_np = np.squeeze(process_x_np)  # 假设 process_x 是一个通道数为1的图像
plt.pcolormesh(process_x_np,  # 转换为dB尺度
        shading='gouraud',  # 平滑渲染
        cmap='winter',  # 使用turbo颜色映射
        rasterized=True)  # 栅格化以减小文件大小
plt.colorbar()  # 添加颜色条以显示数值范围
plt.title('Process X')

plt.subplot(132)  # 在第二个子图中显示 recons
recons_np = recons.detach().cpu().numpy()
recons_np = np.squeeze(recons_np)  # 假设 recons 是一个通道数为1的图像
plt.pcolormesh(recons_np,  # 转换为dB尺度
        shading='gouraud',  # 平滑渲染
        cmap='winter',  # 使用turbo颜色映射
        rasterized=True)  # 栅格化以减小文件大小
plt.colorbar()  # 添加颜色条以显示数值范围
plt.title('Reconstructed Image')

plt.subplot(133)  # 在第三个子图中显示 errormap
plt.imshow(errormap_np, cmap='winter')  # 使用 viridis 颜色映射
plt.colorbar()  # 添加颜色条以显示数值范围
plt.title('Error Map')

plt.tight_layout()  # 自动调整子图参数，使之填充整个图像区域
plt.savefig(f'./ssl_test_{name}.png')