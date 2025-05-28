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
import scipy

device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
model_package = 'src.model.LineSpecDetec'
cfg = OmegaConf.load('/workplace/exp_lite/config/model/LineSpecDetec.yaml')
cfg.flip = False
name = 'LineSpecDetecModel'
model_class = getattr(import_module(model_package), name)
print(f'{model_class}')
model_cfg = instantiate(cfg)
model_ckpt_path = '/workplace/exp_lite/log/Freq_Block_0525_conv1dencoder_transformerdecoder/LineSpecDetec/line_dataset_cycv1/train/lightning_logs/version_1/checkpoints/last.ckpt'
model = model_class.build(
        model_cfg, model_ckpt_path)

model.to(device)
model.eval()
test_sigmoid = nn.Sigmoid()
debug = False

if debug:
    # test_wav_file = '/workplace/data/jtc_total_segment/目标_5.wav'
    # filename = os.path.basename(test_wav_file[:-4])
    # wav, fs = soundfile.read(test_wav_file)
    label = None
    debug_input = torch.randn((32,256,50), dtype = torch.float32, device=device)
    model.debug(debug_input)

else:
    # test_wav_file = '/workplace/data/jtc_total_segment/目标_5.wav'
    # filename = os.path.basename(test_wav_file[:-4])
    # wav, fs = soundfile.read(test_wav_file)
    label = None

    test_npy_path = '/workplace/data/simulate_line_data/fs5000_snr-20_interFalse/signal__122.npy'
    wav = np.load(test_npy_path)

    label = np.load(test_npy_path.replace('signal', 'label'))
    filename = os.path.basename(test_npy_path[:-4])

    x = torch.tensor(wav, dtype=torch.float32).unsqueeze_(0).unsqueeze_(0).to(device)
    if label is not None:
        label = torch.tensor(label, dtype=torch.float32).unsqueeze_(0).to(device)
        print(label.shape)
        
    if label is not None:
        x_feat, pred, label = model.inference(x, label)
    else:
        x_feat, pred, label = model.inference(x)


    mapping = test_sigmoid(pred)

    print(x_feat.shape, pred.shape, label.shape)

    # 计算mask中的重建的平均误差和方差
    # Visualize errormap
    # errormap_np = errormap.detach().cpu().numpy()
    # errormap_np = np.squeeze(errormap_np)  # 假设 errormap 是一个通道数为1的图像

    # plt.figure(figsize=(15, 4))  # 创建一个新的图形，设置大小
    # x_feat_np = x_feat.detach().cpu().numpy()
    # x_feat_np = np.squeeze(x_feat_np)

    # plt.subplot(131)  # 在第一个子图中显示 process_x
    # plt.pcolormesh(np.log10(x_feat_np),  # 转换为dB尺度
    #         shading='gouraud',  # 平滑渲染
    #         cmap='winter',  # 使用turbo颜色映射
    #         rasterized=True)  # 栅格化以减小文件大小
    # plt.colorbar()  # 添加颜色条以显示数值范围
    # plt.title('Input')

    # plt.subplot(132)  # 在第一个子图中显示 process_x
    # pred_map = pred.detach().cpu().numpy()
    # pred_map = np.squeeze(pred_map)  # 假设 process_x 是一个通道数为1的图像
    # plt.pcolormesh(pred_map,  # 转换为dB尺度
    #         shading='gouraud',  # 平滑渲染
    #         cmap='winter',  # 使用turbo颜色映射
    #         rasterized=True)  # 栅格化以减小文件大小
    # plt.colorbar()  # 添加颜色条以显示数值范围
    # plt.title('PredMap')

    # plt.subplot(133)  # 在第二个子图中显示 recons
    # label_np = label.detach().cpu().numpy()
    # label_np = np.squeeze(label_np)  # 假设 recons 是一个通道数为1的图像
    # plt.pcolormesh(label_np,  # 转换为dB尺度
    #         shading='gouraud',  # 平滑渲染
    #         cmap='winter',  # 使用turbo颜色映射
    #         rasterized=True)  # 栅格化以减小文件大小
    # plt.colorbar()  # 添加颜色条以显示数值范围
    # plt.title('label')

    # # plt.subplot(133)  # 在第三个子图中显示 errormap
    # # plt.imshow(errormap_np, cmap='winter')  # 使用 viridis 颜色映射
    # # plt.colorbar()  # 添加颜色条以显示数值范围
    # # plt.title('Error Map')

    # plt.tight_layout()  # 自动调整子图参数，使之填充整个图像区域
    # plt.savefig(f'./model1_Conv1D_test_{filename}.png')