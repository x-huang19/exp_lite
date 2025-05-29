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
cfg.batch_size = 1
name = 'LineSpecDetecModel'
model_class = getattr(import_module(model_package), name)
print(f'{model_class}')
model_cfg = instantiate(cfg)
# model_ckpt_path = '/workplace/exp_lite/log/0525_woOTA_woConsistency/LineSpecDetec/line_dataset_cycv1/train/lightning_logs/version_2/checkpoints/last.ckpt'
model_ckpt_path = '/workplace/exp_lite/log/0529_/LineSpecDetec/line_dataset_cycv1/train/lightning_logs/version_0/checkpoints/last.ckpt'
model = model_class.build(
        model_cfg, model_ckpt_path)

model.to(device)
model.eval()
test_sigmoid = nn.Sigmoid()
debug = False

if debug:

    from src.model.LineSpecDetec import TemporalConsistencyLoss

    def test_temporal_consistency_loss():
        # 设置随机种子以确保可重复性
        torch.manual_seed(0)
        
        # 创建一个模拟的特征张量，形状为 [batch_size, sequence_length, feature_dim]
        batch_size = 4
        sequence_length = 10
        feature_dim = 5
        
        features = torch.randn(batch_size, sequence_length, feature_dim)
        
        # 初始化损失函数对象
        loss_fn = TemporalConsistencyLoss(window_size=2, weight=0.1)
        
        # 计算损失
        loss_value = loss_fn(features)
        
        print(f"Computed Loss: {loss_value.item()}")
        
        # 预期的输出可以通过手动计算或预先运行来确定
        # 这里我们仅检查是否可以成功执行
        assert not torch.isnan(loss_value), "Loss should not be NaN"
        assert loss_value >= 0, "Loss should be non-negative"

    test_temporal_consistency_loss()

else:
    # test_wav_file = '/workplace/data/jtc_total_segment/目标_5.wav'
    # test_wav_file = '/workplace/data/jtc_total_segment_v2/ArrayData1103-2100-0100_878b_898b_139f_218f_1.wav'
    # filename = os.path.basename(test_wav_file[:-4])
    # wav, fs = soundfile.read(test_wav_file)
    # label = None

    test_npy_path = '/workplace/data/simulate_line_data/fs5000_snr-20_interFalse/signal__135.npy'
    wav = np.load(test_npy_path)
    filename = os.path.basename(test_npy_path[:-4])
    label = np.load(test_npy_path.replace('signal', 'label'))

    x = torch.tensor(wav, dtype=torch.float32).unsqueeze_(0).unsqueeze_(0).to(device)
    if label is not None:
        label = torch.tensor(label, dtype=torch.float32).unsqueeze_(0).to(device)
        print(label.shape)

    if label is not None:
        x_feat, pred, label = model.inference(x, label)
    else:
        x_feat, pred, label = model.inference(x)


    pred = test_sigmoid(pred) 
    print(x_feat.shape, pred.shape, label.shape)

    # 计算mask中的重建的平均误差和方差

    plt.figure(figsize=(15, 4))  # 创建一个新的图形，设置大小
    x_feat_np = x_feat.detach().cpu().numpy()
    x_feat_np = np.squeeze(x_feat_np)

    plt.subplot(131)  # 在第一个子图中显示 process_x
    plt.pcolormesh(np.log10(x_feat_np),  # 转换为dB尺度
            shading='gouraud',  # 平滑渲染
            cmap='winter',  # 使用turbo颜色映射
            rasterized=True)  # 栅格化以减小文件大小
    plt.colorbar()  # 添加颜色条以显示数值范围
    plt.title('Input')

    plt.subplot(132)  # 在第一个子图中显示 process_x
    pred_map = pred.detach().cpu().numpy()
    pred_map = np.squeeze(pred_map)  # 假设 process_x 是一个通道数为1的图像

    plt.pcolormesh(pred_map,  # 转换为dB尺度
            shading='gouraud',  # 平滑渲染
            cmap='winter',  # 使用turbo颜色映射
            rasterized=True)  # 栅格化以减小文件大小
    plt.colorbar()  # 添加颜色条以显示数值范围
    plt.title('PredMap')
    
    plt.subplot(133)  # 在第二个子图中显示 recons
    label_np = label.detach().cpu().numpy()
    label_np = np.squeeze(label_np)  # 假设 recons 是一个通道数为1的图像
    plt.pcolormesh(label_np,  # 转换为dB尺度
            shading='gouraud',  # 平滑渲染
            cmap='winter',  # 使用turbo颜色映射
            rasterized=True)  # 栅格化以减小文件大小
    plt.colorbar()  # 添加颜色条以显示数值范围
    plt.title('label')

    # plt.subplot(133)  # 在第三个子图中显示 errormap
    # plt.imshow(errormap_np, cmap='winter')  # 使用 viridis 颜色映射
    # plt.colorbar()  # 添加颜色条以显示数值范围
    # plt.title('Error Map')

    plt.tight_layout()  # 自动调整子图参数，使之填充整个图像区域
    plt.savefig(f'./png/Conv1D_Transformer_0529_test_all_{filename}.png')