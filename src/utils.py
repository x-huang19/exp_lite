import os
from pathlib import Path
from operator import itemgetter

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from rich import print as rich_print
from scipy.optimize import brentq
from sklearn.metrics import roc_curve
from scipy.interpolate import interp1d
# from matplotlib import pyplot as plt

# def visualize_spec_and_label(spec, label = None, pred = None, 
#                              freq_range = 300, 
#                              dpi = 100,
#                              save_path = None,
#                              log_ok = False):
#     """
#     可视化频谱图和标签
#     参数:
#         spec: numpy 表示频谱图数据
#         label: numpy 表示标签数据
#         pred: numpy 表示预测数据
#     """
    
#     # 转换为numpy数组
#     if torch.is_tensor(spec):
#         spec = spec.detach().cpu().numpy()
#     if pred is not None and torch.is_tensor(pred):
#         pred = pred.detach().cpu().numpy()
#     if label is not None and torch.is_tensor(label):
#         label = label.detach().cpu().numpy()
    
#     # 移除多余的维度
#     spec = np.squeeze(spec)
#     if pred is not None:
#         pred = np.squeeze(pred)
#     if label is not None:
#         label = np.squeeze(label)
    
#    # 确定子图数量和布局
#     n_plots = 1 + (pred is not None) + (label is not None)
    
#     # 创建图形和子图
#     plt.figure(figsize=(6*n_plots, 6), dpi=dpi)
    
#     # 绘制频谱图 (总是存在)
#     plt.subplot(1, n_plots, 1)
#     plt.pcolormesh(np.log10(spec + 1e-9) if log_ok else spec,  # 转换为对数尺度
#                   shading='gouraud',  # 平滑渲染
#                   cmap='winter',  # 使用winter颜色映射
#                   rasterized=True)  # 栅格化以减小文件大小
#     plt.xlim(0, freq_range)  # 设置频率范围
#     plt.colorbar(label='intensity [dB]')  # 添加颜色条
#     plt.gca().invert_yaxis()
#     plt.xlabel('freq [Hz]')
#     plt.ylabel('time [frame]')
#     plt.title('spectrum')
    
#     # 绘制预测结果 (如果提供)
#     if pred is not None:
#         plt.subplot(1, n_plots, 2)
#         plt.pcolormesh(np.log10(pred + 1e-9) if log_ok else pred,
#                       shading='gouraud',
#                       cmap='binary',
#                       rasterized=True)
#         plt.xlim(0, freq_range)
#         plt.colorbar(label='prediction')
#         plt.gca().invert_yaxis()
#         plt.xlabel('freq [Hz]')
#         plt.ylabel('time [frame]')
#         plt.title('model prediction')
    
#     # 绘制真实标签 (如果提供)
#     if label is not None:
#         plt.subplot(1, n_plots, n_plots)  # 最后一个子图位置
#         plt.pcolormesh(label,
#                       shading='gouraud',
#                       cmap='binary',
#                       rasterized=True)
#         plt.xlim(0, freq_range)
#         plt.colorbar(label='label')
#         plt.gca().invert_yaxis()
#         plt.xlabel('freq [Hz]')
#         plt.ylabel('time [frame]')
#         plt.title('ground truth')
    
#     plt.tight_layout()
    
#     # 保存或显示图像
#     if save_path is not None:
#         os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
#         plt.savefig(save_path, bbox_inches='tight')
#         plt.close()
#         print(f"图像已保存至: {save_path}")

def is_dist_ok():
    return dist.is_available() and dist.is_initialized()

def get_world_size():
    if is_dist_ok():
        return dist.get_world_size()
    else:
        return 1

def get_rank():
    if is_dist_ok():
        return dist.get_rank()
    else:
        return 0
    
def print(*x, **kwargs):
    if get_rank() == 0:
        rich_print(*x, **kwargs)

def rank_print(rank=0, *x, **kwargs):
    if get_rank() == rank:
        rich_print(*x, **kwargs)

def set_dist_print(rank):
    # disable print not in master proc
    import builtins as __builtin__
    builtin_print = __builtin__.print
    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if rank==0 or force:
            builtin_print(*args, **kwargs)
    __builtin__.print = print

    dist.barrier()

def setup_dist(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '77777'
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', rank=rank, world_size=world_size, init_method='env://')
    
    # disable print not in master proc
    import builtins as __builtin__
    builtin_print = __builtin__.print
    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if rank==0 or force:
            builtin_print(*args, **kwargs)
    __builtin__.print = print

    dist.barrier()

def cleanup_dist():
    dist.destroy_process_group()

def cosine_distance(x: np.ndarray, y: np.ndarray):
    # x: [1, embedding_dim]
    # y: [1, embedding_dim]
    return x @ y.T / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))

def calc_eer(scores, flags):
    fpr, tpr, thresholds = roc_curve(
        flags, scores, pos_label=1
    )
    eer = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)
    thresh = interp1d(fpr, thresholds)(eer).item()
    return eer, thresh

def calc_minDCF(scores, labels, c_fr, c_fa, p_target):
    # compute error rates
    sorted_indexes, thresholds = zip(
        *sorted(
            [(index, thresh) for index, thresh in enumerate(scores)], 
            key=itemgetter(1)
        )
    )
    sorted_labels = []
    labels = [labels[i] for i in sorted_indexes]
    fnrs = []
    fprs = []
    for i in range(len(labels)):
        if i == 0:
            fnrs.append(labels[i])
            fprs.append(1 - labels[i])
        else:
            fnrs.append(fnrs[i-1] + labels[i])
            fprs.append(fprs[i-1] + 1 - labels[i])
    fnrs_norm = sum(labels)
    fprs_norm = len(labels) - fnrs_norm
    fnrs = [x / float(fnrs_norm) for x in fnrs]
    fprs = [1 - x / float(fprs_norm) for x in fprs]
    # compute minDCF
    min_c_det = float('inf')
    min_c_det_thresh = thresholds[0]
    for i in range(len(fnrs)):
        c_det = c_fr * fnrs[i] * p_target + c_fa * fprs[i] * (1 - p_target)
        if c_det < min_c_det:
            min_c_det = c_det
            min_c_det_thresh = thresholds[i]
    c_def = min(c_fr * p_target, c_fa * (1 - p_target))
    min_dcf = min_c_det / c_def
    return min_dcf, min_c_det_thresh

# hydra resolvers
def parse_path(x: str):
    return Path(x)

def parse_sum(x, y):
    return x + y

def parse_axb(x, y):
    return x * y

def pad_wav(wav: np.array, dst_dur: int):
    cur_dur = wav.shape[-1]
    if dst_dur <= cur_dur:
        return wav[..., :dst_dur]
    # always pad the last dim
    pad_width = ((0,0),) * (len(wav.shape)-1) + ((0, dst_dur - cur_dur),)
    return np.pad(wav, pad_width, 'wrap')

def dino_get_params_groups(model):
    regularized = []
    not_regularized = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # we do not regularize biases nor Norm parameters
        if name.endswith(".bias") or len(param.shape) == 1:
            not_regularized.append(param)
        else:
            regularized.append(param)
    return [{'params': regularized}, {'params': not_regularized, 'weight_decay': 0.}]

def load_utt2spk(f):
    utt2spk = {}
    with open(f, 'r') as fr:
        for line in fr:
            utt, spk = line.strip().split()
            utt2spk[utt] = spk
    return utt2spk

def load_spk2utt(f):
    spk2utt = {}
    with open(f, 'r') as fr:
        for line in fr:
            spk, *utts = line.strip().split()
            spk2utt[spk] = utts
    return spk2utt

def params_counter(model: nn.Module):
    cnt = 0
    for p in model.parameters():
        cnt += p.numel()
    return cnt

