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
from pytorch_lightning.strategies import DDPStrategy
from src.specline_inference import Dataset, LLA_metric
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import os
import scipy.signal

def plot_22(spec, spec_back, x_encoded, pred, save_dir, filename, seg_idx = 1, param=''):

    # 确保都是np 且维度是 T F
    plt.figure(figsize=(15, 15))
    plt.title(f'{filename} result')

    plt.subplot(221)  # 在第一个子图中显示 process_x
    plt.pcolormesh(np.log10(spec + 1e-9),  # 转换为dB尺度
            shading='gouraud',  # 平滑渲染
            cmap='winter',  # 使用turbo颜色映射
            rasterized=True)  # 栅格化以减小文件大小
    plt.colorbar()  # 添加颜色条以显示数值范围
    plt.title('Input')

    plt.subplot(222)  # 在第一个子图中显示 process_x
    plt.pcolormesh(spec_back,  # 转换为dB尺度
            shading='gouraud',  # 平滑渲染
            cmap='winter',  # 使用turbo颜色映射
            rasterized=True)  # 栅格化以减小文件大小
    plt.colorbar()  # 添加颜色条以显示数值范围
    plt.title('input after background equetion')

    plt.subplot(223)  # 在第二个子图中显示 recons
    plt.pcolormesh(x_encoded,  # 转换为dB尺度
            shading='gouraud',  # 平滑渲染
            cmap='winter',  # 使用turbo颜色映射
            rasterized=True)  # 栅格化以减小文件大小
    plt.colorbar()  # 添加颜色条以显示数值范围
    plt.title('x_encoded predmap')

    plt.subplot(224)  # 在第二个子图中显示 recons
    plt.pcolormesh(pred,  # 转换为dB尺度
            shading='gouraud',  # 平滑渲染
            cmap='winter',  # 使用turbo颜色映射
            rasterized=True)  # 栅格化以减小文件大小
    plt.colorbar()  # 添加颜色条以显示数值范围
    plt.title('x_decoded predmap')

    plt.tight_layout()  # 自动调整子图参数，使之填充整个图像区域
    plt.savefig(os.path.join(save_dir, f'{filename}_{seg_idx}_{param}.png'))
    
    plt.close()

def tensor2numpy(x):
    x_np = x.detach().cpu().numpy()
    x_np = np.squeeze(x_np)
    return x_np

def plot_13(spec, spec_back, pred, save_dir, filename, seg_idx = 1):

    plt.figure(figsize=(15, 4))
    plt.title(f'{filename} result')

    plt.subplot(131)  # 在第一个子图中显示 process_x
    plt.pcolormesh(np.log10(spec + 1e-9),  # 转换为dB尺度
            shading='gouraud',  # 平滑渲染
            cmap='winter',  # 使用turbo颜色映射
            rasterized=True)  # 栅格化以减小文件大小
    plt.colorbar()  # 添加颜色条以显示数值范围
    plt.title('Input')

    plt.subplot(132)  # 在第一个子图中显示 process_x
    plt.pcolormesh(spec_back,  # 转换为dB尺度
            shading='gouraud',  # 平滑渲染
            cmap='winter',  # 使用turbo颜色映射
            rasterized=True)  # 栅格化以减小文件大小
    plt.colorbar()  # 添加颜色条以显示数值范围
    plt.title('input after background equetion')

    plt.subplot(133)  # 在第二个子图中显示 recons
    plt.pcolormesh(pred,  # 转换为dB尺度
            shading='gouraud',  # 平滑渲染
            cmap='winter',  # 使用turbo颜色映射
            rasterized=True)  # 栅格化以减小文件大小
    plt.colorbar()  # 添加颜色条以显示数值范围
    plt.title('x_decoded predmap')

    plt.tight_layout()  # 自动调整子图参数，使之填充整个图像区域
    plt.savefig(os.path.join(save_dir, f'{filename}_{seg_idx}.png'))    

def eval_one_wav(test_wav_file, f, model, device, save_dir, th=0.5, frame_length=128):

    filename = os.path.basename(test_wav_file[:-4])
    parent_folder_name = os.path.basename(os.path.dirname(test_wav_file))

    f.write(parent_folder_name + filename + '\n')
    print(parent_folder_name, test_wav_file)
    wav, fs = soundfile.read(test_wav_file)
    
    if len(wav.shape) > 1:
        wav = wav[:, 0].reshape(-1)

    _, _, Sxx = scipy.signal.spectrogram(wav, fs, nperseg=fs, noverlap=0)
    spec = Sxx[:256, :].T # T, F
    seg = True
    cut_freq = 0
    
    if seg:

        segment_length = frame_length
        T = spec.shape[0]
        num_segments = T // segment_length
        for seg_idx in range(num_segments):
            frame_start = seg_idx * segment_length
            if frame_start + segment_length > T:
                break
            segment_spec = spec[frame_start:frame_start + segment_length, :]                
            x = torch.tensor(segment_spec, dtype=torch.float32).unsqueeze_(0).unsqueeze_(0).to(device)  # 1,1,T,256

            if model_type == 'FLDNet_transformer' or model_type == 'LineSpecDetec': # encoder-decoder 结构
                
                if cut_freq:
                    x_feat, x_encoded, pred = model.forward_inference_cut_freq(x)
                else:
                    x_feat, x_encoded, pred = model.forward_inference_x(x) # 默认模型内有sigmoid

                x_feat_np = tensor2numpy(x_feat)
                pred_np = tensor2numpy(pred)
                pred_map = (pred_np > th).astype(int)
                x_encoded_np = tensor2numpy(x_encoded)
                x_encoded_np = (x_encoded_np > th).astype(int)

                freq_counts = np.sum(pred_map, axis=0)
                total_frames = pred_map.shape[0]
                freq_counts = freq_counts / total_frames
                valid_indices = np.where(freq_counts > 0.3)[0]
                ratios = freq_counts[valid_indices]
                result_dict = {freq: ratio for freq, ratio in zip(valid_indices, ratios)}
                write_str = ' '.join([str(cell) for cell in valid_indices])
                f.write(f'{seg_idx}:{write_str}\n')

                plot_22(segment_spec, x_feat_np, x_encoded_np, pred_map, save_dir, f'{parent_folder_name}_{filename}_{th}', seg_idx)

            else:

                x_feat, pred = model.forward_inference_x(x)
                x_feat_np = tensor2numpy(x_feat)
                pred_np = tensor2numpy(pred)
                pred_map = (pred_np > th).astype(int)

                plot_13(segment_spec, x_feat_np, pred_map, save_dir, f'{parent_folder_name}_{filename}_{th}', seg_idx)                       

                freq_counts = np.sum(pred_map, axis=0)
                total_frames = pred_map.shape[0]
                freq_counts = freq_counts / total_frames
                valid_indices = np.where(freq_counts > 0.3)[0]
                ratios = freq_counts[valid_indices]
                result_dict = {freq: ratio for freq, ratio in zip(valid_indices, ratios)}
                write_str = ' '.join([str(cell) for cell in valid_indices])
                f.write(f'{seg_idx}:{write_str}\n')

    # else:

    #     x = torch.tensor(spec, dtype=torch.float32).unsqueeze_(0).unsqueeze_(0).to(device)  # 1,1,T,256
    #     x_feat, pred = model.forward_inference(x)

    #     plt.figure(figsize=(15, 4))  # 创建一个新的图形，设置大小
    #     x_feat_np = x_feat.detach().cpu().numpy()
    #     x_feat_np = np.squeeze(x_feat_np)

    #     plt.subplot(131)  # 在第一个子图中显示 process_x
    #     plt.pcolormesh(np.log10(spec + 1e-9),  # 转换为dB尺度
    #             shading='gouraud',  # 平滑渲染
    #             cmap='winter',  # 使用turbo颜色映射
    #             rasterized=True)  # 栅格化以减小文件大小
    #     plt.colorbar()  # 添加颜色条以显示数值范围
    #     plt.title('Input')

    #     plt.subplot(133)  # 在第一个子图中显示 process_x
    #     pred_map = pred.detach().cpu().numpy()
    #     pred_map = np.squeeze(pred_map)  # 假设 process_x 是一个通道数为1的图像
    #     pred_map = (pred_map > th).astype(int)
    #     freq_counts = np.sum(pred_map, axis=0)
    #     total_frames = pred_map.shape[0]
    #     freq_counts = freq_counts / total_frames
    #     valid_indices = np.where(freq_counts > 0.3)[0]
    #     ratios = freq_counts[valid_indices]
    #     result_dict = {freq: ratio for freq, ratio in zip(valid_indices, ratios)}
    #     f.write(f'{valid_indices}\n')

    #     plt.pcolormesh(pred_map,  # 转换为dB尺度
    #             shading='gouraud',  # 平滑渲染
    #             cmap='winter',  # 使用turbo颜色映射
    #             rasterized=True)  # 栅格化以减小文件大小
    #     plt.colorbar()  # 添加颜色条以显示数值范围
    #     plt.title('PredMap')

    #     plt.subplot(132)  # 在第二个子图中显示 recons
    #     plt.pcolormesh(x_feat_np,  # 转换为dB尺度
    #             shading='gouraud',  # 平滑渲染
    #             cmap='winter',  # 使用turbo颜色映射
    #             rasterized=True)  # 栅格化以减小文件大小
    #     plt.colorbar()  # 添加颜色条以显示数值范围
    #     plt.title('label')

    #     plt.tight_layout()  # 自动调整子图参数，使之填充整个图像区域
    #     plt.savefig(os.path.join(save_dir, f'{filename}_th{th}total.png'))

def eval_one_wav_band(test_wav_file, f, model, device, save_dir, th=0.5, frame_length=128, freq_start=0, freq_end=256, freq_num=256):
    
    filename = os.path.basename(test_wav_file[:-4])
    parent_folder_name = os.path.basename(os.path.dirname(test_wav_file))

    f.write(parent_folder_name + filename + '\n')
    print(parent_folder_name, test_wav_file)
    wav, fs = soundfile.read(test_wav_file)
    
    if len(wav.shape) > 1:
        wav = wav[:, 0].reshape(-1)

    _, _, Sxx = scipy.signal.spectrogram(wav, fs, nperseg=fs, noverlap=0)
    Sxx = Sxx.T
    T, F = Sxx.shape
    seg = True
    cut_freq = 0
    total_freq_band_num = (freq_end - freq_start) // freq_num
    if seg:
        segment_length = frame_length
        num_segments = T // segment_length
        # 先遍历时间帧
        for seg_idx in range(num_segments):
            frame_start = seg_idx * segment_length
            if frame_start + segment_length > T:
                break
            segment_spec_time = Sxx[frame_start:frame_start + segment_length, :] # t f
            # 对每帧的指定频带范围进行处理

            for freq_counter in range(total_freq_band_num):    

                segment_spec = segment_spec_time[:, freq_start + freq_counter*freq_num:freq_start + (freq_counter+1)*freq_num] # 获取指定频带范围内的频谱图 t f
                x = torch.tensor(segment_spec, dtype=torch.float32).unsqueeze_(0).unsqueeze_(0).to(device)  # 1,1,T,256

                if model_type == 'FLDNet_transformer' or model_type == 'LineSpecDetec': # encoder-decoder 结构
                    
                    if cut_freq:
                        x_feat, x_encoded, pred = model.forward_inference_cut_freq(x)
                    else:
                        x_feat, x_encoded, pred = model.forward_inference_x(x) # 默认模型内有sigmoid

                    x_feat_np = tensor2numpy(x_feat)
                    pred_np = tensor2numpy(pred)
                    pred_map = (pred_np > th).astype(int)
                    x_encoded_np = tensor2numpy(x_encoded)
                    x_encoded_np = (x_encoded_np > th).astype(int)

                    freq_counts = np.sum(pred_map, axis=0)
                    total_frames = pred_map.shape[0]
                    freq_counts = freq_counts / total_frames
                    valid_indices = np.where(freq_counts > 0.3)[0]
                    ratios = freq_counts[valid_indices]
                    result_dict = {freq: ratio for freq, ratio in zip(valid_indices, ratios)}
                    write_str = ' '.join([str(cell + freq_start + freq_counter * freq_num) for cell in valid_indices])
                    f.write(f'{freq_start + freq_counter*freq_num}-{freq_start + (freq_counter+1)*freq_num}_t{seg_idx}:{write_str}\n')

                    plot_22(segment_spec, x_feat_np, x_encoded_np, pred_map, save_dir, f'{parent_folder_name}_{filename}_{th}', seg_idx, f'{freq_start + freq_counter*freq_num}-{freq_start + (freq_counter+1)*freq_num}')

                else:

                    x_feat, pred = model.forward_inference_x(x)
                    x_feat_np = tensor2numpy(x_feat)
                    pred_np = tensor2numpy(pred)
                    pred_map = (pred_np > th).astype(int)

                    plot_13(segment_spec, x_feat_np, pred_map, save_dir, f'{parent_folder_name}_{filename}_{th}', seg_idx)                       

                    freq_counts = np.sum(pred_map, axis=0)
                    total_frames = pred_map.shape[0]
                    freq_counts = freq_counts / total_frames
                    valid_indices = np.where(freq_counts > 0.3)[0]
                    ratios = freq_counts[valid_indices]
                    result_dict = {freq: ratio for freq, ratio in zip(valid_indices, ratios)}
                    write_str = ' '.join([str(cell) for cell in valid_indices])
                    f.write(f'{seg_idx}:{write_str}\n')

# FLDNet
model_type = 'FLDNet_transformer'
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
model_package = f'src.model.{model_type}'

name = f'FLDNet_TransformerModel'
model_class = getattr(import_module(model_package), name)
print(f'{model_class}')

# FLDNet_input_channel: int = 1
# FLDNet_encoder_channel_num: [16, 32, 64, 128] # 编码器通道数
# FLDNet_encoder_layer_num: [1, 4, 6, 8] # 编码器层数
# FLDNet_decoder_channel_num: [64, 32, 16] # 解码器通道数
# FLDNet_decoder_layer_num: [3, 2, 1] # 解码器层数

# FLDNet_blocks: 'Bottleneck' # 编码器和解码器块类型
# FLDNet_block_drop_path: 0.
# FLDNet_block_kwargs: None
# FLDNet_manual_stride: None

# Transformer_hidden_dim: 256
# Transformer_num_layers: 2
# Transformer_num_heads: 8
# Transformer_ffn_dim: 1024
# Transformer_dropout: 0.3
# Transformer_max_seq_len: 1000     # 位置编码参数
# Transformer_use_causal_mask: True  # 启用因果掩码

# frame_num_max: 64
# freq_num: 256
# use_ls_loss: False
# ls_loss_weight: 0.3

train_param = '0706_addstrongweak_64'
os.makedirs(f'./result/{train_param}', exist_ok=True)
model_ckpt_path = f'/workplace/exp_lite/model/0706_FLDNet/version_10/checkpoints/last.ckpt'
model_name = os.path.basename(model_ckpt_path)[:-4]

model_cfg = instantiate(cfg)

if model_type == 'FLDNet_transformer':
    model_cfg.frame_num_max = 64
    model_cfg.freq_num = 256
    model_cfg.Transformer_hidden_dim = 256

elif model_type == 'LineSpecDetec':   
    cfg.flip = False
    cfg.batch_size = 1
    model_cfg.Transformer_input_dim = 512
    model_cfg.local_norm = False

model = model_class.build(
        model_cfg, model_ckpt_path)

model.to(device)
model.eval()
test_sigmoid = nn.Sigmoid()
th = 0.5
test_type = 'singel_test'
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

    if test_type == 'singel':
        
        # E:\huangxian\data\wav\2024_1103_hx
        # E:\huangxian\data\wav\new\2022\wav\pos
        # E:\huangxian\data\wav\202401
        # E:\huangxian\data\wav\neg_v2
        # E:\huangxian\data\wav\new\2024
        # data\wav\dx

        wav_file_dir = '/workplace/data/wav/dx'
        data_type = 'dx'
        save_dir = f'/workplace/spec_line_result/{train_param}/{data_type}'
        run_type = 'eval_bands' # eval one band

        os.makedirs(save_dir, exist_ok=True)  # 确保保存目录存在
        test_wav_list = []
        for root, dir, files in os.walk(wav_file_dir):
            for file in files:
                if file.endswith('.wav'):
                    test_wav_list.append(os.path.join(root, file))

        f = open(os.path.join(save_dir, 'log.txt'), 'w')
        if run_type == 'eval_one_band':
            for test_wav_file in test_wav_list: eval_one_wav(test_wav_file, f, model, device, save_dir, th, frame_length=64)
        else:
            freq_start = 0
            freq_end = 6000
            freq_num = 256
            for test_wav_file in test_wav_list: eval_one_wav_band(test_wav_file, f, model, device, save_dir, th=0.5, frame_length=64, freq_start=freq_start, freq_end=freq_end, freq_num=freq_num)
        f.close()

    else:

        save_dir = f'/workplace/spec_line_result/{train_param}/single_test/'
        os.makedirs(save_dir, exist_ok=True)  # 确保保存目录存在
        f = open(os.path.join(save_dir, 'log.txt'), 'a')
        # '/workplace/data/wav/new/2022/wav/pos/02_20221105120059_72125942_322f_524f-988b_995b.wav'
        # '/workplace/data/wav/2024_1103_hx/ArrayData1103-2100-0100_901b_899b_266f_372f.wav'
        test_wav_file = '/workplace/data/wav/new/2022/wav/pos/02_20221105120059_72125942_322f_524f-988b_995b.wav'
        eval_one_wav(test_wav_file, f, model, device, save_dir, th=th, frame_length=128)