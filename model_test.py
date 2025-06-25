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

import matplotlib.pyplot as plt
import numpy as np
import os
import scipy

model_type = 'FLDNet'
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
model_package = f'src.model.{model_type}'
cfg = OmegaConf.load(f'/workplace/exp_lite/config/model/{model_type}.yaml')
# cfg.flip = False
# cfg.batch_size = 1
name = f'{model_type}Model'
model_class = getattr(import_module(model_package), name)
print(f'{model_class}')

train_param = '0619_mixlowsnr_offline_lr1e-31e-6_outdim512_0.1dropout_FLDNet'
os.makedirs(f'./result/{train_param}', exist_ok=True)
model_ckpt_path = f'/workplace/exp_lite/model_0624/FLDNet/version_5/checkpoints/last.ckpt'
model_name = os.path.basename(model_ckpt_path)[:-4]

model_cfg = instantiate(cfg)
# model_cfg.Transformer_input_dim = 512
# model_cfg.local_norm = True

model = model_class.build(
        model_cfg, model_ckpt_path)

model.to(device)
model.eval()
test_sigmoid = nn.Sigmoid()
test_type = 'singel'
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
        # test_wav_file = '/workplace/data/jtc_total_segment/目标_5.wav' ArrayData1103-2100-0100_901b_899b_266f_372f_
        # test_wav_file = f'/workplace/data/jtc_total_segment_v2/ArrayData1103-2100-0100_901b_899b_266f_372f_{m}.wav'
        # /workplace/data/jtc_total_segment_v2/ArrayData1103-2100-0100_878b_898b_139f_218f_{m}.wav

        wav_file_dir = '/workplace/data/256/'
        save_dir = f'/workplace/spec_line_result/{train_param}'
        os.makedirs(save_dir, exist_ok=True)  # 确保保存目录存在
        test_wav_list = []
        for root, dir, files in os.walk(wav_file_dir):
            for file in files:
                if file.endswith('.wav'):
                    test_wav_list.append(os.path.join(root, file))

        f = open(os.path.join(save_dir, 'log.txt'), 'w')

        for test_wav_file in test_wav_list:

            filename = os.path.basename(test_wav_file[:-4])
            f.write(filename + '\n')
            print(test_wav_file)
            wav, fs = soundfile.read(test_wav_file)
            label = None
            
            # test_npy_path = '/workplace/data/simulate_line_data/fs5000_snr-20_interFalse/signal__135.npy'
            # wav = np.load(test_npy_path)
            # label = np.load(test_npy_path.replace('signal', 'label'))
            # filename = os.path.basename(test_npy_path[:-4])

            _, _, Sxx = scipy.signal.spectrogram(wav, fs, nperseg=fs, noverlap=0)
            spec = Sxx[:256, :].T # T, F
            seg = True
            if seg:
                segment_length = 64
                T = spec.shape[0]
                num_segments = T // segment_length
                for seg_idx in range(num_segments):
                    frame_start = seg_idx * segment_length
                    if frame_start + segment_length > T:
                        break
                    segment_spec = spec[frame_start:frame_start + segment_length, :]                
                    x = torch.tensor(segment_spec, dtype=torch.float32).unsqueeze_(0).unsqueeze_(0).to(device)  # 1,1,T,256
                    x_feat, pred = model.forward_inference(x)

                    plt.figure(figsize=(15, 4))  # 创建一个新的图形，设置大小
                    x_feat_np = x_feat.detach().cpu().numpy()
                    x_feat_np = np.squeeze(x_feat_np)

                    plt.subplot(131)  # 在第一个子图中显示 process_x
                    plt.pcolormesh(np.log10(segment_spec + 1e-9),  # 转换为dB尺度
                            shading='gouraud',  # 平滑渲染
                            cmap='winter',  # 使用turbo颜色映射
                            rasterized=True)  # 栅格化以减小文件大小
                    plt.colorbar()  # 添加颜色条以显示数值范围
                    plt.title('Input')

                    plt.subplot(133)  # 在第一个子图中显示 process_x
                    pred_map = pred.detach().cpu().numpy()
                    pred_map = np.squeeze(pred_map)  # 假设 process_x 是一个通道数为1的图像
                    pred_map = (pred_map > 0.5).astype(int)
                    freq_counts = np.sum(pred_map, axis=0)
                    total_frames = pred_map.shape[0]
                    freq_counts = freq_counts / total_frames
                    valid_indices = np.where(freq_counts > 0.3)[0]
                    ratios = freq_counts[valid_indices]
                    result_dict = {freq: ratio for freq, ratio in zip(valid_indices, ratios)}
                    write_str = ' '.join([str(cell) for cell in valid_indices])
                    f.write(f'{seg_idx}:{write_str}\n')

                    plt.pcolormesh(pred_map,  # 转换为dB尺度
                            shading='gouraud',  # 平滑渲染
                            cmap='winter',  # 使用turbo颜色映射
                            rasterized=True)  # 栅格化以减小文件大小
                    plt.colorbar()  # 添加颜色条以显示数值范围
                    plt.title('PredMap')

                    plt.subplot(132)  # 在第二个子图中显示 recons
                    plt.pcolormesh(x_feat_np,  # 转换为dB尺度
                            shading='gouraud',  # 平滑渲染
                            cmap='winter',  # 使用turbo颜色映射
                            rasterized=True)  # 栅格化以减小文件大小
                    plt.colorbar()  # 添加颜色条以显示数值范围
                    plt.title('after background equetion')

                    plt.tight_layout()  # 自动调整子图参数，使之填充整个图像区域
                    plt.savefig(os.path.join(save_dir, f'{filename}_{seg_idx}.png'))

            else:
                    x = torch.tensor(spec, dtype=torch.float32).unsqueeze_(0).unsqueeze_(0).to(device)  # 1,1,T,256
                    x_feat, pred = model.forward_inference(x)

                    plt.figure(figsize=(15, 4))  # 创建一个新的图形，设置大小
                    x_feat_np = x_feat.detach().cpu().numpy()
                    x_feat_np = np.squeeze(x_feat_np)

                    plt.subplot(131)  # 在第一个子图中显示 process_x
                    plt.pcolormesh(np.log10(spec + 1e-9),  # 转换为dB尺度
                            shading='gouraud',  # 平滑渲染
                            cmap='winter',  # 使用turbo颜色映射
                            rasterized=True)  # 栅格化以减小文件大小
                    plt.colorbar()  # 添加颜色条以显示数值范围
                    plt.title('Input')

                    plt.subplot(133)  # 在第一个子图中显示 process_x
                    pred_map = pred.detach().cpu().numpy()
                    pred_map = np.squeeze(pred_map)  # 假设 process_x 是一个通道数为1的图像
                    pred_map = (pred_map > 0.5).astype(int)
                    freq_counts = np.sum(pred_map, axis=0)
                    total_frames = pred_map.shape[0]
                    freq_counts = freq_counts / total_frames
                    valid_indices = np.where(freq_counts > 0.3)[0]
                    ratios = freq_counts[valid_indices]
                    result_dict = {freq: ratio for freq, ratio in zip(valid_indices, ratios)}
                    f.write(f'{valid_indices}\n')

                    plt.pcolormesh(pred_map,  # 转换为dB尺度
                            shading='gouraud',  # 平滑渲染
                            cmap='winter',  # 使用turbo颜色映射
                            rasterized=True)  # 栅格化以减小文件大小
                    plt.colorbar()  # 添加颜色条以显示数值范围
                    plt.title('PredMap')

                    plt.subplot(132)  # 在第二个子图中显示 recons
                    plt.pcolormesh(x_feat_np,  # 转换为dB尺度
                            shading='gouraud',  # 平滑渲染
                            cmap='winter',  # 使用turbo颜色映射
                            rasterized=True)  # 栅格化以减小文件大小
                    plt.colorbar()  # 添加颜色条以显示数值范围
                    plt.title('label')

                    plt.tight_layout()  # 自动调整子图参数，使之填充整个图像区域
                    plt.savefig(os.path.join(save_dir, f'{filename}_total.png'))

        f.close()

    else:

        print('...')
        # dataset_path = '/workplace'

        # test_set = Dataset(name, testlist)
        # test_dataloader = DataLoader(test_set,
        #                              batch_size=16,
        #                              shuffle=False,
        #                              num_workers=2,
        #                              collate_fn=SLDB.default_collate_fn
        #                              )