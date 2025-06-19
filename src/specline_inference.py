from pathlib import Path
from typing import List, Tuple, Optional
import torch
import torch.nn as nn
import kaldiio
import soundfile
from tqdm import tqdm
from omegaconf import DictConfig
import numpy as np
from src.build import build_model
from src.utils import pad_wav
import random
import matplotlib.pyplot as plt
# from scipy.signal import spectrogramfrom
from torchmetrics import ConfusionMatrix, Recall, Precision, MeanMetric, AUROC, ROC
from torchmetrics import Metric
from src.data.training_batch import SpecLineDataBatch as SLDB
from src.data.training_batch import SpecLineDataSample as SLDS
from torch.utils.data import DataLoader
from src.module.feature import MelSpecModule, MelSpecModuleConfig, SpecModuleConfig, SpecModule
from sklearn.metrics import roc_auc_score, roc_curve

class Dataset:
    def __init__(
        self, 
        names: List[str], 
        ground_truths: List[str] # 每个dB一个数据集txt文件
    ):
        self.datalist = []
        for name, ground_truth in zip(names, ground_truths): # TODO 体现不同dB量级下的数据
            lines = self.load_one_dataset(ground_truth)
            print(f'{ground_truth}: {len(lines)} samples')
            for line in lines:
                cell = line.split()
                wav = cell[0]
                label = cell[1]
                self.datalist.append([wav, label])

    @staticmethod
    def load_one_dataset(spk2wav):
        lines = [line.strip() for line in open(spk2wav)]
        return lines
    
    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):

        wav_path, label_path = self.datalist[idx]
        
        # 加载wav和label的npy文件
        wav = np.load(wav_path)
        label = np.load(label_path)

        wav_tensor = torch.tensor(wav, dtype=torch.float32).unsqueeze_(0)
        label_tensor = torch.tensor(label, dtype=torch.float32).unsqueeze_(0)
        
        sample = SLDS(
            key=f'{Path(wav_path).stem}_{idx}',  # 使用文件名+索引作为唯一标识
            ground_truth=label_tensor,  # 使用label作为ground_truth
            network_input=wav_tensor,    # 使用wav作为network_input
        )
        return sample

def LLA_metric(pred, label, threshold_pred, lambd):
    
    pred_indices = torch.nonzero(pred > threshold_pred)
    P = pred_indices.flip(1)  # 转换为 (x, y) 坐标
    # 获取标签点集：矩阵中等于 1 的点的坐标
    label_indices = torch.nonzero(label > threshold_pred)
    F = label_indices.flip(1)  # 转换为 (x, y) 坐标   
    max_points = max(P.size(0), F.size(0))
    # 计算所有点对之间的欧几里得距离平方
    distances_squared = torch.sum((P.unsqueeze(1) - F.unsqueeze(0)) ** 2, dim=2)
    # 找到每个预测点到真实点集的最小距离平方
    min_distances_squared = torch.min(distances_squared, dim=1).values
    # 计算每个预测点的分数
    scores = 1.0 / (1.0 + lambd * min_distances_squared)
    
    # 计算 LLA
    lla = torch.sum(scores) / max_points   

    return lla

def predict(cfg: DictConfig):

    # 输入要求是固定长度
    testlist = [Path(cfg.testlist)]
    name = ['test']
    prediction = Path(cfg.prediction)
    gpu_id = int(cfg.gpu_id)
    device = f'cuda:{gpu_id}'
    model = build_model(cfg).cuda(device=device).eval()
    sample_rate = int(cfg.sample_rate)
    threshold = cfg.th
    test_type = cfg.test_type
    confusion_matrix = ConfusionMatrix(num_classes=2, threshold=threshold).cuda(device=device)
    lla_matrix = MeanMetric().cuda(device=device)

    test_set = Dataset(name, testlist)
    segment_length = cfg.segment_length
    test_dataloader = DataLoader(test_set,
                batch_size=cfg.batch_size,
                shuffle=False,
                num_workers=2,
                collate_fn=SLDB.default_collate_fn
                )
    test_sigmoid = nn.Sigmoid()
    num_batch = 0
    total_logit = []

    test_preds = []
    test_targets = []

    for batch in tqdm(test_dataloader):

        num_batch += 1
        spec = batch.network_input.to(device) # B 1 2000*500
        spec = spec.squeeze(dim=1)
        label = batch.ground_truth.to(device)
        label = label.squeeze(dim=1)
        B, T, F = spec.shape

        random.seed(777) # 固定种子 使得每个测试随机长度一致
        if test_type == 'random_length':

            # 随机长度
            min_seg_len = segment_length // 2   # 你可以根据实际情况调整
            max_seg_len = min(segment_length * 2,  T)
            frame_start = 0
            while frame_start < T:

                rand_seg_len = random.randint(min_seg_len, max_seg_len)
                if frame_start + rand_seg_len > T:
                    rand_seg_len = T - frame_start
                segment_spec = spec[:, frame_start:frame_start + rand_seg_len, :]
                segment_label = label[:, frame_start:frame_start + rand_seg_len, :]
                with torch.no_grad():
                    x_feat, segment_pred, segment_label = model.forward_inference(segment_spec, segment_label)
                segment_label = (segment_label > 0.1).to(torch.float32)
                segment_pred = segment_pred.squeeze(dim=1)

                # 计算指标
                test_preds.append(segment_pred)
                test_targets.append(segment_label.int())

                pred_binary_numpy = (segment_pred > threshold).long().cpu().numpy()  # 转换为二值矩阵
                confusion_matrix.update(segment_pred, segment_label.long().cuda(device=device))

                for b in range(B):
                    pred_temp = segment_pred[b,:,:].squeeze(dim=1)
                    label_temp = segment_label[b,:,:].squeeze(dim=1)
                    lla_matrix(LLA_metric(pred_temp.float(), label_temp.float().cuda(device=device), threshold, 1))
                
                frame_start += rand_seg_len
                
        else:

            num_segments = T // segment_length
            for seg_idx in range(num_segments):
                frame_start = seg_idx * segment_length
                if frame_start + segment_length > T:
                    break
                segment_spec = spec[:, frame_start:frame_start + segment_length, :]
                segment_label = label[:, frame_start:frame_start + segment_length, :]
                with torch.no_grad():
                    x_feat, segment_pred, segment_label = model.forward_inference(segment_spec, segment_label)
                segment_label = (segment_label > 0.1).to(torch.float32)
                segment_pred = segment_pred.squeeze(dim=1)
                
                test_preds.append(segment_pred)
                test_targets.append(segment_label.int())

                pred_binary_numpy = (segment_pred > threshold).long().cpu().numpy()  # 转换为二值矩阵
                confusion_matrix.update(segment_pred, segment_label.long().cuda(device=device))
                for b in range(B):
                    pred_temp = segment_pred[b,:,:].squeeze(dim=1)
                    label_temp = segment_label[b,:,:].squeeze(dim=1)
                    lla_matrix(LLA_metric(pred_temp.float(), label_temp.float().cuda(device=device), threshold, 1))

        x_feat_numpy = x_feat.cpu().numpy()
        segment_label_numpy = segment_label.cpu().numpy()

        if cfg.plot:

            for b in range(B):
                if b % 16 == 0:

                    plt.figure(figsize=(16, 8), dpi=100)  # 设置图形大小
                    # 绘制原始频谱图
                    plt.subplot(1, 3, 1)  # 1行2列的第1个子图
                    plt.pcolormesh(x_feat_numpy[b,:,:],  # 转换为dB尺度
                                shading='gouraud',  # 平滑渲染
                                cmap='winter',  # 使用turbo颜色映射
                                rasterized=True)  # 栅格化以减小文件大小
                    plt.xlim(0, 255)  # 设置频率范围
                    plt.colorbar(label='Intensity [dB]')  # 添加颜色条
                    plt.gca().invert_yaxis()
                    plt.xlabel('Frequency [Hz]')
                    plt.ylabel('Time [frame]')
                    plt.title('Short-Time Fourier Transform Spectrogram')

                    plt.subplot(1, 3, 2)  # 1行2列的第2个子图
                    plt.pcolormesh(pred_binary_numpy[b,:,:],  # 转换为dB尺度
                                shading='gouraud',  # 平滑渲染
                                cmap='binary',  # 使用turbo颜色映射
                                rasterized=True)  # 栅格化以减小文件大小
                    plt.xlim(0, 255)  # 设置频率范围
                    plt.colorbar(label='Intensity [dB]')  # 添加颜色条
                    plt.gca().invert_yaxis()
                    plt.xlabel('Frequency [Hz]')
                    plt.ylabel('Time [frame]')

                    plt.subplot(1, 3, 3)  # 1行2列的第2个子图
                    plt.pcolormesh(segment_label_numpy[b, :, :],  # 转换为dB尺度
                                shading='gouraud',  # 平滑渲染
                                cmap='binary',  # 使用turbo颜色映射
                                rasterized=True)  # 栅格化以减小文件大小
                    plt.xlim(0, 255)  # 设置频率范围
                    plt.colorbar(label='Intensity [dB]')  # 添加颜色条
                    plt.gca().invert_yaxis()
                    plt.xlabel('Frequency [Hz]')
                    plt.ylabel('Time [frame]')

                    plt.savefig(f'{prediction}/{num_batch}_{b}_combined.png', bbox_inches='tight')
                    plt.close()
    
    pred_flat = torch.cat([p.flatten() for p in test_preds]).cpu().numpy()
    label_flat = torch.cat([l.flatten() for l in test_targets]).cpu().numpy()
    fpr, tpr, _ = roc_curve(label_flat, pred_flat)
    auc = roc_auc_score(label_flat, pred_flat)
    np.save(np.array([fpr, tpr, auc]), f'{prediction}/roc_curve.npy')

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--')  # 对角线，表示随机猜测
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc='lower right')
    
    # 保存ROC曲线图像
    plt.savefig(f'{prediction}/roc_curve.png')
    plt.close()

    lla = lla_matrix.compute()
    c = confusion_matrix.compute()
    print(c)
    recall = c[1,1] / ((c[1,0]) + (c[1,1]))
    far = c[0,1] / ((c[0,0]) + (c[0,1]))
    print('recall', recall, 'far', far, 'lla', lla, 'auc', auc)  

    with open(f'{prediction}/confusion.txt', 'w') as f:
        # 将 Tensor 转换为 NumPy 数组
        c_array = c.cpu().numpy()
        # 使用 NumPy 的 savetxt 函数将数组写入文件
        f.write('confusion:\n')
        np.savetxt(f, c_array, fmt='%.4f')  # fmt 控制数值的格式
        f.write(f'recall:{recall.cpu().item():.4f}\n')
        f.write(f'far:{far.cpu().item():.4f}\n')
        f.write(f'lla:{lla.cpu().item():.4f}\n')
        f.write(f'auc:{auc:.4f}\n')