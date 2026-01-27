from pathlib import Path
from typing import List, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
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
from torch.utils.data import DataLoader, Subset
# from src.module.feature import MelSpecModule, MelSpecModuleConfig, SpecModuleConfig, SpecModule
from sklearn.metrics import roc_auc_score, roc_curve

def grid_cam_from_feature(feat_bchw: torch.Tensor, grid_hw=(8, 16), agg="abs_mean"):
    """
    feat_bchw: [B, C, H, W]  中间特征
    grid_hw:   (gH, gW)      网格尺寸
    agg:       通道聚合方式: "abs_mean" / "l2" / "max"
    return:
        heat_bhw:  [B, H, W]    连续热力图（0~1）
        grid_bghgw:[B, gH, gW]  网格热力图（0~1）
    """
    x = feat_bchw

    # 1) 通道聚合 -> [B,H,W]
    if agg == "abs_mean":
        heat = x.abs().mean(dim=1)
    elif agg == "l2":
        heat = torch.sqrt((x ** 2).mean(dim=1) + 1e-12)
    elif agg == "max":
        heat = x.abs().amax(dim=1)
    else:
        raise ValueError("agg must be 'abs_mean', 'l2', or 'max'")

    # 2) 归一化到 0~1（每个样本各自归一）
    B = heat.shape[0]
    flat = heat.view(B, -1)
    heat = (heat - flat.min(dim=1)[0].view(B,1,1)) / (flat.max(dim=1)[0].view(B,1,1) - flat.min(dim=1)[0].view(B,1,1) + 1e-6)

    # 3) 网格化 -> [B,gH,gW]
    grid = F.adaptive_avg_pool2d(heat.unsqueeze(1), output_size=grid_hw).squeeze(1)

    # 4) 再归一化一次（可选，网格更“满”）
    flatg = grid.view(B, -1)
    grid = (grid - flatg.min(dim=1)[0].view(B,1,1)) / (flatg.max(dim=1)[0].view(B,1,1) - flatg.min(dim=1)[0].view(B,1,1) + 1e-6)

    return heat, grid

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

def plot1_3(x_feat_numpy, pred_binary_numpy, segment_label_numpy, prediction, num_batch, b):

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

def save_feature_maps(feature_dict, output_dir: Path, prefix: str, sample_idx: int) -> None:
    if not feature_dict:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, feat in feature_dict.items():
        if feat is None or feat.dim() != 4:
            continue
        feat_b = feat.detach().float().cpu()
        heat, grid = grid_cam_from_feature(feat_b, grid_hw=(8, 16), agg="abs_mean")
        heat_map = heat[sample_idx].numpy()
        grid_map = grid[sample_idx].numpy()
        plt.figure(figsize=(8, 4), dpi=120)
        plt.subplot(1, 2, 1)
        plt.imshow(heat_map, cmap="magma", aspect="auto", origin="lower")
        plt.colorbar()
        plt.title(f"{name}_heat")
        plt.subplot(1, 2, 2)
        plt.imshow(grid_map, cmap="magma", aspect="auto", origin="lower")
        plt.colorbar()
        plt.title(f"{name}_grid")
        plt.tight_layout()
        plt.savefig(output_dir / f"{prefix}_{name}.png", bbox_inches="tight")
        plt.close()

def eval_one(
    model,
    segment_spec,
    segment_label,
    threshold,
    B,
    plot_flag,
    prediction,
    num_batch,
    bad_case_num,
    vis_feature: bool = False,
    feature_dir: Optional[Path] = None,
    max_vis_per_batch: int = 1,
):

    with torch.no_grad():
        feature_maps = None
        if vis_feature:
            try:
                x_feat, segment_pred, segment_label, feature_maps = model.forward_inference(
                    segment_spec, segment_label, return_features=True
                )
            except TypeError:
                x_feat, segment_pred, segment_label = model.forward_inference(segment_spec, segment_label)
        else:
            x_feat, segment_pred, segment_label = model.forward_inference(segment_spec, segment_label)
    segment_label = (segment_label > 0.1).to(torch.float32)
    segment_pred = segment_pred.squeeze(dim=1)
    pred_binary_numpy = (segment_pred > threshold).long().cpu().numpy()  # 转换为二值矩阵

    for b in range(B):
        pred_temp = segment_pred[b,:,:].squeeze(dim=1)
        label_temp = segment_label[b,:,:].squeeze(dim=1)
        lla = LLA_metric(pred_temp.float(), label_temp.float().cuda(device=segment_spec.device), threshold, 1)
        if lla.item() < 0.8 and plot_flag:
            bad_case_num += 1
            if bad_case_num % 100 == 0:
                x_feat_numpy = x_feat.cpu().numpy()
                segment_label_numpy = segment_label.cpu().numpy()
                plot1_3(x_feat_numpy, pred_binary_numpy, segment_label_numpy, prediction, num_batch, b)
        if vis_feature and feature_maps is not None and feature_dir is not None and b < max_vis_per_batch:
            save_feature_maps(feature_maps, feature_dir, f"{num_batch}_{b}", b)
            x_feat_numpy = x_feat.cpu().numpy()
            segment_label_numpy = segment_label.cpu().numpy()
            plot1_3(x_feat_numpy, pred_binary_numpy, segment_label_numpy, feature_dir, num_batch, b)

    return segment_pred, segment_label, lla, bad_case_num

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
    confusion_matrix = ConfusionMatrix(task="binary", num_classes=2, threshold=threshold).cuda(device=device)
    lla_matrix = MeanMetric().cuda(device=device)

    test_set = Dataset(name, testlist)
    segment_length = cfg.segment_length
    freq_num = cfg.freq_num
    vis_feature = bool(getattr(cfg, "visualize_features", False))
    max_vis_per_batch = int(getattr(cfg, "feature_vis_max_per_batch", 1))
    feature_dir = getattr(cfg, "feature_vis_dir", None)
    if vis_feature:
        feature_dir = Path(feature_dir) if feature_dir else prediction / "feature_maps"
    test_dataloader = DataLoader(
        test_set,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=SLDB.default_collate_fn,
    )
    
    num_batch = 0
    test_preds = []
    test_targets = []
    bad_case_num = 0

    infer_mode = getattr(cfg, "infer_mode", "full")
    if infer_mode == "random_subset":
        sample_count = int(getattr(cfg, "sample_count", 0))
        sample_seed = int(getattr(cfg, "sample_seed", 0))
        sample_vis_dir = getattr(cfg, "sample_vis_dir", None)
        sample_vis_dir = Path(sample_vis_dir) if sample_vis_dir else prediction / "random_subset"
        testlist_name = Path(cfg.testlist).stem
        ckpt_name = Path(cfg.checkpoint).stem if cfg.checkpoint else "no_ckpt"
        sample_vis_dir = sample_vis_dir / testlist_name / ckpt_name
        sample_vis_dir.mkdir(parents=True, exist_ok=True)
        if vis_feature and getattr(cfg, "feature_vis_dir", None) is None:
            feature_dir = sample_vis_dir / "feature_maps"

        total = len(test_set)
        if sample_count <= 0 or sample_count > total:
            sample_count = total
        rng = random.Random(sample_seed)
        indices = list(range(total))
        rng.shuffle(indices)
        subset = Subset(test_set, indices[:sample_count])
        subset_loader = DataLoader(
            subset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=2,
            collate_fn=SLDB.default_collate_fn,
        )
        for batch in tqdm(subset_loader):
            spec = batch.network_input.to(device)
            spec = spec.squeeze(dim=1)
            label = batch.ground_truth.to(device)
            label = label.squeeze(dim=1)
            B, T, F = spec.shape

            random.seed(777)
            if test_type == 'random_length':
                min_seg_len = segment_length // 2
                max_seg_len = min(segment_length * 2, T)
                frame_start = 0
                while frame_start < T:
                    rand_seg_len = random.randint(min_seg_len, max_seg_len)
                    if frame_start + rand_seg_len > T:
                        rand_seg_len = T - frame_start
                    segment_spec = spec[:, frame_start:frame_start + rand_seg_len, :]
                    segment_label = label[:, frame_start:frame_start + rand_seg_len, :]
                    with torch.no_grad():
                        feature_maps = None
                        if vis_feature:
                            try:
                                x_feat, segment_pred, segment_label, feature_maps = model.forward_inference(
                                    segment_spec, segment_label, return_features=True
                                )
                            except TypeError:
                                x_feat, segment_pred, segment_label = model.forward_inference(segment_spec, segment_label)
                        else:
                            x_feat, segment_pred, segment_label = model.forward_inference(segment_spec, segment_label)
                    segment_label = (segment_label > 0.1).to(torch.float32)
                    segment_pred = segment_pred.squeeze(dim=1)
                    pred_binary_numpy = (segment_pred > threshold).long().cpu().numpy()
                    x_feat_numpy = x_feat.cpu().numpy()
                    segment_label_numpy = segment_label.cpu().numpy()
                    for b in range(B):
                        plot1_3(x_feat_numpy, pred_binary_numpy, segment_label_numpy, sample_vis_dir, num_batch, b)
                        if vis_feature and feature_maps is not None and feature_dir is not None:
                            save_feature_maps(feature_maps, feature_dir, f"{num_batch}_{b}", b)
                    frame_start += rand_seg_len
            else:
                num_segments = T // segment_length
                for seg_idx in range(num_segments):
                    frame_start = seg_idx * segment_length
                    if frame_start + segment_length > T:
                        break
                    segment_spec = spec[:, frame_start:frame_start + segment_length, :freq_num]
                    segment_label = label[:, frame_start:frame_start + segment_length, :freq_num]
                    with torch.no_grad():
                        feature_maps = None
                        if vis_feature:
                            try:
                                x_feat, segment_pred, segment_label, feature_maps = model.forward_inference(
                                    segment_spec, segment_label, return_features=True
                                )
                            except TypeError:
                                x_feat, segment_pred, segment_label = model.forward_inference(segment_spec, segment_label)
                        else:
                            x_feat, segment_pred, segment_label = model.forward_inference(segment_spec, segment_label)
                    segment_label = (segment_label > 0.1).to(torch.float32)
                    segment_pred = segment_pred.squeeze(dim=1)
                    pred_binary_numpy = (segment_pred > threshold).long().cpu().numpy()
                    x_feat_numpy = x_feat.cpu().numpy()
                    segment_label_numpy = segment_label.cpu().numpy()
                    for b in range(B):
                        plot1_3(x_feat_numpy, pred_binary_numpy, segment_label_numpy, sample_vis_dir, num_batch, b)
                        if vis_feature and feature_maps is not None and feature_dir is not None:
                            save_feature_maps(feature_maps, feature_dir, f"{num_batch}_{b}", b)
            num_batch += 1
        return

    for batch in tqdm(test_dataloader):

        spec = batch.network_input.to(device) # B 1 2000*500
        spec = spec.squeeze(dim=1)
        if num_batch == 0: # check dim 
            print(spec.shape)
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
                segment_pred, segment_label, lla, bad_case_num = eval_one(
                    model,
                    segment_spec,
                    segment_label,
                    threshold,
                    B,
                    cfg.plot,
                    prediction,
                    num_batch,
                    bad_case_num,
                    vis_feature=vis_feature,
                    feature_dir=feature_dir,
                    max_vis_per_batch=max_vis_per_batch,
                )

                # 计算指标
                test_preds.append(segment_pred)
                test_targets.append(segment_label.int())
                confusion_matrix.update(segment_pred, segment_label.long().cuda(device=device))
                lla_matrix(lla)
                
                frame_start += rand_seg_len
                
        else:
            
            # 单频带
            num_segments = T // segment_length
            for seg_idx in range(num_segments):
                frame_start = seg_idx * segment_length
                if frame_start + segment_length > T:
                    break

                segment_spec = spec[:, frame_start:frame_start + segment_length, :freq_num]
                segment_label = label[:, frame_start:frame_start + segment_length, :freq_num]

                if num_batch == 0: # check dim 
                    print(segment_spec.shape)

                segment_pred, segment_label, lla, bad_case_num = eval_one(
                    model,
                    segment_spec,
                    segment_label,
                    threshold,
                    B,
                    cfg.plot,
                    prediction,
                    num_batch,
                    bad_case_num,
                    vis_feature=vis_feature,
                    feature_dir=feature_dir,
                    max_vis_per_batch=max_vis_per_batch,
                )

                test_preds.append(segment_pred)
                test_targets.append(segment_label.int())
                confusion_matrix.update(segment_pred, segment_label.long().cuda(device=device))
                lla_matrix(lla)


        num_batch += 1

    pred_flat = torch.cat([p.flatten() for p in test_preds]).cpu().numpy()
    label_flat = torch.cat([l.flatten() for l in test_targets]).cpu().numpy()
    fpr, tpr, _ = roc_curve(label_flat, pred_flat)
    auc = roc_auc_score(label_flat, pred_flat)
    # np.save(f'{prediction}/roc_curve.npy', np.array([fpr, tpr, auc]))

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
