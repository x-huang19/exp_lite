from pathlib import Path
from typing import List, Tuple, Optional
import csv
import json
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

def LLA_metric(pred, label, threshold_pred, lambd, max_pred_points: Optional[int] = 2048):
    pred_mask = pred > threshold_pred
    label_mask = label > threshold_pred

    pred_indices = torch.nonzero(pred_mask, as_tuple=False)
    label_indices = torch.nonzero(label_mask, as_tuple=False)

    if pred_indices.numel() == 0 and label_indices.numel() == 0:
        return pred.new_tensor(1.0)
    if pred_indices.numel() == 0 or label_indices.numel() == 0:
        return pred.new_tensor(0.0)

    if max_pred_points is not None and max_pred_points > 0 and pred_indices.size(0) > max_pred_points:
        pred_scores = pred[pred_mask]
        topk_idx = torch.topk(pred_scores, k=max_pred_points, sorted=False).indices
        pred_indices = pred_indices[topk_idx]

    P = pred_indices.flip(1).float()
    F = label_indices.flip(1).float()
    max_points = max(P.size(0), F.size(0))

    chunk_size = 512
    min_distances_squared_chunks = []
    for start in range(0, P.size(0), chunk_size):
        p_chunk = P[start:start + chunk_size]
        distances_squared = torch.sum((p_chunk.unsqueeze(1) - F.unsqueeze(0)) ** 2, dim=2)
        min_distances_squared_chunks.append(torch.min(distances_squared, dim=1).values)

    min_distances_squared = torch.cat(min_distances_squared_chunks, dim=0)
    scores = 1.0 / (1.0 + lambd * min_distances_squared)
    lla = torch.sum(scores) / max_points

    return lla

def plot1_4(
    x_feat_numpy,
    pred_prob_numpy,
    pred_binary_numpy,
    segment_label_numpy,
    prediction,
    num_batch,
    b,
):

    plt.figure(figsize=(20, 8), dpi=100)  # 设置图形大小
    # 绘制原始频谱图
    plt.subplot(1, 4, 1)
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

    plt.subplot(1, 4, 2)
    plt.pcolormesh(pred_prob_numpy[b,:,:],
                shading='gouraud',
                cmap='turbo',
                vmin=0.0,
                vmax=1.0,
                rasterized=True)
    plt.xlim(0, 255)
    plt.colorbar(label='Probability')
    plt.gca().invert_yaxis()
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('Time [frame]')
    plt.title('Prediction Heatmap')

    plt.subplot(1, 4, 3)
    plt.pcolormesh(pred_binary_numpy[b,:,:],  # 转换为dB尺度
                shading='gouraud',  # 平滑渲染
                cmap='binary',  # 使用turbo颜色映射
                rasterized=True)  # 栅格化以减小文件大小
    plt.xlim(0, 255)  # 设置频率范围
    plt.colorbar(label='Intensity [dB]')  # 添加颜色条
    plt.gca().invert_yaxis()
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('Time [frame]')
    plt.title('Prediction Binary')

    plt.subplot(1, 4, 4)
    plt.pcolormesh(segment_label_numpy[b, :, :],  # 转换为dB尺度
                shading='gouraud',  # 平滑渲染
                cmap='binary',  # 使用turbo颜色映射
                rasterized=True)  # 栅格化以减小文件大小
    plt.xlim(0, 255)  # 设置频率范围
    plt.colorbar(label='Intensity [dB]')  # 添加颜色条
    plt.gca().invert_yaxis()
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('Time [frame]')
    plt.title('Ground Truth')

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

def ensure_probability_tensor(pred: torch.Tensor) -> torch.Tensor:
    pred = pred.float()
    min_val = pred.detach().amin().item()
    max_val = pred.detach().amax().item()
    if min_val < 0.0 or max_val > 1.0:
        pred = torch.sigmoid(pred)
    return pred

def infer_segment(
    model,
    segment_spec: torch.Tensor,
    segment_label: torch.Tensor,
    vis_feature: bool = False,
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

    if getattr(model, "is_freq_line_v3", False):
        # FreqLineNetV3 already applies its configured shared target preparation.
        segment_label = segment_label.to(torch.float32)
    else:
        segment_label = (segment_label > 0.1).to(torch.float32)
    segment_pred = segment_pred.squeeze(dim=1)
    segment_pred = ensure_probability_tensor(segment_pred)
    return x_feat, segment_pred, segment_label, feature_maps

def safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.zeros_like(numerator, dtype=np.float64)
    valid = denominator > 0
    result[valid] = numerator[valid] / denominator[valid]
    return result

def compute_threshold_counts(
    pred: torch.Tensor,
    label: torch.Tensor,
    thresholds: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pred_flat = pred.detach().reshape(-1, 1).cpu()
    label_flat = label.detach().reshape(-1, 1).cpu() > 0.5
    threshold_tensor = torch.from_numpy(thresholds.astype(np.float32)).view(1, -1)
    pred_bin = pred_flat > threshold_tensor

    tp = (pred_bin & label_flat).sum(dim=0).numpy().astype(np.int64)
    fp = (pred_bin & (~label_flat)).sum(dim=0).numpy().astype(np.int64)
    fn = ((~pred_bin) & label_flat).sum(dim=0).numpy().astype(np.int64)
    tn = ((~pred_bin) & (~label_flat)).sum(dim=0).numpy().astype(np.int64)
    return tp, fp, fn, tn

def compute_metrics_from_counts(
    tp: np.ndarray,
    fp: np.ndarray,
    fn: np.ndarray,
    tn: np.ndarray,
) -> dict:
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    f1 = safe_divide(2.0 * precision * recall, precision + recall)
    iou = safe_divide(tp, tp + fp + fn)
    far = safe_divide(fp, fp + tn)
    accuracy = safe_divide(tp + tn, tp + fp + fn + tn)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "far": far,
        "accuracy": accuracy,
    }

def update_probability_samples(
    cache: dict,
    pred: torch.Tensor,
    label: torch.Tensor,
    rng: np.random.Generator,
    max_points_per_class: int,
) -> None:
    pred_np = pred.detach().reshape(-1).cpu().numpy()
    label_np = (label.detach().reshape(-1).cpu().numpy() > 0.5)
    for key, mask in (("line", label_np), ("noise", ~label_np)):
        values = pred_np[mask]
        if values.size == 0:
            continue
        if values.size > max_points_per_class:
            idx = rng.choice(values.size, size=max_points_per_class, replace=False)
            values = values[idx]
        if cache[key].size == 0:
            merged = values.astype(np.float32, copy=False)
        else:
            merged = np.concatenate([cache[key], values.astype(np.float32, copy=False)])
        if merged.size > max_points_per_class:
            idx = rng.choice(merged.size, size=max_points_per_class, replace=False)
            merged = merged[idx]
        cache[key] = merged

def plot_probability_distribution(
    output_path: Path,
    line_probs: np.ndarray,
    noise_probs: np.ndarray,
    threshold: float,
    title: str,
) -> None:
    plt.figure(figsize=(8, 6), dpi=120)
    if line_probs.size > 0:
        plt.hist(
            line_probs,
            bins=50,
            range=(0.0, 1.0),
            density=True,
            alpha=0.5,
            color="tab:blue",
            label="frequency line",
        )
    if noise_probs.size > 0:
        plt.hist(
            noise_probs,
            bins=50,
            range=(0.0, 1.0),
            density=True,
            alpha=0.5,
            color="tab:orange",
            label="noise",
        )
    plt.axvline(threshold, color="red", linestyle="--", linewidth=2, label=f"p_thre={threshold:.2f}")
    plt.xlim(0.0, 1.0)
    plt.xlabel("Pred Probability")
    plt.ylabel("Probability Density")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

def plot_threshold_curves(
    output_path: Path,
    thresholds: np.ndarray,
    metrics: dict,
    title: str,
    best_threshold: float,
) -> None:
    plt.figure(figsize=(9, 6), dpi=120)
    for key, color in (
        ("precision", "tab:blue"),
        ("recall", "tab:orange"),
        ("f1", "tab:green"),
        ("iou", "tab:purple"),
        ("far", "tab:red"),
    ):
        if key in metrics:
            plt.plot(thresholds, metrics[key], label=key.upper(), color=color)
    plt.axvline(best_threshold, color="red", linestyle="--", linewidth=2, label=f"p_thre={best_threshold:.2f}")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.0)
    plt.xlabel("Threshold")
    plt.ylabel("Metric")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

def write_threshold_metrics_csv(output_path: Path, thresholds: np.ndarray, metrics: dict) -> None:
    fieldnames = [
        "threshold",
        "precision",
        "recall",
        "f1",
        "iou",
        "far",
        "accuracy",
        "tp",
        "fp",
        "fn",
        "tn",
    ]
    with open(output_path, "w", newline="") as fw:
        writer = csv.DictWriter(fw, fieldnames=fieldnames)
        writer.writeheader()
        for idx, threshold in enumerate(thresholds):
            writer.writerow(
                {
                    "threshold": f"{threshold:.2f}",
                    "precision": f"{metrics['precision'][idx]:.6f}",
                    "recall": f"{metrics['recall'][idx]:.6f}",
                    "f1": f"{metrics['f1'][idx]:.6f}",
                    "iou": f"{metrics['iou'][idx]:.6f}",
                    "far": f"{metrics['far'][idx]:.6f}",
                    "accuracy": f"{metrics['accuracy'][idx]:.6f}",
                    "tp": int(metrics["tp"][idx]) if "tp" in metrics else "",
                    "fp": int(metrics["fp"][idx]) if "fp" in metrics else "",
                    "fn": int(metrics["fn"][idx]) if "fn" in metrics else "",
                    "tn": int(metrics["tn"][idx]) if "tn" in metrics else "",
                }
            )

def run_threshold_experiment(cfg: DictConfig) -> None:
    testlist = [Path(cfg.testlist)]
    name = ["test"]
    prediction = Path(cfg.prediction)
    prediction.mkdir(parents=True, exist_ok=True)

    gpu_id = int(cfg.gpu_id)
    device = f"cuda:{gpu_id}"
    model = build_model(cfg).cuda(device=device).eval()

    test_set = Dataset(name, testlist)
    test_dataloader = DataLoader(
        test_set,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=SLDB.default_collate_fn,
    )

    thresholds = np.round(np.arange(0.0, 1.01, 0.01), 2)
    total_tp = np.zeros_like(thresholds, dtype=np.int64)
    total_fp = np.zeros_like(thresholds, dtype=np.int64)
    total_fn = np.zeros_like(thresholds, dtype=np.int64)
    total_tn = np.zeros_like(thresholds, dtype=np.int64)
    probability_samples = {
        "line": np.array([], dtype=np.float32),
        "noise": np.array([], dtype=np.float32),
    }
    rng = np.random.default_rng(int(getattr(cfg, "threshold_sample_seed", 123)))
    max_points_per_class = int(getattr(cfg, "threshold_max_points_per_class", 200000))

    segment_length = cfg.segment_length
    freq_num = cfg.freq_num
    test_type = cfg.test_type
    vis_feature = bool(getattr(cfg, "visualize_features", False))

    segment_count = 0
    pred_chunks = []
    label_chunks = []

    for batch in tqdm(test_dataloader):
        spec = batch.network_input.to(device).squeeze(dim=1)
        label = batch.ground_truth.to(device).squeeze(dim=1)
        _, T, F = spec.shape

        random.seed(777)
        if test_type == "random_length":
            min_seg_len = segment_length // 2
            max_seg_len = min(segment_length * 2, T)
            frame_start = 0
            while frame_start < T:
                rand_seg_len = random.randint(min_seg_len, max_seg_len)
                if frame_start + rand_seg_len > T:
                    rand_seg_len = T - frame_start
                segment_spec = spec[:, frame_start:frame_start + rand_seg_len, :]
                segment_label = label[:, frame_start:frame_start + rand_seg_len, :]
                _, segment_pred, segment_label, _ = infer_segment(
                    model,
                    segment_spec,
                    segment_label,
                    vis_feature=vis_feature,
                )
                tp, fp, fn, tn = compute_threshold_counts(segment_pred, segment_label, thresholds)
                total_tp += tp
                total_fp += fp
                total_fn += fn
                total_tn += tn
                update_probability_samples(probability_samples, segment_pred, segment_label, rng, max_points_per_class)
                pred_chunks.append(segment_pred.reshape(-1).detach().cpu())
                label_chunks.append(segment_label.reshape(-1).detach().cpu())
                frame_start += rand_seg_len
                segment_count += 1
        else:
            num_segments = T // segment_length
            for seg_idx in range(num_segments):
                frame_start = seg_idx * segment_length
                if frame_start + segment_length > T:
                    break
                segment_spec = spec[:, frame_start:frame_start + segment_length, :freq_num]
                segment_label = label[:, frame_start:frame_start + segment_length, :freq_num]
                _, segment_pred, segment_label, _ = infer_segment(
                    model,
                    segment_spec,
                    segment_label,
                    vis_feature=vis_feature,
                )
                tp, fp, fn, tn = compute_threshold_counts(segment_pred, segment_label, thresholds)
                total_tp += tp
                total_fp += fp
                total_fn += fn
                total_tn += tn
                update_probability_samples(probability_samples, segment_pred, segment_label, rng, max_points_per_class)
                pred_chunks.append(segment_pred.reshape(-1).detach().cpu())
                label_chunks.append(segment_label.reshape(-1).detach().cpu())
                segment_count += 1

    metrics = compute_metrics_from_counts(total_tp, total_fp, total_fn, total_tn)
    metrics["tp"] = total_tp
    metrics["fp"] = total_fp
    metrics["fn"] = total_fn
    metrics["tn"] = total_tn

    pred_flat = torch.cat(pred_chunks).numpy() if pred_chunks else np.array([], dtype=np.float32)
    label_flat = torch.cat(label_chunks).numpy() if label_chunks else np.array([], dtype=np.int64)
    auc = float("nan")
    if label_flat.size > 0 and label_flat.min() != label_flat.max():
        auc = roc_auc_score(label_flat, pred_flat)

    best_idx = int(np.argmax(metrics["f1"]))
    best_threshold = float(thresholds[best_idx])
    snr_name = str(getattr(cfg, "threshold_exp_snr_name", Path(cfg.testlist).stem))

    write_threshold_metrics_csv(prediction / "threshold_metrics.csv", thresholds, metrics)
    plot_probability_distribution(
        prediction / "probability_distribution.png",
        probability_samples["line"],
        probability_samples["noise"],
        best_threshold,
        f"Probability Distribution - {snr_name}",
    )
    plot_threshold_curves(
        prediction / "threshold_metric_curves.png",
        thresholds,
        metrics,
        f"Threshold Curves - {snr_name}",
        best_threshold,
    )

    summary = {
        "snr_name": snr_name,
        "best_threshold_by_f1": best_threshold,
        "best_f1": float(metrics["f1"][best_idx]),
        "precision_at_best": float(metrics["precision"][best_idx]),
        "recall_at_best": float(metrics["recall"][best_idx]),
        "iou_at_best": float(metrics["iou"][best_idx]),
        "far_at_best": float(metrics["far"][best_idx]),
        "accuracy_at_best": float(metrics["accuracy"][best_idx]),
        "auc": auc,
        "segments": int(segment_count),
        "line_sample_count": int(probability_samples["line"].size),
        "noise_sample_count": int(probability_samples["noise"].size),
    }
    with open(prediction / "threshold_summary.json", "w") as fw:
        json.dump(summary, fw, indent=2)

    np.savez_compressed(
        prediction / "threshold_scan_counts.npz",
        thresholds=thresholds,
        tp=total_tp,
        fp=total_fp,
        fn=total_fn,
        tn=total_tn,
        line_probs=probability_samples["line"],
        noise_probs=probability_samples["noise"],
        auc=np.array([auc], dtype=np.float64),
    )

    with open(prediction / "recommendation.txt", "w") as fw:
        fw.write(f"snr_name: {snr_name}\n")
        fw.write(f"recommended_threshold: {best_threshold:.2f}\n")
        fw.write(f"best_f1: {metrics['f1'][best_idx]:.4f}\n")
        fw.write(f"precision: {metrics['precision'][best_idx]:.4f}\n")
        fw.write(f"recall: {metrics['recall'][best_idx]:.4f}\n")
        fw.write(f"iou: {metrics['iou'][best_idx]:.4f}\n")
        fw.write(f"far: {metrics['far'][best_idx]:.4f}\n")
        fw.write(f"accuracy: {metrics['accuracy'][best_idx]:.4f}\n")
        fw.write(f"auc: {auc:.4f}\n")

def summarize_threshold_experiment(cfg: DictConfig) -> None:
    root_dir = Path(getattr(cfg, "threshold_exp_root"))
    output_dir = Path(getattr(cfg, "prediction", root_dir / "summary"))
    output_dir.mkdir(parents=True, exist_ok=True)

    stat_paths = sorted(root_dir.glob("*/threshold_scan_counts.npz"))
    if not stat_paths:
        raise FileNotFoundError(f"No threshold_scan_counts.npz found under {root_dir}")

    per_snr_metrics = []
    thresholds = None
    f1_stack = []
    precision_stack = []
    recall_stack = []
    iou_stack = []
    far_stack = []
    accuracy_stack = []

    for stat_path in stat_paths:
        data = np.load(stat_path)
        if thresholds is None:
            thresholds = data["thresholds"]
        tp = data["tp"]
        fp = data["fp"]
        fn = data["fn"]
        tn = data["tn"]
        metrics = compute_metrics_from_counts(tp, fp, fn, tn)
        best_idx = int(np.argmax(metrics["f1"]))
        snr_name = stat_path.parent.name
        per_snr_metrics.append(
            {
                "snr_name": snr_name,
                "best_threshold_by_f1": float(thresholds[best_idx]),
                "best_f1": float(metrics["f1"][best_idx]),
                "precision_at_best": float(metrics["precision"][best_idx]),
                "recall_at_best": float(metrics["recall"][best_idx]),
                "iou_at_best": float(metrics["iou"][best_idx]),
                "far_at_best": float(metrics["far"][best_idx]),
                "accuracy_at_best": float(metrics["accuracy"][best_idx]),
                "auc": float(data["auc"][0]),
            }
        )
        f1_stack.append(metrics["f1"])
        precision_stack.append(metrics["precision"])
        recall_stack.append(metrics["recall"])
        iou_stack.append(metrics["iou"])
        far_stack.append(metrics["far"])
        accuracy_stack.append(metrics["accuracy"])

    mean_metrics = {
        "precision": np.mean(np.stack(precision_stack, axis=0), axis=0),
        "recall": np.mean(np.stack(recall_stack, axis=0), axis=0),
        "f1": np.mean(np.stack(f1_stack, axis=0), axis=0),
        "iou": np.mean(np.stack(iou_stack, axis=0), axis=0),
        "far": np.mean(np.stack(far_stack, axis=0), axis=0),
        "accuracy": np.mean(np.stack(accuracy_stack, axis=0), axis=0),
    }
    best_idx = int(np.argmax(mean_metrics["f1"]))
    best_threshold = float(thresholds[best_idx])

    plot_threshold_curves(
        output_dir / "global_threshold_metric_curves.png",
        thresholds,
        mean_metrics,
        "Global Threshold Curves Across SNRs",
        best_threshold,
    )
    write_threshold_metrics_csv(output_dir / "global_threshold_metrics.csv", thresholds, mean_metrics)

    with open(output_dir / "per_snr_best_thresholds.csv", "w", newline="") as fw:
        fieldnames = [
            "snr_name",
            "best_threshold_by_f1",
            "best_f1",
            "precision_at_best",
            "recall_at_best",
            "iou_at_best",
            "far_at_best",
            "accuracy_at_best",
            "auc",
        ]
        writer = csv.DictWriter(fw, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_snr_metrics:
            writer.writerow(row)

    summary = {
        "recommended_global_threshold": best_threshold,
        "mean_f1_at_recommended_threshold": float(mean_metrics["f1"][best_idx]),
        "mean_precision_at_recommended_threshold": float(mean_metrics["precision"][best_idx]),
        "mean_recall_at_recommended_threshold": float(mean_metrics["recall"][best_idx]),
        "mean_iou_at_recommended_threshold": float(mean_metrics["iou"][best_idx]),
        "mean_far_at_recommended_threshold": float(mean_metrics["far"][best_idx]),
        "mean_accuracy_at_recommended_threshold": float(mean_metrics["accuracy"][best_idx]),
        "snr_count": len(per_snr_metrics),
    }
    with open(output_dir / "global_recommendation.json", "w") as fw:
        json.dump(summary, fw, indent=2)
    with open(output_dir / "global_recommendation.txt", "w") as fw:
        fw.write(f"recommended_global_threshold: {best_threshold:.2f}\n")
        fw.write(f"mean_f1: {mean_metrics['f1'][best_idx]:.4f}\n")
        fw.write(f"mean_precision: {mean_metrics['precision'][best_idx]:.4f}\n")
        fw.write(f"mean_recall: {mean_metrics['recall'][best_idx]:.4f}\n")
        fw.write(f"mean_iou: {mean_metrics['iou'][best_idx]:.4f}\n")
        fw.write(f"mean_far: {mean_metrics['far'][best_idx]:.4f}\n")
        fw.write(f"mean_accuracy: {mean_metrics['accuracy'][best_idx]:.4f}\n")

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
    lla_max_pred_points: Optional[int] = 2048,
):
    x_feat, segment_pred, segment_label, feature_maps = infer_segment(
        model,
        segment_spec,
        segment_label,
        vis_feature=vis_feature,
    )
    pred_prob_numpy = segment_pred.detach().cpu().numpy()
    pred_binary_numpy = (segment_pred > threshold).long().cpu().numpy()  # 转换为二值矩阵

    for b in range(B):
        pred_temp = segment_pred[b,:,:].squeeze(dim=1)
        label_temp = segment_label[b,:,:].squeeze(dim=1)
        lla = LLA_metric(
            pred_temp.float(),
            label_temp.float().cuda(device=segment_spec.device),
            threshold,
            1,
            max_pred_points=lla_max_pred_points,
        )
        if lla.item() < 0.8 and plot_flag:
            bad_case_num += 1
            if bad_case_num % 100 == 0:
                x_feat_numpy = x_feat.cpu().numpy()
                segment_label_numpy = segment_label.cpu().numpy()
                plot1_4(
                    x_feat_numpy,
                    pred_prob_numpy,
                    pred_binary_numpy,
                    segment_label_numpy,
                    prediction,
                    num_batch,
                    b,
                )
        if vis_feature and feature_maps is not None and feature_dir is not None and b < max_vis_per_batch:
            save_feature_maps(feature_maps, feature_dir, f"{num_batch}_{b}", b)
            x_feat_numpy = x_feat.cpu().numpy()
            segment_label_numpy = segment_label.cpu().numpy()
            plot1_4(
                x_feat_numpy,
                pred_prob_numpy,
                pred_binary_numpy,
                segment_label_numpy,
                feature_dir,
                num_batch,
                b,
            )

    return segment_pred, segment_label, lla, bad_case_num

def predict(cfg: DictConfig):
    experiment_mode = str(getattr(cfg, "experiment_mode", "default"))
    if experiment_mode == "threshold_experiment_summary":
        summarize_threshold_experiment(cfg)
        return
    if experiment_mode == "threshold_experiment":
        run_threshold_experiment(cfg)
        return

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
    lla_max_pred_points_cfg = getattr(cfg, "lla_max_pred_points", 2048)
    if experiment_mode == "real" or lla_max_pred_points_cfg in (None, "null", "None"):
        lla_max_pred_points = None
    else:
        lla_max_pred_points_int = int(lla_max_pred_points_cfg)
        lla_max_pred_points = None if lla_max_pred_points_int <= 0 else lla_max_pred_points_int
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
                    lla_max_pred_points=lla_max_pred_points,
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
                    lla_max_pred_points=lla_max_pred_points,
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
