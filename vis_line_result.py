from pathlib import Path
from typing import List, Tuple
import copy
import random

import hydra
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from omegaconf import DictConfig, OmegaConf, ListConfig, open_dict

from src.build import build_model
from src.specline_inference import Dataset
from src.utils import parse_sum, parse_path


OmegaConf.register_new_resolver("path", parse_path)
OmegaConf.register_new_resolver("sum", parse_sum)


def grid_cam_from_feature(feat_bchw: torch.Tensor, grid_hw: Tuple[int, int] = (8, 16), agg: str = "abs_mean"):
    x = feat_bchw
    if agg == "abs_mean":
        heat = x.abs().mean(dim=1)
    elif agg == "l2":
        heat = torch.sqrt((x ** 2).mean(dim=1) + 1e-12)
    elif agg == "max":
        heat = x.abs().amax(dim=1)
    else:
        raise ValueError("agg must be 'abs_mean', 'l2', or 'max'")

    bsz = heat.shape[0]
    flat = heat.view(bsz, -1)
    heat = (heat - flat.min(dim=1)[0].view(bsz, 1, 1)) / (
        flat.max(dim=1)[0].view(bsz, 1, 1) - flat.min(dim=1)[0].view(bsz, 1, 1) + 1e-6
    )
    grid = F.adaptive_avg_pool2d(heat.unsqueeze(1), output_size=grid_hw).squeeze(1)
    flatg = grid.view(bsz, -1)
    grid = (grid - flatg.min(dim=1)[0].view(bsz, 1, 1)) / (
        flatg.max(dim=1)[0].view(bsz, 1, 1) - flatg.min(dim=1)[0].view(bsz, 1, 1) + 1e-6
    )
    return heat, grid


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


def plot_input_with_cmap(x_feat_numpy: np.ndarray, out_path: Path, cmap: str) -> None:
    plt.figure(figsize=(8, 6), dpi=100)
    plt.pcolormesh(
        x_feat_numpy,
        shading="gouraud",
        cmap=cmap,
        rasterized=True,
    )
    plt.xlim(0, x_feat_numpy.shape[1] - 1)
    plt.colorbar(label="Intensity [dB]")
    plt.gca().invert_yaxis()
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Time [frame]")
    plt.xticks([])
    plt.yticks([])
    plt.title("Short-Time Fourier Transform Spectrogram")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def plot_input(x_feat_numpy: np.ndarray, out_path: Path) -> None:
    plot_input_with_cmap(x_feat_numpy, out_path, "viridis")


def plot_input_log(x_feat_numpy: np.ndarray, out_path: Path) -> None:
    plot_input_with_cmap(np.log10(x_feat_numpy + 1e-9), out_path, "viridis")


def plot_segment_spec(segment_spec_numpy: np.ndarray, out_path: Path) -> None:
    plot_input(segment_spec_numpy, out_path)


def plot_segment_spec_log(segment_spec_numpy: np.ndarray, out_path: Path) -> None:
    plot_input_log(segment_spec_numpy, out_path)


def plot_pred(pred_binary_numpy: np.ndarray, out_path: Path) -> None:
    plt.figure(figsize=(8, 6), dpi=100)
    plt.pcolormesh(
        pred_binary_numpy,
        shading="gouraud",
        cmap="binary",
        rasterized=True,
    )
    plt.xlim(0, pred_binary_numpy.shape[1] - 1)
    plt.colorbar(label="Intensity [dB]")
    plt.gca().invert_yaxis()
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Time [frame]")
    plt.xticks([])
    plt.yticks([])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def plot_label(label_numpy: np.ndarray, out_path: Path) -> None:
    plt.figure(figsize=(8, 6), dpi=100)
    plt.pcolormesh(
        label_numpy,
        shading="gouraud",
        cmap="binary",
        rasterized=True,
    )
    plt.xlim(0, label_numpy.shape[1] - 1)
    plt.colorbar(label="Intensity [dB]")
    plt.gca().invert_yaxis()
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Time [frame]")
    plt.xticks([])
    plt.yticks([])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def parse_model_paths(model_path_list) -> List[Path]:
    if model_path_list is None:
        raise ValueError("model_path_list must be provided.")
    if isinstance(model_path_list, list):
        return [Path(p) for p in model_path_list]
    if isinstance(model_path_list, ListConfig):
        return [Path(p) for p in list(model_path_list)]
    if isinstance(model_path_list, str):
        text = model_path_list.strip()
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]
        parts = [p.strip() for p in text.split(",") if p.strip()]
        return [Path(p) for p in parts]
    raise ValueError("model_path_list must be a list or comma-separated string.")


def parse_model_types(cfg: DictConfig, model_paths: List[Path]) -> List[str]:
    model_type_list = getattr(cfg, "model_type_list", None)
    if model_type_list:
        if isinstance(model_type_list, list):
            types = model_type_list
        elif isinstance(model_type_list, ListConfig):
            types = list(model_type_list)
        else:
            text = str(model_type_list).strip()
            if text.startswith("[") and text.endswith("]"):
                text = text[1:-1]
            types = [t.strip() for t in text.split(",") if t.strip()]
        if len(types) != len(model_paths):
            raise ValueError("model_type_list length must match model_path_list length.")
        return types

    types = []
    for path in model_paths:
        name = path.stem.lower()
        if "dual" in name:
            types.append("DualFLDNet")
        else:
            types.append("FLDNet")
    return types


def apply_model_overrides(cfg: DictConfig, model_type: str, segment_length: int) -> None:
    model_cfg_path = Path("/workplace/exp_lite/config/model/FLDNet.yaml")
    base_model_cfg = OmegaConf.load(model_cfg_path)
    cfg.model = base_model_cfg
    with open_dict(cfg.model):
        if model_type == "FLDNet":
            cfg.model.model_type = "FLDNet"
            cfg.model.ls_loss_weight = 0.1
            cfg.model.freq_num = 256
            cfg.model.is_add_vit = False
        elif model_type == "DualFLDNet":
            cfg.model.model_type = "DualBranchFLDNet"
            cfg.model.upsampletype = "carafe"
            cfg.model.swin_img_size = [segment_length, 256]
            cfg.model.ls_loss_weight = 0.1
            cfg.model.frame_num_max = segment_length
            cfg.model.freq_num = 256
            cfg.model.is_add_vit = False
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")


def build_models(cfg: DictConfig, model_paths: List[Path], model_types: List[str], device: torch.device):
    models = []
    for model_path, model_type in zip(model_paths, model_types):
        cfg_one = copy.deepcopy(cfg)
        cfg_one.checkpoint = str(model_path)
        apply_model_overrides(cfg_one, model_type, int(cfg.segment_length))
        model = build_model(cfg_one).to(device).eval()
        models.append((model, model_path.stem))
    return models


def parse_thresholds(cfg: DictConfig) -> List[float]:
    th_list = getattr(cfg, "th_list", None)
    if th_list is None:
        return [float(cfg.th)]
    if isinstance(th_list, list):
        return [float(x) for x in th_list]
    if isinstance(th_list, ListConfig):
        return [float(x) for x in list(th_list)]
    text = str(th_list).strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    parts = [p.strip() for p in text.split(",") if p.strip()]
    return [float(x) for x in parts]


def select_indices(total: int, sample_count: int, sample_seed: int) -> List[int]:
    if sample_count <= 0 or sample_count > total:
        sample_count = total
    rng = random.Random(sample_seed)
    indices = list(range(total))
    rng.shuffle(indices)
    return indices[:sample_count]


def predict(cfg: DictConfig) -> None:
    device = torch.device(f"cuda:{int(cfg.gpu_id)}" if torch.cuda.is_available() else "cpu")
    test_set = Dataset(["test"], [Path(cfg.testlist)])

    model_paths = parse_model_paths(getattr(cfg, "model_path_list", None))
    model_types = parse_model_types(cfg, model_paths)
    models = build_models(cfg, model_paths, model_types, device)

    thresholds = parse_thresholds(cfg)
    sample_count = int(getattr(cfg, "sample_count", 1))
    sample_seed = int(getattr(cfg, "sample_seed", 0))

    out_root = Path(getattr(cfg, "sample_vis_dir", None) or cfg.prediction)
    testlist_name = Path(cfg.testlist).stem
    out_root = out_root / testlist_name
    out_root.mkdir(parents=True, exist_ok=True)

    selected_indices = select_indices(len(test_set), sample_count, sample_seed)
    segment_length = int(cfg.segment_length)
    freq_num = int(cfg.freq_num)
    test_type = cfg.test_type
    vis_feature = bool(getattr(cfg, "visualize_features", False))

    for local_idx, idx in enumerate(selected_indices):
        wav_path, label_path = test_set.datalist[idx]
        sample = test_set[idx]
        spec = sample.network_input.to(device).squeeze(dim=0)
        label = sample.ground_truth.to(device).squeeze(dim=0)
        T = spec.shape[0]
        sample_dir = out_root / str(local_idx)
        sample_dir.mkdir(parents=True, exist_ok=True)
        saved_input_segments = set()

        for model, model_name in models:
            model_dir = sample_dir
            feature_dir = sample_dir / "feature_maps" / model_name if vis_feature else None

            random.seed(777)
            if test_type == "random_length":
                min_seg_len = segment_length // 2
                max_seg_len = min(segment_length * 2, T)
                frame_start = 0
                seg_idx = 0
                while frame_start < T:
                    rand_seg_len = random.randint(min_seg_len, max_seg_len)
                    if frame_start + rand_seg_len > T:
                        rand_seg_len = T - frame_start
                    segment_spec = spec[frame_start:frame_start + rand_seg_len, :].unsqueeze(0)
                    segment_label = label[frame_start:frame_start + rand_seg_len, :].unsqueeze(0)
                    with torch.no_grad():
                        feature_maps = None
                        if vis_feature:
                            try:
                                x_feat, segment_pred, segment_label, feature_maps = model.forward_inference(
                                    segment_spec, segment_label, return_features=True
                                )
                            except TypeError:
                                x_feat, segment_pred, segment_label = model.forward_inference(
                                    segment_spec, segment_label
                                )
                        else:
                            x_feat, segment_pred, segment_label = model.forward_inference(segment_spec, segment_label)
                        segment_spec_log = torch.log10(segment_spec + 1e-9)
                        try:
                            x_feat_log, segment_pred_log, _ = model.forward_inference(
                                segment_spec_log, segment_label
                            )
                        except TypeError:
                            x_feat_log, segment_pred_log = model.forward_inference(
                                segment_spec_log, segment_label
                            )
                    segment_label = (segment_label > 0.1).to(torch.float32)
                    segment_pred = segment_pred.squeeze(dim=1)
                    if segment_pred_log.dim() == 4:
                        segment_pred_log = segment_pred_log.squeeze(dim=1)
                    x_feat_numpy = x_feat.cpu().numpy()[0]
                    x_feat_log_numpy = x_feat_log.cpu().numpy()[0]
                    segment_spec_numpy = segment_spec.cpu().numpy()[0]
                    label_numpy = segment_label.cpu().numpy()[0]
                    if seg_idx not in saved_input_segments:
                        raw_name = "segment_spec.png" if seg_idx == 0 else f"segment_spec_seg{seg_idx}.png"
                        plot_segment_spec(segment_spec_numpy, sample_dir / raw_name)
                        raw_log_name = "segment_spec_log.png" if seg_idx == 0 else f"segment_spec_seg{seg_idx}_log.png"
                        plot_segment_spec_log(segment_spec_numpy, sample_dir / raw_log_name)
                        input_name = "input.png" if seg_idx == 0 else f"input_seg{seg_idx}.png"
                        plot_input(x_feat_numpy, sample_dir / input_name)
                        input_log_name = "input_log.png" if seg_idx == 0 else f"input_seg{seg_idx}_log.png"
                        plot_input_log(x_feat_numpy, sample_dir / input_log_name)
                        input_infer_log_name = (
                            "input_infer_log.png" if seg_idx == 0 else f"input_seg{seg_idx}_infer_log.png"
                        )
                        plot_input(x_feat_log_numpy, sample_dir / input_infer_log_name)
                        label_name = "label.png" if seg_idx == 0 else f"label_seg{seg_idx}.png"
                        plot_label(label_numpy, sample_dir / label_name)
                        saved_input_segments.add(seg_idx)
                    for th in thresholds:
                        pred_binary = (segment_pred > th).long().cpu().numpy()[0]
                        name = f"{model_name}_th{th}.png"
                        if rand_seg_len != T:
                            name = f"{model_name}_th{th}_seg{seg_idx}.png"
                        plot_pred(pred_binary, model_dir / name)
                        pred_binary_log = (segment_pred_log > th).long().cpu().numpy()[0]
                        log_name = f"{model_name}_th{th}_log.png"
                        if rand_seg_len != T:
                            log_name = f"{model_name}_th{th}_seg{seg_idx}_log.png"
                        plot_pred(pred_binary_log, model_dir / log_name)
                    if vis_feature and feature_maps is not None and feature_dir is not None:
                        save_feature_maps(feature_maps, feature_dir, f"{model_name}_{seg_idx}", 0)
                    frame_start += rand_seg_len
                    seg_idx += 1
            else:
                num_segments = T // segment_length
                for seg_idx in range(num_segments):
                    frame_start = seg_idx * segment_length
                    if frame_start + segment_length > T:
                        break
                    segment_spec = spec[frame_start:frame_start + segment_length, :freq_num].unsqueeze(0)
                    segment_label = label[frame_start:frame_start + segment_length, :freq_num].unsqueeze(0)
                    with torch.no_grad():
                        feature_maps = None
                        if vis_feature:
                            try:
                                x_feat, segment_pred, segment_label, feature_maps = model.forward_inference(
                                    segment_spec, segment_label, return_features=True
                                )
                            except TypeError:
                                x_feat, segment_pred, segment_label = model.forward_inference(
                                    segment_spec, segment_label
                                )
                        else:
                            x_feat, segment_pred, segment_label = model.forward_inference(segment_spec, segment_label)
                        segment_spec_log = torch.log10(segment_spec + 1e-9)
                        try:
                            x_feat_log, segment_pred_log, _ = model.forward_inference(
                                segment_spec_log, segment_label
                            )
                        except TypeError:
                            x_feat_log, segment_pred_log = model.forward_inference(
                                segment_spec_log, segment_label
                            )
                    segment_label = (segment_label > 0.1).to(torch.float32)
                    segment_pred = segment_pred.squeeze(dim=1)
                    if segment_pred_log.dim() == 4:
                        segment_pred_log = segment_pred_log.squeeze(dim=1)
                    x_feat_numpy = x_feat.cpu().numpy()[0]
                    x_feat_log_numpy = x_feat_log.cpu().numpy()[0]
                    segment_spec_numpy = segment_spec.cpu().numpy()[0]
                    label_numpy = segment_label.cpu().numpy()[0]
                    if seg_idx not in saved_input_segments:
                        raw_name = "segment_spec.png" if seg_idx == 0 else f"segment_spec_seg{seg_idx}.png"
                        plot_segment_spec(segment_spec_numpy, sample_dir / raw_name)
                        raw_log_name = "segment_spec_log.png" if seg_idx == 0 else f"segment_spec_seg{seg_idx}_log.png"
                        plot_segment_spec_log(segment_spec_numpy, sample_dir / raw_log_name)
                        input_name = "input.png" if seg_idx == 0 else f"input_seg{seg_idx}.png"
                        plot_input(x_feat_numpy, sample_dir / input_name)
                        input_log_name = "input_log.png" if seg_idx == 0 else f"input_seg{seg_idx}_log.png"
                        plot_input_log(x_feat_numpy, sample_dir / input_log_name)
                        input_infer_log_name = (
                            "input_infer_log.png" if seg_idx == 0 else f"input_seg{seg_idx}_infer_log.png"
                        )
                        plot_input(x_feat_log_numpy, sample_dir / input_infer_log_name)
                        label_name = "label.png" if seg_idx == 0 else f"label_seg{seg_idx}.png"
                        plot_label(label_numpy, sample_dir / label_name)
                        saved_input_segments.add(seg_idx)
                    for th in thresholds:
                        pred_binary = (segment_pred > th).long().cpu().numpy()[0]
                        name = f"{model_name}_th{th}.png"
                        if num_segments > 1:
                            name = f"{model_name}_th{th}_seg{seg_idx}.png"
                        plot_pred(pred_binary, model_dir / name)
                        pred_binary_log = (segment_pred_log > th).long().cpu().numpy()[0]
                        log_name = f"{model_name}_th{th}_log.png"
                        if num_segments > 1:
                            log_name = f"{model_name}_th{th}_seg{seg_idx}_log.png"
                        plot_pred(pred_binary_log, model_dir / log_name)
                    if vis_feature and feature_maps is not None and feature_dir is not None:
                        save_feature_maps(feature_maps, feature_dir, f"{model_name}_{seg_idx}", 0)


@hydra.main(config_path="config", config_name="specline_inference", version_base="1.1")
def main(cfg: DictConfig) -> None:
    predict(cfg)


if __name__ == "__main__":
    main()
