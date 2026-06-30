from pathlib import Path
from typing import List, Optional, Tuple

import hydra
import soundfile as sf
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib import font_manager
from omegaconf import DictConfig, OmegaConf

from src.build import build_model
from src.data.preprocess.spec_augment import extract_spectrogram
from src.utils import parse_sum, parse_path


OmegaConf.register_new_resolver("path", parse_path)
OmegaConf.register_new_resolver("sum", parse_sum)


def configure_matplotlib_for_chinese() -> None:
    preferred_fonts = [
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "Microsoft YaHei",
        "SimHei",
        "WenQuanYi Zen Hei",
        "PingFang SC",
        "Heiti SC",
        "STHeiti",
        "Arial Unicode MS",
    ]
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    selected_fonts = [font for font in preferred_fonts if font in available_fonts]
    if selected_fonts:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = selected_fonts + ["DejaVu Sans"]
    else:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


configure_matplotlib_for_chinese()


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


# LOG_CMAPS = ["viridis", "turbo", "inferno", "magma", "winter"]
LOG_CMAPS = ["viridis"]

def _plot_heatmap(
    ax: plt.Axes,
    data: np.ndarray,
    cmap: str,
    title: Optional[str] = None,
    colorbar_label: str = "Intensity [dB]",
) -> None:
    mesh = ax.pcolormesh(
        data,
        shading="gouraud",
        cmap=cmap,
        rasterized=True,
    )
    ax.set_xlim(0, data.shape[1] - 1)
    ax.invert_yaxis()
    # ax.set_xlabel("频率 [Hz]")
    # ax.set_ylabel("时间 [frame]")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title)
    # plt.colorbar(mesh, ax=ax, label=colorbar_label)


def plot_input_with_cmap(x_feat_numpy: np.ndarray, out_path: Path, cmap: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
    _plot_heatmap(ax, x_feat_numpy, cmap, title="Short-Time Fourier Transform Spectrogram")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_input(x_feat_numpy: np.ndarray, out_path: Path) -> None:
    plot_input_with_cmap(x_feat_numpy, out_path, "viridis")


def plot_input_log(x_feat_numpy: np.ndarray, out_path: Path) -> None:
    plot_input_with_cmap(np.log10(x_feat_numpy + 1e-9), out_path, "viridis")


def plot_segment_spec(segment_spec_numpy: np.ndarray, out_path: Path) -> None:
    plot_input(segment_spec_numpy, out_path)


def plot_segment_spec_log(segment_spec_numpy: np.ndarray, out_path: Path) -> None:
    plot_input_log(segment_spec_numpy, out_path)


def save_input_spec_mat(segment_spec: torch.Tensor, out_path: Path) -> None:
    import scipy.io as iomat

    out_path.parent.mkdir(parents=True, exist_ok=True)
    iomat.savemat(out_path, {"spec": segment_spec.detach().cpu().numpy()[0]})


def is_dual_fldnet_cfg(cfg: DictConfig) -> bool:
    model_cfg = getattr(cfg, "model", None)
    if model_cfg is None:
        return False
    return str(getattr(model_cfg, "model_type", "")) == "DualBranchFLDNet"


def save_dual_fldnet_real_pair(
    segment_spec: torch.Tensor,
    segment_pred: torch.Tensor,
    th: float,
    band_dir: Path,
    seg_idx: int,
    num_segments: int,
) -> Tuple[Path, Path]:
    input_name = "segment_spec.npy" if num_segments == 1 else f"segment_spec_seg{seg_idx}.npy"
    label_name = (
        f"temp_label_th{th}.npy"
        if num_segments == 1
        else f"temp_label_th{th}_seg{seg_idx}.npy"
    )
    input_path = band_dir / input_name
    label_path = band_dir / label_name

    segment_spec_numpy = segment_spec.detach().cpu().numpy()[0]
    temp_label_numpy = (segment_pred > th).detach().cpu().numpy()[0].astype(np.uint8)
    np.save(input_path, segment_spec_numpy)
    np.save(label_path, temp_label_numpy)
    return input_path.resolve(), label_path.resolve()


def pred_freq_points_from_time_mean(
    segment_pred: torch.Tensor,
    threshold: float = 0.5,
) -> Tuple[List[int], List[float]]:
    pred = segment_pred.detach().float()
    if pred.dim() == 3:
        time_mean = pred.mean(dim=1)[0]
    elif pred.dim() == 2:
        time_mean = pred.mean(dim=0)
    else:
        raise ValueError(f"Expected pred shape [B,T,F] or [T,F], got {tuple(pred.shape)}.")

    local_freq_idx = torch.nonzero(time_mean > threshold, as_tuple=False).flatten().cpu().tolist()
    mean_values = time_mean[local_freq_idx].cpu().tolist() if local_freq_idx else []
    return [int(idx) for idx in local_freq_idx], [float(value) for value in mean_values]


def format_freq_points(
    tensor: torch.Tensor,
    band_start: int,
) -> Tuple[str, str, str]:
    local_freq_idx, mean_values = pred_freq_points_from_time_mean(tensor, threshold=0.5)
    global_freq_idx = [band_start + idx for idx in local_freq_idx]
    local_text = ",".join(str(idx) for idx in local_freq_idx)
    global_text = ",".join(str(idx) for idx in global_freq_idx)
    value_text = ",".join(f"{value:.6f}" for value in mean_values)
    return local_text, global_text, value_text


def write_freq_log(
    log_handle,
    wav_path: Path,
    seg_idx: int,
    frame_start: int,
    band_idx: int,
    band_start: int,
    band_end: int,
    segment_pred: torch.Tensor,
    x_feat: torch.Tensor,
) -> None:
    pred_local, pred_global, pred_values = format_freq_points(segment_pred, band_start)
    input_local, input_global, input_values = format_freq_points(x_feat, band_start)
    log_handle.write(
        f"{wav_path}\t{seg_idx}\t{frame_start}\t{band_idx}\t{band_start}\t{band_end}\t"
        f"{pred_local}\t{pred_global}\t{pred_values}\t"
        f"{input_local}\t{input_global}\t{input_values}\n"
    )


def plot_pred(pred_binary_numpy: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
    _plot_heatmap(ax, pred_binary_numpy, "binary")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_input_pred(x_feat_numpy: np.ndarray, pred_binary_numpy: np.ndarray, output_dir: Path, prefix: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), dpi=100)
    _plot_heatmap(
        axes[0],
        x_feat_numpy,
        "winter",
        title="Short-Time Fourier Transform Spectrogram",
    )
    _plot_heatmap(
        axes[1],
        pred_binary_numpy,
        "binary",
    )
    fig.savefig(output_dir / f"{prefix}_combined.png", bbox_inches="tight")
    plt.close(fig)


def plot_input_pred_triplet(
    x_feat_numpy: np.ndarray,
    pred_binary_numpy: np.ndarray,
    out_path: Path,
    log_epsilon: float = 1e-9,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=100)
    _plot_heatmap(axes[0], x_feat_numpy, "viridis", title="Input")
    _plot_heatmap(axes[1], np.log10(x_feat_numpy + log_epsilon), "viridis", title="Input (log)")
    _plot_heatmap(axes[2], pred_binary_numpy, "binary", title="Prediction")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def load_wav_paths(cfg: DictConfig) -> List[Path]:
    wav_list = getattr(cfg, "wav_list", None)
    wav_path = getattr(cfg, "wav_path", None)
    wav_dir = getattr(cfg, "wav_dir", None)
    if wav_list:
        lines = [line.strip() for line in open(wav_list)]
        return [Path(line.split()[0]) for line in lines if line]
    if wav_dir:
        dir_path = Path(wav_dir)
        wav_files = sorted(dir_path.rglob("*.wav"))
        if not wav_files:
            raise ValueError(f"No wav files found under {dir_path}.")
        return wav_files
    if wav_path:
        return [Path(wav_path)]
    raise ValueError("wav_path, wav_list, or wav_dir must be provided.")


def run_inference(
    model,
    segment_spec: torch.Tensor,
    vis_feature: bool,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[dict]]:
    feature_maps = None
    with torch.no_grad():
        if hasattr(model, "forward_inference"):
            dummy_label = torch.zeros_like(segment_spec)
            if vis_feature:
                try:
                    x_feat, segment_pred, _label, feature_maps = model.forward_inference(
                        segment_spec, dummy_label, return_features=True
                    )
                except TypeError:
                    x_feat, segment_pred, _label = model.forward_inference(segment_spec, dummy_label)
            else:
                x_feat, segment_pred, _label = model.forward_inference(segment_spec, dummy_label)
        elif hasattr(model, "forward_inference_x"):
            out = model.forward_inference_x(segment_spec)
            if isinstance(out, tuple):
                if len(out) == 3:
                    x_feat, _, segment_pred = out
                else:
                    x_feat, segment_pred = out
            else:
                raise ValueError("forward_inference_x returned unexpected output.")
        else:
            raise AttributeError("Model does not expose a compatible inference method.")

    if segment_pred.dim() == 4:
        segment_pred = segment_pred.squeeze(dim=1)
    return x_feat, segment_pred, feature_maps


def parse_thresholds(cfg: DictConfig) -> List[float]:
    th_list = getattr(cfg, "th_list", None)
    if th_list is None:
        return [float(cfg.th)]
    if isinstance(th_list, list):
        return [float(x) for x in th_list]
    text = str(th_list).strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    parts = [p.strip() for p in text.split(",") if p.strip()]
    return [float(x) for x in parts]


def build_band_ranges(
    total_freq_bins: int,
    freq_low: int,
    freq_num: int,
    band_num: int,
    freq_high: Optional[int] = None,
) -> List[Tuple[int, int]]:
    if freq_num <= 0:
        raise ValueError(f"freq_num must be positive, got {freq_num}.")
    if band_num <= 0:
        raise ValueError(f"band_num must be positive, got {band_num}.")
    if freq_low < 0 or freq_low >= total_freq_bins:
        raise ValueError(f"freq_low {freq_low} out of range for spec with {total_freq_bins} bins.")

    upper_freq = total_freq_bins if freq_high is None else int(freq_high)
    if upper_freq <= freq_low or upper_freq > total_freq_bins:
        raise ValueError(
            f"freq_high must be in ({freq_low}, {total_freq_bins}], got {upper_freq}."
        )

    available_bins = upper_freq - freq_low
    max_band_num = available_bins // freq_num
    if max_band_num <= 0:
        raise ValueError(
            f"Frequency range [{freq_low}, {upper_freq}) is smaller than one band width {freq_num}."
        )
    if band_num > max_band_num:
        raise ValueError(
            f"band_num {band_num} exceeds available full bands {max_band_num} "
            f"within [{freq_low}, {upper_freq}) for freq_num {freq_num}."
        )

    return [
        (freq_low + band_idx * freq_num, freq_low + (band_idx + 1) * freq_num)
        for band_idx in range(band_num)
    ]


def predict(cfg: DictConfig) -> None:
    prediction = Path(cfg.prediction) if cfg.prediction else None
    if prediction is None:
        raise ValueError("prediction output directory must be provided.")
    prediction.mkdir(parents=True, exist_ok=True)

    gpu_id = int(getattr(cfg, "gpu_id", 0))
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{gpu_id}")
    else:
        device = torch.device("cpu")

    model = build_model(cfg).to(device).eval()
    thresholds = parse_thresholds(cfg)
    segment_length = int(cfg.segment_length)
    freq_num = int(getattr(cfg, "freq_num", 256))
    freq_low = int(getattr(cfg, "freq_low", 0))
    freq_high = getattr(cfg, "freq_high", None)
    band_num = int(getattr(cfg, "band_num", 1))
    save_input_spec = bool(getattr(cfg, "save_input_spec_mat", False))

    vis_feature = bool(getattr(cfg, "visualize_features", False))
    feature_dir = getattr(cfg, "feature_vis_dir", None)
    base_feature_dir = Path(feature_dir) if feature_dir else None
    ckpt_path = getattr(cfg, "checkpoint", None)
    ckpt_stem = Path(ckpt_path).stem if ckpt_path else "no_ckpt"
    export_real_pairs = is_dual_fldnet_cfg(cfg)
    main_threshold = float(cfg.th)
    test_real_list_path = prediction / "test_real.list"
    test_real_list_handle = None
    if export_real_pairs:
        test_real_list_handle = test_real_list_path.open("w", encoding="utf-8")
    pred_log_dir = prediction / "log"
    pred_log_dir.mkdir(parents=True, exist_ok=True)
    freq_log_path = pred_log_dir / "time_mean_freq_points.txt"
    freq_log_handle = freq_log_path.open("w", encoding="utf-8")
    freq_log_handle.write(
        "wav_path\tseg_idx\tframe_start\tband_idx\tband_start\tband_end\t"
        "pred_local_freq_idx_gt_0.5\tpred_global_freq_idx_gt_0.5\tpred_time_mean_values\t"
        "input_compensated_norm_local_freq_idx_gt_0.5\t"
        "input_compensated_norm_global_freq_idx_gt_0.5\t"
        "input_compensated_norm_time_mean_values\n"
    )

    try:
        for wav_path in load_wav_paths(cfg):
            print(wav_path)
            wav, sr = sf.read(wav_path)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            wav = wav.astype(np.float32, copy=False)

            spec = extract_spectrogram(wav, sr)
            spec = torch.tensor(spec, dtype=torch.float32, device=device)
            band_ranges = build_band_ranges(spec.shape[1], freq_low, freq_num, band_num, freq_high)

            total_frames = spec.shape[0]
            num_segments = total_frames // segment_length
            print(num_segments)
            wav_dir = prediction / wav_path.stem / ckpt_stem
            wav_dir.mkdir(parents=True, exist_ok=True)
            feature_dir = base_feature_dir if base_feature_dir else (wav_dir / "feature_maps")
            for seg_idx in range(num_segments):
                frame_start = seg_idx * segment_length
                if frame_start + segment_length > total_frames:
                    break
                segment_full_spec = spec[frame_start:frame_start + segment_length, :]
                for band_idx, (band_start, band_end) in enumerate(band_ranges):
                    band_dir = wav_dir / f"band{band_idx}_f{band_start}_{band_end}"
                    band_dir.mkdir(parents=True, exist_ok=True)

                    segment_spec = segment_full_spec[:, band_start:band_end].unsqueeze(0)
                    if save_input_spec:
                        mat_name = "segment_spec.mat" if seg_idx == 0 else f"segment_spec_seg{seg_idx}.mat"
                        save_input_spec_mat(segment_spec, band_dir / mat_name)
                    x_feat, segment_pred, feature_maps = run_inference(
                        model, segment_spec, vis_feature
                    )
                    write_freq_log(
                        freq_log_handle,
                        wav_path,
                        seg_idx,
                        frame_start,
                        band_idx,
                        band_start,
                        band_end,
                        segment_pred,
                        x_feat,
                    )

                    if export_real_pairs and test_real_list_handle is not None:
                        input_path, label_path = save_dual_fldnet_real_pair(
                            segment_spec,
                            segment_pred,
                            main_threshold,
                            band_dir,
                            seg_idx,
                            num_segments,
                        )
                        test_real_list_handle.write(f"{input_path} {label_path}\n")

                    if cfg.plot:
                        plot_mode = str(getattr(cfg, "plot_mode", "separate")).lower()
                        if plot_mode not in {"separate", "triplet", "both"}:
                            raise ValueError(
                                f"plot_mode must be one of 'separate', 'triplet', or 'both', got '{plot_mode}'."
                            )
                        plot_separate = plot_mode in {"separate", "both"}
                        plot_triplet = plot_mode in {"triplet", "both"}

                        x_feat_numpy = x_feat.detach().cpu().numpy()[0]
                        segment_spec_numpy = segment_spec.detach().cpu().numpy()[0]
                        if plot_separate:
                            segment_spec_log = torch.log10(segment_spec + 1e-9)
                            x_feat_log, segment_pred_log, _ = run_inference(
                                model, segment_spec_log, vis_feature
                            )
                            x_feat_log_numpy = x_feat_log.detach().cpu().numpy()[0]
                            raw_name = "segment_spec.png" if seg_idx == 0 else f"segment_spec_seg{seg_idx}.png"
                            plot_segment_spec(segment_spec_numpy, band_dir / raw_name)
                            raw_log_base = "segment_spec_log" if seg_idx == 0 else f"segment_spec_seg{seg_idx}_log"
                            for cmap in LOG_CMAPS:
                                plot_input_with_cmap(
                                    np.log10(segment_spec_numpy + 1e-9),
                                    band_dir / f"{raw_log_base}_{cmap}.png",
                                    cmap,
                                )
                            input_name = "input.png" if seg_idx == 0 else f"input_seg{seg_idx}.png"
                            plot_input(x_feat_numpy, band_dir / input_name)
                            input_log_name = "input_log.png" if seg_idx == 0 else f"input_seg{seg_idx}_log.png"
                            # plot_input_log(x_feat_numpy, band_dir / input_log_name)
                            input_log_infer_name = (
                                "input_infer_log.png" if seg_idx == 0 else f"input_seg{seg_idx}_infer_log.png"
                            )
                            # plot_input(x_feat_log_numpy, band_dir / input_log_infer_name)
                        for th in thresholds:
                            pred_binary = (segment_pred > th).long()
                            pred_binary_numpy = pred_binary.detach().cpu().numpy()[0]
                            if plot_separate:
                                pred_name = (
                                    f"pred_th{th}.png"
                                    if num_segments == 1
                                    else f"pred_th{th}_seg{seg_idx}.png"
                                )
                                plot_pred(pred_binary_numpy, band_dir / pred_name)
                                pred_binary_log = (segment_pred_log > th).long()
                                pred_binary_log_numpy = pred_binary_log.detach().cpu().numpy()[0]
                                pred_log_name = (
                                    f"pred_th{th}_log.png"
                                    if num_segments == 1
                                    else f"pred_th{th}_seg{seg_idx}_log.png"
                                )
                                # plot_pred(pred_binary_log_numpy, band_dir / pred_log_name)
                            if plot_triplet:
                                triplet_name = (
                                    f"input_pred_log_th{th}.png"
                                    if num_segments == 1
                                    else f"input_pred_log_th{th}_seg{seg_idx}.png"
                                )
                                plot_input_pred_triplet(x_feat_numpy, pred_binary_numpy, band_dir / triplet_name)

                    if vis_feature and feature_maps is not None and feature_dir is not None:
                        save_feature_maps(
                            feature_maps,
                            feature_dir,
                            f"{wav_path.stem}_seg{seg_idx}_band{band_idx}_f{band_start}_{band_end}",
                            0,
                        )
    finally:
        if test_real_list_handle is not None:
            test_real_list_handle.close()
        freq_log_handle.close()


@hydra.main(config_path="config", config_name="specline_inference", version_base="1.1")
def main(cfg: DictConfig) -> None:
    predict(cfg)


if __name__ == "__main__":
    main()
