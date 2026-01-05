from pathlib import Path
from typing import List, Optional, Tuple

import hydra
import soundfile as sf
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from omegaconf import DictConfig, OmegaConf

from src.build import build_model
from src.data.preprocess.spec_augment import extract_spectrogram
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


def plot_input_pred(x_feat_numpy: np.ndarray, pred_binary_numpy: np.ndarray, output_dir: Path, prefix: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(12, 6), dpi=100)
    plt.subplot(1, 2, 1)
    plt.pcolormesh(
        x_feat_numpy,
        shading="gouraud",
        cmap="winter",
        rasterized=True,
    )
    plt.xlim(0, x_feat_numpy.shape[1] - 1)
    plt.colorbar(label="Intensity [dB]")
    plt.gca().invert_yaxis()
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Time [frame]")
    plt.title("Short-Time Fourier Transform Spectrogram")

    plt.subplot(1, 2, 2)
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

    plt.savefig(output_dir / f"{prefix}_combined.png", bbox_inches="tight")
    plt.close()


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
    threshold: float,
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
    pred_binary = (segment_pred > threshold).long()
    return x_feat, pred_binary, feature_maps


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
    threshold = float(cfg.th)
    segment_length = int(cfg.segment_length)
    freq_num = int(getattr(cfg, "freq_num", 256))
    freq_low = int(getattr(cfg, "freq_low", 0))

    vis_feature = bool(getattr(cfg, "visualize_features", False))
    feature_dir = getattr(cfg, "feature_vis_dir", None)
    if vis_feature:
        feature_dir = Path(feature_dir) if feature_dir else prediction / "feature_maps"

    for wav_path in load_wav_paths(cfg):
        print(wav_path)
        wav, sr = sf.read(wav_path)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = wav.astype(np.float32, copy=False)

        spec = extract_spectrogram(wav, sr)
        spec = torch.tensor(spec, dtype=torch.float32, device=device)

        if freq_low < 0 or freq_low >= spec.shape[1]:
            raise ValueError(f"freq_low {freq_low} out of range for spec with {spec.shape[1]} bins.")
        freq_high = min(freq_low + freq_num, spec.shape[1])
        spec = spec[:, freq_low:freq_high]

        total_frames = spec.shape[0]
        num_segments = total_frames // segment_length
        for seg_idx in range(num_segments):
            frame_start = seg_idx * segment_length
            if frame_start + segment_length > total_frames:
                break
            segment_spec = spec[frame_start:frame_start + segment_length, :].unsqueeze(0)
            x_feat, pred_binary, feature_maps = run_inference(
                model, segment_spec, threshold, vis_feature
            )

            if cfg.plot:
                x_feat_numpy = x_feat.detach().cpu().numpy()[0]
                pred_binary_numpy = pred_binary.detach().cpu().numpy()[0]
                plot_input_pred(
                    x_feat_numpy,
                    pred_binary_numpy,
                    prediction,
                    f"{wav_path.stem}_{seg_idx}",
                )

            if vis_feature and feature_maps is not None and feature_dir is not None:
                save_feature_maps(feature_maps, feature_dir, f"{wav_path.stem}_{seg_idx}", 0)


@hydra.main(config_path="config", config_name="specline_inference", version_base="1.1")
def main(cfg: DictConfig) -> None:
    predict(cfg)


if __name__ == "__main__":
    main()
