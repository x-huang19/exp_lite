from __future__ import annotations

import argparse
import os
from collections import OrderedDict
from pathlib import Path
from typing import List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchaudio
from torch import Tensor

from src.module.FLDNet import FLDNetModule, FLDNetModuleConfig


## 处理是1Hz一个频点，帧与帧之间没有重叠
def extract_spectrogram(wav: np.ndarray, sr: int) -> np.ndarray:
    """Return a Kaldi-style magnitude spectrogram with shape (frames, freq_bins)."""
    wav_tensor = torch.from_numpy(wav.astype(np.float32, copy=False)).view(1, -1)
    log_power = torchaudio.compliance.kaldi.spectrogram(
        wav_tensor,
        sample_frequency=sr,
        frame_length=1000,
        frame_shift=1000,
        round_to_power_of_two=False,
        preemphasis_coefficient=0.0,
        remove_dc_offset=False,
        dither=0.0,
        raw_energy=True,
        energy_floor=0.0,
        window_type="hanning",
    )
    return torch.sqrt(torch.exp(log_power)).numpy()


def ota_smooth(p: Tensor) -> Tensor:
    """Simple OTA smoothing copied from FLDNet inference preprocessing."""
    p_t = p.permute(0, 2, 1)
    batch_size, time_num, freq_num = p_t.shape
    window_radius = 1
    alpha = 1.2

    padded = torch.cat(
        (
            p_t[:, :, 0:1].expand(-1, -1, window_radius),
            p_t,
            p_t[:, :, -1:].expand(-1, -1, window_radius),
        ),
        dim=2,
    )
    out = torch.zeros_like(p_t)
    for freq_idx in range(window_radius, window_radius + freq_num):
        window = padded[:, :, freq_idx - window_radius : freq_idx + window_radius + 1]
        sorted_window, _ = torch.sort(window, dim=2)
        mean = torch.mean(sorted_window.float(), dim=2, keepdim=True)
        keep = sorted_window < (alpha * mean)
        denominator = torch.sum(keep, dim=2, dtype=p.dtype)
        numerator = torch.sum(sorted_window * keep, dim=2)
        valid = torch.abs(denominator) > 1e-9
        column = torch.zeros(batch_size, time_num, device=p.device, dtype=p.dtype)
        column[valid] = numerator[valid] / denominator[valid]
        out[:, :, freq_idx - window_radius] = column
    return out.permute(0, 2, 1)


def extract_compensated_spectrum(p: Tensor, eps: float = 1e-9) -> Tuple[Tensor, Tensor]:
    """Background compensation used by FLDNet before encoder inference."""
    smooth = ota_smooth(p)
    y = p - smooth
    smooth_min = torch.min(smooth, dim=1, keepdim=True).values
    smooth_max = torch.max(smooth, dim=1, keepdim=True).values
    smooth_norm = (smooth - smooth_min) / (smooth_max - smooth_min + eps)
    y = y / (1.0 + smooth_norm + eps)

    y_min = torch.min(y, dim=1, keepdim=True).values
    y_max = torch.max(y, dim=1, keepdim=True).values
    y_norm = (y - y_min) / (y_max - y_min + eps)
    return y, y_norm


class FLDNetWavModel(nn.Module):
    """Minimal FLDNet inference wrapper without Lightning, Hydra, or OmegaConf."""

    def __init__(self, freq_num: int = 256):
        super().__init__()
        cfg = FLDNetModuleConfig(is_add_vit=False)
        self.encoder = FLDNetModule(cfg)
        self.freq_num = int(freq_num)
        self.sigmoid = nn.Sigmoid()

    def preprocess_x(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        x_feat, x_norm = extract_compensated_spectrum(x.transpose(1, 2))
        x_feat = x_norm.transpose(1, 2).clone()
        x_norm = x_norm.transpose(1, 2)[:, :, : self.freq_num]
        return x_feat, x_norm

    def forward_inference_x(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        x = x.squeeze(1)
        x_feat, x_norm = self.preprocess_x(x)
        logits = self.encoder(x_norm.unsqueeze(1)).squeeze(1)
        return x_feat, self.sigmoid(logits)


def normalize_checkpoint_key(key: str) -> str:
    if key.startswith("model."):
        key = key[len("model.") :]
    if key.startswith("module."):
        key = key[len("module.") :]
    return key


def load_fldnet(checkpoint: Path, freq_num: int, device: torch.device) -> FLDNetWavModel:
    model = FLDNetWavModel(freq_num=freq_num)
    ckpt = torch.load(checkpoint, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)

    cleaned = OrderedDict()
    for key, value in state_dict.items():
        key = normalize_checkpoint_key(key)

        ## 对DualFLDNet读取需要
        if key.endswith("attn_mask"):
            continue
        if not key.startswith("encoder."):
            key = f"encoder.{key}"
        cleaned[key] = value

    load_result = model.load_state_dict(cleaned, strict=False)
    print(f"Loaded {checkpoint} with {load_result}")
    return model.to(device).eval()


def iter_wav_paths(wav_path: Optional[Path], wav_dir: Optional[Path], wav_list: Optional[Path]) -> List[Path]:
    paths: List[Path] = []
    if wav_path is not None:
        paths.append(wav_path)
    if wav_dir is not None:
        paths.extend(sorted(wav_dir.rglob("*.wav")))
    if wav_list is not None:
        with wav_list.open("r", encoding="utf-8") as handle:
            paths.extend(Path(line.split()[0]) for line in handle if line.strip())
    if not paths:
        raise ValueError("Please provide --wav-path, --wav-dir, or --wav-list.")
    return paths


def build_band_ranges(
    total_freq_bins: int,
    freq_low: int,
    freq_num: int,
    band_num: int,
    freq_high: Optional[int],
) -> List[Tuple[int, int]]:
    freq_high = total_freq_bins if freq_high is None else min(int(freq_high), total_freq_bins)
    return [
        (freq_low + band_idx * freq_num, freq_low + (band_idx + 1) * freq_num)
        for band_idx in range(band_num)
        if freq_low + (band_idx + 1) * freq_num <= freq_high
    ]


def plot_input_prediction(input_map: np.ndarray, pred_binary: np.ndarray, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=120)
    panels = [
        (input_map, "viridis", "Input"),
        (pred_binary, "binary", "Prediction"),
    ]
    for ax, (data, cmap, title) in zip(axes, panels):
        ax.pcolormesh(data, shading="gouraud", cmap=cmap, rasterized=True)
        ax.set_xlim(0, data.shape[1] - 1)
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def read_wav(path: Path) -> Tuple[np.ndarray, int]:
    wav, sr = torchaudio.load(str(path))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    return wav.squeeze(0).numpy().astype(np.float32, copy=False), int(sr)


def run(args: argparse.Namespace) -> None:
    device = torch.device(
        f"cuda:{args.gpu_id}" if args.gpu_id >= 0 and torch.cuda.is_available() else "cpu"
    )
    model = load_fldnet(args.checkpoint, args.freq_num, device)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    for wav_path in iter_wav_paths(args.wav_path, args.wav_dir, args.wav_list):
        print(f"Processing {wav_path}")
        wav, sr = read_wav(wav_path)
        spec = torch.tensor(extract_spectrogram(wav, sr), dtype=torch.float32, device=device)
        bands = build_band_ranges(spec.shape[1], args.freq_low, args.freq_num, args.band_num, args.freq_high)
        if not bands:
            raise ValueError(f"No valid frequency band for {wav_path}; spectrogram bins={spec.shape[1]}.")

        num_segments = spec.shape[0] // args.segment_length
        wav_out_dir = output_dir / wav_path.stem / args.checkpoint.stem

        ## 逐个seg进行处理
        for seg_idx in range(num_segments):
            start = seg_idx * args.segment_length
            segment = spec[start : start + args.segment_length]
            for band_idx, (band_start, band_end) in enumerate(bands):
                segment_spec = segment[:, band_start:band_end].unsqueeze(0)
                with torch.no_grad():
                    x_feat, pred = model.forward_inference_x(segment_spec)
                pred_binary = (pred > args.threshold).long()

                out_path = (
                    wav_out_dir
                    / f"band{band_idx}_f{band_start}_{band_end}"
                    / f"seg{seg_idx:04d}_input_pred_th{args.threshold:g}.png"
                )
                plot_input_prediction(
                    x_feat.detach().cpu().numpy()[0],
                    pred_binary.detach().cpu().numpy()[0],
                    out_path,
                )

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal FLDNet wav inference.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="FLDNet checkpoint path.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for output figures.")
    parser.add_argument("--wav-path", type=Path, help="Single wav path.")
    parser.add_argument("--wav-dir", type=Path, help="Directory searched recursively for wav files.")
    parser.add_argument("--wav-list", type=Path, help="Text file containing wav paths.")
    parser.add_argument("--gpu-id", type=int, default=0, help="Use -1 for CPU.")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--segment-length", type=int, default=256)
    parser.add_argument("--freq-num", type=int, default=256) ## 单个频带内处理的频点数 模型是支持256
    parser.add_argument("--freq-low", type=int, default=0) ## 频点处理下限
    parser.add_argument("--freq-high", type=int) ## 频点处理上限
    parser.add_argument("--band-num", type=int, default=1) ## 处理频带的数量

    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
