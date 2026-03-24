from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence, Tuple
import random

import hydra
import numpy as np
import soundfile as sf
import torch
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from src.build import build_model
from src.data.preprocess.spec_augment import extract_spectrogram
from src.utils import parse_sum, parse_path


OmegaConf.register_new_resolver("path", parse_path)
OmegaConf.register_new_resolver("sum", parse_sum)


def _normalize_exts(exts: Sequence[str]) -> set[str]:
    normalized = set()
    for ext in exts:
        if not ext:
            continue
        ext = ext.strip().lower()
        if not ext:
            continue
        if not ext.startswith("."):
            ext = f".{ext}"
        normalized.add(ext)
    return normalized


def _collect_wavs(root_dirs: Sequence[str], exts: Sequence[str]) -> List[Tuple[Path, Path]]:
    normalized_exts = _normalize_exts(exts)
    wavs: List[Tuple[Path, Path]] = []
    for root in root_dirs:
        root_path = Path(root).expanduser().resolve()
        if not root_path.is_dir():
            raise ValueError(f"Directory not found: {root_path}")
        for path in root_path.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() in normalized_exts:
                wavs.append((root_path, path))
    wavs.sort(key=lambda x: str(x[1]))
    return wavs


def _run_inference(
    model,
    segment_spec: torch.Tensor,
    vis_feature: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        if hasattr(model, "forward_inference"):
            dummy_label = torch.zeros_like(segment_spec)
            if vis_feature:
                try:
                    x_feat, segment_pred, _label, _feature_maps = model.forward_inference(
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
    return x_feat, segment_pred


def _infer_wav_to_npy(
    wav_path: Path,
    segment_dir: Path,
    model,
    device: torch.device,
    segment_length: int,
    freq_low: int,
    freq_num: int,
    skip_existing: bool,
) -> List[Path]:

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
    if num_segments <= 0:
        print(f"[skip] too short: {wav_path} (frames={total_frames}, segment_length={segment_length})")
        return []

    segment_paths: List[Path] = []
    segment_dir.mkdir(parents=True, exist_ok=True)
    for seg_idx in range(num_segments):
        frame_start = seg_idx * segment_length
        if frame_start + segment_length > total_frames:
            break
        out_path = segment_dir / f"seg_{seg_idx}.npy"
        if skip_existing and out_path.exists():
            segment_paths.append(out_path)
            continue
        segment_spec = spec[frame_start:frame_start + segment_length, :].unsqueeze(0)
        _, segment_pred = _run_inference(model, segment_spec, vis_feature=False)
        segment_pred_np = segment_pred.detach().cpu().numpy()[0].astype(np.float32, copy=False)
        np.save(out_path, segment_pred_np)
        segment_paths.append(out_path)

    if not segment_paths:
        print(f"[skip] no valid segments: {wav_path}")
        return []

    return segment_paths


def _build_segment_dir(
    wav_path: Path,
    root_dir: Path,
    base_out_dir: Path,
    label_name: str,
    ckpt_stem: str,
) -> Path:
    try:
        rel = wav_path.relative_to(root_dir)
    except ValueError:
        rel = wav_path.name
    rel_path = Path(rel)
    return base_out_dir / ckpt_stem / label_name / rel_path.parent / rel_path.stem


def _split_list(
    items: List[Tuple[List[Path], int]],
    train_ratio: float,
    seed: int,
) -> Tuple[List[Tuple[List[Path], int]], List[Tuple[List[Path], int]]]:
    rng = random.Random(seed)
    items = items.copy()
    rng.shuffle(items)
    split_idx = int(len(items) * train_ratio)
    return items[:split_idx], items[split_idx:]


def _write_list(list_path: Path, items: Iterable[Tuple[Path, int]]) -> None:
    list_path.parent.mkdir(parents=True, exist_ok=True)
    with list_path.open("w") as f:
        for path, label in items:
            f.write(f"{path} {label}\n")


def _flatten_segments(entries: Iterable[Tuple[List[Path], int]]) -> List[Tuple[Path, int]]:
    items: List[Tuple[Path, int]] = []
    for segment_paths, label in entries:
        for path in segment_paths:
            items.append((path, label))
    return items


def _validate_dirs(dirs: Sequence[str], name: str) -> None:
    if not dirs:
        raise ValueError(f"{name} must not be empty.")


@hydra.main(config_path="config", config_name="line_inference_dirs", version_base="1.1")
def main(cfg: DictConfig) -> None:
    pos_dirs: List[str] = list(getattr(cfg, "pos_dirs", []))
    neg_dirs: List[str] = list(getattr(cfg, "neg_dirs", []))
    _validate_dirs(pos_dirs, "pos_dirs")
    _validate_dirs(neg_dirs, "neg_dirs")

    pred_dir = Path(cfg.pred_dir).expanduser().resolve() if cfg.pred_dir else None
    if pred_dir is None:
        raise ValueError("pred_dir must be provided.")

    train_only = bool(getattr(cfg, "train_only", False))

    train_list_path = Path(cfg.train_list).expanduser().resolve() if cfg.train_list else None
    test_list_path = Path(cfg.test_list).expanduser().resolve() if cfg.test_list else None
    if train_list_path is None:
        raise ValueError("train_list must be provided.")
    if not train_only and test_list_path is None:
        raise ValueError("test_list must be provided when train_only is False.")

    train_ratio = float(getattr(cfg, "train_ratio", 0.9))
    if not train_only and not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}")

    seed = int(getattr(cfg, "seed", 42))
    skip_existing = bool(getattr(cfg, "skip_existing", True))
    wav_exts = list(getattr(cfg, "wav_exts", [".wav"]))

    gpu_id = int(getattr(cfg, "gpu_id", 0))
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{gpu_id}")
    else:
        device = torch.device("cpu")

    model = build_model(cfg).to(device).eval()
    segment_length = int(cfg.segment_length)
    freq_num = int(getattr(cfg, "freq_num", 256))
    freq_low = int(getattr(cfg, "freq_low", 0))

    ckpt_path = getattr(cfg, "checkpoint", None)
    ckpt_stem = Path(ckpt_path).stem if ckpt_path else "no_ckpt"

    pos_wavs = _collect_wavs(pos_dirs, wav_exts)
    neg_wavs = _collect_wavs(neg_dirs, wav_exts)

    pos_entries: List[Tuple[List[Path], int]] = []
    neg_entries: List[Tuple[List[Path], int]] = []

    for root_dir, wav_path in tqdm(pos_wavs, desc="pos inference"):
        segment_dir = _build_segment_dir(wav_path, root_dir, pred_dir, "pos", ckpt_stem)
        segment_paths = _infer_wav_to_npy(
            wav_path,
            segment_dir,
            model,
            device,
            segment_length,
            freq_low,
            freq_num,
            skip_existing,
        )
        if segment_paths:
            pos_entries.append((segment_paths, 1))

    for root_dir, wav_path in tqdm(neg_wavs, desc="neg inference"):
        segment_dir = _build_segment_dir(wav_path, root_dir, pred_dir, "neg", ckpt_stem)
        segment_paths = _infer_wav_to_npy(
            wav_path,
            segment_dir,
            model,
            device,
            segment_length,
            freq_low,
            freq_num,
            skip_existing,
        )
        if segment_paths:
            neg_entries.append((segment_paths, 0))

    if train_only:
        train_items = _flatten_segments(pos_entries) + _flatten_segments(neg_entries)
        rng = random.Random(seed)
        rng.shuffle(train_items)
        _write_list(train_list_path, train_items)
        if test_list_path is not None:
            _write_list(test_list_path, [])
        train_audio = len(pos_entries) + len(neg_entries)
        print(f"train: {len(train_items)} segments from {train_audio} audios (train_only)")
    else:
        pos_train, pos_test = _split_list(pos_entries, train_ratio, seed)
        neg_train, neg_test = _split_list(neg_entries, train_ratio, seed + 1)

        train_items = _flatten_segments(pos_train) + _flatten_segments(neg_train)
        test_items = _flatten_segments(pos_test) + _flatten_segments(neg_test)
        rng = random.Random(seed)
        rng.shuffle(train_items)
        rng.shuffle(test_items)

        _write_list(train_list_path, train_items)
        _write_list(test_list_path, test_items)

        train_audio = len(pos_train) + len(neg_train)
        test_audio = len(pos_test) + len(neg_test)
        print(
            f"train: {len(train_items)} segments from {train_audio} audios, "
            f"test: {len(test_items)} segments from {test_audio} audios"
        )


if __name__ == "__main__":
    main()
