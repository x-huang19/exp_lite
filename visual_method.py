from __future__ import annotations

import argparse
import csv
import importlib.util
import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.model.FLDNet import FLDNetModel, FLDNetModelConfig
from src.module.PGLGNet import PGLGNet, PGLGNetConfig
from src.specline_inference import LLA_metric


CACFAR_PATH = Path("/workplace/CACFAR/CA-CFAR.py")
HMM_EXTRACTOR_PATH = Path("/workplace/hmm_line_spec/hmm_line_extractor.py")
METHOD_ORDER = ("FLDNet", "DualFLDNet", "TransFuse", "PGLGNet", "CACFAR", "HMM")


def load_module(module_name: str, module_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def ensure_2d(array: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(array)
    array = np.squeeze(array)
    if array.ndim != 2:
        raise ValueError(f"{name} must be 2D after squeeze, but got shape {array.shape}.")
    return array


def load_time_freq(array: np.ndarray, name: str) -> np.ndarray:
    return ensure_2d(array, name).astype(np.float32, copy=False)


def crop_or_pad(array: np.ndarray, time_size: int, freq_size: int) -> np.ndarray:
    array = ensure_2d(array, "array")
    fill_value = float(np.min(array)) if array.size else 0.0
    out = np.full((time_size, freq_size), fill_value, dtype=array.dtype)
    time_len = min(time_size, array.shape[0])
    freq_len = min(freq_size, array.shape[1])
    out[:time_len, :freq_len] = array[:time_len, :freq_len]
    return out


def load_testlist(testlist_path: Path) -> List[Tuple[Path, Path]]:
    pairs: List[Tuple[Path, Path]] = []
    with testlist_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            cells = stripped.split()
            if len(cells) < 2:
                raise ValueError(
                    f"Expected 'spec.npy label.npy' in {testlist_path}:{line_number}, got {stripped!r}."
                )
            pairs.append((Path(cells[0]), Path(cells[1])))
    if not pairs:
        raise ValueError(f"No samples found in {testlist_path}.")
    return pairs


def select_pairs(
    pairs: Sequence[Tuple[Path, Path]],
    sample_count: int,
    selection_mode: str,
    sample_seed: int,
) -> List[Tuple[int, Path, Path]]:
    indexed_pairs = list(enumerate(pairs))
    if sample_count <= 0 or sample_count >= len(indexed_pairs):
        return [(idx, spec_path, label_path) for idx, (spec_path, label_path) in indexed_pairs]
    if selection_mode == "head":
        chosen = indexed_pairs[:sample_count]
    else:
        rng = random.Random(sample_seed)
        chosen = rng.sample(indexed_pairs, sample_count)
        chosen.sort(key=lambda item: item[0])
    return [(idx, spec_path, label_path) for idx, (spec_path, label_path) in chosen]


def parse_index_list_mapping(items: Sequence[str]) -> Dict[str, List[int]]:
    mapping: Dict[str, List[int]] = {}
    for item in items:
        if ":" not in item:
            raise ValueError(
                f"Invalid --sample-indices-per-snr item {item!r}. Expected format like snr_-20_val:1,5,8"
            )
        snr_name, index_str = item.split(":", 1)
        snr_name = snr_name.strip()
        if not snr_name:
            raise ValueError(f"Empty snr name in --sample-indices-per-snr item {item!r}")
        indices: List[int] = []
        for cell in index_str.split(","):
            cell = cell.strip()
            if not cell:
                continue
            indices.append(int(cell))
        mapping[snr_name] = indices
    return mapping


def select_pairs_by_index_list(
    pairs: Sequence[Tuple[Path, Path]],
    requested_indices: Sequence[int],
) -> List[Tuple[int, Path, Path]]:
    chosen: List[Tuple[int, Path, Path]] = []
    seen = set()
    total = len(pairs)
    for sample_index in requested_indices:
        if sample_index in seen:
            continue
        if sample_index < 0 or sample_index >= total:
            raise IndexError(f"Requested sample index {sample_index} out of range [0, {total - 1}]")
        spec_path, label_path = pairs[sample_index]
        chosen.append((sample_index, spec_path, label_path))
        seen.add(sample_index)
    return chosen


def save_method_plot(
    input_map: np.ndarray,
    continuous_map: np.ndarray,
    pred_binary: np.ndarray,
    label_binary: np.ndarray,
    output_path: Path,
    method_name: str,
    lla_score: float | None = None,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), dpi=100)
    input_db = 10.0 * np.log10(np.maximum(input_map.astype(np.float32, copy=False), 1e-12))
    panels = [
        (input_db, "viridis", "Input (dB)"),
        (continuous_map, "turbo", "Continuous Map"),
        (pred_binary, "binary", "Prediction"),
        (label_binary, "binary", "Ground Truth"),
    ]
    for ax, (data, cmap, title) in zip(axes, panels):
        ax.pcolormesh(data, shading="gouraud", cmap=cmap, rasterized=True)
        ax.set_xlim(0, data.shape[1] - 1)
        ax.invert_yaxis()
        ax.set_box_aspect(1)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    title = method_name if lla_score is None else f"{method_name} | LLA={lla_score:.4f}"
    fig.suptitle(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_sample_info(output_dir: Path, spec_path: Path, label_path: Path) -> None:
    info_path = output_dir / "sample_info.txt"
    with info_path.open("w", encoding="utf-8") as handle:
        handle.write(f"spec_path={spec_path}\n")
        handle.write(f"label_path={label_path}\n")


def save_sample_scores(output_dir: Path, scores: Dict[str, float]) -> None:
    score_path = output_dir / "lla_scores.txt"
    with score_path.open("w", encoding="utf-8") as handle:
        for method_name, score in scores.items():
            handle.write(f"{method_name}={score:.6f}\n")


def compute_binary_lla(pred_binary: np.ndarray, label_binary: np.ndarray) -> float:
    pred_tensor = torch.from_numpy(pred_binary.astype(np.float32, copy=False))
    label_tensor = torch.from_numpy(label_binary.astype(np.float32, copy=False))
    return float(LLA_metric(pred_tensor, label_tensor, 0.5, 1.0).item())


def build_dl_model(
    model_type: str,
    checkpoint: Path,
    segment_length: int,
    freq_num: int,
    upsampletype: str,
    device: torch.device,
) -> FLDNetModel:
    cfg = FLDNetModelConfig(
        model_type=model_type,
        frame_num_max=segment_length,
        freq_num=freq_num,
        use_ls_loss=False,
        is_random_length_train=False,
        is_add_vit=False,
    )
    if model_type == "DualBranchFLDNet":
        cfg = replace(cfg, swin_img_size=(segment_length, freq_num), upsampletype=upsampletype)
    model = FLDNetModel.build(cfg, str(checkpoint))
    model = model.to(device).eval()
    return model


def build_pglgnet_model(
    checkpoint: Path,
    segment_length: int,
    freq_num: int,
    device: torch.device,
) -> PGLGNet:
    cfg = PGLGNetConfig(
        input_size=(segment_length, freq_num),
        frame_num_max=segment_length,
        freq_num=freq_num,
        is_random_length_train=False,
        use_pair_consistency=False,
    )
    model = PGLGNet.build(cfg, str(checkpoint))
    model = model.to(device).eval()
    return model


def run_dl_method(
    model,
    spec_tf: np.ndarray,
    label_tf: np.ndarray,
    threshold: float,
    label_threshold: float,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    spec_tensor = torch.tensor(spec_tf, dtype=torch.float32, device=device).unsqueeze(0)
    label_tensor = torch.tensor(label_tf, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        x_feat, pred_prob, output_label = model.forward_inference(spec_tensor, label_tensor)
    x_feat_np = x_feat.detach().cpu().numpy()[0]
    pred_prob_np = pred_prob.detach().cpu().numpy()
    if pred_prob_np.ndim == 4:
        pred_prob_np = np.squeeze(pred_prob_np, axis=1)
    pred_prob_np = pred_prob_np[0]
    label_np = output_label.detach().cpu().numpy()
    if label_np.ndim == 4:
        label_np = np.squeeze(label_np, axis=1)
    label_np = label_np[0]
    pred_binary = (pred_prob_np > threshold).astype(np.uint8)
    label_binary = (label_np > label_threshold).astype(np.uint8)
    lla_score = compute_binary_lla(pred_binary, label_binary)
    return {
        "input_map": x_feat_np,
        "continuous_map": pred_prob_np,
        "pred_binary": pred_binary,
        "label_binary": label_binary,
        "lla": lla_score,
    }


def create_hmm_config(hmm_module, args: argparse.Namespace):
    overlap_freq = max(0, args.hmm_freq_length - args.hmm_freq_shift)
    cfg = hmm_module.make_line_spectrum_tuned_config(
        image_shape=(args.segment_length, args.freq_num),
        sub_time_frames=args.hmm_time_block_size,
        sub_freq_bins=args.hmm_freq_length,
        overlap_time=args.hmm_time_overlap,
        overlap_freq=overlap_freq,
        max_tracks_per_subimage=args.hmm_max_lines_per_band,
        transition_sigma=args.hmm_sigma,
        transition_radius=args.hmm_max_freq_change,
    )
    if args.hmm_energy_threshold is not None:
        cfg.min_mean_log_emission = float(args.hmm_energy_threshold)
    return cfg


def run_hmm_method(
    hmm_module,
    extractor_cfg,
    spec_tf: np.ndarray,
    label_tf: np.ndarray,
    label_threshold: float,
) -> Dict[str, np.ndarray]:
    image_ft = spec_tf.T.astype(np.float64, copy=False)
    result = hmm_module.detect_lines_hmm(image_ft, extractor_cfg)
    pred_binary = result.mask.T.astype(np.uint8, copy=False)
    continuous_map = result.debug["equalized_image"].T.astype(np.float32, copy=False)
    label_binary = (label_tf > label_threshold).astype(np.uint8)
    lla_score = compute_binary_lla(pred_binary, label_binary)
    return {
        "input_map": spec_tf,
        "continuous_map": continuous_map,
        "pred_binary": pred_binary,
        "label_binary": label_binary,
        "lla": lla_score,
    }


def run_cacfar_method(
    cacfar_module,
    spec_tf: np.ndarray,
    label_tf: np.ndarray,
    args: argparse.Namespace,
) -> Dict[str, np.ndarray]:
    result = cacfar_module.infer_lines_cacfar(
        image=spec_tf.astype(np.float64, copy=False),
        guard_cells=args.cacfar_guard_cells,
        train_cells=args.cacfar_train_cells,
        threshold_db=args.cacfar_threshold_db,
        min_peak_distance=args.cacfar_min_peak_distance,
        eps=args.cacfar_eps,
        input_scale=args.cacfar_input_scale,
    )
    label_binary = (label_tf > args.label_threshold).astype(np.uint8)
    pred_binary = result["binary_mask"].astype(np.uint8, copy=False)
    lla_score = compute_binary_lla(pred_binary, label_binary)
    return {
        "input_map": spec_tf,
        "continuous_map": result["score_map"].astype(np.float32, copy=False),
        "pred_binary": pred_binary,
        "label_binary": label_binary,
        "lla": lla_score,
    }


def sample_dir_name(sample_index: int, spec_path: Path) -> str:
    return f"sample_{sample_index:05d}_{spec_path.stem}"


def load_sample_arrays(
    spec_path: Path,
    label_path: Path,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray]:
    spec_raw = np.load(spec_path)
    label_raw = np.load(label_path)
    spec_tf = crop_or_pad(
        load_time_freq(spec_raw, f"spec {spec_path}"),
        time_size=args.segment_length,
        freq_size=args.freq_num,
    ).astype(np.float32, copy=False)
    label_tf = crop_or_pad(
        load_time_freq(label_raw, f"label {label_path}"),
        time_size=args.segment_length,
        freq_size=args.freq_num,
    ).astype(np.float32, copy=False)
    return spec_tf, label_tf


def rank_pairs_by_dualfldnet(
    indexed_pairs: Sequence[Tuple[int, Path, Path]],
    dualfldnet_model: FLDNetModel,
    args: argparse.Namespace,
    device: torch.device,
    ranking_csv_path: Path,
) -> List[Tuple[int, Path, Path, float]]:
    ranked_rows: List[Tuple[int, Path, Path, float]] = []
    for sample_index, spec_path, label_path in indexed_pairs:
        spec_tf, label_tf = load_sample_arrays(spec_path, label_path, args)
        result = run_dl_method(
            dualfldnet_model,
            spec_tf,
            label_tf,
            args.threshold,
            args.label_threshold,
            device,
        )
        ranked_rows.append((sample_index, spec_path, label_path, float(result["lla"])))

    ranked_rows.sort(key=lambda item: item[3], reverse=True)
    ranking_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with ranking_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rank", "sample_index", "dualfldnet_lla", "spec_path", "label_path"])
        for rank, (sample_index, spec_path, label_path, lla_score) in enumerate(ranked_rows, start=1):
            writer.writerow([rank, sample_index, f"{lla_score:.6f}", spec_path, label_path])

    top_k = min(args.dual_topk, len(ranked_rows))
    return ranked_rows[:top_k]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize FLDNet, DualFLDNet, PG-LGNet, CA-CFAR and HMM on shared npy inputs."
    )
    parser.add_argument("--txt-dir", type=Path, required=True, help="Directory containing snr txt lists.")
    parser.add_argument("--txt-names", nargs="+", required=True, help="Txt file stems or names, e.g. snr_-10_val.")
    parser.add_argument("--output-dir", type=Path, default=Path("png/visual_method"), help="Output root directory.")
    parser.add_argument("--samples-per-snr", type=int, default=10, help="Number of samples visualized per snr txt.")
    parser.add_argument(
        "--selection-mode",
        choices=("head", "random", "dual_lla_topk", "index_list"),
        default="head",
    )
    parser.add_argument("--sample-seed", type=int, default=123)
    parser.add_argument("--dual-topk", type=int, default=20, help="Top-K samples ranked by DualFLDNet LLA.")
    parser.add_argument(
        "--sample-indices-per-snr",
        nargs="*",
        default=[],
        help="Per-SNR sample indices, e.g. snr_-20_val:1,5,8 snr_-22_val:2,9",
    )
    parser.add_argument("--segment-length", type=int, default=256)
    parser.add_argument("--freq-num", type=int, default=256)
    parser.add_argument("--threshold", type=float, default=0.9, help="Binary threshold for deep learning methods.")
    parser.add_argument("--label-threshold", type=float, default=0.1)
    parser.add_argument("--cuda-idx", type=int, default=0, help="Use -1 for cpu.")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHOD_ORDER,
        help="Methods to visualize. If omitted, runs every method with available checkpoint plus CACFAR/HMM.",
    )
    parser.add_argument("--fldnet-checkpoint", type=Path)
    parser.add_argument("--dualfldnet-checkpoint", type=Path)
    parser.add_argument("--transfuse-checkpoint", type=Path, help="Optional TransFuse checkpoint.")
    parser.add_argument("--pglgnet-checkpoint", type=Path, help="Optional PG-LGNet checkpoint.")
    parser.add_argument("--dual-upsampletype", choices=("bilinear", "carafe"), default="carafe")

    parser.add_argument("--cacfar-threshold-db", type=float, default=6.0)
    parser.add_argument("--cacfar-guard-cells", type=int, default=4)
    parser.add_argument("--cacfar-train-cells", type=int, default=20)
    parser.add_argument("--cacfar-min-peak-distance", type=int, default=1)
    parser.add_argument("--cacfar-input-scale", choices=("power", "amplitude"), default="power")
    parser.add_argument("--cacfar-eps", type=float, default=1e-12)

    parser.add_argument("--hmm-time-block-size", type=int, default=20)
    parser.add_argument("--hmm-time-overlap", type=int, default=10)
    parser.add_argument("--hmm-freq-length", type=int, default=21)
    parser.add_argument("--hmm-freq-shift", type=int, default=10)
    parser.add_argument("--hmm-max-lines-per-band", type=int, default=8)
    parser.add_argument("--hmm-energy-threshold", type=float, default=0.45)
    parser.add_argument("--hmm-sigma", type=float, default=0.8)
    parser.add_argument("--hmm-max-freq-change", type=int, default=1)
    return parser.parse_args(argv)


def resolve_methods(args: argparse.Namespace) -> List[str]:
    if args.methods:
        return list(dict.fromkeys(args.methods))

    methods: List[str] = []
    if args.fldnet_checkpoint is not None:
        methods.append("FLDNet")
    if args.dualfldnet_checkpoint is not None:
        methods.append("DualFLDNet")
    if args.transfuse_checkpoint is not None:
        methods.append("TransFuse")
    if args.pglgnet_checkpoint is not None:
        methods.append("PGLGNet")
    methods.extend(["CACFAR", "HMM"])
    return methods


def require_checkpoint(method_name: str, checkpoint: Path | None) -> Path:
    if checkpoint is None:
        raise ValueError(f"{method_name} was selected but its checkpoint argument was not provided.")
    return checkpoint


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    selected_methods = resolve_methods(args)
    selected_set = set(selected_methods)
    if "HMM" in selected_set and (args.segment_length, args.freq_num) != (256, 256):
        raise ValueError(
            "This unified visualizer currently requires --segment-length 256 and --freq-num 256 "
            "because the imported HMM implementation only supports 256x256 inputs."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sample_indices_per_snr = parse_index_list_mapping(args.sample_indices_per_snr)

    device = torch.device(
        f"cuda:{args.cuda_idx}" if args.cuda_idx >= 0 and torch.cuda.is_available() else "cpu"
    )

    cacfar_module = load_module("visual_cacfar_module", CACFAR_PATH) if "CACFAR" in selected_set else None
    hmm_module = load_module("visual_hmm_module", HMM_EXTRACTOR_PATH) if "HMM" in selected_set else None
    hmm_cfg = create_hmm_config(hmm_module, args) if hmm_module is not None else None

    ranking_needs_dual = args.selection_mode == "dual_lla_topk"
    fldnet_model = None
    if "FLDNet" in selected_set:
        fldnet_model = build_dl_model(
            model_type="FLDNet",
            checkpoint=require_checkpoint("FLDNet", args.fldnet_checkpoint),
            segment_length=args.segment_length,
            freq_num=args.freq_num,
            upsampletype="bilinear",
            device=device,
        )
    dualfldnet_model = None
    if "DualFLDNet" in selected_set or ranking_needs_dual:
        dualfldnet_model = build_dl_model(
            model_type="DualBranchFLDNet",
            checkpoint=require_checkpoint("DualFLDNet", args.dualfldnet_checkpoint),
            segment_length=args.segment_length,
            freq_num=args.freq_num,
            upsampletype=args.dual_upsampletype,
            device=device,
        )
    transfuse_model = None
    if "TransFuse" in selected_set:
        transfuse_model = build_dl_model(
            model_type="TransFuse",
            checkpoint=require_checkpoint("TransFuse", args.transfuse_checkpoint),
            segment_length=args.segment_length,
            freq_num=args.freq_num,
            upsampletype="bilinear",
            device=device,
        )
    pglgnet_model = None
    if "PGLGNet" in selected_set:
        pglgnet_model = build_pglgnet_model(
            checkpoint=require_checkpoint("PGLGNet", args.pglgnet_checkpoint),
            segment_length=args.segment_length,
            freq_num=args.freq_num,
            device=device,
        )

    method_runners: List[Tuple[str, Callable[[np.ndarray, np.ndarray], Dict[str, np.ndarray]]]] = []
    if "FLDNet" in selected_set:
        method_runners.append((
            "FLDNet",
            lambda spec_tf, label_tf: run_dl_method(fldnet_model, spec_tf, label_tf, args.threshold, args.label_threshold, device),
        ))
    if "DualFLDNet" in selected_set:
        method_runners.append((
            "DualFLDNet",
            lambda spec_tf, label_tf: run_dl_method(dualfldnet_model, spec_tf, label_tf, args.threshold, args.label_threshold, device),
        ))
    if "TransFuse" in selected_set:
        method_runners.append((
            "TransFuse",
            lambda spec_tf, label_tf: run_dl_method(transfuse_model, spec_tf, label_tf, args.threshold, args.label_threshold, device),
        ))
    if "PGLGNet" in selected_set:
        method_runners.append((
            "PGLGNet",
            lambda spec_tf, label_tf: run_dl_method(pglgnet_model, spec_tf, label_tf, args.threshold, args.label_threshold, device),
        ))
    if "CACFAR" in selected_set:
        method_runners.append(("CACFAR", lambda spec_tf, label_tf: run_cacfar_method(cacfar_module, spec_tf, label_tf, args)))
    if "HMM" in selected_set:
        method_runners.append((
            "HMM",
            lambda spec_tf, label_tf: run_hmm_method(hmm_module, hmm_cfg, spec_tf, label_tf, args.label_threshold),
        ))

    if not method_runners:
        raise ValueError("No visualization method selected.")

    for txt_name in args.txt_names:
        txt_filename = txt_name if txt_name.endswith(".txt") else f"{txt_name}.txt"
        txt_path = args.txt_dir / txt_filename
        sample_pairs = load_testlist(txt_path)
        snr_dir = args.output_dir / Path(txt_filename).stem
        txt_stem = Path(txt_filename).stem
        if args.selection_mode == "dual_lla_topk":
            indexed_pairs = [(idx, spec_path, label_path) for idx, (spec_path, label_path) in enumerate(sample_pairs)]
            chosen_ranked = rank_pairs_by_dualfldnet(
                indexed_pairs,
                dualfldnet_model,
                args,
                device,
                snr_dir / "dualfldnet_lla_ranking.csv",
            )
            chosen_pairs = [(sample_index, spec_path, label_path) for sample_index, spec_path, label_path, _ in chosen_ranked]
        elif args.selection_mode == "index_list":
            requested_indices = sample_indices_per_snr.get(txt_stem, [])
            if not requested_indices:
                print(f"skip {txt_stem}: no indices configured in --sample-indices-per-snr")
                continue
            chosen_pairs = select_pairs_by_index_list(sample_pairs, requested_indices)
        else:
            chosen_pairs = select_pairs(
                sample_pairs,
                sample_count=args.samples_per_snr,
                selection_mode=args.selection_mode,
                sample_seed=args.sample_seed,
            )

        summary_rows: List[Dict[str, str]] = []
        for sample_index, spec_path, label_path in chosen_pairs:
            spec_tf, label_tf = load_sample_arrays(spec_path, label_path, args)

            current_sample_dir = snr_dir / sample_dir_name(sample_index, spec_path)
            current_sample_dir.mkdir(parents=True, exist_ok=True)
            save_sample_info(current_sample_dir, spec_path, label_path)

            sample_scores: Dict[str, float] = {}
            for method_name, runner in method_runners:
                result = runner(spec_tf, label_tf)
                sample_scores[method_name] = float(result["lla"])
                save_method_plot(
                    input_map=result["input_map"],
                    continuous_map=result["continuous_map"],
                    pred_binary=result["pred_binary"],
                    label_binary=result["label_binary"],
                    output_path=current_sample_dir / f"{method_name}.png",
                    method_name=method_name,
                    lla_score=float(result["lla"]),
                )
            save_sample_scores(current_sample_dir, sample_scores)
            summary_row = {
                "sample_index": str(sample_index),
                "spec_path": str(spec_path),
                "label_path": str(label_path),
            }
            for method_name, score in sample_scores.items():
                summary_row[f"{method_name}_LLA"] = f"{score:.6f}"
            summary_rows.append(summary_row)
            print(f"saved {current_sample_dir}")

        if summary_rows:
            fieldnames = list(summary_rows[0].keys())
            with (snr_dir / "selected_sample_lla_summary.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(summary_rows)


if __name__ == "__main__":
    main(sys.argv[1:])
