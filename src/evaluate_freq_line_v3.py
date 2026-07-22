"""Standalone full-validation evaluation for FreqLineNetV3 checkpoints."""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from omegaconf import OmegaConf, open_dict

from src.build import build_dataset, build_model
from src.task.LineSpecDetec import LLA_metric
from src.metrics.freq_line_diagnostics import compute_segmentation_diagnostics


def _sample_metrics(prediction: torch.Tensor, target: torch.Tensor, logits: torch.Tensor, model, threshold: float) -> Dict[str, float]:
    prediction_binary = prediction > threshold
    target_binary = target > 0.5
    true_positive = (prediction_binary & target_binary).sum().float()
    false_positive = (prediction_binary & ~target_binary).sum().float()
    false_negative = (~prediction_binary & target_binary).sum().float()
    true_negative = (~prediction_binary & ~target_binary).sum().float()
    precision = true_positive / (true_positive + false_positive).clamp_min(1.0)
    recall = true_positive / (true_positive + false_negative).clamp_min(1.0)
    f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1e-9)
    dice = 2.0 * true_positive / (2.0 * true_positive + false_positive + false_negative).clamp_min(1.0)
    iou = true_positive / (true_positive + false_positive + false_negative).clamp_min(1.0)
    false_alarm = false_positive / (false_positive + true_negative).clamp_min(1.0)
    lla = LLA_metric(prediction, target, threshold, 1.0)
    diagnostics = compute_segmentation_diagnostics(logits, target, threshold)
    model._segmentation_loss(logits.unsqueeze(0).unsqueeze(1), target.unsqueeze(0).unsqueeze(1))
    loss_logs = model.last_loss_logs
    scalar = lambda value: float(value.detach().cpu())
    return {
        "loss_total": scalar(loss_logs["loss_total"]),
        "loss_primary": scalar(loss_logs["loss_primary"]),
        "loss_focal": scalar(loss_logs["loss_focal"]),
        "loss_ls": scalar(loss_logs["loss_ls"]),
        "loss_gate_reg": scalar(loss_logs["loss_gate_reg"]),
        "bce_positive": scalar(diagnostics["bce_positive_sum"] / diagnostics["positive_count"].clamp_min(1.0)),
        "bce_negative": scalar(diagnostics["bce_negative_sum"] / diagnostics["negative_count"].clamp_min(1.0)),
        "pred_positive_ratio": scalar(diagnostics["pred_positive_count"] / diagnostics["loss_numel"].clamp_min(1.0)),
        "label_positive_ratio": scalar(diagnostics["positive_count"] / diagnostics["loss_numel"].clamp_min(1.0)),
        "prob_on_positive": scalar(diagnostics["prob_positive_sum"] / diagnostics["positive_count"].clamp_min(1.0)),
        "prob_on_negative": scalar(diagnostics["prob_negative_sum"] / diagnostics["negative_count"].clamp_min(1.0)),
        "logit_abs_mean": scalar(diagnostics["logit_abs_sum"] / diagnostics["loss_numel"].clamp_min(1.0)),
        "logit_abs_max": scalar(diagnostics["logit_abs_max"]),
        "val_LLA": float(lla.detach().cpu()),
        "precision": float(precision.cpu()),
        "recall": float(recall.cpu()),
        "f1": float(f1.cpu()),
        "dice": float(dice.cpu()),
        "iou": float(iou.cpu()),
        "false_alarm_rate": float(false_alarm.cpu()),
    }


def _save_visualization(path: Path, input_spec, target, prediction, threshold: float) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    axes[0].imshow(input_spec, aspect="auto", origin="lower", cmap="viridis")
    axes[0].set_title("Input")
    axes[1].imshow(target, aspect="auto", origin="lower", cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Label")
    axes[2].imshow(prediction, aspect="auto", origin="lower", cmap="magma", vmin=0, vmax=1)
    axes[2].contour(prediction > threshold, levels=[0.5], colors="cyan", linewidths=0.4)
    axes[2].set_title("Prediction")
    for axis in axes:
        axis.set_xlabel("Frequency bin")
        axis.set_ylabel("Frame")
    figure.savefig(path, dpi=130)
    plt.close(figure)


def _write_csv(path: Path, rows: Iterable[Dict[str, object]], fieldnames: List[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _collect_loader(loader, model, device, threshold, args, visualization_dir, rows, visualization_count):
    """Collect per-sample metrics from one validation population."""
    visualization_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            network_input = batch.network_input.to(device)
            target = batch.ground_truth.to(device)
            input_spec, prediction, prepared_target, logits = model.forward_inference(
                network_input, target, return_logits=True
            )
            keys = list(batch.keys)
            for sample_index in range(prediction.shape[0]):
                key = str(keys[sample_index])
                metrics = _sample_metrics(
                    prediction[sample_index], prepared_target[sample_index],
                    logits[sample_index], model, threshold
                )
                rows.append({"key": key, **metrics})
                if visualization_count < args.num_visualizations:
                    safe_key = "".join(character if character.isalnum() or character in "-_" else "_" for character in key)
                    _save_visualization(
                        visualization_dir / f"{visualization_count:03d}_{safe_key}.png",
                        input_spec[sample_index].detach().cpu().numpy(),
                        prepared_target[sample_index].detach().cpu().numpy(),
                        prediction[sample_index].detach().cpu().numpy(),
                        threshold,
                    )
                    visualization_count += 1
            if args.max_batches is not None and batch_index + 1 >= args.max_batches:
                break
    return visualization_count


def evaluate(args: argparse.Namespace) -> Dict[str, float]:
    config_path = Path(args.config).expanduser().resolve()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if args.split != "val":
        raise ValueError("Only the existing validation split is supported.")
    output_dir.mkdir(parents=True, exist_ok=True)
    visualization_dir = output_dir / "visualizations"
    visualization_dir.mkdir(exist_ok=True)

    cfg = OmegaConf.load(config_path)
    with open_dict(cfg):
        cfg.checkpoint = str(checkpoint_path)
    print(f"Loading best checkpoint explicitly: {checkpoint_path}")
    model = build_model(cfg)
    data_module = build_dataset(cfg)
    loaders = data_module.val_dataloader()
    if loaders is None:
        raise RuntimeError("Configured data module has no validation dataloader")
    if isinstance(loaders, (list, tuple)):
        anchor_loader = loaders[0]
        robust_loader = loaders[1] if len(loaders) > 1 else None
    else:
        anchor_loader = loaders
        robust_loader = None
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)
    model.eval()
    threshold = float(cfg.get("threshold", 0.5))
    rows: List[Dict[str, object]] = []
    visualization_count = 0
    visualization_count = _collect_loader(
        anchor_loader, model, device, threshold, args, visualization_dir, rows, visualization_count
    )
    if not rows:
        raise RuntimeError("Validation dataloader produced no samples")
    metric_names = [
        "loss_total", "loss_primary", "loss_focal", "loss_ls", "loss_gate_reg",
        "bce_positive", "bce_negative",
        "pred_positive_ratio", "label_positive_ratio", "prob_on_positive",
        "prob_on_negative", "logit_abs_mean", "logit_abs_max", "val_LLA",
        "precision", "recall", "f1", "dice",
        "iou", "false_alarm_rate",
    ]
    summary = {name: sum(float(row[name]) for row in rows) / len(rows) for name in metric_names}
    summary["num_samples"] = len(rows)
    summary["checkpoint"] = str(checkpoint_path)
    summary["threshold"] = threshold
    callback_cfg = cfg.get("callback", {}).get("checkpoint", {})
    summary["monitor"] = callback_cfg.get("monitor", "val_line_f1")
    summary["best_score"] = summary.get("f1", 0.0) if summary["monitor"] == "val_line_f1" else summary.get("val_LLA", 0.0)
    snr_groups = {}
    for row in rows:
        match = re.search(r"snr_-?(\d+)", str(row["key"]))
        if match:
            snr_groups.setdefault(f"snr{match.group(1)}", []).append(row)
    summary["per_snr"] = {
        name: {
            metric: sum(float(row[metric]) for row in group) / len(group)
            for metric in metric_names
        }
        for name, group in snr_groups.items()
    }
    if robust_loader is not None:
        robust_rows: List[Dict[str, object]] = []
        _collect_loader(
            robust_loader, model, device, threshold, args,
            visualization_dir / "robust", robust_rows, 0,
        )
        if robust_rows:
            robust_summary = {
                name: sum(float(row[name]) for row in robust_rows) / len(robust_rows)
                for name in metric_names
            }
            robust_summary["num_samples"] = len(robust_rows)
            summary["anchor"] = {name: summary[name] for name in metric_names}
            summary["robust"] = robust_summary
            summary["combined_score"] = 0.6 * summary["f1"] + 0.4 * robust_summary["f1"]
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    _write_csv(
        output_dir / "metrics.csv",
        [{"metric": name, "value": summary[name]} for name in metric_names] + [
            {"metric": "num_samples", "value": len(rows)}
        ],
        ["metric", "value"],
    )
    _write_csv(output_dir / "per_sample_metrics.csv", rows, ["key", *metric_names])
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Evaluation outputs: {output_dir}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val", choices=["val"])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-visualizations", type=int, default=10)
    parser.add_argument("--max-batches", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
