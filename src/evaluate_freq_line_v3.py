"""Standalone full-validation evaluation for FreqLineNetV3 checkpoints."""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from omegaconf import OmegaConf, open_dict

from src.build import build_dataset, build_model
from src.task.LineSpecDetec import LLA_metric


def _sample_metrics(prediction: torch.Tensor, target: torch.Tensor, threshold: float) -> Dict[str, float]:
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
    return {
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
    loader = data_module.val_dataloader()
    if loader is None:
        raise RuntimeError("Configured data module has no validation dataloader")
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)
    model.eval()
    threshold = float(cfg.get("threshold", 0.5))
    rows: List[Dict[str, object]] = []
    visualization_count = 0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            network_input = batch.network_input.to(device)
            target = batch.ground_truth.to(device)
            input_spec, prediction, prepared_target = model.forward_inference(network_input, target)
            keys = list(batch.keys)
            for sample_index in range(prediction.shape[0]):
                key = str(keys[sample_index])
                metrics = _sample_metrics(prediction[sample_index], prepared_target[sample_index], threshold)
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
    if not rows:
        raise RuntimeError("Validation dataloader produced no samples")
    metric_names = ["val_LLA", "precision", "recall", "f1", "dice", "iou", "false_alarm_rate"]
    summary = {name: sum(float(row[name]) for row in rows) / len(rows) for name in metric_names}
    summary["num_samples"] = len(rows)
    summary["checkpoint"] = str(checkpoint_path)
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
