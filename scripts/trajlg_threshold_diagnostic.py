#!/usr/bin/env python
"""Threshold sensitivity diagnostic for TrajLG checkpoints.

Evaluates an existing checkpoint across multiple decision thresholds
(0.50, 0.55, 0.60, 0.65, 0.70) in a single model forward pass.
Outputs metrics to <run_dir>/eval/diagnostics/threshold_sweep.json
without altering any primary evaluation artifacts.
"""

import argparse
import glob
import json
import os
import sys
from omegaconf import OmegaConf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch  # noqa: E402

from src.build import build_dataset  # noqa: E402
from src.metrics.evaluation_adapters import SegmentationEvaluationAdapter  # noqa: E402
from src.metrics.unified_evaluator import UnifiedSegmentationEvaluator  # noqa: E402
from scripts.trajlg_evaluate_checkpoint import SPLIT_NAMES, load_model  # noqa: E402

DEFAULT_THRESHOLDS = (0.50, 0.55, 0.60, 0.65, 0.70)


def run_threshold_diagnostic(
    run_dir: str,
    role: str = "last",
    thresholds=DEFAULT_THRESHOLDS,
    device: str = "cuda:0",
    inject_h0: bool = True,
) -> dict:
    run_dir = os.path.abspath(run_dir)
    version_dir = os.path.join(run_dir, "lightning_logs", "version_0")
    if not os.path.isdir(version_dir):
        candidates = sorted(
            glob.glob(os.path.join(run_dir, "outputs", "**", "lightning_logs", "version_0"), recursive=True),
            key=os.path.getmtime,
        )
        if candidates:
            version_dir = candidates[-1]
    config_path = os.path.join(version_dir, "config_final.yaml")
    ckpt_path = os.path.join(version_dir, "checkpoints", f"{role}.ckpt")
    if not os.path.isfile(ckpt_path):
        ckpt_dir = os.path.join(version_dir, "checkpoints")
        if os.path.isdir(ckpt_dir):
            for name in os.listdir(ckpt_dir):
                if name.startswith(f"{role}-") or name == f"{role}.ckpt":
                    ckpt_path = os.path.join(ckpt_dir, name)
                    break
    assert os.path.isfile(ckpt_path), f"checkpoint not found for {role} in {run_dir} (searched {version_dir})"

    cfg = OmegaConf.load(config_path)
    if not cfg.data.dataset.get("ground_truths_h0_val") and inject_h0:
        root = str(cfg.get("new_data_root", ""))
        h0_manifest = os.path.join(root, "val_h0.txt") if root else ""
        if h0_manifest and os.path.isfile(h0_manifest):
            cfg.data.dataset.has_h0_valid = True
            cfg.data.dataset.ground_truths_h0_val = [h0_manifest]

    print(f"[diag] {os.path.basename(run_dir)} role={role} ckpt={os.path.basename(ckpt_path)} thresholds={thresholds}", flush=True)
    model = load_model(cfg, ckpt_path, device)
    dataset = build_dataset(cfg)

    loaders = dataset.val_dataloader()
    if not isinstance(loaders, list):
        loaders = [loaders]

    evaluators = {}
    adapters = {}
    for t in thresholds:
        ev = UnifiedSegmentationEvaluator(threshold=float(t), compute_widths=False)
        evaluators[t] = ev
        adapters[t] = SegmentationEvaluationAdapter(evaluator=ev)

    with torch.no_grad():
        for split_index, loader in enumerate(loaders):
            split_name = SPLIT_NAMES[split_index] if split_index < len(SPLIT_NAMES) else f"split{split_index}"
            seen = 0
            for batch in loader:
                inputs = batch.network_input.to(device, non_blocking=True)
                outputs = model(inputs)
                for t in thresholds:
                    adapters[t].update_from_batch(outputs, batch, extra_bucket_keys=[f"split={split_name}"])
                seen += int(batch.batch_size)
            print(f"[diag]   {split_name}: {seen} samples", flush=True)

    sweep_results = {}
    for t in thresholds:
        computed = evaluators[t].compute()
        ov = computed["overall"]
        rob = computed.get("split=robust", {})
        anc = computed.get("split=anchor", {})
        sweep_results[f"{t:.2f}"] = {
            "threshold": float(t),
            "exact_f1": float(ov["f1"]),
            "precision": float(ov["precision"]),
            "recall": float(ov["recall"]),
            "f1_1bin": float(ov.get("f1@1bin", 0.0)),
            "f1_2bin": float(ov.get("f1@2bin", 0.0)),
            "gap_2bin": float(ov.get("exact_to_tolerant_f1_gap@2bin", 0.0)),
            "h0_far": float(ov.get("h0_sample_far", 0.0)),
            "h0_prob_max_mean": float(ov.get("h0_prob_max_mean", 0.0)),
            "h0_topk_prob_mean": float(ov.get("h0_topk_prob_mean", 0.0)),
            "robust_f1": float(rob.get("f1", 0.0)),
            "anchor_f1": float(anc.get("f1", 0.0)),
        }

    diag_payload = {
        "provenance": {
            "run_dir": run_dir,
            "role": role,
            "checkpoint": ckpt_path,
            "config": config_path,
            "thresholds": [float(t) for t in thresholds],
        },
        "sweep": sweep_results,
    }

    diag_dir = os.path.join(run_dir, "eval", "diagnostics")
    os.makedirs(diag_dir, exist_ok=True)
    out_path = os.path.join(diag_dir, "threshold_sweep.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(diag_payload, f, indent=2)
    print(f"[diag] Saved diagnostic to {out_path}", flush=True)
    return diag_payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--role", default="last")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--thresholds", nargs="+", type=float, default=list(DEFAULT_THRESHOLDS))
    parser.add_argument("--no-h0", action="store_true")
    args = parser.parse_args()

    for r in args.run_dirs:
        run_threshold_diagnostic(
            run_dir=r,
            role=args.role,
            thresholds=args.thresholds,
            device=args.device,
            inject_h0=not args.no_h0,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
