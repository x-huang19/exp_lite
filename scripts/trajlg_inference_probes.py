#!/usr/bin/env python
"""Declared inference probes on a frozen checkpoint (screening P2/P3).

For a TrajLG rung, re-grades the anchor validation population under the
baseline and each single-variable inference_ablation switch whose module
the variant actually contains, writing per-probe metrics plus a summary
delta table to <run-dir>/eval/probes/. Mechanism claims survive only if
ablating the claimed component moves the endpoint in the claimed
direction; everything else is recorded as-is.
"""

import argparse
import json
import os
import sys

from omegaconf import OmegaConf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch  # noqa: E402

from src.build import build_dataset  # noqa: E402
from src.metrics.evaluation_adapters import state_to_json_safe  # noqa: E402
from src.metrics.unified_evaluator import UnifiedSegmentationEvaluator  # noqa: E402
from scripts.trajlg_evaluate_checkpoint import load_model  # noqa: E402

# switch -> (manifest key that must be active, human claim)
PROBE_CATALOG = {
    "disable_trajectory_alignment": ("mixer", "alignment carries part of the signal"),
    "disable_memory": ("memory", "memory contributes beyond alignment"),
    "disable_restore_l3": ("restore_stages", "restore-L3 readout contributes"),
    "disable_restore_l2": ("restore_stages", "restore-L2 readout contributes"),
    "disable_frequency_refine": ("thin_decoder", "frequency refinement contributes"),
}


def resolve_probe_path(ckpt_dir: str, role: str) -> str:
    exact = os.path.join(ckpt_dir, f"{role}.ckpt")
    if os.path.isfile(exact):
        return exact
    for name in os.listdir(ckpt_dir):
        if name.startswith(f"{role}-"):
            return os.path.join(ckpt_dir, name)
    raise FileNotFoundError(f"no {role} checkpoint in {ckpt_dir}")


def grade(model, loader, device: str, limit_batches: int = 0) -> dict:
    evaluator = UnifiedSegmentationEvaluator(compute_widths=False)
    adapter = __import__(
        "src.metrics.evaluation_adapters", fromlist=["SegmentationEvaluationAdapter"]
    ).SegmentationEvaluationAdapter(evaluator=evaluator)
    seen = 0
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if limit_batches and index >= limit_batches:
                break
            outputs = model(batch.network_input.to(device, non_blocking=True))
            adapter.update_from_batch(outputs, batch)
            seen += int(batch.batch_size)
    metrics = evaluator.compute()
    metrics["samples"] = seen
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--role", default="best_anchor")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit-batches", type=int, default=0, help="smoke cap; 0 = full pass")
    args = parser.parse_args()

    version_dir = os.path.join(args.run_dir, "lightning_logs", "version_0")
    cfg = OmegaConf.load(os.path.join(version_dir, "config_final.yaml"))
    ckpt_path = resolve_probe_path(os.path.join(version_dir, "checkpoints"), args.role)

    model = load_model(cfg, ckpt_path, args.device)
    # Live module introspection is the ground truth for what can be ablated.
    modules = {
        "correlation": bool(model.trajectory_correlation.enable),
        "mixer": bool(model.trajectory_mixer.enable),
        "memory": bool(getattr(model.trajectory_memory, "enable", False)),
        "restore_stages": list(getattr(model, "restore_stages", [])),
        "thin_decoder": bool(getattr(model, "thin_decoder_active", False)),
    }

    dataset = build_dataset(cfg)
    loaders = dataset.val_dataloader()
    if not isinstance(loaders, list):
        loaders = [loaders]
    anchor_loader = loaders[0]  # fixed-SNR anchor population, shared by all rungs

    out_dir = os.path.join(args.run_dir, "eval", "probes")
    os.makedirs(out_dir, exist_ok=True)

    # Applicable probes: switch targets a module this variant actually has.
    def applicable_probe(switch: str) -> bool:
        requirement = PROBE_CATALOG[switch][0]
        if requirement == "mixer":
            # Alignment heads exist only when correlation feeds them.
            return modules["correlation"] and modules["mixer"]
        if requirement == "memory":
            return modules["memory"]
        if requirement == "restore_stages":
            return bool(modules["restore_stages"])
        if requirement == "thin_decoder":
            return modules["thin_decoder"]
        return False

    applicable = ["baseline"] + [s for s in PROBE_CATALOG if applicable_probe(s)]

    summary = {}
    baseline_metrics = None
    for probe in applicable:
        model.ablation = {switch: True for switch in [probe] if probe != "baseline"}
        metrics = grade(model, anchor_loader, args.device, args.limit_batches)
        overall = metrics["overall"]
        summary[probe] = {
            "f1": overall.get("f1"),
            "f1_2bin": overall.get("f1@2bin"),
            "h0_far": overall.get("h0_sample_far") if "h0_sample_count" in overall else None,
        }
        if probe == "baseline":
            baseline_metrics = metrics
        probe_dir = os.path.join(out_dir, probe)
        os.makedirs(probe_dir, exist_ok=True)
        with open(os.path.join(probe_dir, "metrics.json"), "w") as handle:
            json.dump(metrics, handle, indent=2)
        print(f"[probe] {probe}: f1={summary[probe]['f1']}", flush=True)

    lines = ["| 探针 | 精确F1 | ΔF1 | ±2bin F1 |", "|---|---|---|---|"]
    base_f1 = summary["baseline"]["f1"]
    for probe, values in summary.items():
        delta = "" if probe == "baseline" else f"{(values['f1'] - base_f1) * 100:+.1f}"
        lines.append(
            f"| {probe} | {_f(values['f1'])} | {delta} | {_f(values['f1_2bin'])} |"
        )
    with open(os.path.join(out_dir, "probe_summary.md"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    with open(os.path.join(out_dir, "probe_summary.json"), "w") as handle:
        json.dump({"checkpoint": ckpt_path, "applicable": applicable, "probes": summary}, handle,
                  indent=2, ensure_ascii=False)
    print("\n".join(lines))
    return 0


def _f(value):
    return "n/a" if value is None else f"{value:.4f}"


if __name__ == "__main__":
    raise SystemExit(main())
