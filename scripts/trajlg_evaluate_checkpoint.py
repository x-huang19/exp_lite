#!/usr/bin/env python
"""Evaluate one P1 checkpoint with the unified evaluator (screening endpoint).

Loads the run's frozen config_final.yaml, rebuilds the identical validation
population, and feeds anchor/robust/H0 splits through the shared adapter so
every rung is graded by the same code path. Artifacts land in
<run-dir>/eval/: counts.json (mergeable), metrics.json, efficiency.json.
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
from src.experiments.efficiency import collect_efficiency, write_efficiency  # noqa: E402
from src.metrics.evaluation_adapters import (  # noqa: E402
    SegmentationEvaluationAdapter,
    state_to_json_safe,
)
from src.metrics.unified_evaluator import UnifiedSegmentationEvaluator  # noqa: E402

SPLIT_NAMES = ("anchor", "robust", "h0")


def load_model(cfg, checkpoint_path: str, device: str):
    package, name = cfg.model._target_.rsplit(".", maxsplit=1)
    import importlib

    model_class = getattr(importlib.import_module(package), name[:-6])
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    model = model_class.build(model_cfg, checkpoint_path, offset=int(cfg.get("spk_offset", -1)))
    return model.to(device).eval()


def evaluate_run(run_dir: str, role: str = "best_anchor", device: str = "cuda:0",
                 inject_h0: bool = True, compute_widths: bool = False) -> dict:
    import glob
    run_dir = os.path.abspath(run_dir)
    version_dir = os.path.join(run_dir, "lightning_logs", "version_0")
    if not os.path.isdir(version_dir):
        candidates = sorted(glob.glob(os.path.join(run_dir, "outputs", "**", "lightning_logs", "version_0"), recursive=True), key=os.path.getmtime)
        if candidates:
            version_dir = candidates[-1]
    config_path = os.path.join(version_dir, "config_final.yaml")
    ckpt_path = os.path.join(version_dir, "checkpoints", f"{role}.ckpt")
    if not os.path.isfile(ckpt_path):
        # Lightning embeds the score in the filename; find by prefix.
        ckpt_dir = os.path.join(version_dir, "checkpoints")
        if os.path.isdir(ckpt_dir):
            for name in os.listdir(ckpt_dir):
                if name.startswith(f"{role}-") or name == f"{role}.ckpt":
                    ckpt_path = os.path.join(ckpt_dir, name)
                    break
    assert os.path.isfile(ckpt_path), f"checkpoint not found for {role} in {run_dir} (searched {version_dir})"

    cfg = OmegaConf.load(config_path)
    # Wire the semantic-v3 H0 validation population when the run did not
    # already carry one, so the H0 guardrail is graded on real noise-only
    # samples instead of being silently absent.
    if not cfg.data.dataset.get("ground_truths_h0_val") and inject_h0:
        root = str(cfg.get("new_data_root", ""))
        h0_manifest = os.path.join(root, "val_h0.txt") if root else ""
        if h0_manifest and os.path.isfile(h0_manifest):
            cfg.data.dataset.has_h0_valid = True
            cfg.data.dataset.ground_truths_h0_val = [h0_manifest]
            print(f"[eval]   injected H0 validation: {h0_manifest}")
    print(f"[eval] {os.path.basename(run_dir)} role={role} ckpt={os.path.basename(ckpt_path)}", flush=True)
    model = load_model(cfg, ckpt_path, device)
    dataset = build_dataset(cfg)

    loaders = dataset.val_dataloader()
    if not isinstance(loaders, list):
        loaders = [loaders]
    assert len(loaders) <= len(SPLIT_NAMES) + 1, "unexpected extra validation loaders"

    evaluator = UnifiedSegmentationEvaluator(compute_widths=compute_widths)
    adapter = SegmentationEvaluationAdapter(evaluator=evaluator)
    with torch.no_grad():
        for split_index, loader in enumerate(loaders):
            split_name = SPLIT_NAMES[split_index] if split_index < len(SPLIT_NAMES) else f"split{split_index}"
            seen = 0
            for batch in loader:
                inputs = batch.network_input.to(device, non_blocking=True)
                outputs = model(inputs)
                adapter.update_from_batch(outputs, batch, extra_bucket_keys=[f"split={split_name}"])
                seen += int(batch.batch_size)
            print(f"[eval]   {split_name}: {seen} samples", flush=True)

    eval_dir = os.path.join(run_dir, "eval", role)
    os.makedirs(eval_dir, exist_ok=True)
    with open(os.path.join(eval_dir, "counts.json"), "w", encoding="utf-8") as handle:
        json.dump({"counts": state_to_json_safe(evaluator.state())}, handle, indent=2)
    metrics = evaluator.compute()
    metrics["provenance"] = {
        "run_dir": run_dir,
        "role": role,
        "checkpoint": ckpt_path,
        "config": config_path,
    }
    with open(os.path.join(eval_dir, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    write_efficiency(
        os.path.join(eval_dir, "efficiency.json"),
        collect_efficiency(model, input_size=(1, 1, 256, 256)),
    )
    overall = metrics["overall"]
    print(
        f"[eval]   f1={overall.get('f1')} f1@2bin={overall.get('f1@2bin')} "
        f"h0_far={(overall.get('h0_sample_far') if 'h0_sample_count' in overall else None)}"
    )
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--role", default="best_anchor")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-widths", action="store_true", help="skip width histogram for speed")
    parser.add_argument("--no-h0", action="store_true", help="do not inject val_h0.txt")
    args = parser.parse_args()
    for run_dir in args.run_dirs:
        evaluate_run(
            run_dir,
            role=args.role,
            device=args.device,
            inject_h0=not args.no_h0,
            compute_widths=not args.no_widths,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
