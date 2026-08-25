#!/usr/bin/env python
"""Unified TrajLG experiment runner: resolve -> audit -> train -> evaluate -> summarize.

Phases (parent design contract):
- resolve   print/emit the single-source run configuration (no side effects)
- audit     validate seeds, protocol totals, rung identity, manifest hash;
            writes <run_dir>/audit.json and refuses to pass on any problem
- train     build the training command for the resolved config; printing it
            is the default, launching requires --execute (never in tests)
- evaluate  merge saved raw-count files and derive final metrics; or, given
            --dataloader-programmatic use, call evaluate_dataloader()
- summarize assemble the run report from counts + metrics + provenance

Datasets, callbacks, the evaluator, artifact writing, and Trainer lifecycle
are shared here; model families differ only through construction/output
adapters. Raw additive counts are always persisted first so a derived-metric
bug never forces a retrain.
"""

import argparse
import glob
import json
import os
import sys
from typing import Any, Dict, Iterable, List, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.experiments.run_artifacts import (  # noqa: E402
    EXPECTED_MANIFEST_PREFIX,
    AuditError,
    audit_run_config,
    build_provenance,
    create_run_dir,
    resolve_run_config,
    write_json_atomic,
)
from src.metrics.unified_evaluator import UnifiedSegmentationEvaluator  # noqa: E402


# --------------------------------------------------------------------- phases


def phase_resolve(args) -> Dict[str, Any]:
    config = resolve_run_config(args.rung, args.protocol, args.model_seed)
    print(json.dumps(config, indent=2, sort_keys=True))
    return config


def phase_audit(args, run_dir: Optional[str] = None) -> Dict[str, Any]:
    try:
        config = resolve_run_config(args.rung, args.protocol, args.model_seed)
    except ValueError as error:
        # Every audit failure must leave a written record, including seed
        # problems caught during resolution.
        if run_dir is None:
            run_dir = create_run_dir(args.run_root, args.rung, args.protocol, args.model_seed)
        report = {"ok": False, "problems": [str(error)], "manifest_hash_prefix": None,
                  "run_config": {"rung": args.rung, "protocol": args.protocol,
                                 "model_seed": args.model_seed}}
        write_json_atomic(os.path.join(run_dir, "audit.json"), report)
        raise AuditError(str(error)) from error
    if run_dir is None:
        run_dir = create_run_dir(args.run_root, args.rung, args.protocol, args.model_seed)
    report = audit_run_config(
        config,
        run_dir=run_dir,
        manifest_path=args.manifest,
        # Fall back to the frozen constant; --manifest-prefix overrides for tests.
        expected_manifest_prefix=args.manifest_prefix or EXPECTED_MANIFEST_PREFIX,
    )
    write_json_atomic(
        os.path.join(run_dir, "run_config.json"),
        {**config, "provenance": build_provenance(REPO_ROOT)},
    )
    print(f"audit ok -> {os.path.join(run_dir, 'audit.json')}")
    return report


def phase_train(args) -> int:
    """Print the exact training command. Only --execute runs it."""
    config = resolve_run_config(args.rung, args.protocol, args.model_seed)
    overrides = [
        f"model_seed={config['model_seed']}",
        f"data_seed={config['data_seed']}",
        f"trainer.max_epochs={config['total_epochs']}",
        f"run_id={args.rung}_{args.protocol}_seed{args.model_seed}",
    ]
    if config["family"] == "trajlg":
        overrides.append(f"model.pglg.experiment_variant={config['experiment_variant']}")
    command = "python train.py --config-name " + args.config_name + " " + " ".join(overrides)
    if getattr(args, "dry_audit_first", True):
        print("# run phase_audit before this command; see audit.json")
    print(command)
    if getattr(args, "execute", False):
        raise SystemExit(
            "refusing to auto-launch training from the runner in this program stage; "
            "copy the printed command into your launch wrapper after audit passes"
        )
    return 0


def _load_count_files(paths: Iterable[str]) -> List[Dict[str, Any]]:
    states = []
    for path in sorted(paths):
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        states.append(payload["counts"])
    if not states:
        raise FileNotFoundError("no count files found to merge")
    return states


def phase_evaluate(args) -> Dict[str, Any]:
    paths = []
    for pattern in args.counts:
        paths.extend(glob.glob(pattern))
    merged = UnifiedSegmentationEvaluator.merge(_load_count_files(paths))
    evaluator = UnifiedSegmentationEvaluator()
    evaluator.load_state(merged)
    metrics = evaluator.compute()
    provenance: Dict[str, Any] = {"count_files": sorted(map(os.path.abspath, paths))}
    if getattr(args, "checkpoint", None):
        provenance["checkpoint_path"] = os.path.abspath(args.checkpoint)
    write_json_atomic(args.output, {**metrics, "provenance": provenance})
    print(f"metrics -> {args.output}")
    return metrics


def phase_summarize(args) -> Dict[str, Any]:
    with open(args.metrics, "r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    summary = {
        "rung": args.rung,
        "protocol": args.protocol,
        "model_seed": args.model_seed,
        "metric_version": metrics.get("metric_version"),
        "threshold": metrics.get("threshold"),
        "primary": metrics.get("overall"),
        "checkpoint_path": (metrics.get("provenance") or {}).get("checkpoint_path"),
        "buckets": {k: v for k, v in metrics.items() if k not in ("overall", "metric_version", "threshold", "provenance")},
        "reference_section": {
            "note": "historical scores live ONLY here, never beside protocol results",
            "entries": [],
        },
    }
    write_json_atomic(args.output, summary)
    print(f"summary -> {args.output}")
    return summary


# ----------------------------------------------------------------------- main


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="phase", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--rung", required=True, choices=["B0", "A1", "A2", "A3", "A4", "A5a", "A5b"])
    common.add_argument("--protocol", required=True, choices=["P1", "P2", "P4"])

    p_resolve = sub.add_parser("resolve", parents=[common])
    p_resolve.add_argument("--model-seed", type=int, required=True)

    p_audit = sub.add_parser("audit", parents=[common])
    p_audit.add_argument("--model-seed", type=int, required=True)
    p_audit.add_argument("--run-root", default=os.path.join(REPO_ROOT, "runs", "trajlg"))
    p_audit.add_argument("--manifest", default=None, help="dataset manifest json path")
    p_audit.add_argument("--manifest-prefix", default=None, help="override expected sha256 prefix")

    p_train = sub.add_parser("train", parents=[common])
    p_train.add_argument("--model-seed", type=int, required=True)
    p_train.add_argument("--config-name", default="train_bi_eg_traj_lg")
    p_train.add_argument("--execute", action="store_true")

    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("--counts", nargs="+", required=True, help="glob(s) of count json files")
    p_eval.add_argument("--output", required=True)
    p_eval.add_argument("--checkpoint", default=None, help="checkpoint path for provenance")

    p_sum = sub.add_parser("summarize")
    p_sum.add_argument("--metrics", required=True)
    p_sum.add_argument("--output", required=True)
    p_sum.add_argument("--rung", required=True)
    p_sum.add_argument("--protocol", required=True)
    p_sum.add_argument("--model-seed", type=int, required=True)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.phase == "resolve":
            phase_resolve(args)
        elif args.phase == "audit":
            try:
                phase_audit(args)
            except AuditError as error:
                print(f"AUDIT FAILED: {error}", file=sys.stderr)
                return 2
        elif args.phase == "train":
            return phase_train(args)
        elif args.phase == "evaluate":
            phase_evaluate(args)
        elif args.phase == "summarize":
            phase_summarize(args)
    except (KeyError, ValueError, FileNotFoundError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
