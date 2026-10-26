#!/usr/bin/env python
"""Register, audit, and optionally launch one formal-cohort training run.

Phase F1/F2 of 08-25-trajlg-formal-benchmark. The runner's own ``train``
phase only prints a generic command; this wrapper performs the full
resolve -> audit -> register sequence into a canonical run directory
(``<protocol>_<rung>_seed<seed>``, matching the P1 naming convention) and
translates the frozen protocol identity into the exact Hydra overrides the
P1 screening runs used:

- model seed -> ``cfg.seed`` (weights, init, online augmentation stream);
- ``data.dataset.seed=20260724`` (frozen semantic-v3 population identity);
- curriculum knobs (``new_snrs/new_epochs_per_snr/new_mixed_epochs``)
  derived from the protocol state machine so P4 = 5 fixed stages x 3 epochs
  + mixed x 12;
- single GPU per run, cwd=run dir so lightning_logs lands inside it.

Launch requires --execute; without it the wrapper stops after audit +
command print. An existing run directory with checkpoints is refused to
prevent accidental overwrite.
"""

import argparse
import json
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.experiments.run_artifacts import (  # noqa: E402
    audit_run_config,
    build_provenance,
    resolve_run_config,
)

MANIFEST = "/data/gpfs/panguanglin/cds/huangxian/freq_line_new_0724/dataset_manifest.json"


def build_overrides(config: dict, model_seed: int, num_workers: int) -> list:
    overrides = [
        f"seed={model_seed}",
        "data.dataset.seed=20260724",
        f"data.dataloader.num_workers={num_workers}",
        "gpus=1",
        f"trainer.max_epochs={config['total_epochs']}",
    ]
    fixed = [s for s in config["stage_boundaries"] if s["kind"] == "fixed"]
    mixed = [s for s in config["stage_boundaries"] if s["kind"] == "mixed"]
    if fixed:
        # The callback expects positive magnitudes; it negates internally.
        snrs = ",".join(str(abs(int(s["snrs"][0]))) for s in fixed)
        overrides.append(f"new_snrs=[{snrs}]")
        overrides.append(f"new_epochs_per_snr={fixed[0]['epochs']}")
    if mixed:
        overrides.append(f"new_mixed_epochs={mixed[0]['epochs']}")
    for ov in config.get("protocol_overrides", []):
        overrides.append(ov)
    if config["protocol"] == "V4_MAINLINE":
        overrides.extend(["data/simulation=line_sim_v4", "data.dataset.h0_ratio=0.20",
                          "data.dataset.target_h0_ratio=0.20"])
        if config["rung"].startswith("A2-S"):
            overrides.extend([
                "+model.pglg.trajectory_correlation.null_enabled=true",
                "+model.pglg.trajectory_correlation.structure_channels=28",
                "model.pglg.trajectory_correlation.temporal_lags=[-8,-4,-2,-1,1,2,4,8]",
                "+model.pglg.corr_supervision.enable=true",
                "+model.loss.corr.weight=" + ("0.0" if config["rung"] == "A2-S-no-corr" else "0.1"),
            ])
    family = config.get("family")
    if family == "trajlg":
        overrides.append(f"model.pglg.experiment_variant={config['experiment_variant']}")
    elif family == "bi_eg_pglg_lite":
        overrides.append("model=bi_eg_pglg_lite")
    elif family == "freq_line_v3":
        overrides.append("model=FreqLineNetV3")
        overrides.append("find_unused_parameters=true")
    elif family == "cau":
        if config["protocol"] != "V4_MAINLINE":
            raise ValueError("CAU is registered only for the authorized v4 comparison")
        overrides.extend(["model=CAUNet", "~model.pglg"])
    else:
        raise ValueError(f"no launch mapping for family {family!r} yet")
    return overrides


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rung", required=True, choices=["B0", "FREQ", "CAU", "A1", "A2-S", "A2-S-no-corr", "A2", "A3", "A3LP", "A4", "A5a", "A5b"])
    parser.add_argument("--model-seed", type=int, required=True)
    parser.add_argument("--protocol", default="P4")
    parser.add_argument("--run-root", default=os.path.join(REPO_ROOT, "runs", "trajlg"))
    parser.add_argument("--manifest", default=MANIFEST)
    parser.add_argument("--config-name", default="train_bi_eg_traj_lg")
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES for --execute")
    parser.add_argument("--execute", action="store_true", help="launch training after audit passes")
    parser.add_argument("--resume", action="store_true", help="resume from existing last.ckpt in run dir")
    args = parser.parse_args()

    config = resolve_run_config(args.rung, args.protocol, args.model_seed)  # validates seeds/epochs
    run_name = f"{args.protocol}_{args.rung}_seed{args.model_seed}"
    run_dir = os.path.join(args.run_root, run_name)

    resume_ckpt = None
    if args.resume:
        import glob
        ckpts = sorted(glob.glob(os.path.join(run_dir, "**", "last.ckpt"), recursive=True), key=os.path.getmtime)
        if not ckpts:
            print(f"ERROR: No last.ckpt found in {run_dir} to resume", file=sys.stderr)
            return 2
        resume_ckpt = os.path.abspath(ckpts[-1])
        print(f"# Found resume checkpoint: {resume_ckpt}")
    else:
        ckpt_dir = os.path.join(run_dir, "lightning_logs", "version_0", "checkpoints")
        if os.path.isdir(ckpt_dir) and os.listdir(ckpt_dir):
            print(f"REFUSING: {run_dir} already holds checkpoints; pass --resume to continue", file=sys.stderr)
            return 3
    os.makedirs(run_dir, exist_ok=True)

    if args.protocol == "V4_MAINLINE":
        # Physical-label/isolation checks are performed once by the v4 runner.
        # Never compare the v4 manifest hash to the semantic-v3 population.
        audit_run_config(config, run_dir=run_dir, manifest_path=None)
        config["manifest"] = os.path.abspath(args.manifest)
    else:
        audit_run_config(config, run_dir=run_dir, manifest_path=args.manifest)

    with open(os.path.join(run_dir, "run_config.json"), "w", encoding="utf-8") as handle:
        json.dump({**config, "provenance": build_provenance(REPO_ROOT)}, handle, indent=2)

    overrides = build_overrides(config, args.model_seed, args.num_workers)
    if resume_ckpt:
        overrides.append(f"checkpoint={resume_ckpt}")
        overrides.append("resume=true")

    command = (
        f"CUDA_VISIBLE_DEVICES={args.gpu} {sys.executable} "
        f"{os.path.join(REPO_ROOT, 'train.py')} --config-name {args.config_name} "
        + " ".join(overrides)
    )
    print("# run dir:", run_dir)
    print(command)
    if not args.execute:
        print("# dry-run: pass --execute to launch from inside the run directory")
        return 0

    log_mode = "a" if args.resume else "w"
    with open(os.path.join(run_dir, "launch.log"), log_mode, encoding="utf-8") as log:
        if args.resume:
            log.write(f"\n\n# --- RESUMING FROM {resume_ckpt} ---\n")
            log.flush()
        proc = subprocess.run(command, shell=True, cwd=run_dir, stdout=log, stderr=subprocess.STDOUT)
    print(f"# exit code: {proc.returncode}; log: {os.path.join(run_dir, 'launch.log')}")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
