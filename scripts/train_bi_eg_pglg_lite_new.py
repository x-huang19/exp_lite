#!/usr/bin/env python3
"""Train the new Bi-EG-PGLG-Lite model on one named data branch."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.build import build_dataset, build_task, build_trainer
from src.train import fit_and_save


def _set_validation(cfg: DictConfig, root: Path, snrs) -> None:
    cfg.data.dataset.name_val = [f"snr_-{snr}_val" for snr in snrs]
    cfg.data.dataset.ground_truths_val = [
        str(root / f"val_snr_-{snr}.txt") for snr in snrs
    ]
    cfg.data.dataset.has_valid = True
    h0_manifest = root / "val_h0.txt"
    cfg.data.dataset.ground_truths_h0_val = [str(h0_manifest)] if h0_manifest.is_file() else []
    cfg.data.dataset.has_h0_valid = bool(cfg.data.dataset.ground_truths_h0_val)


def _set_initial_branch(cfg: DictConfig, root: Path, branch: str, snrs) -> None:
    aliases = {
        "online_ger": "dynamic_online",
        "online": "fixed_scene_online_render",
        "offline": "offline_preaugmented",
    }
    canonical = aliases.get(branch, branch)
    if canonical not in ("dynamic_online", "fixed_scene_online_render", "offline_preaugmented"):
        raise ValueError(f"unsupported branch {branch!r}")
    cfg.train_type = branch
    cfg.project_name = f"{cfg.project_name}-{branch}"
    # Keep the simulator stream tied to the run seed rather than the dataclass
    # default, so online and robust validation are reproducible per run.
    cfg.data.dataset.seed = int(cfg.seed)
    _set_validation(cfg, root, snrs)
    cfg.data.dataset.data_mode = canonical
    if canonical == "dynamic_online":
        cfg.data.dataset.Online = True
        cfg.data.dataset.Generate = True
        cfg.data.dataset.RandomLenth = False
        cfg.data.dataset.snr = -int(snrs[0])
        cfg.data.dataset.random_snr = False
        cfg.data.dataset.allow_noise_only = True
        cfg.data.dataset.h0_ratio = 0.10
        cfg.data.dataset.target_h0_ratio = 0.10
    elif canonical == "fixed_scene_online_render":
        cfg.data.dataset.Online = True
        cfg.data.dataset.Generate = True
        cfg.data.dataset.RandomLenth = False
        cfg.data.dataset.snr = -int(snrs[0])
        cfg.data.dataset.random_snr = False
        cfg.data.dataset.allow_noise_only = True
        cfg.data.dataset.h0_ratio = 0.10
        cfg.data.dataset.target_h0_ratio = 0.10
    elif canonical == "offline_preaugmented":
        cfg.data.dataset.Online = False
        cfg.data.dataset.Generate = False
        cfg.data.dataset.RandomLenth = False
        cfg.data.dataset.name = [f"snr_-{snrs[0]}"]
        cfg.data.dataset.ground_truths = [str(root / f"train_snr_-{snrs[0]}.txt")]
        cfg.data.dataset.allow_noise_only = False
        cfg.data.dataset.h0_ratio = 0.0
        cfg.data.dataset.target_h0_ratio = 0.10


def _audit_shapes(dataset) -> None:
    sample = dataset.dataset[0]
    spec = np.asarray(sample.network_input.detach().cpu())
    if spec.ndim != 3 or tuple(spec.shape[-2:]) != (256, 256):
        raise RuntimeError(f"sample shape must be [1,T,F]=[1,256,256], got {tuple(spec.shape)}")
    batch = next(iter(dataset.train_dataloader()))
    shape = tuple(batch.network_input.shape)
    if len(shape) != 4 or shape[1:] != (1, 256, 256):
        raise RuntimeError(f"forward batch must be [B,1,T,F], got {shape}")
    print(f"shape audit: raw_simulator=[T,F]=(256,256) sample={tuple(spec.shape)} forward_batch={shape}", flush=True)


@hydra.main(config_path="../config", config_name="train_bi_eg_pglg_lite_new", version_base=None)
def main(cfg: DictConfig) -> None:
    branch = str(cfg.train_type)
    root = Path(str(cfg.new_data_root)).expanduser()
    snrs = [int(value) for value in cfg.get("new_snrs", [20, 22, 24, 26, 28])]
    if not (root / "dataset_manifest.json").is_file():
        raise FileNotFoundError(f"dataset manifest missing: {root / 'dataset_manifest.json'}")
    _set_initial_branch(cfg, root, branch, snrs)
    cfg.trainer.max_epochs = int(cfg.new_epochs_per_snr) * len(snrs) + int(cfg.new_mixed_epochs)
    cfg.save_best_manifest = True
    cfg.best_manifest_path = str(root / "runs" / branch / "best_checkpoint.json")
    print(OmegaConf.to_yaml(cfg), flush=True)
    dataset = build_dataset(cfg)
    _audit_shapes(dataset)
    task = build_task(cfg)
    trainer = build_trainer(cfg)
    fit_and_save(trainer, task, dataset, cfg)
    print(f"branch complete: {branch}", flush=True)


if __name__ == "__main__":
    main()
