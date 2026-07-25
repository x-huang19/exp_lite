#!/usr/bin/env python3
"""Audit branch-specific scene/render and robust reproducibility semantics."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.module.fixed_scene_online_dataset import FixedSceneOnlineRenderDataset
from src.data.module.simulate_line_dataset import Dataset, DatasetOnlineGenerate, SimulateConfig


def _config(config_path: Path, data_root: Path) -> SimulateConfig:
    raw_config = OmegaConf.load(config_path)
    if "data" in raw_config and "simulation" in raw_config.get("data", {}):
        simulation = OmegaConf.to_container(raw_config.data.simulation.simulation, resolve=False)
        payload = OmegaConf.to_container(raw_config, resolve=False)
    else:
        simulation = OmegaConf.to_container(raw_config.get("simulation", raw_config), resolve=False)
        payload = {}
    scene = simulation.get("scene", {})
    render = simulation.get("render", {})
    jitter = render.get("jitter", {})
    noise = render.get("noise", {})
    variation = scene.get("variation_ranges_hz", {})
    cfg = SimulateConfig(
        seed=int(payload.get("seed", 20260724)),
        simulation=simulation,
        len_each_epoch=8,
        snr=-20,
        random_snr=False,
        num_lines_type=scene.get("num_lines_type", "L"),
        group=bool(scene.get("cluster", {}).get("enabled", True)),
        strong_weak=True,
        time_masking=bool(render.get("time_masking", {}).get("enabled", False)),
        freq_shift=bool(jitter.get("enabled", True)),
        jitter_prob=float(jitter.get("probability", 0.1)),
        jitter_range=float(jitter.get("range_hz", 2.0)),
        noise_type=str(noise.get("type", "white")),
        allow_noise_only=False,
        h0_ratio=0.0,
        target_h0_ratio=0.10,
        sample_rate=int(simulation.get("sample_rate", 2000)),
        frame_length_ms=int(simulation.get("frame_length_ms", 1000)),
        frame_shift_ms=int(simulation.get("frame_shift_ms", 1000)),
        n_frames=int(simulation.get("n_frames", 256)),
        n_freq=int(simulation.get("n_freq", 256)),
        track_variation_ranges={
            "constant": variation.get("constant", [0.0, 0.0]),
            "linear": variation.get("nonconstant", [2.0, 5.0]),
            "smooth_random_walk": variation.get("nonconstant", [2.0, 5.0]),
            "piecewise_linear": variation.get("nonconstant", [2.0, 5.0]),
            "low_rate_modulation": variation.get("nonconstant", [2.0, 5.0]),
        },
    )
    return cfg


def _sample(dataset, epoch: int):
    dataset.set_epoch(epoch)
    return dataset[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    args = parser.parse_args()
    config_path = Path(args.config).expanduser().resolve()
    root = Path(args.data_root).expanduser().resolve()
    base_cfg = _config(config_path, root)
    pipeline = [object()]

    dynamic_cfg = copy.deepcopy(base_cfg)
    dynamic_cfg.data_mode = "dynamic_online"
    dynamic = DatasetOnlineGenerate(dynamic_cfg, pipeline, dataset_role="train")
    dynamic_0 = _sample(dynamic, 0)
    dynamic_1 = _sample(dynamic, 1)
    dynamic_scene_changed = not np.array_equal(dynamic_0.metadata["latent_tracks"], dynamic_1.metadata["latent_tracks"])
    dynamic_render_changed = not np.array_equal(dynamic_0.network_input.numpy(), dynamic_1.network_input.numpy())

    fixed_cfg = copy.deepcopy(base_cfg)
    fixed = FixedSceneOnlineRenderDataset(fixed_cfg, pipeline, dataset_role="train")
    fixed_0 = _sample(fixed, 0)
    fixed_1 = _sample(fixed, 1)
    fixed_scene_changed = not np.array_equal(fixed_0.metadata["latent_tracks"], fixed_1.metadata["latent_tracks"])
    fixed_render_changed = not np.array_equal(fixed_0.network_input.numpy(), fixed_1.network_input.numpy())

    offline_manifest = root / "train_snr_-20.txt"
    offline = Dataset(["snr_-20"], [str(offline_manifest)], pipeline)
    offline_index = next(index for index, item in enumerate(offline.datalist) if item[2] is not True)
    offline_sample = offline[offline_index]
    with np.load(offline.datalist[offline_index][5]) as audit:
        paired_latent = np.asarray(audit["latent_tracks"])
    fixed.set_epoch(0)
    fixed_pair = fixed[offline_index]
    fixed_offline_latent_equal = np.array_equal(fixed_pair.metadata["latent_tracks"], paired_latent)
    fixed_offline_spec_equal = np.allclose(fixed_pair.network_input.numpy(), offline_sample.network_input.numpy(), atol=1e-5)

    robust_samples = []
    for mode in ("dynamic_online", "fixed_scene_online_render"):
        robust_cfg = copy.deepcopy(base_cfg)
        robust_cfg.data_mode = mode
        robust_cfg.robust_val_seed = 1729
        robust_cfg.random_snr = True
        robust_cfg.snr_range = [-28, -18]
        robust_samples.append(DatasetOnlineGenerate(robust_cfg, pipeline, dataset_role="robust")[0])
    robust_identical = all(np.array_equal(robust_samples[0].network_input.numpy(), sample.network_input.numpy()) for sample in robust_samples[1:])

    result = {
        "dynamic_online": {"scene_changed_epoch_0_to_1": dynamic_scene_changed, "render_changed_epoch_0_to_1": dynamic_render_changed},
        "fixed_scene_online_render": {"scene_changed_epoch_0_to_1": fixed_scene_changed, "render_changed_epoch_0_to_1": fixed_render_changed},
        "offline_preaugmented": {"scene_changed": False, "render_changed": False},
        "robust_across_branches": {"identical": robust_identical},
        "fixed_offline_latent_equal": fixed_offline_latent_equal,
        "fixed_offline_spec_equal": fixed_offline_spec_equal,
        "offline_pair_index": offline_index,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if not (dynamic_scene_changed and dynamic_render_changed and not fixed_scene_changed and fixed_render_changed and robust_identical and fixed_offline_latent_equal and fixed_offline_spec_equal):
        raise SystemExit("branch semantic audit failed")


if __name__ == "__main__":
    main()
