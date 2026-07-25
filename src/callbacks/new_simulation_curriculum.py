"""Curriculum callback for the pre-generated v2 simulation pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import Callback


class NewSimulationCurriculumCallback(Callback):
    """Switch the data module at fixed-SNR epoch boundaries without rebuilding the model."""

    def __init__(self):
        super().__init__()
        self._active_stage = None

    @staticmethod
    def _root_cfg(trainer):
        hparams = getattr(getattr(trainer, "lightning_module", None), "hparams", None)
        if hparams is None:
            return None
        try:
            return OmegaConf.create(dict(hparams))
        except (TypeError, ValueError):
            return hparams

    @staticmethod
    def _stage(cfg, epoch: int):
        snrs = [int(value) for value in cfg.get("new_snrs", [20, 22, 24, 26, 28])]
        epochs = int(cfg.get("new_epochs_per_snr", 10))
        mixed = int(cfg.get("new_mixed_epochs", 10))
        if epoch < epochs * len(snrs):
            index = min(epoch // epochs, len(snrs) - 1)
            return index, snrs[index], False
        return len(snrs), snrs[0], True

    @staticmethod
    def _stratified_subset(items, total_count, h0_ratio, seed):
        total_count = min(int(total_count), len(items))
        h0 = [item for item in items if item[2] is True]
        h1 = [item for item in items if item[2] is not True]
        target_h0 = min(len(h0), int(round(total_count * float(h0_ratio))))
        target_h1 = min(len(h1), total_count - target_h0)
        rng = np.random.default_rng(int(seed))
        choose = lambda values, count: [values[index] for index in rng.choice(len(values), count, replace=False)] if count else []
        selected = choose(h0, target_h0) + choose(h1, target_h1)
        rng.shuffle(selected)
        return selected

    @staticmethod
    def _sync_dataset_epoch(trainer, epoch: int):
        datamodule = getattr(trainer, "datamodule", None)
        if datamodule is None:
            return
        for name in ("dataset", "robust_set"):
            dataset = getattr(datamodule, name, None)
            if dataset is not None and hasattr(dataset, "set_epoch"):
                dataset.set_epoch(epoch)
        if getattr(trainer, "is_global_zero", True):
            train_dataset = getattr(datamodule, "dataset", None)
            robust_dataset = getattr(datamodule, "robust_set", None)
            print(
                "dataset epoch sync: "
                f"epoch={epoch} "
                f"train_mode={getattr(getattr(datamodule, 'cfg', None), 'data_mode', 'offline_preaugmented')} "
                f"train_dataset_epoch={getattr(train_dataset, 'current_epoch', 'n/a')} "
                f"robust_dataset_epoch={getattr(robust_dataset, 'current_epoch', 'n/a')}"
            )

    def _apply(self, trainer, epoch: int):
        self._sync_dataset_epoch(trainer, epoch)
        cfg = self._root_cfg(trainer)
        datamodule = getattr(trainer, "datamodule", None)
        if cfg is None or datamodule is None or "new_data_root" not in cfg:
            return
        index, snr, mixed = self._stage(cfg, epoch)
        if index == self._active_stage:
            return
        self._active_stage = index
        dataset_cfg = datamodule.cfg
        root = Path(str(cfg.new_data_root))
        branch = str(cfg.get("train_type", "online_ger"))
        if branch in ("online_ger", "dynamic_online"):
            dataset_cfg.Online = True
            dataset_cfg.Generate = True
            dataset_cfg.data_mode = "dynamic_online"
            dataset_cfg.random_snr = bool(mixed)
            dataset_cfg.snr = -int(snr)
            dataset_cfg.snr_range = [-28, -19]
        elif branch in ("online", "fixed_scene_online_render"):
            dataset_cfg.Online = True
            dataset_cfg.Generate = True
            dataset_cfg.data_mode = "fixed_scene_online_render"
            dataset_cfg.random_snr = bool(mixed)
            dataset_cfg.snr = -int(snr)
            dataset_cfg.snr_range = [-28, -19]
        else:
            dataset_cfg.Online = False
            dataset_cfg.Generate = False
            dataset_cfg.random_snr = False
            selected = [abs(int(value)) for value in cfg.get("new_snrs", [20, 22, 24, 26, 28])] if mixed else [abs(int(snr))]
            dataset_cfg.name = [f"snr_-{value}" for value in selected]
            dataset_cfg.ground_truths = [str(root / f"train_snr_-{value}.txt") for value in selected]
            # Lightning 2.x no longer exposes reset_train_dataloader().  Keep
            # the existing DataLoader object and replace the contents of its
            # dataset in place so the next epoch sees the new manifests.
            from src.data.module.simulate_line_dataset import Dataset
            if mixed and len(selected) > 1:
                # Keep the sampler length equal to the configured epoch size
                # (5400) even though the mixed population has five sources.
                per_source = max(1, int(getattr(dataset_cfg, "len_each_epoch", 5400)) // len(selected))
                refreshed_items = []
                for value in selected:
                    source = Dataset(
                        [f"snr_-{value}"],
                        [str(root / f"train_snr_-{value}.txt")],
                        datamodule.pipeline,
                        [],
                    )
                    refreshed_items.extend(self._stratified_subset(
                        source.datalist, per_source,
                        float(getattr(dataset_cfg, "target_h0_ratio", 0.10)),
                        int(getattr(dataset_cfg, "seed", 7777)) + int(value),
                    ))
                refreshed = source
                refreshed.datalist = refreshed_items
                refreshed.normal_sample_count = sum(item[2] is not True for item in refreshed_items)
                refreshed.h0_sample_count = sum(item[2] is True for item in refreshed_items)
            else:
                refreshed = Dataset(
                    dataset_cfg.name,
                    dataset_cfg.ground_truths,
                    datamodule.pipeline,
                    [],
                )
            if datamodule.dataset is not None:
                datamodule.dataset.datalist = refreshed.datalist
                datamodule.dataset.normal_sample_count = refreshed.normal_sample_count
                datamodule.dataset.h0_sample_count = refreshed.h0_sample_count
        if getattr(trainer, "is_global_zero", True):
            active_dataset = getattr(datamodule, "dataset", None)
            actual_h0 = int(getattr(active_dataset, "h0_sample_count", 0)) if active_dataset is not None else 0
            actual_total = len(active_dataset) if active_dataset is not None else 0
            print(
                "New simulation curriculum: "
                f"epoch={epoch} branch={branch} stage={'mixed' if mixed else f'snr_-{snr}'} "
                f"online={dataset_cfg.Online} train_size={getattr(dataset_cfg, 'len_each_epoch', 'manifest')} "
                f"actual_h0={actual_h0}/{actual_total} "
                f"actual_h0_ratio={(actual_h0 / actual_total) if actual_total else 0.0:.6f}"
            )

    def on_train_epoch_start(self, trainer, pl_module):
        self._apply(trainer, int(trainer.current_epoch))
