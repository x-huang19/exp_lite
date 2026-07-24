"""Continuous six-stage curriculum for FreqLineNetV3.

The callback deliberately owns only stage state.  It never recreates the
Lightning trainer, optimizer, or scheduler, so global epoch/step accounting
and checkpoint state remain continuous across fixed-SNR and mixed stages.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import Callback


class FreqLineCurriculumCallback(Callback):
    """Apply the requested fixed-SNR -> mixed-SNR schedule at epoch boundaries."""

    def __init__(self):
        super().__init__()
        self._active_stage: Optional[int] = None
        self._stage_start_metrics: Dict[str, float] = {}
        self._stage_epochs: List[Dict[str, Any]] = []
        self._stage_best_f1 = float("-inf")
        self._stage_best_robust = float("-inf")
        self._stage_best_combined = float("-inf")
        self._stage_best_paths: Dict[str, str] = {}
        self._stage_best_sample_rows: Dict[str, List[Dict[str, Any]]] = {}
        self._mixed_controls_applied = False

    @staticmethod
    def _dataset_cfg(trainer) -> Optional[DictConfig]:
        datamodule = getattr(trainer, "datamodule", None)
        return getattr(datamodule, "cfg", None)

    @staticmethod
    def _root_cfg(trainer) -> Optional[DictConfig]:
        module = getattr(trainer, "lightning_module", None)
        hparams = getattr(module, "hparams", None)
        if hparams is None:
            return None
        try:
            return OmegaConf.create(dict(hparams))
        except Exception:
            return hparams

    @staticmethod
    def _curriculum_cfg(cfg: DictConfig) -> DictConfig:
        value = cfg.get("curriculum", None)
        if value is None:
            return OmegaConf.create({})
        return value

    @classmethod
    def _plan(cls, cfg: DictConfig) -> List[Dict[str, Any]]:
        curriculum = cls._curriculum_cfg(cfg)
        snrs = [int(item) for item in curriculum.get("snrs", [20, 22, 24, 26, 28])]
        epochs_per_snr = int(curriculum.get("epochs_per_snr", 10))
        mixed_epochs = int(curriculum.get("mixed_epochs", 10))
        fixed_type = str(curriculum.get("fixed_num_lines_type", "L"))
        mixed_type = str(curriculum.get("mixed_num_lines_type", "L"))
        mixed_random = bool(curriculum.get("mixed_random_snr", True))
        fixed_intermittency = float(curriculum.get("fixed_intermittency_on_prob", 0.8))
        fixed_jitter = float(curriculum.get("fixed_jitter_prob", 0.1))
        mixed_intermittency = float(curriculum.get("mixed_intermittency_on_prob", 0.7))
        mixed_jitter = float(curriculum.get("mixed_jitter_prob", 0.2))

        plan: List[Dict[str, Any]] = []
        start = 0
        for snr in snrs:
            plan.append({
                "index": len(plan),
                "start": start,
                "end": start + epochs_per_snr,
                "name": f"snr_-{snr}",
                "snr": -snr,
                "random_snr": False,
                "num_lines_type": fixed_type,
                "intermittency_on_prob": fixed_intermittency,
                "jitter_prob": fixed_jitter,
            })
            start += epochs_per_snr
        if mixed_epochs > 0:
            plan.append({
                "index": len(plan),
                "start": start,
                "end": start + mixed_epochs,
                "name": "mixed",
                "snr": -snrs[0] if snrs else -20,
                "random_snr": mixed_random,
                "num_lines_type": mixed_type,
                "intermittency_on_prob": mixed_intermittency,
                "jitter_prob": mixed_jitter,
            })
        return plan

    @classmethod
    def total_epochs(cls, cfg: DictConfig) -> int:
        plan = cls._plan(cfg)
        return int(plan[-1]["end"]) if plan else 0

    @classmethod
    def stage_for_epoch(cls, cfg: DictConfig, epoch: int) -> Dict[str, Any]:
        plan = cls._plan(cfg)
        if not plan:
            raise ValueError("FreqLine curriculum is empty")
        for stage in plan:
            if stage["start"] <= epoch < stage["end"]:
                return stage
        return plan[-1]

    def _state_path(self, cfg: DictConfig, trainer) -> Path:
        configured = cfg.get("curriculum_state_path", None)
        if configured:
            path = Path(str(configured)).expanduser()
        else:
            logger = getattr(trainer, "logger", None)
            log_dir = getattr(logger, "log_dir", None)
            path = Path(log_dir or os.getcwd()) / "curriculum_state.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def _metrics(trainer) -> Dict[str, float]:
        output: Dict[str, float] = {}
        for key, value in getattr(trainer, "callback_metrics", {}).items():
            try:
                output[str(key)] = float(value.detach().cpu())
            except Exception:
                try:
                    output[str(key)] = float(value)
                except Exception:
                    continue
        return output

    @staticmethod
    def _set_optimizer_lr(trainer, lr: float) -> None:
        optimizers = getattr(trainer, "optimizers", []) or []
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                group["lr"] = float(lr)
        scheduler_configs = getattr(trainer, "lr_scheduler_configs", None)
        if scheduler_configs is None:
            scheduler_configs = getattr(trainer, "lr_schedulers", []) or []
        for scheduler in scheduler_configs:
            scheduler_obj = getattr(scheduler, "scheduler", None)
            if scheduler_obj is None:
                scheduler_obj = scheduler.get("scheduler") if isinstance(scheduler, dict) else scheduler
            if scheduler_obj is not None and hasattr(scheduler_obj, "base_lrs"):
                scheduler_obj.base_lrs = [float(lr) for _ in scheduler_obj.base_lrs]

    @staticmethod
    def _set_requires_grad(module, requires_grad: bool) -> None:
        if module is None:
            return
        if hasattr(module, "requires_grad") and not hasattr(module, "parameters"):
            module.requires_grad = bool(requires_grad)
            return
        for parameter in module.parameters():
            parameter.requires_grad = bool(requires_grad)

    def _apply_mixed_controls(self, trainer, cfg: DictConfig) -> None:
        if self._mixed_controls_applied:
            return
        curriculum = self._curriculum_cfg(cfg)
        mixed_lr = float(curriculum.get("mixed_lr", 1.0e-5))
        mixed_lr_mode = str(curriculum.get("mixed_lr_mode", "override"))
        if mixed_lr_mode not in ("override", "legacy"):
            raise ValueError(
                "curriculum.mixed_lr_mode must be 'override' or 'legacy', "
                f"got {mixed_lr_mode!r}"
            )
        if mixed_lr_mode != "legacy":
            self._set_optimizer_lr(trainer, mixed_lr)
            # The stage transition mutates the live optimizer, not just the
            # Hydra config.  Verify every parameter group so a multi-group
            # optimizer cannot silently keep the fixed-stage LR.
            for optimizer in getattr(trainer, "optimizers", []) or []:
                for group_index, group in enumerate(optimizer.param_groups):
                    actual_lr = float(group.get("lr", 0.0))
                    if abs(actual_lr - mixed_lr) > max(1.0e-12, abs(mixed_lr) * 1.0e-6):
                        raise RuntimeError(
                            "FreqLine mixed-stage optimizer LR mismatch: "
                            f"group={group_index} actual={actual_lr} expected={mixed_lr}"
                        )
        else:
            optimizers = getattr(trainer, "optimizers", []) or []
            if optimizers and optimizers[0].param_groups:
                mixed_lr = float(optimizers[0].param_groups[0]["lr"])
        model = getattr(getattr(trainer, "lightning_module", None), "model", None)
        mixed_ls_weight = float(curriculum.get("mixed_ls_loss_weight", 0.03))
        if model is not None:
            if hasattr(model, "set_local_structure_weight"):
                model.set_local_structure_weight(mixed_ls_weight)
            else:
                if hasattr(model, "local_structure_weight"):
                    model.local_structure_weight = mixed_ls_weight
                if hasattr(model, "ls_loss_weight"):
                    model.ls_loss_weight = mixed_ls_weight

        if model is not None and bool(curriculum.get("freeze_clgi_gamma", True)):
            network = getattr(model, "network", None)
            for block in getattr(network, "interactions", []):
                self._set_requires_grad(getattr(block, "gamma_l2g", None), False)
                self._set_requires_grad(getattr(block, "gamma_g2l", None), False)

        # ``freeze_stage1`` is explicit and configurable: only the first
        # local/global/interaction stage is frozen during robust fine-tuning.
        if model is not None and bool(curriculum.get("freeze_stage1", True)):
            network = getattr(model, "network", None)
            for name in ("local_stages", "global_stages", "interactions"):
                modules = getattr(network, name, None)
                if modules is not None and len(modules) > 0:
                    self._set_requires_grad(modules[0], False)
        if getattr(trainer, "is_global_zero", True):
            print(
                "FreqLine mixed controls: "
                f"lr={mixed_lr} lr_mode={mixed_lr_mode} "
                f"active_local_structure_weight={getattr(model, 'local_structure_weight', None)} "
                f"legacy_ls_loss_weight={getattr(model, 'ls_loss_weight', None)} "
                f"freeze_stage1={bool(curriculum.get('freeze_stage1', True))} "
                f"freeze_clgi_gamma={bool(curriculum.get('freeze_clgi_gamma', True))}"
            )
        self._mixed_controls_applied = True

    @staticmethod
    def _offline_stage_cfg(root_cfg: DictConfig, dataset_cfg: DictConfig, stage: Dict[str, Any]) -> None:
        train_dir = str(root_cfg.get("curriculum_train_dir", "/workplace/exp_lite/data/simulate_offline"))
        snrs = [int(item) for item in root_cfg.get("curriculum", {}).get("snrs", [20, 22, 24, 26, 28])]
        if stage["name"] == "mixed":
            dataset_cfg.name = [f"snr_-{snr}" for snr in snrs]
            dataset_cfg.ground_truths = [
                os.path.join(train_dir, f"gt_-{snr}.txt") for snr in snrs
            ]
        else:
            snr = abs(int(stage["snr"]))
            dataset_cfg.name = [f"snr_-{snr}"]
            dataset_cfg.ground_truths = [os.path.join(train_dir, f"gt_-{snr}.txt")]
        dataset_cfg.Online = False
        dataset_cfg.Generate = False

    def _apply_stage(self, trainer, stage: Dict[str, Any]) -> None:
        root_cfg = self._root_cfg(trainer)
        dataset_cfg = self._dataset_cfg(trainer)
        if root_cfg is None or dataset_cfg is None:
            return
        dataset_cfg.num_lines_type = stage["num_lines_type"]
        dataset_cfg.snr = int(stage["snr"])
        dataset_cfg.random_snr = bool(stage["random_snr"])
        dataset_cfg.intermittency_on_prob = float(stage["intermittency_on_prob"])
        dataset_cfg.jitter_prob = float(stage["jitter_prob"])
        if str(root_cfg.get("train_type", "")) == "offline":
            h0_dir = str(root_cfg.get("curriculum_h0_dir", ""))
            h0_template = str(root_cfg.get("curriculum_h0_manifest_template", "h0_gt_-{snr}.txt"))
            h0_enabled = bool(root_cfg.get("offline_h0_enabled", True))
            if h0_enabled and h0_dir:
                snrs = [int(item) for item in self._curriculum_cfg(root_cfg).get("snrs", [20, 22, 24, 26, 28])]
                selected = snrs if stage["name"] == "mixed" else [abs(int(stage["snr"]))]
                dataset_cfg.offline_h0_enabled = True
                dataset_cfg.offline_h0_ratio = float(root_cfg.get("offline_h0_ratio", 0.10))
                dataset_cfg.offline_h0_ground_truths = [
                    str(Path(h0_dir) / h0_template.format(snr=snr)) for snr in selected
                ]
            else:
                dataset_cfg.offline_h0_enabled = False
                dataset_cfg.offline_h0_ground_truths = []
            self._offline_stage_cfg(root_cfg, dataset_cfg, stage)
            datamodule = getattr(trainer, "datamodule", None)
            if datamodule is not None:
                datamodule.setup("fit")
                trainer.reset_train_dataloader(getattr(trainer, "lightning_module", None))
        if stage["name"] == "mixed":
            self._apply_mixed_controls(trainer, root_cfg)

        if getattr(trainer, "is_global_zero", True):
            print(
                "FreqLine curriculum: "
                f"global_epoch={int(trainer.current_epoch) + int(self._curriculum_cfg(root_cfg).get('start_global_epoch', 0))} "
                f"stage=[{stage['start']},{stage['end']}) "
                f"name={stage['name']} snr={stage['snr']} "
                f"num_lines_type={stage['num_lines_type']} "
                f"random_snr={stage['random_snr']}"
            )

    def _write_state(self, trainer, cfg: DictConfig, stage: Dict[str, Any]) -> None:
        if not getattr(trainer, "is_global_zero", True):
            return
        epoch_offset = int(self._curriculum_cfg(cfg).get("start_global_epoch", 0))
        payload = {
            "global_epoch": int(trainer.current_epoch) + epoch_offset,
            "global_step": int(getattr(trainer, "global_step", 0)),
            "stage_index": int(stage["index"]),
            "stage_name": stage["name"],
            "current_snr": int(stage["snr"]),
            "random_snr": bool(stage["random_snr"]),
            "branch": str(cfg.get("train_type", "")),
            "num_lines_type": stage["num_lines_type"],
        }
        path = self._state_path(cfg, trainer)
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def _write_stage_summary(self, trainer, cfg: DictConfig, stage: Dict[str, Any]) -> None:
        if not getattr(trainer, "is_global_zero", True):
            return
        metrics = self._metrics(trainer)
        epoch_offset = int(self._curriculum_cfg(cfg).get("start_global_epoch", 0))
        self._stage_epochs.append({"epoch": int(trainer.current_epoch) + epoch_offset, **metrics})
        module = getattr(trainer, "lightning_module", None)
        anchor_rows = [dict(row) for row in getattr(module, "_freq_val_sample_rows", [])]
        robust_rows = [dict(row) for row in getattr(module, "_freq_robust_sample_rows", [])]
        state_path = self._state_path(cfg, trainer)
        eval_dir = state_path.parent / "eval" / stage["name"]
        eval_dir.mkdir(parents=True, exist_ok=True)
        current_f1 = metrics.get("val_line_f1")
        if current_f1 is not None and current_f1 > self._stage_best_f1:
            self._stage_best_f1 = current_f1
            path = eval_dir / "best_anchor.ckpt"
            trainer.save_checkpoint(str(path))
            self._stage_best_paths["anchor"] = str(path)
            self._stage_best_sample_rows["anchor"] = anchor_rows
        current_robust = metrics.get("val_robust_f1")
        if current_robust is not None and current_robust > self._stage_best_robust:
            self._stage_best_robust = current_robust
            path = eval_dir / "best_robust.ckpt"
            trainer.save_checkpoint(str(path))
            self._stage_best_paths["robust"] = str(path)
            self._stage_best_sample_rows["robust"] = robust_rows
        current_combined = metrics.get("val_combined_score")
        if current_combined is not None and current_combined > self._stage_best_combined:
            self._stage_best_combined = current_combined
            path = eval_dir / "best_combined.ckpt"
            trainer.save_checkpoint(str(path))
            self._stage_best_paths["combined"] = str(path)
            self._stage_best_sample_rows["combined"] = anchor_rows + robust_rows
        global_epoch = int(trainer.current_epoch) + epoch_offset
        if global_epoch + 1 < int(stage["end"]):
            return
        f1_values = [item.get("val_line_f1") for item in self._stage_epochs if item.get("val_line_f1") is not None]
        loss_values = [item.get("val_loss") for item in self._stage_epochs if item.get("val_loss") is not None]
        summary = {
            "stage": stage["name"],
            "snr": stage["snr"],
            "start_epoch": stage["start"],
            "end_epoch": stage["end"],
            "epochs": self._stage_epochs,
            "stage_mean_f1": sum(f1_values) / len(f1_values) if f1_values else None,
            "stage_mean_loss": sum(loss_values) / len(loss_values) if loss_values else None,
            "stage_best_f1": max(f1_values) if f1_values else None,
            "stage_best_epoch": max(
                (item for item in self._stage_epochs if item.get("val_line_f1") is not None),
                key=lambda item: item["val_line_f1"],
                default={},
            ).get("epoch"),
            "stage_best_robust_f1": max(
                (item.get("val_robust_f1") for item in self._stage_epochs if item.get("val_robust_f1") is not None),
                default=None,
            ),
            "stage_best_combined_score": max(
                (item.get("val_combined_score") for item in self._stage_epochs if item.get("val_combined_score") is not None),
                default=None,
            ),
            "best_anchor_checkpoint": self._stage_best_paths.get("anchor"),
            "best_robust_checkpoint": self._stage_best_paths.get("robust"),
            "best_combined_checkpoint": self._stage_best_paths.get("combined"),
        }
        summary_path = state_path.parent / f"stage_summary_{stage['name']}.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        eval_dir = state_path.parent / "eval" / stage["name"]
        eval_dir.mkdir(parents=True, exist_ok=True)
        (eval_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        metric_keys = sorted(metrics)
        (eval_dir / "metrics.csv").write_text(
            ",".join(["epoch"] + metric_keys) + "\n"
            + ",".join([str(int(trainer.current_epoch) + epoch_offset)] + [str(metrics[key]) for key in metric_keys]) + "\n",
            encoding="utf-8",
        )
        sample_rows = self._stage_best_sample_rows.get("combined")
        if sample_rows is None:
            sample_rows = self._stage_best_sample_rows.get("anchor", [])
        sample_path = eval_dir / "per_sample_metrics.csv"
        if sample_rows:
            fieldnames = sorted({key for row in sample_rows for key in row})
            lines = [",".join(fieldnames)]
            for row in sample_rows:
                lines.append(",".join(str(row.get(key, "")) for key in fieldnames))
            sample_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        else:
            sample_path.write_text("population,key,loss_total,precision,recall,f1,val_LLA\n", encoding="utf-8")
        (eval_dir / "visualizations").mkdir(exist_ok=True)
        self._stage_epochs = []
        self._stage_best_f1 = float("-inf")
        self._stage_best_robust = float("-inf")
        self._stage_best_combined = float("-inf")
        self._stage_best_paths = {}
        self._stage_best_sample_rows = {}

    def on_fit_start(self, trainer, pl_module) -> None:
        cfg = self._root_cfg(trainer)
        if cfg is None or not bool(self._curriculum_cfg(cfg).get("enabled", True)):
            return
        self._normalize_epoch_end_resume(trainer)
        if getattr(trainer, "is_global_zero", True):
            print(f"FreqLine curriculum plan: {json.dumps(self._plan(cfg), ensure_ascii=False)}")

    @staticmethod
    def _normalize_epoch_end_resume(trainer) -> None:
        """Make an end-of-epoch checkpoint start the next epoch cleanly.

        Lightning 1.6 saves ``TrainingEpochLoop.batch_progress.current`` before
        its restart reset has run.  Consequently an epoch-end checkpoint can
        reload with ``current.completed == num_training_batches`` and the
        first resumed epoch exits without consuming a batch.  The resulting
        empty epoch has no validation metrics (and the task's aggregate loss is
        undefined).  Reset only this per-epoch cursor when the checkpoint
        demonstrably consumed the complete train loader; mid-epoch checkpoints
        retain their cursor and resume at the next batch.
        """
        checkpoint_connector = getattr(trainer, "_checkpoint_connector", None)
        loaded_checkpoint = getattr(checkpoint_connector, "_loaded_checkpoint", None)
        if not loaded_checkpoint:
            return
        fit_loop = getattr(trainer, "fit_loop", None)
        epoch_loop = getattr(fit_loop, "epoch_loop", None)
        progress = getattr(epoch_loop, "batch_progress", None)
        current = getattr(progress, "current", None)
        num_batches = getattr(trainer, "num_training_batches", None)
        if current is None or not isinstance(num_batches, int) or num_batches <= 0:
            return
        if int(getattr(current, "completed", 0)) != num_batches:
            return
        current.reset()
        progress.is_last_batch = False
        scheduler_progress = getattr(epoch_loop, "scheduler_progress", None)
        if scheduler_progress is not None:
            scheduler_progress.current.reset()
        if getattr(trainer, "is_global_zero", True):
            print(
                "FreqLine resume: normalized completed epoch cursor "
                f"(epoch={trainer.current_epoch}, batches={num_batches})"
            )

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        cfg = self._root_cfg(trainer)
        if cfg is None or not bool(self._curriculum_cfg(cfg).get("enabled", True)):
            return
        epoch_offset = int(self._curriculum_cfg(cfg).get("start_global_epoch", 0))
        stage = self.stage_for_epoch(cfg, int(trainer.current_epoch) + epoch_offset)
        if self._active_stage != stage["index"]:
            self._apply_stage(trainer, stage)
            self._active_stage = stage["index"]
        self._write_state(trainer, cfg, stage)

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        cfg = self._root_cfg(trainer)
        if cfg is None or self._active_stage is None:
            return
        epoch_offset = int(self._curriculum_cfg(cfg).get("start_global_epoch", 0))
        stage = self.stage_for_epoch(cfg, int(trainer.current_epoch) + epoch_offset)
        self._write_stage_summary(trainer, cfg, stage)
