import logging
import re
from typing import Optional
from pytorch_lightning import LightningModule
import torch
import torch.nn
import torch.nn.functional as F
import torchmetrics
import os
import torch.distributed as dist
from omegaconf import DictConfig
from src.task.base import BaseTask
from src.data.training_batch import SpecLineDataBatch as SLDB
from src.metrics.freq_line_diagnostics import compute_segmentation_diagnostics
import numpy as np

log = logging.getLogger(__name__)

def LLA_metric(pred, label, threshold_pred, lambd):
    pred_mask = pred > threshold_pred
    label_mask = label > threshold_pred

    pred_indices = torch.nonzero(pred_mask, as_tuple=False)
    label_indices = torch.nonzero(label_mask, as_tuple=False)

    if pred_indices.numel() == 0 and label_indices.numel() == 0:
        return pred.new_tensor(1.0)
    if pred_indices.numel() == 0 or label_indices.numel() == 0:
        return pred.new_tensor(0.0)

    P = pred_indices.flip(1).float()
    F = label_indices.flip(1).float()
    max_points = max(P.size(0), F.size(0))

    chunk_size = 512
    min_distances_squared_chunks = []
    for start in range(0, P.size(0), chunk_size):
        p_chunk = P[start:start + chunk_size]
        distances_squared = torch.sum((p_chunk.unsqueeze(1) - F.unsqueeze(0)) ** 2, dim=2)
        min_distances_squared_chunks.append(torch.min(distances_squared, dim=1).values)

    min_distances_squared = torch.cat(min_distances_squared_chunks, dim=0)
    scores = 1.0 / (1.0 + lambd * min_distances_squared)
    lla = torch.sum(scores) / max_points
    return lla

class LineSpecDetecTask(BaseTask):
    def __init__(
        self,
        hyperparameter_config: DictConfig,
        model: LightningModule = None,
        optimizer: torch.optim.Optimizer = None,
        scheduler: torch.optim.lr_scheduler._LRScheduler = None
    ):
        super().__init__(hyperparameter_config)

        self.set_model(model)
        self.set_optimizer(optimizer)
        self.set_lr_scheduler(scheduler)
        self.set_trials(hyperparameter_config.trials)
        self.threshold = hyperparameter_config.threshold
        self.sample_rate = hyperparameter_config.sample_rate
        self.label_exist = hyperparameter_config.label_exist
        self.save_flag = hyperparameter_config.save_flag # 决定是否保存训练数据
        self.save_dir = '/data/gpfs/liuzhengkun/cds/huangxian/train_online_0613'
        self.is_deeplofar = hasattr(model, "training_step_core")
        self.is_freq_line_v3 = bool(getattr(model, "is_freq_line_v3", False))
        self.is_bi_eg = bool(getattr(model, "is_bi_eg_pglg_lite", False))

        # used to keep track of training/val metrics
        self.metric_train_acc = torchmetrics.Accuracy(task='binary')
        self.metric_train_loss = torchmetrics.MeanMetric()
        self.metric_train_loss_cos = torchmetrics.MeanMetric()
        self.metric_val_acc = torchmetrics.Accuracy(task='binary')
        self.metric_val_loss = torchmetrics.MeanMetric()
        self.metric_val_LLA = torchmetrics.MeanMetric()
        self.metric_train_det_loss = torchmetrics.MeanMetric()
        self.metric_train_rec_loss = torchmetrics.MeanMetric()
        self.metric_train_ls_loss = torchmetrics.MeanMetric()
        self.metric_val_det_loss = torchmetrics.MeanMetric()
        self.metric_val_rec_loss = torchmetrics.MeanMetric()
        self.metric_val_ls_loss = torchmetrics.MeanMetric()
        self.metric_val_precision = torchmetrics.Precision(task='binary')
        self.metric_val_recall = torchmetrics.Recall(task='binary')
        self.metric_val_f1 = torchmetrics.F1Score(task='binary')
        self.metric_val_auc = torchmetrics.AUROC(task='binary')
        self.metric_val_rec_iou = torchmetrics.MeanMetric()
        self.metric_val_rec_dice = torchmetrics.MeanMetric()
        self.metric_val_rec_pixel_f1 = torchmetrics.MeanMetric()
        self.metric_val_line_precision = torchmetrics.MeanMetric()
        self.metric_val_line_recall = torchmetrics.MeanMetric()
        self.metric_robust_line_precision = torchmetrics.MeanMetric()
        self.metric_robust_line_recall = torchmetrics.MeanMetric()
        self.metric_h0_false_alarm = torchmetrics.MeanMetric()
        self.metric_h0_max_probability = torchmetrics.MeanMetric()
        self.metric_h0_topk_probability = torchmetrics.MeanMetric()
        self.metric_robust_LLA = torchmetrics.MeanMetric()
        self.metric_robust_loss = torchmetrics.MeanMetric()
        self._bi_eg_robust_updated = False
        self._bi_eg_h0_updated = False
        self._val_auc_updated = False
        self._val_rec_updated = False

        self.my_epoch = 0
        self._freq_train_stats = {}
        self._freq_val_stats = {}
        self._freq_robust_stats = {}
        self._freq_snr_stats = {}
        self._freq_val_sample_rows = []
        self._freq_robust_sample_rows = []
        self._freq_input_logged = False
        self._freq_config_logged = False
    
    def prepare(self, batch: SLDB):
        if hasattr(batch, "pos_input"):
            return (
                batch.pos_input,
                batch.pos_label,
                batch.neg_input,
                batch.neg_label,
                True,
                None,
                getattr(batch, "pos_valid_mask", None),
                getattr(batch, "neg_valid_mask", None),
            )

        audio_input = batch.network_input  # B 1 2000*500
        label = batch.ground_truth
        return (
            audio_input,
            label,
            None,
            None,
            False,
            getattr(batch, "is_noise_only", None),
            getattr(batch, "valid_mask", None),
            None,
        )
    
    def on_train_epoch_start(self):
        if self.is_freq_line_v3:
            self._freq_train_stats = {}
            self._freq_input_logged = False
        if self.save_flag:
            os.makedirs(os.path.join(self.save_dir, f'train_online_{self.my_epoch}'), exist_ok=True)

    def on_fit_start(self):
        if self.is_freq_line_v3 and getattr(self.trainer, "is_global_zero", True):
            model = self.model
            primary = str(getattr(model, "loss_primary_type", "")) or (
                "focal_bce" if model.use_focal_loss else (
                    "mask_balance_bce" if model.use_mask_balance_loss else "bce"
                )
            )
            print(
                "FreqLine loss config: "
                f"effective_primary_loss={primary} "
                f"effective_alpha_pos={getattr(model.asymmetric_focal, 'alpha_pos', None)} "
                f"effective_alpha_neg={getattr(model.asymmetric_focal, 'alpha_neg', None)} "
                f"effective_gamma_pos={getattr(model.asymmetric_focal, 'gamma_pos', None)} "
                f"effective_gamma_neg={getattr(model.asymmetric_focal, 'gamma_neg', None)} "
                f"effective_local_structure_weight={getattr(model, 'local_structure_weight', None)} "
                f"effective_ring_weight={getattr(model, 'frequency_ring_weight', None)} "
                f"effective_hard_negative_weight={getattr(model, 'hard_negative_weight', None)} "
                f"hard_negative_exclude_h0={getattr(model, 'hard_negative_exclude_h0', None)} "
                f"effective_h0_weight={getattr(model, 'h0_weight', None)} "
                f"target_threshold={model.target_threshold}"
            )
            datamodule = getattr(self.trainer, "datamodule", None)
            dataset_cfg = getattr(datamodule, "cfg", None)
            robust_cfg = getattr(datamodule, "robust_cfg", None)
            print(
                "FreqLine augmentation config: "
                "anchor_time_masking=False "
                f"train_time_masking={bool(getattr(dataset_cfg, 'time_masking', False))} "
                f"robust_time_masking={bool(getattr(robust_cfg, 'time_masking', False))} "
                f"robust_intermittency={bool(getattr(robust_cfg, 'intermittency', False))} "
                f"robust_freq_shift={bool(getattr(robust_cfg, 'freq_shift', False))}"
            )
            scheduler = self.scheduler.get("scheduler") if isinstance(self.scheduler, dict) else self.scheduler
            root_cfg = getattr(self, "hparams", None)
            curriculum_cfg = root_cfg.get("curriculum", {}) if root_cfg is not None else {}
            if scheduler is None:
                scheduler_name = "fixed"
                fixed_stage_lr = None
            else:
                scheduler_name = scheduler.__class__.__name__
                fixed_stage_lr = getattr(scheduler, "base_lrs", None)
            if fixed_stage_lr is None and root_cfg is not None:
                optim_cfg = root_cfg.get("optim", {})
                algo_cfg = optim_cfg.get("algo", {}) if hasattr(optim_cfg, "get") else {}
                fixed_stage_lr = algo_cfg.get("lr", None) if hasattr(algo_cfg, "get") else None
            print(
                "FreqLine LR policy: "
                f"scheduler={scheduler_name} "
                f"fixed_stage_lr={fixed_stage_lr} "
                f"mixed_stage_lr={curriculum_cfg.get('mixed_lr', None)} "
                f"mixed_lr_mode={curriculum_cfg.get('mixed_lr_mode', None)}"
            )
            if scheduler is not None:
                step_size_up = getattr(scheduler, "step_size_up", None)
                step_size_down = getattr(scheduler, "step_size_down", None)
                total_size = getattr(scheduler, "total_size", None)
                if total_size is not None:
                    # Recent PyTorch versions expose CyclicLR's cycle as
                    # total_size/step_ratio instead of the original fields.
                    ratio = getattr(scheduler, "step_ratio", 0.5)
                    step_size_up = step_size_up if step_size_up is not None else total_size * ratio
                    step_size_down = step_size_down if step_size_down is not None else total_size - step_size_up
                print(
                    "FreqLine scheduler config: "
                    f"name={scheduler.__class__.__name__} "
                    f"base_lr={getattr(scheduler, 'base_lrs', None)} "
                    f"max_lr={getattr(scheduler, 'max_lrs', None)} "
                    f"step_size_up={step_size_up} "
                    f"step_size_down={step_size_down} "
                    f"period={total_size}"
                )

    def on_validation_epoch_start(self):
        if self.is_freq_line_v3:
            self._freq_val_stats = {}
            self._freq_robust_stats = {}
            self._freq_snr_stats = {}
            self._freq_val_sample_rows = []
            self._freq_robust_sample_rows = []
            if not self._freq_config_logged and getattr(self, "trainer", None) is not None:
                datamodule = getattr(self.trainer, "datamodule", None)
                cfg = getattr(datamodule, "cfg", None)
                if cfg is not None and getattr(self.trainer, "is_global_zero", True):
                    print(
                        "FreqLine validation config: "
                        f"limit_val_batches={self.trainer.limit_val_batches} "
                        f"val_batch_size={datamodule.dl_cfg.val_batch_size} "
                        f"validation_samples={datamodule.valid_set.sample_num if datamodule.valid_set is not None else 0} "
                        f"robust_validation_samples={datamodule.robust_set.sample_num if getattr(datamodule, 'robust_set', None) is not None else 0} "
                        f"ground_truths_val={list(cfg.ground_truths_val)}"
                    )
                self._freq_config_logged = True

    @staticmethod
    def _add_freq_stat(stats, key, value):
        value = value.detach() if isinstance(value, torch.Tensor) else torch.as_tensor(value)
        if key == "logit_abs_max":
            current = stats.get(key)
            stats[key] = value.float() if current is None else torch.maximum(current.float(), value.float())
            return
        stats[key] = stats.get(key, value.new_zeros(())) + value

    def _update_freq_stats(self, prefix: str, batch_size: int, extra_diagnostics=None):
        batch_stats = getattr(self.model, "last_batch_diagnostics", {})
        loss_logs = getattr(self.model, "last_loss_logs", {})
        if prefix == "tra":
            stats = self._freq_train_stats
        elif prefix == "robust":
            stats = self._freq_robust_stats
        else:
            stats = self._freq_val_stats
        input_stats = getattr(self.model, "last_input_stats", {})
        input_logged = self._freq_input_logged if prefix == "tra" else bool(stats.get("_input_logged", False))
        if input_stats and not input_logged:
            group = "train" if prefix == "tra" else prefix
            for name, value in input_stats.items():
                self.log(f"{group}/input_{name}", value, on_step=True, on_epoch=False, sync_dist=True)
            if prefix == "tra":
                self._freq_input_logged = True
            else:
                stats["_input_logged"] = torch.tensor(1.0, device=self.device)
        for key, value in batch_stats.items():
            self._add_freq_stat(stats, key, value)
        if extra_diagnostics:
            for key, value in extra_diagnostics.items():
                self._add_freq_stat(stats, key, value)
        for name in (
            "loss_total", "loss_primary", "loss_asymmetric_focal", "loss_focal_positive",
            "loss_focal_negative", "loss_focal", "loss_ls", "loss_ls_continuity",
            "loss_ls_edge", "loss_ring", "loss_hard_negative", "loss_gate_reg", "loss_h0",
        ):
            value = loss_logs.get(name)
            if isinstance(value, torch.Tensor):
                self._add_freq_stat(stats, f"{name}_sum", value * batch_size)
        if isinstance(loss_logs.get("ring_pixel_count"), torch.Tensor):
            ring_count = loss_logs["ring_pixel_count"].float()
            self._add_freq_stat(stats, "ring_pixel_count_sum", ring_count)
            self._add_freq_stat(
                stats,
                "probability_on_ring_weighted_sum",
                loss_logs.get("probability_on_ring", ring_count * 0.0).float() * ring_count,
            )
        for name in ("hard_negative_k_mean", "hard_negative_prob_mean", "h0_fraction", "h0_topk_probability"):
            value = loss_logs.get(name)
            if isinstance(value, torch.Tensor):
                self._add_freq_stat(stats, f"{name}_sum", value.float() * batch_size)
        value = loss_logs.get("hard_negative_h1_fraction")
        if isinstance(value, torch.Tensor):
            self._add_freq_stat(stats, "hard_negative_h1_fraction_sum", value.float() * batch_size)
        for name in ("hard_negative_prob_max", "h0_max_probability"):
            value = loss_logs.get(name)
            if isinstance(value, torch.Tensor):
                current = stats.get(name)
                stats[name] = value.float() if current is None else torch.maximum(current.float(), value.float())
        for name in ("h0_false_alarm_count", "h0_pixel_count"):
            value = loss_logs.get(name)
            if isinstance(value, torch.Tensor):
                self._add_freq_stat(stats, name, value.float())
        self._add_freq_stat(stats, "sample_count", torch.tensor(float(batch_size), device=self.device))
        self._add_freq_stat(stats, "batch_count", torch.tensor(1.0, device=self.device))
        for name, value in getattr(self.model, "last_interaction_stats", {}).items():
            self._add_freq_stat(stats, f"interaction_{name}_sum", value)
        self._add_freq_stat(stats, "interaction_count", torch.tensor(1.0, device=self.device))
        for name, value in getattr(self.model, "last_decoder_stats", {}).items():
            self._add_freq_stat(stats, f"decoder_{name}_sum", value * batch_size)
        if getattr(self.model, "last_decoder_stats", None):
            self._add_freq_stat(stats, "decoder_count", torch.tensor(float(batch_size), device=self.device))

    def _update_freq_snr_stats(self, logits: torch.Tensor, target: torch.Tensor, keys, valid_mask=None):
        for index, key in enumerate(keys):
            match = re.search(r"snr_-?(\d+)", str(key))
            if match is None:
                continue
            snr_key = f"snr{match.group(1)}"
            stats = self._freq_snr_stats.setdefault(snr_key, {})
            sample_stats = compute_segmentation_diagnostics(
                logits[index:index + 1], target[index:index + 1], self.threshold,
                valid_mask=None if valid_mask is None else valid_mask[index:index + 1],
            )
            for name, value in sample_stats.items():
                self._add_freq_stat(stats, name, value)

    def _collect_freq_sample_rows(
        self,
        prefix: str,
        logits: torch.Tensor,
        prediction: torch.Tensor,
        target: torch.Tensor,
        keys,
        loss: torch.Tensor,
        valid_mask=None,
    ) -> None:
        """Keep lightweight per-sample validation rows for stage evaluation."""
        destination = self._freq_robust_sample_rows if prefix == "robust" else self._freq_val_sample_rows
        target_binary = target > 0.5
        prediction_binary = prediction > self.threshold
        if valid_mask is not None:
            if valid_mask.ndim == 4:
                valid_mask = valid_mask[:, 0]
            valid_mask = valid_mask > 0.5
            prediction_binary = prediction_binary & valid_mask
            target_binary = target_binary & valid_mask
        for index in range(prediction.shape[0]):
            pred = prediction_binary[index]
            truth = target_binary[index]
            tp = (pred & truth).sum().float()
            fp = (pred & ~truth).sum().float()
            fn = (~pred & truth).sum().float()
            precision = tp / (tp + fp).clamp_min(1.0)
            recall = tp / (tp + fn).clamp_min(1.0)
            f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1e-9)
            lla = LLA_metric(
                prediction[index] * valid_mask[index].to(prediction.dtype)
                if valid_mask is not None else prediction[index],
                target[index] * valid_mask[index].to(target.dtype)
                if valid_mask is not None else target[index],
                self.threshold,
                1.0,
            )
            destination.append({
                "population": "robust" if prefix == "robust" else "anchor",
                "key": str(keys[index]),
                "loss_total": float(loss.detach().float().cpu()),
                "precision": float(precision.cpu()),
                "recall": float(recall.cpu()),
                "f1": float(f1.cpu()),
                "val_LLA": float(lla.detach().cpu()),
            })

    @staticmethod
    def _global_reduce(key: str, value: torch.Tensor) -> torch.Tensor:
        value = value.detach().clone()
        if dist.is_available() and dist.is_initialized():
            op = dist.ReduceOp.MAX if key in ("logit_abs_max", "hard_negative_prob_max", "h0_max_probability") else dist.ReduceOp.SUM
            dist.all_reduce(value, op=op)
        return value

    def _freq_values(self, stats):
        if not stats:
            return {}
        reduced = {key: self._global_reduce(key, value) for key, value in stats.items()}
        pixels = reduced.get("loss_numel", reduced.get("negative_count", torch.tensor(1.0, device=self.device))).clamp_min(1.0)
        positive = reduced.get("positive_count", torch.tensor(0.0, device=self.device)).clamp_min(1.0)
        negative = reduced.get("negative_count", torch.tensor(0.0, device=self.device)).clamp_min(1.0)
        pred_positive = reduced.get("pred_positive_count", torch.tensor(0.0, device=self.device))
        tp = reduced.get("true_positive", torch.tensor(0.0, device=self.device))
        fp = reduced.get("false_positive", torch.tensor(0.0, device=self.device))
        fn = reduced.get("false_negative", torch.tensor(0.0, device=self.device))
        precision = tp / (tp + fp).clamp_min(1.0)
        recall = tp / (tp + fn).clamp_min(1.0)
        f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1e-9)
        predicted_count = pred_positive.clamp_min(1.0)
        precision_tolerance_tp_1 = reduced.get("precision_tolerance_tp_1bin", reduced.get("tolerance_true_positive_1bin", torch.tensor(0.0, device=self.device)))
        precision_tolerance_tp_2 = reduced.get("precision_tolerance_tp_2bin", reduced.get("tolerance_true_positive_2bin", torch.tensor(0.0, device=self.device)))
        recall_tolerance_tp_1 = reduced.get("recall_tolerance_tp_1bin", precision_tolerance_tp_1)
        recall_tolerance_tp_2 = reduced.get("recall_tolerance_tp_2bin", precision_tolerance_tp_2)
        fp_count = fp.clamp_min(1.0)
        fp_within_1 = reduced.get("fp_within_1bin_count", torch.tensor(0.0, device=self.device))
        fp_within_2 = reduced.get("fp_within_2bin_count", torch.tensor(0.0, device=self.device))
        fp_far = reduced.get("fp_far_count", torch.tensor(0.0, device=self.device))
        fp_distance_count = reduced.get("fp_distance_count", torch.tensor(0.0, device=self.device)).clamp_min(1.0)
        width_count = reduced.get("predicted_line_width_count", torch.tensor(0.0, device=self.device)).clamp_min(1.0)
        values = {
            "loss_total": reduced.get("loss_total_sum", torch.tensor(0.0, device=self.device)) / reduced.get("sample_count", pixels).clamp_min(1.0),
            "loss_primary": reduced.get("loss_primary_sum", torch.tensor(0.0, device=self.device)) / reduced.get("sample_count", pixels).clamp_min(1.0),
            "loss_focal": reduced.get("loss_focal_sum", torch.tensor(0.0, device=self.device)) / reduced.get("sample_count", pixels).clamp_min(1.0),
            "loss_ls": reduced.get("loss_ls_sum", torch.tensor(0.0, device=self.device)) / reduced.get("sample_count", pixels).clamp_min(1.0),
            "loss_gate_reg": reduced.get("loss_gate_reg_sum", torch.tensor(0.0, device=self.device)) / reduced.get("sample_count", pixels).clamp_min(1.0),
            "bce_positive": reduced.get("bce_positive_sum", torch.tensor(0.0, device=self.device)) / positive,
            "bce_negative": reduced.get("bce_negative_sum", torch.tensor(0.0, device=self.device)) / negative,
            "label_positive_ratio": reduced.get("positive_count", torch.tensor(0.0, device=self.device)) / pixels,
            "pred_positive_ratio": pred_positive / pixels,
            "prob_on_positive": reduced.get("prob_positive_sum", torch.tensor(0.0, device=self.device)) / positive,
            "prob_on_negative": reduced.get("prob_negative_sum", torch.tensor(0.0, device=self.device)) / negative,
            "logit_abs_mean": reduced.get("logit_abs_sum", torch.tensor(0.0, device=self.device)) / pixels,
            "logit_abs_max": reduced.get("logit_abs_max", torch.tensor(0.0, device=self.device)),
            "line_precision": precision,
            "line_recall": recall,
            "line_f1": f1,
            "precision_exact": precision,
            "precision_tol_1bin": (precision_tolerance_tp_1 / predicted_count).clamp(0.0, 1.0),
            "precision_tol_2bin": (precision_tolerance_tp_2 / predicted_count).clamp(0.0, 1.0),
            "recall_exact": recall,
            "recall_tol_1bin": (recall_tolerance_tp_1 / positive).clamp(0.0, 1.0),
            "recall_tol_2bin": (recall_tolerance_tp_2 / positive).clamp(0.0, 1.0),
            "fp_within_1bin_ratio": fp_within_1 / fp_count,
            "fp_within_2bin_ratio": fp_within_2 / fp_count,
            "fp_far_ratio": fp_far / fp_count,
            "fp_distance_mean": reduced.get("fp_distance_sum", torch.tensor(0.0, device=self.device)) / fp_distance_count,
            "mean_batch_fp_distance_p95": reduced.get("fp_distance_p95", torch.tensor(0.0, device=self.device))
            / reduced.get("batch_count", torch.tensor(1.0, device=self.device)).clamp_min(1.0),
            "predicted_line_width_mean": reduced.get("predicted_line_width_sum", torch.tensor(0.0, device=self.device)) / width_count,
            "mean_batch_predicted_line_width_p95": reduced.get("predicted_line_width_p95", torch.tensor(0.0, device=self.device))
            / reduced.get("batch_count", torch.tensor(1.0, device=self.device)).clamp_min(1.0),
            "num_samples": reduced.get("sample_count", torch.tensor(0.0, device=self.device)),
            "num_batches": reduced.get("batch_count", torch.tensor(0.0, device=self.device)),
            "ring_pixel_count": reduced.get("ring_pixel_count_sum", torch.tensor(0.0, device=self.device)),
            "probability_on_ring": reduced.get("probability_on_ring_weighted_sum", torch.tensor(0.0, device=self.device))
            / reduced.get("ring_pixel_count_sum", torch.tensor(1.0, device=self.device)).clamp_min(1.0),
            "hard_negative_k_mean": reduced.get("hard_negative_k_mean_sum", torch.tensor(0.0, device=self.device))
            / reduced.get("sample_count", pixels).clamp_min(1.0),
            "hard_negative_prob_mean": reduced.get("hard_negative_prob_mean_sum", torch.tensor(0.0, device=self.device))
            / reduced.get("sample_count", pixels).clamp_min(1.0),
            "hard_negative_h1_fraction": reduced.get("hard_negative_h1_fraction_sum", torch.tensor(0.0, device=self.device))
            / reduced.get("sample_count", pixels).clamp_min(1.0),
            "hard_negative_prob_max": reduced.get("hard_negative_prob_max", torch.tensor(0.0, device=self.device)),
            "h0_fraction": reduced.get("h0_fraction_sum", torch.tensor(0.0, device=self.device))
            / reduced.get("sample_count", pixels).clamp_min(1.0),
            "h0_max_probability": reduced.get("h0_max_probability", torch.tensor(0.0, device=self.device)),
            "h0_topk_probability": reduced.get("h0_topk_probability_sum", torch.tensor(0.0, device=self.device))
            / reduced.get("sample_count", pixels).clamp_min(1.0),
            "h0_false_alarm": reduced.get("h0_false_alarm_count", torch.tensor(0.0, device=self.device))
            / reduced.get("h0_pixel_count", torch.tensor(1.0, device=self.device)).clamp_min(1.0),
            "valid_pixel_ratio": reduced.get("valid_pixel_count", torch.tensor(0.0, device=self.device))
            / (reduced.get("valid_pixel_count", torch.tensor(0.0, device=self.device))
               + reduced.get("masked_pixel_count", torch.tensor(0.0, device=self.device))).clamp_min(1.0),
            "masked_pixel_ratio": reduced.get("masked_pixel_count", torch.tensor(0.0, device=self.device))
            / (reduced.get("valid_pixel_count", torch.tensor(0.0, device=self.device))
               + reduced.get("masked_pixel_count", torch.tensor(0.0, device=self.device))).clamp_min(1.0),
            "masked_positive_ratio": reduced.get("masked_positive_count", torch.tensor(0.0, device=self.device))
            / (reduced.get("masked_positive_count", torch.tensor(0.0, device=self.device))
               + reduced.get("positive_count", torch.tensor(0.0, device=self.device))).clamp_min(1.0),
            "loss_valid_pixel_count": reduced.get("valid_pixel_count", torch.tensor(0.0, device=self.device)),
        }
        values["fp_distance_p95"] = values["mean_batch_fp_distance_p95"]
        values["predicted_line_width_p95"] = values["mean_batch_predicted_line_width_p95"]
        for name in (
            "loss_asymmetric_focal", "loss_focal_positive", "loss_focal_negative",
            "loss_ls_continuity", "loss_ls_edge", "loss_ring", "loss_hard_negative", "loss_h0",
        ):
            values[name] = reduced.get(f"{name}_sum", torch.tensor(0.0, device=self.device)) / reduced.get(
                "sample_count", pixels
            ).clamp_min(1.0)
        values["loss_gate_regularization"] = values["loss_gate_reg"]
        interaction_count = reduced.get("interaction_count", torch.tensor(0.0, device=self.device)).clamp_min(1.0)
        for key, value in reduced.items():
            if key.startswith("interaction_") and key.endswith("_sum"):
                values[key[:-4]] = value / interaction_count
            if key.startswith("decoder_") and key.endswith("_sum"):
                decoder_count = reduced.get(
                    "decoder_count", reduced.get("sample_count", torch.tensor(1.0, device=self.device))
                ).clamp_min(1.0)
                values[key[:-4]] = value / decoder_count
        # Stable public names for CLGI diagnostics (stage numbers are 1-based).
        for stage in range(1, 5):
            prefix = f"interaction_stage{stage - 1}_"
            for suffix in ("gate_mean", "gate_min", "gate_max", "gamma_l2g", "gamma_g2l", "gate_reg"):
                source = f"{prefix}{suffix}"
                if source in values:
                    public_suffix = suffix[5:] if suffix.startswith("gate_") else suffix
                    values[f"gate_stage{stage}_{public_suffix}"] = values[source]
        return values

    def _log_freq_values(self, prefix: str, values):
        group = "train" if prefix == "tra" else "val"
        for name, value in values.items():
            if name in ("num_samples", "num_batches"):
                self.log(f"{prefix}_{name}", value, on_epoch=True, sync_dist=True)
                continue
            self.log(f"{prefix}_{name}", value, on_epoch=True, sync_dist=True)
            self.log(f"{group}/{name}", value, on_epoch=True, sync_dist=True)
        if prefix == "val":
            for stage in range(1, 5):
                l2g = values.get(f"gate_stage{stage}_gamma_l2g")
                g2l = values.get(f"gate_stage{stage}_gamma_g2l")
                if l2g is not None and g2l is not None:
                    self.log(
                        f"val/gamma_stage{stage}",
                        0.5 * (l2g.abs() + g2l.abs()),
                        on_epoch=True,
                        sync_dist=True,
                    )
        if prefix == "tra":
            self.log("tra_loss_total_epoch", values["loss_total"], on_epoch=True, sync_dist=True)
            self.log("tra_loss_primary_epoch", values["loss_primary"], on_epoch=True, sync_dist=True)
            self.log("tra_loss_focal_epoch", values["loss_focal"], on_epoch=True, sync_dist=True)
            self.log("tra_loss_ls_epoch", values["loss_ls"], on_epoch=True, sync_dist=True)
            self.log("tra_gate_reg_loss", values["loss_gate_reg"], on_epoch=True, sync_dist=True)
            self.log("train/gate_reg_loss", values["loss_gate_reg"], on_epoch=True, sync_dist=True)
        else:
            self.log("val_loss", values["loss_total"], on_epoch=True, prog_bar=True, sync_dist=True)

    def on_train_epoch_end(self):
        if self.is_freq_line_v3:
            values = self._freq_values(self._freq_train_stats)
            if values:
                self._log_freq_values("tra", values)

    @staticmethod
    def _compute_segmentation_metrics(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5):
        pred_bin = (pred > threshold).float()
        target_bin = (target > threshold).float()

        pred_flat = pred_bin.view(pred_bin.shape[0], -1)
        target_flat = target_bin.view(target_bin.shape[0], -1)

        intersection = (pred_flat * target_flat).sum(dim=1)
        pred_sum = pred_flat.sum(dim=1)
        target_sum = target_flat.sum(dim=1)
        union = pred_sum + target_sum - intersection

        iou = intersection / union.clamp_min(1.0)
        dice = 2.0 * intersection / (pred_sum + target_sum).clamp_min(1.0)
        precision = intersection / pred_sum.clamp_min(1.0)
        recall = intersection / target_sum.clamp_min(1.0)
        pixel_f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1e-9)

        return iou.mean(), dice.mean(), pixel_f1.mean()

    @staticmethod
    def _compute_line_point_metrics(
        pred: torch.Tensor,
        target: torch.Tensor,
        threshold: float = 0.5,
        valid_mask: Optional[torch.Tensor] = None,
    ):
        pred_bin = (pred > threshold).float()
        target_bin = (target > 0.5).float()
        if valid_mask is not None:
            if valid_mask.ndim == 4:
                valid_mask = valid_mask[:, 0]
            if valid_mask.shape != pred_bin.shape:
                raise ValueError(
                    f"line metric valid_mask mismatch: {tuple(valid_mask.shape)} != {tuple(pred_bin.shape)}"
                )
            valid_mask = valid_mask > 0.5
            pred_bin = pred_bin * valid_mask.to(pred_bin.dtype)
            target_bin = target_bin * valid_mask.to(target_bin.dtype)

        pred_flat = pred_bin.reshape(pred_bin.shape[0], -1)
        target_flat = target_bin.reshape(target_bin.shape[0], -1)

        true_positive = (pred_flat * target_flat).sum(dim=1)
        pred_positive = pred_flat.sum(dim=1)
        target_positive = target_flat.sum(dim=1)

        precision = true_positive / pred_positive.clamp_min(1.0)
        recall = true_positive / target_positive.clamp_min(1.0)
        return precision.mean(), recall.mean()

    @staticmethod
    def _align_valid_mask(valid_mask: Optional[torch.Tensor], reference: torch.Tensor):
        """Crop a batch mask to the model output's temporal/frequency extent."""
        if valid_mask is None:
            return None
        if valid_mask.ndim == 3:
            valid_mask = valid_mask.unsqueeze(1)
        if valid_mask.ndim != 4 or valid_mask.shape[0] != reference.shape[0]:
            raise ValueError(
                f"valid_mask must be [B,1,T,F] for output {tuple(reference.shape)}, "
                f"got {tuple(valid_mask.shape)}"
            )
        target_frames, target_freqs = reference.shape[-2:]
        if valid_mask.shape[-2] < target_frames or valid_mask.shape[-1] < target_freqs:
            raise ValueError(
                f"valid_mask spatial shape {tuple(valid_mask.shape[-2:])} is smaller than "
                f"model output {tuple(reference.shape[-2:])}"
            )
        return valid_mask[:, :1, :target_frames, :target_freqs]

    def _validation_step_bi_eg(self, audio_input, label, valid_mask, dataloader_idx, line_metadata=None):
        """Run the complete masked metric path for the evidence-guided model."""
        batch_size = int(audio_input.shape[0])
        with torch.no_grad():
            kwargs = {"valid_mask": valid_mask}
            if any(getattr(self.model, key, False) for key in ("corr_supervision_enabled", "offset_supervision_enabled", "line_balanced_supervision_enabled", "position_supervision_enabled", "dual_candidate_supervision_enabled")):
                kwargs["line_metadata"] = line_metadata
            _, loss, prediction, target, logits = self.model.forward_val(audio_input, label, **kwargs)
        aligned_valid = self._align_valid_mask(valid_mask, prediction)
        has_robust_loader = getattr(getattr(self, "trainer", None), "datamodule", None) is not None and getattr(self.trainer.datamodule, "robust_set", None) is not None
        is_h0_loader = dataloader_idx >= 2 or (dataloader_idx == 1 and not has_robust_loader)
        prefix = "h0" if is_h0_loader else ("robust" if dataloader_idx > 0 else "val")
        line_precision, line_recall = self._compute_line_point_metrics(
            prediction, target, self.threshold, aligned_valid
        )
        if prefix == "h0":
            self._bi_eg_h0_updated = True
            probabilities = prediction.detach().flatten(1)
            self.metric_h0_false_alarm.update((probabilities > self.threshold).float().mean())
            self.metric_h0_max_probability.update(probabilities.max(dim=1).values.mean())
            topk = max(1, probabilities.shape[1] // 100)
            self.metric_h0_topk_probability.update(probabilities.topk(topk, dim=1).values.mean())
        elif prefix == "val":
            self.metric_val_loss(loss.detach())
            self.metric_val_line_precision.update(line_precision)
            self.metric_val_line_recall.update(line_recall)
        elif prefix == "robust":
            self.metric_robust_loss.update(loss.detach())
            self.metric_robust_line_precision.update(line_precision)
            self.metric_robust_line_recall.update(line_recall)
            self._bi_eg_robust_updated = True

        if prefix == "h0":
            return
        metric_valid = aligned_valid[:, 0] if aligned_valid is not None else None
        final = prediction > self.threshold
        truth = target > 0.5
        if metric_valid is not None:
            valid_bool = metric_valid > 0.5
            final = final & valid_bool
            truth = truth & valid_bool
        tp = (final & truth).float().sum()
        fp = (final & ~truth).float().sum()
        fn = (~final & truth).float().sum()
        precision = tp / (tp + fp).clamp_min(1.0)
        recall = tp / (tp + fn).clamp_min(1.0)
        self.log(
            f"{prefix}/final_precision",
            precision,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=batch_size,
        )
        self.log(
            f"{prefix}/final_recall",
            recall,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=batch_size,
        )
        for name, value in getattr(self.model, "last_loss_logs", {}).items():
            if (name.startswith("loss_") or
                (any(getattr(self.model, key, False) for key in ("line_balanced_supervision_enabled", "position_supervision_enabled")) and name.startswith("line_"))) and isinstance(value, torch.Tensor):
                self.log(
                    f"{prefix}/{name}",
                    value.detach(),
                    on_step=False,
                    on_epoch=True,
                    sync_dist=True,
                    batch_size=batch_size,
                )
        for name, value in getattr(self.model, "last_batch_diagnostics", {}).items():
            if isinstance(value, torch.Tensor):
                self.log(
                    f"{prefix}/{name}",
                    value.detach(),
                    on_step=False,
                    on_epoch=True,
                    sync_dist=True,
                    batch_size=batch_size,
                )
        for index in range(prediction.shape[0]):
            pred_for_lla = prediction[index]
            target_for_lla = target[index]
            if metric_valid is not None:
                mask = metric_valid[index].to(pred_for_lla.dtype)
                pred_for_lla = pred_for_lla * mask
                target_for_lla = target_for_lla * mask
            value = LLA_metric(pred_for_lla.squeeze(), target_for_lla.squeeze(), self.threshold, 1.0)
            if prefix == "val":
                self.metric_val_LLA.update(value)
            else:
                self.metric_robust_LLA.update(value)

    def training_step(
        self,
        batch: SLDB,
        batch_idx: int,
        optimized_idx: Optional[int] = None,
    ):
        (
            audio_input,
            label,
            neg_input,
            neg_label,
            is_pair,
            is_noise_only,
            valid_mask,
            neg_valid_mask,
        ) = self.prepare(batch)
        
        # 每个step保存一次数据
        if self.save_flag:
            save_path = os.path.join(self.save_dir, f'train_online_{self.my_epoch}')
            for b in range(audio_input.shape[0]):
                spec_numpy = audio_input[b].squeeze().cpu().numpy()
                label_numpy = label[b].squeeze().cpu().numpy()
                np.save(os.path.join(save_path, f'{self.global_step}_{batch_idx}_{b}_spec.npy'), spec_numpy)
                np.save(os.path.join(save_path, f'{self.global_step}_{batch_idx}_{b}_label.npy'), label_numpy)

        if self.is_deeplofar:
            if is_pair:
                raise ValueError("DeepLofar does not support pair consistency batches.")
            outputs = self.model.training_step_core(audio_input, label)
            loss = outputs["loss"]
            y_cls = outputs["y_cls"]
            pos_prob = outputs["probs"][:, 1]
            pred_cls = (pos_prob > 0.5).long()

            self._log_train_loss(loss.item(), batch_idx)
            self.metric_train_det_loss(outputs["loss_det"].item())
            self.metric_train_rec_loss(outputs["loss_rec"].item())
            self.metric_train_ls_loss(outputs["loss_ls"].item())
            self._log_train_det_loss(batch_idx)
            self._log_train_rec_loss(batch_idx)
            self._log_train_ls_loss(batch_idx)
            self._log_train_acc(pos_prob.detach(), y_cls.detach(), batch_idx)
        elif self.is_bi_eg:
            train_kwargs = dict(valid_mask=valid_mask, is_noise_only=is_noise_only)
            if any(getattr(self.model, key, False) for key in ("corr_supervision_enabled", "offset_supervision_enabled", "line_balanced_supervision_enabled", "position_supervision_enabled", "dual_candidate_supervision_enabled")):
                train_kwargs["line_metadata"] = getattr(batch, "metadata", None)
            _, loss = self.model.forward_train(audio_input, label, **train_kwargs)
            self._log_train_loss(loss, batch_idx)
            self._log_model_loss_components(batch_idx)
            metadata = getattr(batch, "metadata", None) or []
            for field in ("requested_snr_db", "measured_snr_db", "num_lines", "visibility_mean", "background_power"):
                values = [item.get(field) for item in metadata if item.get(field) is not None]
                if values:
                    # These provenance diagnostics are optional per batch
                    # (e.g. H0 samples omit requested/measured SNR).  They
                    # must not issue rank-synchronizing collectives here:
                    # different DDP ranks can legitimately have different
                    # metadata keys in their first batch.
                    self.log(f"train/sim_{field}_mean", torch.as_tensor(values, device=loss.device, dtype=loss.dtype).mean(), on_step=True, on_epoch=False, sync_dist=False)
            if metadata:
                h0_values = [float(bool(item.get("is_noise_only", False))) for item in metadata]
                self.log("train/sim_h0_ratio", torch.as_tensor(h0_values, device=loss.device, dtype=loss.dtype).mean(), on_step=True, on_epoch=False, sync_dist=False)
            if valid_mask is not None:
                self.log("train/valid_pixel_ratio", valid_mask.float().mean(), on_step=True, on_epoch=False, sync_dist=False)
            for name, value in getattr(self.model, "last_loss_logs", {}).items():
                if name != "loss_total" and isinstance(value, torch.Tensor):
                    self.log(f"train/{name}", value.detach(), on_step=True, on_epoch=False, sync_dist=False)
            for name, value in getattr(self.model, "last_batch_diagnostics", {}).items():
                if isinstance(value, torch.Tensor):
                    self.log(f"train/{name}", value.detach(), on_step=True, on_epoch=False, sync_dist=False)
        elif is_pair:
            loss_Consistency, loss = self.model.forward_pair(
                audio_input,
                label,
                neg_input,
                neg_label,
                pos_valid_mask=valid_mask,
                neg_valid_mask=neg_valid_mask,
            )
            self._log_train_loss(loss.item(), batch_idx)
            self._log_train_loss_cos(loss_Consistency.item(), batch_idx)
            self._log_model_loss_components(batch_idx)
        else:
            if self.is_freq_line_v3:
                loss_Consistency, loss = self.model.forward_train(
                    audio_input,
                    label,
                    is_noise_only=is_noise_only,
                    valid_mask=valid_mask,
                )
            else:
                loss_Consistency, loss = self.model.forward_train(audio_input, label)

            self._log_train_loss(loss.item(), batch_idx)
            if self.is_freq_line_v3:
                self.log(
                    "tra_loss_ls_step",
                    loss_Consistency.detach(),
                    on_step=True,
                    on_epoch=False,
                    prog_bar=False,
                )
            else:
                self._log_train_loss_cos(loss_Consistency.item(), batch_idx)
            self._log_model_loss_components(batch_idx)
        if self.is_freq_line_v3:
            self._update_freq_stats("tra", audio_input.shape[0])
            if self.trainer.optimizers:
                learning_rate = self.trainer.optimizers[0].param_groups[0]["lr"]
                self.log(
                    "lr",
                    learning_rate,
                    on_step=True,
                    on_epoch=False,
                    prog_bar=False,
                )
                self.log(
                    "learning_rate",
                    learning_rate,
                    on_step=True,
                    on_epoch=False,
                    prog_bar=False,
                )
        self.log('global_step', float(self.global_step))
        
        return {"loss": loss}

    def validation_step(
        self,
        batch: SLDB,
        batch_idx: int,
        dataloader_idx: int = 0,
    ):
        (
            audio_input,
            label,
            _,
            _,
            _,
            is_noise_only,
            valid_mask,
            _,
        ) = self.prepare(batch)
        if not self.is_freq_line_v3:
            label = (label > 0.2).float()

        if self.is_deeplofar:
            with torch.cuda.amp.autocast(False):
                outputs = self.model.validation_step_core(audio_input, label)
            pos_prob = outputs["probs"][:, 1].detach()
            y_cls = outputs["y_cls"].detach()
            pred_cls = (pos_prob > 0.5).long()
            self.metric_val_loss(outputs["loss"].item())
            self.metric_val_det_loss(outputs["loss_det"].item())
            self.metric_val_rec_loss(outputs["loss_rec"].item())
            self.metric_val_ls_loss(outputs["loss_ls"].item())
            self.metric_val_acc(pos_prob, y_cls)
            self.metric_val_precision(pos_prob, y_cls)
            self.metric_val_recall(pos_prob, y_cls)
            self.metric_val_f1(pos_prob, y_cls)
            if y_cls.min() != y_cls.max():
                self.metric_val_auc(pos_prob, y_cls)
                self._val_auc_updated = True

            pos_mask = y_cls == 1
            if pos_mask.any():
                rec_pred = outputs["recovery_prob"].detach()[pos_mask]
                rec_target = outputs["y_map"].detach()[pos_mask]
                iou, dice, pixel_f1 = self._compute_segmentation_metrics(rec_pred, rec_target)
                self.metric_val_rec_iou(iou)
                self.metric_val_rec_dice(dice)
                self.metric_val_rec_pixel_f1(pixel_f1)
                batch_pos = rec_pred.shape[0]
                for b in range(batch_pos):
                    self.metric_val_LLA(
                        LLA_metric(
                            rec_pred[b].squeeze(),
                            rec_target[b].squeeze(),
                            self.threshold,
                            1,
                        )
                    )
                self._val_rec_updated = True
        else:
            if self.is_bi_eg:
                self._validation_step_bi_eg(
                    audio_input, label, valid_mask, dataloader_idx,
                    line_metadata=getattr(batch, "metadata", None),
                )
                return
            batch_size_val = audio_input.shape[0]
            if getattr(self.model, "requires_input_grad", False):
                with torch.cuda.amp.autocast(False):
                    if self.is_freq_line_v3:
                        output = self.model.forward_val(
                            audio_input,
                            label,
                            is_noise_only=is_noise_only,
                            valid_mask=valid_mask,
                        )
                    else:
                        output = self.model.forward_val(audio_input, label)
            else:
                with torch.no_grad():
                    with torch.cuda.amp.autocast(False):
                        if self.is_freq_line_v3:
                            output = self.model.forward_val(
                                audio_input,
                                label,
                                is_noise_only=is_noise_only,
                                valid_mask=valid_mask,
                            )
                        else:
                            output = self.model.forward_val(audio_input, label)

            if self.is_freq_line_v3:
                loss_Consistency, loss, pred_sigmoid, label, logits = output
            else:
                loss_Consistency, loss, pred_sigmoid, label = output

            if self.is_freq_line_v3:
                valid_mask = self._align_valid_mask(valid_mask, pred_sigmoid)

            validation_prefix = "robust" if dataloader_idx > 0 else "val"
            if validation_prefix == "val":
                self.metric_val_loss(loss.item())
            line_precision, line_recall = self._compute_line_point_metrics(
                pred_sigmoid,
                label,
                self.threshold,
                valid_mask=valid_mask,
            )
            metric_valid = None
            if valid_mask is not None:
                metric_valid = valid_mask[:, 0] if valid_mask.ndim == 4 else valid_mask
            if validation_prefix == "val":
                self.metric_val_line_precision(line_precision)
                self.metric_val_line_recall(line_recall)
            for b in range(batch_size_val):
                pred_for_lla = pred_sigmoid[b, :, :]
                label_for_lla = label[b, :, :]
                if metric_valid is not None:
                    pred_for_lla = pred_for_lla * metric_valid[b].to(pred_for_lla.dtype)
                    label_for_lla = label_for_lla * metric_valid[b].to(label_for_lla.dtype)
                lla_value = LLA_metric(pred_for_lla.squeeze(), label_for_lla.squeeze(), self.threshold, 1)
                if validation_prefix == "val":
                    self.metric_val_LLA(lla_value)
                else:
                    self.metric_robust_LLA(lla_value)
            if self.is_freq_line_v3:
                validation_diagnostics = compute_segmentation_diagnostics(
                    logits,
                    label,
                    self.threshold,
                    include_false_alarm_geometry=True,
                    valid_mask=valid_mask,
                )
                validation_diagnostics = {
                    key: value for key, value in validation_diagnostics.items()
                    if key in {
                        "precision_tolerance_tp_1bin", "recall_tolerance_tp_1bin",
                        "precision_tolerance_tp_2bin", "recall_tolerance_tp_2bin",
                        "fp_within_1bin_count", "fp_within_2bin_count", "fp_far_count",
                        "fp_distance_sum", "fp_distance_count", "fp_distance_p95",
                        "predicted_line_width_sum", "predicted_line_width_count",
                        "predicted_line_width_p95", "ring_pixel_count",
                        "probability_on_ring_sum",
                    }
                }
                self._update_freq_stats(
                    validation_prefix,
                    batch_size_val,
                    extra_diagnostics=validation_diagnostics,
                )
                self._collect_freq_sample_rows(
                    validation_prefix,
                    logits,
                    pred_sigmoid,
                    label,
                    batch.keys,
                    loss,
                    valid_mask=valid_mask,
                )
                if validation_prefix == "val":
                    self._update_freq_snr_stats(logits, label, batch.keys, valid_mask=valid_mask)

    def on_validation_epoch_end(self):
        if self.is_freq_line_v3:
            values = self._freq_values(self._freq_val_stats)
            if not values:
                return
            self._log_freq_values("val", values)
            val_lla = self.metric_val_LLA.compute()
            self.log("val_LLA", val_lla, on_epoch=True, prog_bar=True, sync_dist=True)
            self.log("val_line_LLA", val_lla, on_epoch=True, prog_bar=False, sync_dist=True)
            # Explicit anchor aliases distinguish the fixed-SNR validation
            # population from legacy ``val_*`` names in TensorBoard.
            for name, value in (
                ("loss", values["loss_total"]),
                ("f1", values["line_f1"]),
                ("precision", values["line_precision"]),
                ("recall", values["line_recall"]),
                ("LLA", val_lla),
            ):
                self.log(f"val_anchor_{name}", value, on_epoch=True, sync_dist=True)
            robust_values = self._freq_values(self._freq_robust_stats)
            if robust_values:
                for name in (
                    "valid_pixel_ratio",
                    "masked_pixel_ratio",
                    "masked_positive_ratio",
                    "loss_valid_pixel_count",
                ):
                    self.log(
                        f"robust/{name}",
                        robust_values[name],
                        on_epoch=True,
                        sync_dist=True,
                    )
                robust_lla = self.metric_robust_LLA.compute()
                self.log("val_robust_loss", robust_values["loss_total"], on_epoch=True, sync_dist=True)
                self.log("val_robust_f1", robust_values["line_f1"], on_epoch=True, sync_dist=True)
                self.log("val_robust_precision", robust_values["line_precision"], on_epoch=True, sync_dist=True)
                self.log("val_robust_recall", robust_values["line_recall"], on_epoch=True, sync_dist=True)
                self.log("val_robust_LLA", robust_lla, on_epoch=True, sync_dist=True)
                combined = 0.6 * values["line_f1"] + 0.4 * robust_values["line_f1"]
                self.log("val_combined_score", combined, on_epoch=True, prog_bar=False, sync_dist=True)
            for snr_key, snr_stats in sorted(self._freq_snr_stats.items()):
                snr_values = self._freq_values(snr_stats)
                self.log(f"val_{snr_key}_f1", snr_values["line_f1"], on_epoch=True, sync_dist=True)
            self.metric_val_line_precision.reset()
            self.metric_val_line_recall.reset()
            self.metric_val_LLA.reset()
            self.metric_robust_LLA.reset()
            self.my_epoch += 1
            return

        if self.is_bi_eg:
            val_precision = self.metric_val_line_precision.compute()
            val_recall = self.metric_val_line_recall.compute()
            val_f1 = 2.0 * val_precision * val_recall / (val_precision + val_recall).clamp_min(1e-9)
            val_loss = self.metric_val_loss.compute()
            val_lla = self.metric_val_LLA.compute()
            self.log("val_loss", val_loss, on_epoch=True, prog_bar=True, sync_dist=True)
            for name, value in (
                ("precision", val_precision), ("recall", val_recall),
                ("f1", val_f1), ("LLA", val_lla), ("loss", val_loss),
            ):
                self.log(f"val_anchor_{name}", value, on_epoch=True, sync_dist=True)
            self.log("val_line_precision", val_precision, on_epoch=True, sync_dist=True)
            self.log("val_line_recall", val_recall, on_epoch=True, sync_dist=True)
            self.log("val_line_f1", val_f1, on_epoch=True, sync_dist=True)
            self.log("val_LLA", val_lla, on_epoch=True, prog_bar=True, sync_dist=True)
            if self._bi_eg_robust_updated:
                robust_loss = self.metric_robust_loss.compute()
                robust_precision = self.metric_robust_line_precision.compute()
                robust_recall = self.metric_robust_line_recall.compute()
                robust_f1 = 2.0 * robust_precision * robust_recall / (robust_precision + robust_recall).clamp_min(1e-9)
                robust_lla = self.metric_robust_LLA.compute()
                self.log("val_robust_loss", robust_loss, on_epoch=True, sync_dist=True)
                self.log("val_robust_precision", robust_precision, on_epoch=True, sync_dist=True)
                self.log("val_robust_recall", robust_recall, on_epoch=True, sync_dist=True)
                self.log("val_robust_f1", robust_f1, on_epoch=True, sync_dist=True)
                self.log("val_robust_LLA", robust_lla, on_epoch=True, sync_dist=True)
                self.log("val_combined_score", 0.6 * val_f1 + 0.4 * robust_f1, on_epoch=True, sync_dist=True)
            if self._bi_eg_h0_updated:
                self.log("val_h0_false_alarm", self.metric_h0_false_alarm.compute(), on_epoch=True, sync_dist=True)
                self.log("val_h0_max_probability", self.metric_h0_max_probability.compute(), on_epoch=True, sync_dist=True)
                self.log("val_h0_topk_probability", self.metric_h0_topk_probability.compute(), on_epoch=True, sync_dist=True)
            self.metric_val_loss.reset()
            self.metric_val_line_precision.reset()
            self.metric_val_line_recall.reset()
            self.metric_robust_line_precision.reset()
            self.metric_robust_line_recall.reset()
            self.metric_h0_false_alarm.reset()
            self.metric_h0_max_probability.reset()
            self.metric_h0_topk_probability.reset()
            self._bi_eg_h0_updated = False
            self.metric_val_LLA.reset()
            self.metric_robust_loss.reset()
            self.metric_robust_LLA.reset()
            self._bi_eg_robust_updated = False
            self.my_epoch += 1
            return

        self.log("val_loss", self.metric_val_loss.compute(), on_epoch=True, prog_bar=True, sync_dist=True)
        self.metric_val_loss.reset()

        if self.is_deeplofar:
            self.log("val_det_loss", self.metric_val_det_loss.compute(), on_epoch=True, prog_bar=False)
            self.log("val_rec_loss", self.metric_val_rec_loss.compute(), on_epoch=True, prog_bar=False)
            self.log("val_ls_loss", self.metric_val_ls_loss.compute(), on_epoch=True, prog_bar=False)
            self.log("val_acc", self.metric_val_acc.compute(), on_epoch=True, prog_bar=True)
            self.log("val_precision", self.metric_val_precision.compute(), on_epoch=True, prog_bar=False)
            self.log("val_recall", self.metric_val_recall.compute(), on_epoch=True, prog_bar=False)
            self.log("val_f1", self.metric_val_f1.compute(), on_epoch=True, prog_bar=True)
            if self._val_rec_updated:
                self.log("val_LLA", self.metric_val_LLA.compute(), on_epoch=True, prog_bar=True)
            if self._val_auc_updated:
                self.log("val_auc", self.metric_val_auc.compute(), on_epoch=True, prog_bar=False)
            if self._val_rec_updated:
                self.log("val_rec_iou", self.metric_val_rec_iou.compute(), on_epoch=True, prog_bar=False)
                self.log("val_rec_dice", self.metric_val_rec_dice.compute(), on_epoch=True, prog_bar=False)
                self.log("val_rec_pixel_f1", self.metric_val_rec_pixel_f1.compute(), on_epoch=True, prog_bar=False)

            self.metric_val_det_loss.reset()
            self.metric_val_rec_loss.reset()
            self.metric_val_ls_loss.reset()
            self.metric_val_acc.reset()
            self.metric_val_precision.reset()
            self.metric_val_recall.reset()
            self.metric_val_f1.reset()
            self.metric_val_LLA.reset()
            self.metric_val_auc.reset()
            self.metric_val_rec_iou.reset()
            self.metric_val_rec_dice.reset()
            self.metric_val_rec_pixel_f1.reset()
            self._val_auc_updated = False
            self._val_rec_updated = False
        else:
            self.log(
                "val_line_precision", self.metric_val_line_precision.compute(),
                on_epoch=True, prog_bar=False, sync_dist=True,
            )
            self.log(
                "val_line_recall", self.metric_val_line_recall.compute(),
                on_epoch=True, prog_bar=False, sync_dist=True,
            )
            val_lla = self.metric_val_LLA.compute()
            self.log("val_LLA", val_lla, on_epoch=True, prog_bar=True, sync_dist=True)
            self.log("val_line_LLA", val_lla, on_epoch=True, prog_bar=False, sync_dist=True)
            self.metric_val_line_precision.reset()
            self.metric_val_line_recall.reset()
            self.metric_val_LLA.reset()

        self.my_epoch += 1

    def _log_train_acc(self, prediction: torch.Tensor, label: torch.Tensor, batch_idx: int):
        
        self.metric_train_acc(prediction, label)
        if batch_idx % 10 == 0:
            self.log(
                "tra_acc",
                self.metric_train_acc.compute(),
                on_step=True,
                on_epoch=False,
                prog_bar=True,
            )
            self.metric_train_acc.reset()

    def _log_train_loss(self, loss: torch.Tensor, batch_idx: int):

        self.metric_train_loss(loss)
        if batch_idx % 10 == 0:
            self.log(
                "tra_loss",
                self.metric_train_loss.compute(),
                on_step=True,
                on_epoch=False,
                prog_bar=True,
            )
            self.metric_train_loss.reset()

    def _log_train_det_loss(self, batch_idx: int):
        if batch_idx % 10 == 0:
            self.log(
                "tra_loss_det",
                self.metric_train_det_loss.compute(),
                on_step=True,
                on_epoch=False,
                prog_bar=False,
            )
            self.metric_train_det_loss.reset()

    def _log_train_rec_loss(self, batch_idx: int):
        if batch_idx % 10 == 0:
            self.log(
                "tra_loss_rec",
                self.metric_train_rec_loss.compute(),
                on_step=True,
                on_epoch=False,
                prog_bar=False,
            )
            self.metric_train_rec_loss.reset()

    def _log_train_ls_loss(self, batch_idx: int):
        if batch_idx % 10 == 0:
            self.log(
                "tra_loss_ls",
                self.metric_train_ls_loss.compute(),
                on_step=True,
                on_epoch=False,
                prog_bar=False,
            )
            self.metric_train_ls_loss.reset()

    def _log_train_loss_cos(self, loss: torch.Tensor, batch_idx: int):

        self.metric_train_loss_cos(loss)
        if batch_idx % 10 == 0:
            self.log(
                "tra_loss_Consistency",
                self.metric_train_loss_cos.compute(),
                on_step=True,
                on_epoch=False,
                prog_bar=True,
            )
            self.metric_train_loss_cos.reset()

    def _log_model_loss_components(self, batch_idx: int):
        if batch_idx % 10 != 0:
            return
        loss_logs = getattr(self.model, "last_loss_logs", None)
        if not loss_logs:
            return
        for name, value in loss_logs.items():
            if name == "loss_total":
                continue
            if not isinstance(value, torch.Tensor):
                continue
            self.log(
                f"tra_{name}",
                value.detach(),
                on_step=True,
                on_epoch=False,
                prog_bar=False,
            )

    def optimizer_step(self, *args, **kwargs):
        super().optimizer_step(*args, **kwargs)
        if hasattr(self.model, "_update_ema_teacher"):
            self.model._update_ema_teacher()
