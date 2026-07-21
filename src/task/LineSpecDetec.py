import logging
from typing import Optional
from pytorch_lightning import LightningModule
import torch
import torch.nn
import torchmetrics
import os
from omegaconf import DictConfig
from src.task.base import BaseTask
from src.data.training_batch import SpecLineDataBatch as SLDB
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
        self._val_auc_updated = False
        self._val_rec_updated = False

        self.my_epoch = 0
    
    def prepare(self, batch: SLDB):
        if hasattr(batch, "pos_input"):
            return batch.pos_input, batch.pos_label, batch.neg_input, batch.neg_label, True

        audio_input = batch.network_input  # B 1 2000*500
        label = batch.ground_truth
        return audio_input, label, None, None, False
    
    def on_train_epoch_start(self):
        
        if self.save_flag:
            os.makedirs(os.path.join(self.save_dir, f'train_online_{self.my_epoch}'), exist_ok=True)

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
    def _compute_line_point_metrics(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5):
        pred_bin = (pred > threshold).float()
        target_bin = (target > 0.5).float()

        pred_flat = pred_bin.reshape(pred_bin.shape[0], -1)
        target_flat = target_bin.reshape(target_bin.shape[0], -1)

        true_positive = (pred_flat * target_flat).sum(dim=1)
        pred_positive = pred_flat.sum(dim=1)
        target_positive = target_flat.sum(dim=1)

        precision = true_positive / pred_positive.clamp_min(1.0)
        recall = true_positive / target_positive.clamp_min(1.0)
        return precision.mean(), recall.mean()

    def training_step(
        self,
        batch: SLDB,
        batch_idx: int,
        optimized_idx: Optional[int] = None,
    ):
        audio_input, label, neg_input, neg_label, is_pair = self.prepare(batch)
        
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
        elif is_pair:
            loss_Consistency, loss = self.model.forward_pair(audio_input, label, neg_input, neg_label)
            self._log_train_loss(loss.item(), batch_idx)
            self._log_train_loss_cos(loss_Consistency.item(), batch_idx)
            self._log_model_loss_components(batch_idx)
        else:
            loss_Consistency, loss = self.model.forward_train(audio_input, label)

            self._log_train_loss(loss.item(), batch_idx)
            self._log_train_loss_cos(loss_Consistency.item(), batch_idx)
            self._log_model_loss_components(batch_idx)
        self.log('global_step', float(self.global_step))
        
        return {"loss": loss}

    def validation_step(
        self, 
        batch: SLDB,
        batch_idx: int
    ):  
        audio_input, label, _, _, _ = self.prepare(batch)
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
            batch_size_val = audio_input.shape[0]
            if getattr(self.model, "requires_input_grad", False):
                with torch.cuda.amp.autocast(False):
                    loss_Consistency, loss, pred_sigmoid, label = self.model.forward_val(audio_input, label)
            else:
                with torch.no_grad():
                    with torch.cuda.amp.autocast(False):
                        loss_Consistency, loss, pred_sigmoid, label = self.model.forward_val(audio_input, label)
            
            self.metric_val_loss(loss.item())
            line_precision, line_recall = self._compute_line_point_metrics(
                pred_sigmoid,
                label,
                self.threshold,
            )
            self.metric_val_line_precision(line_precision)
            self.metric_val_line_recall(line_recall)
            for b in range(batch_size_val):
                self.metric_val_LLA(LLA_metric(pred_sigmoid[b,:,:].squeeze(), label[b,:,:].squeeze(), self.threshold, 1))

    def on_validation_epoch_end(self):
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
