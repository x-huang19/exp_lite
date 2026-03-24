import logging
from typing import Optional
from pytorch_lightning import LightningModule
import random
import torch
import torch.nn
import torch.nn as nn
import torchmetrics
import os
from omegaconf import DictConfig
from src.task.base import BaseTask
from src.data.training_batch import SpecLineDataBatch as SLDB
# import matplotlib.pyplot as plt
import numpy as np

log = logging.getLogger(__name__)

def LLA_metric(pred, label, threshold_pred, lambd):
    
    pred_indices = torch.nonzero(pred > threshold_pred)
    P = pred_indices.flip(1)  # 转换为 (x, y) 坐标
    # 获取标签点集：矩阵中等于 1 的点的坐标
    label_indices = torch.nonzero(label > threshold_pred)
    F = label_indices.flip(1)  # 转换为 (x, y) 坐标   
    max_points = max(P.size(0), F.size(0))
    # 计算所有点对之间的欧几里得距离平方
    distances_squared = torch.sum((P.unsqueeze(1) - F.unsqueeze(0)) ** 2, dim=2)
    # 找到每个预测点到真实点集的最小距离平方
    min_distances_squared = torch.min(distances_squared, dim=1).values
    # 计算每个预测点的分数
    scores = 1.0 / (1.0 + lambd * min_distances_squared)
    # 计算 LLA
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

        # used to keep track of training/val accuracy
        self.metric_train_acc = torchmetrics.Accuracy(task='binary')
        self.metric_train_loss = torchmetrics.MeanMetric()
        self.metric_train_loss_cos = torchmetrics.MeanMetric()
        self.metric_val_acc = torchmetrics.Accuracy(task='binary')
        self.metric_val_loss = torchmetrics.MeanMetric()
        self.metric_val_LLA = torchmetrics.MeanMetric()

        self.my_epoch = 0
        # self.confusion = torchmetrics.ConfusionMatrix(num_classes=2)
        # self.metric_train_LLA = LineLocationMetric()
    
    def prepare(self, batch: SLDB):
        if hasattr(batch, "pos_input"):
            return batch.pos_input, batch.pos_label, batch.neg_input, batch.neg_label, True

        audio_input = batch.network_input  # B 1 2000*500
        label = batch.ground_truth
        return audio_input, label, None, None, False
    
    def on_train_epoch_start(self):
        
        if self.save_flag:
            os.makedirs(os.path.join(self.save_dir, f'train_online_{self.my_epoch}'), exist_ok=True)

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

        if is_pair:
            loss_Consistency, loss = self.model.forward_pair(audio_input, label, neg_input, neg_label)
        else:
            loss_Consistency, loss = self.model.forward_train(audio_input, label)
        
        self._log_train_loss(loss.item(), batch_idx)
        self._log_train_loss_cos(loss_Consistency.item(), batch_idx)
        self.log('global_step', float(self.global_step))
        
        return {"loss": loss}

    def validation_step(
        self, 
        batch: SLDB,
        batch_idx: int
    ):  
        audio_input, label, _, _, _ = self.prepare(batch)
        label = (label > 0.2).float()
        batch_size_val = audio_input.shape[0]
        with torch.cuda.amp.autocast(False) and torch.no_grad():
            loss_Consistency, loss, pred_sigmoid, label = self.model.forward_val(audio_input, label)
        
        self.metric_val_loss(loss.item())
        for b in range(batch_size_val):
            self.metric_val_LLA(LLA_metric(pred_sigmoid[b,:,:].squeeze(), label[b,:,:].squeeze(), self.threshold, 1))

    def on_validation_epoch_end(self):

        self.log("val_loss", self.metric_val_loss.compute(), on_epoch=True, prog_bar=True)
        self.metric_val_loss.reset()

        self.log("val_LLA", self.metric_val_LLA.compute(), on_epoch=True, prog_bar=True)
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

    def optimizer_step(self, *args, **kwargs):
        super().optimizer_step(*args, **kwargs)
        if hasattr(self.model, "_update_ema_teacher"):
            self.model._update_ema_teacher()
