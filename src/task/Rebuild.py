import logging
from typing import Optional
from pytorch_lightning import LightningModule
import random
import torch
import torch.nn
import torch.nn as nn
import torchmetrics
from omegaconf import DictConfig
from src.task.base import BaseTask
from src.data.training_batch import SpecLineDataBatch as SLDB
# import matplotlib.pyplot as plt

log = logging.getLogger(__name__)

class RebuildTask(BaseTask):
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

        # used to keep track of training/val accuracy
        self.metric_train_acc = torchmetrics.Accuracy()
        self.metric_train_ce_loss = torchmetrics.MeanMetric()
        self.metric_train_ls_loss = torchmetrics.MeanMetric()
        self.metric_val_acc = torchmetrics.Accuracy()
        self.metric_val_ce_loss = torchmetrics.MeanMetric()
        self.metric_val_ls_loss = torchmetrics.MeanMetric()
        self.my_epoch = 0
        # self.confusion = torchmetrics.ConfusionMatrix(num_classes=2)
        # self.metric_train_LLA = LineLocationMetric()
    
    def prepare(self, batch: SLDB):

        audio_input = batch.network_input # B 1 2000*500
        label = batch.ground_truth

        return audio_input, label

    def training_step(
        self,
        batch: SLDB,
        batch_idx: int,
        optimized_idx: Optional[int] = None,
    ):
        audio_input, label = self.prepare(batch)
        ce_loss, ls_loss, prediction, label = self.model(audio_input, label)
        loss = ce_loss + ls_loss
        binary_map = (prediction > self.threshold).float() # 转为二值图
        
        self._log_train_loss(ce_loss.item(), ls_loss.item(), batch_idx)
        self._log_train_acc(binary_map, label.long(), batch_idx)
        self.log('global_step', float(self.global_step))
        
        return {"loss": loss}

    def validation_step(
        self, 
        batch: SLDB,
        batch_idx: int
    ):  
        audio_input, label = self.prepare(batch)
        with torch.cuda.amp.autocast(False) and torch.no_grad():
            ce_loss, ls_loss, prediction, label = self.model(audio_input, label)
        loss = ce_loss + ls_loss 
        binary_map = (prediction> self.threshold).float()
        self.metric_val_ce_loss(ce_loss.item())
        self.metric_val_ls_loss(ls_loss.item())
        self.metric_val_acc(binary_map, label.long())

    # def on_train_epoch_end(self):
    #     self.my_epoch += 1
    #     self.log('my_epoch', self.my_epoch, on_epoch=True)

    def validation_epoch_end(self, outputs):

        avg_ce_loss = self.metric_val_ce_loss.compute()
        avg_ls_loss = self.metric_val_ls_loss.compute()
        avg_acc = self.metric_val_acc.compute()

        # 记录验证损失和准确率
        self.log("val_loss", avg_ce_loss + 0.5 * avg_ls_loss, on_epoch=True, prog_bar=True)
        self.log("val_ls_loss", avg_ls_loss, on_epoch=True, prog_bar=True)
        self.log("val_acc", avg_acc, on_epoch=True, prog_bar=True)
        self.my_epoch += 1
        self.log('my_epoch', self.my_epoch, on_epoch=True, prog_bar=True)

        # 重置指标
        self.metric_val_ce_loss.reset()
        self.metric_val_ls_loss.reset()
        self.metric_val_acc.reset()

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

    def _log_train_loss(self, ce_loss: torch.Tensor, ls_loss: torch.Tensor, batch_idx: int):

        self.metric_train_ce_loss(ce_loss)
        self.metric_train_ls_loss(ls_loss)

        if batch_idx % 10 == 0:
            self.log(
                "tra_ce_loss",
                self.metric_train_ce_loss.compute(),
                on_step=True,
                on_epoch=False,
                prog_bar=True,
            )
            self.log(
                "tra_ls_loss",
                self.metric_train_ls_loss.compute(),
                on_step=True,
                on_epoch=False,
                prog_bar=True,
            )
            self.metric_train_ce_loss.reset()
            self.metric_train_ls_loss.reset()


    # def _log_val_acc(self, prediction: torch.Tensor, label: torch.Tensor, batch_idx: int):
    #     self.metric_val_acc(prediction, label)

    #     if batch_idx % 10 == 0:
    #         self.log(
    #             "val_acc",
    #             self.metric_val_acc.compute(),
    #             on_step=True,
    #             on_epoch=False,
    #             prog_bar=True,
    #         )
    #         self.metric_val_acc.reset()

    # def _log_val_loss(self, loss: torch.Tensor, batch_idx: int):
        
    #     self.metric_val_loss(loss)
    #     self.log(
    #             "val_loss",
    #             self.metric_val_loss.compute(),
    #             on_step=True,
    #             on_epoch=False,
    #             prog_bar=True,
    #         )
    #     self.metric_val_loss.reset()
