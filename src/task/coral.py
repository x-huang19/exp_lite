import logging
from typing import List, Optional
import numpy as np
from pytorch_lightning import LightningModule

import torch
import torch.nn
import torch.nn as nn
import torchmetrics
from omegaconf import DictConfig
from src.task.base import BaseTask
from src.data.training_batch import SpeakerClassificationDataBatch

log = logging.getLogger(__name__)

class CoralTask(BaseTask):
    def __init__(
        self,
        hyperparameter_config: DictConfig,
        model: LightningModule = None,
        optimizer: torch.optim.Optimizer = None,
        scheduler: torch.optim.lr_scheduler._LRScheduler = None,
        mode: str = 'deep_coral'
    ):
        super().__init__(hyperparameter_config)

        self.set_model(model)
        self.set_optimizer(optimizer)
        self.set_lr_scheduler(scheduler)

        self.metric_src_acc = torchmetrics.Accuracy()
        self.metric_src_loss = torchmetrics.MeanMetric()
        self.metric_dst_acc = torchmetrics.Accuracy()
        self.metric_dst_loss = torchmetrics.MeanMetric()
        self.metric_coral_loss = torchmetrics.MeanMetric()
        self.metric_final_loss = torchmetrics.MeanMetric()
        self.mode = mode

    def generate_example_input(
        self, 
        include_batch_dimension: bool, 
        batch_size: Optional[int] = None
    ):
        shape = [batch_size, 16000] if include_batch_dimension else [16000]
        return torch.rand(shape)

    def training_step(
        self,
        batch: SpeakerClassificationDataBatch,
        batch_idx: int,
        optimized_idx: Optional[int] = None,
    ):
        audio_input = batch.network_input
        label = batch.ground_truth
        domain = np.array(batch.domains)
        domains = list(set(batch.domains))
        assert len(domains) == 2
        src_audio_input = audio_input[domain==domains[0]]
        src_label = label[domain==domains[0]]
        dst_audio_input = audio_input[domain==domains[1]]
        dst_label = label[domain==domains[1]]
        
        if self.mode == 'deep_coral':
            loss = self._deep_coral_training(
                src_audio_input, src_label, dst_audio_input, dst_label,
                batch_idx
            )
        else:
            raise ValueError(f'invalid mode {self.mode}')

        return {"loss": loss}

    def _deep_coral_training(self, src_input, src_label, dst_input, dst_label, batch_idx):
        src_ce_loss, src_prediction, \
        dst_ce_loss, dst_prediction, \
        coral_loss, loss = self.model(
            src_input, src_label, dst_input, dst_label)

        if src_prediction is not None:
            self._log_acc('src', src_prediction, src_label, batch_idx)
            self._log_loss('src', src_ce_loss, batch_idx)
        if dst_prediction is not None:
            self._log_acc('dst', dst_prediction, dst_label, batch_idx)
            self._log_loss('dst', dst_ce_loss, batch_idx)
        self._log_loss('coral', coral_loss, batch_idx)
        self._log_loss('final', loss, batch_idx)

        return loss

    def _log_acc(self, mode, prediction: torch.Tensor, label: torch.Tensor, batch_idx: int):
        if mode == 'src':
            metric = self.metric_src_acc
            name = 'src_acc'
        else:
            metric = self.metric_dst_acc
            name = 'dst_acc'
            
        metric(prediction, label)
        if batch_idx % 100 == 0:
            self.log(
                name,
                metric.compute(),
                on_step=True,
                on_epoch=False,
                prog_bar=True,
            )
            metric.reset()
        

    def _log_loss(self, mode, loss: torch.Tensor, batch_idx: int):
        if mode == 'src':
            metric = self.metric_src_loss
            name = 'src_loss'
        elif mode == 'dst':
            metric = self.metric_dst_loss
            name = 'dst_loss'
        elif mode == 'coral':
            metric = self.metric_coral_loss
            name = 'coral_loss'
        elif mode == 'final':
            metric = self.metric_final_loss
            name = 'final_loss'

        metric(loss)

        if batch_idx % 100 == 0:
            self.log(
                name,
                metric.compute(),
                on_step=True,
                on_epoch=False,
                prog_bar=True,
            )
            metric.reset()