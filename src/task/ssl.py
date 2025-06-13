import logging
from typing import List, Optional
from pytorch_lightning import LightningModule

import torch
import torch.nn
import torch.nn as nn
import torchmetrics
from omegaconf import DictConfig
from src.task.base import BaseTask
from src.data.training_batch import SpeakerClassificationDataBatch

log = logging.getLogger(__name__)

class SslTask(BaseTask):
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

        # used to keep track of training/val accuracy
        self.metric_train_acc = torchmetrics.Accuracy()
        self.metric_train_loss = torchmetrics.MeanMetric()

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
        x_1, x_2 = batch.network_input.chunk(2)
        loss = self.model(x_1, x_2)
        self._log_train_loss(loss, batch_idx)
        self.log('global_step', self.global_step)
        
        return {"loss": loss}

    def _log_train_loss(self, loss: torch.Tensor, batch_idx: int):
        self.metric_train_loss(loss)

        if batch_idx % 100 == 0:
            self.log(
                "train_loss",
                self.metric_train_loss.compute(),
                on_step=True,
                on_epoch=False,
                prog_bar=True,
            )
            self.metric_train_loss.reset()
