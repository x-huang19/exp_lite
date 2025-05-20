import logging
from typing import List, Optional
from pytorch_lightning import LightningModule

import torch
import torch.nn
import torch.nn as nn
import torchmetrics
from omegaconf import DictConfig
from src.task.base import BaseTask
from src.data.training_batch import SpecLineDataBatch as SLDB
from src.data.training_batch import SpecLineDataSample as SLDS

log = logging.getLogger(__name__)

class SslSpTask(BaseTask):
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
        self.metric_train_loss = torchmetrics.MeanMetric()

    def training_step(
        self,
        batch: SLDB,
        batch_idx: int,
        optimized_idx: Optional[int] = None,
    ):
        x = batch.network_input
        loss = self.model(x)
        self._log_train_loss(loss, batch_idx)
        self.log('global_step', float(self.global_step), on_step=True, prog_bar=True)

        return {"loss": loss}

    def _log_train_loss(self, loss: torch.Tensor, batch_idx: int):
        self.metric_train_loss(loss)

        if batch_idx % 4 == 0:
            self.log(
                "train_loss",
                self.metric_train_loss.compute(),
                on_step=True,
                on_epoch=False,
                prog_bar=True,
            )
            self.metric_train_loss.reset()
