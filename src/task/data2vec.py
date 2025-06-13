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

class Data2VecTask(BaseTask):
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
        loss = self.model(batch.network_input, self.global_step)
        self._log_metric('train_loss', batch_idx, [loss])
        self.log('global_step', float(self.global_step))
        
        return {"loss": loss}

    def _log_metric(self, name, batch_idx, value):
        metric = getattr(self, f'metric_{name}')
        metric(*value)
        if batch_idx % 100 == 0:
            self.log(
                name, 
                metric.compute(),
                on_step=True,
                on_epoch=False,
                prog_bar=True,
            )
        metric.reset()