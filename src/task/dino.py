import logging
from typing import List, Optional
from pytorch_lightning import LightningModule

import torch
import torch.nn
import torch.nn as nn
import torch.distributed as dist
import torchmetrics
from omegaconf import DictConfig
from src.task.base import BaseTask
from src.data.training_batch import SpeakerClassificationDataBatch

log = logging.getLogger(__name__)

class DinoTask(BaseTask):
    def __init__(
        self,
        hyperparameter_config: DictConfig,
        model: LightningModule = None,
        optimizer: torch.optim.Optimizer = None,
        scheduler: torch.optim.lr_scheduler._LRScheduler = None,
        mode: str = 'dino'
    ):
        super().__init__(hyperparameter_config)

        self.set_model(model)
        self.set_optimizer(optimizer)
        self.set_lr_scheduler(scheduler)
        self.set_trials(hyperparameter_config.trials)

        self.mode = mode
        if self.mode == 'dino':
            self.metric_train_loss = torchmetrics.MeanMetric()
        elif self.mode == 'dino_class':
            self.metric_train_acc = torchmetrics.Accuracy()
            self.metric_dino_loss = torchmetrics.MeanMetric()
            self.metric_class_loss = torchmetrics.MeanMetric()
        elif self.mode == 'msn_manual_optim':
            self.automatic_optimization = False
            self.metric_train_loss = torchmetrics.MeanMetric()
        elif self.mode == 'dino_mae':
            self.metric_train_loss = torchmetrics.MeanMetric()
        else:
            raise ValueError(f'invalid task mode {self.mode}')

    def generate_example_input(
        self, 
        include_batch_dimension: bool, 
        batch_size: Optional[int] = None
    ):
        shape = [batch_size, 16000] if include_batch_dimension else [16000]
        return torch.rand(shape)

    def training_step(
        self,
        batch: List[SpeakerClassificationDataBatch],
        batch_idx: int,
        optimized_idx: Optional[int] = None,
    ):
        global_crop, local_crop = batch
        global_input = global_crop.network_input
        local_input = local_crop.network_input
        global_ori = global_crop.ori_input
        local_ori = local_crop.ori_input
        
        if self.mode == 'dino':
            loss = self._train_dino_step(
                global_input, local_input, self.global_step)
        elif self.mode == 'dino_class':
            loss = self._train_dino_class_step(
                global_input, local_input, self.global_step, global_crop.ground_truth)
        elif self.mode == 'dino_mae':
            loss = self._train_dino_mae_step(
                global_input, local_input, self.global_step, global_ori, local_ori)
        elif self.mode == 'msn_manual_optim': 
            loss: torch.Tensor = self._train_dino_step(
                global_input, local_input, self.global_step)
            opt = self.optimizers()
            sched = self.lr_schedulers()
            loss.backward()
            if (self.global_step+1) % 4 == 0:
                with torch.no_grad():
                    self.model.msn.prototypes.grad.data = AllReduceSum.apply(self.model.msn.prototypes.grad.data)
                torch.nn.utils.clip_grad_norm_(self.model.student.parameters(), 0.3)
                opt.step()
                opt.zero_grad()
                sched.step()
            
        self.log('global_step', float(self.global_step))
        
        return {"loss": loss}

    def _train_dino_step(
        self, 
        global_input, 
        local_input, 
        global_step
    ):
        loss = self.model(global_input, local_input, global_step)
        self._log_metric('train_loss', global_step, [loss])
        return loss

    def _train_dino_class_step(
        self, 
        global_input, 
        local_input,
        batch_idx, 
        label
    ):
        loss_d, loss_c, pred = self.model(
            global_input, local_input, batch_idx, label)
        self._log_metric('dino_loss', batch_idx, [loss_d])
        self._log_metric('class_loss', batch_idx, [loss_c])
        self._log_metric('train_acc', batch_idx, [pred, label[label!=-1][:len(pred)]])
        loss = loss_d + loss_c
        return loss
    
    def _train_dino_mae_step(
        self, 
        global_input, 
        local_input, 
        batch_idx,
        global_ori,
        local_ori
    ):
        loss, loss_log = self.model(global_input, local_input, batch_idx, global_ori, local_ori)
        self._log_metric('train_loss', batch_idx, [loss])
        self.log_dict(loss_log, on_step=True, on_epoch=False)
        return loss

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

class AllReduceSum(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x):
        if (
            dist.is_available()
            and dist.is_initialized()
            and (dist.get_world_size() > 1)
        ):
            x = x.contiguous()
            dist.all_reduce(x)
        return x

    @staticmethod
    def backward(ctx, grads):
        return 