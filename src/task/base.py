from abc import abstractmethod
from pathlib import Path
from typing import Optional
from collections import ChainMap

import torch
import pytorch_lightning as pl
import torch.distributed as dist
from omegaconf import OmegaConf, DictConfig
from src.data.training_batch import SpeakerClassificationDataBatch
from src.eval import cosine_similarity
from src.utils import calc_eer, calc_minDCF, get_world_size, get_rank

class BaseTask(pl.LightningModule):
    def __init__(
        self,
        hyperparameter_config: DictConfig
    ):
        super().__init__()

        # created by set_methods
        self.model: pl.LightningModule = None
        self.optimizer = None
        self.scheduler = None
        self.trials = None

        # log hyperparameters
        self.save_hyperparameters(OmegaConf.to_container(hyperparameter_config))

    def set_model(self, model: pl.LightningModule):
        self.model = model

    def set_optimizer(self, optimizer: torch.optim.Optimizer):
        self.optimizer = optimizer

    def set_lr_scheduler(self, scheduler: torch.optim.lr_scheduler._LRScheduler):
        self.scheduler = scheduler

    def set_trials(self, trials: str):
        if Path(trials).exists():
            self.trials = [line.strip().split() for line in open(trials)]
            for line in self.trials:
                assert len(line) == 3, 'trials must have labels'
            print(f'load {trials} with {len(self.trials)} pairs')
        else:
            print(f'{trials} does not exists')

    @abstractmethod
    def generate_example_input(
        self, 
        include_batch_dimension: bool, 
        batch_size: Optional[int] = None
    ):
        pass

    def configure_optimizers(self):
        return [self.optimizer], [self.scheduler]

    # def on_train_start(self) -> None:
    #     self.model.on_train_start()

    # def on_after_backward(self) -> None:
    #     self.model.on_after_backward(self.global_step)
    
    # def on_train_batch_end(self, *args, **kwargs) -> None:
    #     self.model.on_train_batch_end(*args, **kwargs)