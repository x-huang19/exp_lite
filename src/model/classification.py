from typing import Dict
from importlib import import_module
from collections import OrderedDict

import torch
import torch.nn as nn
from torch import Tensor
from omegaconf import DictConfig
from src.utils import print
from hydra.utils import instantiate
from pytorch_lightning import LightningModule


class ClassificationModel(LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.pipeline = nn.ModuleDict()
        self.register_buffer('step', torch.tensor(0, dtype=torch.long))

    @staticmethod
    def build(
        cfg: DictConfig, 
        checkpoint: str, 
        **kwargs):
        model = ClassificationModel()
        for module in cfg['model']:
            config = cfg[module]['config']
            package, name = config._target_.rsplit('.', maxsplit=1)
            module_class = getattr(import_module(package), name[:-6])
            print(f'{module}: {module_class}')
            config = instantiate(config)
            model.pipeline[module] = module_class(config)
        print(f'model pipeline: {list(model.pipeline)}')

        offset = kwargs['offset']
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location='cpu')
            sd = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                sd[k[6:]] = v
            if 'loss.fc_weights' not in sd:
                print('checkpoint do not have loss.fc_weights')
            elif sd['loss.fc_weights'].shape != model.pipeline['loss'].fc_weights.shape:
                assert sd['loss.fc_weights'].shape[1] == model.pipeline['loss'].fc_weights.shape[1]
                if offset < 0:
                    print(f"checkpoint classes {sd['loss.fc_weights'].shape[0]} != model classes {model.pipeline['loss'].fc_weights.shape[0]}, omit pretrained weight, make sure in finetune stage")
                    sd.pop('loss.fc_weights')
                else:
                    target_spk_num = model.pipeline['loss'].fc_weights.shape[0]
                    new_weights = sd['loss.fc_weights'][offset:offset+target_spk_num, :]
                    sd['loss.fc_weights'] = new_weights
                    print(f'use {offset}-{offset+target_spk_num} weights')
            keys = model.load_state_dict(sd, strict=False)
            print(f'Model load checkpoint {checkpoint} with {keys}')
        return model

    def build_optimizer(
        self,
        cfg: DictConfig
    ):
        param_groups = []
        for name, module in self.pipeline.items():
            opt_cfg = getattr(cfg, f'model.{name}.optim', None)
            if opt_cfg is not None:
                param_groups.append(
                    {'params': module.parameters(), **opt_cfg}
                )
            else:
                param_groups.append({'params': module.parameters()})
        optimizer = instantiate(cfg.optim.algo, params=param_groups)
        scheduler = {
            "scheduler": instantiate(cfg.optim.schedule.scheduler, optimizer=optimizer),
            "monitor": cfg.optim.schedule.monitor,
            "interval": cfg.optim.schedule.interval,
            "frequency": cfg.optim.schedule.frequency,
            "name": cfg.optim.schedule.name,
        }
        scheduler = {k: v for k, v in scheduler.items() if v is not None}
        if cfg.load_optim and cfg.checkpoint:
            ckpt = torch.load(cfg.checkpoint, map_location='cpu')
            optimizer.load_state_dict(ckpt['optimizer_states'][0])
            scheduler['scheduler'].load_state_dict(ckpt['lr_schedulers'][0])
        return optimizer, scheduler        

    def forward(self, batch: Dict):
        # data: {'data': Tensor, 'label': Tensor, ...}
        for name, module in self.pipeline.items():
            batch = module(batch)
        return batch
