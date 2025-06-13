from typing import OrderedDict

import numpy as np
import torch
import torch.nn as nn
from src.utils import print


def cosine_scheduler(base_value, final_value, total_iters, warmup_iters=0, start_warmup_value=0):
    warmup_schedule = np.array([])
    if warmup_iters > 0:
        warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters)

    iters = np.arange(total_iters - warmup_iters) + 1
    schedule = final_value + 0.5 * (base_value - final_value) * (1 + np.cos(np.pi * iters / len(iters)))

    schedule = np.concatenate((warmup_schedule, schedule))
    assert len(schedule) == total_iters, f'{len(schedule)}, {total_iters}'
    return schedule

def cosine_scheduler_v2(base_value, final_value, total_iters, iters_stage1, iters_stage2, warmup_iters=0, start_warmup_value=0):
    warmup_schedule = np.array([])
    if warmup_iters > 0:
        warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters)

    iters_s1 = np.arange(iters_stage1)
    schedule_s1 = final_value + 0.5 * (base_value - final_value) * (1 + np.cos(np.pi * iters_s1 / len(iters_s1)))
    iters_s2 = np.arange(iters_stage2 + 1)
    schedule_s2 = final_value + 0.5 * (base_value - final_value) * (1 + np.cos(np.pi * iters_s2 / len(iters_s2)))

    schedule = np.concatenate((warmup_schedule, schedule_s1, schedule_s2))
    assert len(schedule) == total_iters, f'{len(schedule)}, {total_iters}'
    return schedule

def transfer_checkpoint(src, src_ckpt, dst, dst_ckpt, modules):
    if src == 'dino' and dst == 'classification':
        ckpt = torch.load(src_ckpt, map_location='cpu')
        sd = ckpt['state_dict']
        new_sd = OrderedDict()
        for key in sd:
            try:
                _, branch, module, p = key.split('.', maxsplit=3)
            except:
                continue
            if branch == 'teacher':
                if module in modules:
                    new_sd[f'model.{module}.{p}'] = sd[key]
        torch.save({'state_dict': new_sd}, dst_ckpt)
    else:
        raise ValueError(f'invalid src and dst pairs: {src} {dst}')

class FreezerPlugin:
    def __init__(
        self,
        module: nn.Module,
        freeze_steps: int
    ):
        self.module = module
        self.freeze_steps = freeze_steps
        self.active = True
    
    def step(self, step: int):
        if self.active:
            if step <= self.freeze_steps:
                self.module.requires_grad_(False)
            else:
                self.module.requires_grad_(True)
                self.active = False

class SchedulerPlugin:
    def __init__(
        self,
        param,
        scheduler,
        **kwargs
    ):
        self.param = param
        self.scheduler = self.get_scheduler(scheduler, kwargs)
    
    def step(self, step: int):
        self.param = self.scheduler[step]
    
    def get_scheduler(self, scheduler, **kwargs):
        if scheduler == 'linear':
            start = kwargs['start']
            linear = kwargs['linear']
            stop = kwargs['stop']
            steps = kwargs['steps']

            return np.concatenate([
                np.linspace(start, stop, linear), 
                np.linspace(stop, stop, steps - linear + 1)
            ])
        else:
            raise ValueError(f'invalid scheduler: {scheduler}')