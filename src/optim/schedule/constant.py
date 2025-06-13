import math

import torch


class ConstantScheduler:
    def __init__(
        self,
        lr: float = 1e-4,
        lr_init: float = 1e-8,
        warmup_steps: int = 1000
    ):
        self.lr = lr
        self.warmup_steps = warmup_steps

        # warmup_stage lin_space
        self.warmup_stage= (
            torch.linspace(
                lr_init, 
                lr, 
                steps=warmup_steps
            ).cpu().tolist()
        )

    def __call__(self, step_count: int):
        if step_count < self.warmup_steps:
            desired_lr = self.warmup_stage[step_count]
        else:
            desired_lr = self.lr

        factor = desired_lr / self.lr
        return factor
