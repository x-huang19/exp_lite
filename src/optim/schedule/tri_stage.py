import math

import torch


class TriStageScheduler:
    @staticmethod
    def round_ratio(ratio: float, left: float):
        assert ratio >= 0
        return min(ratio, left), max(left - ratio, 0.0)

    def __init__(
        self,
        max_steps: int = 100,
        warmup_stage_ratio: float = 0.1,
        constant_stage_ratio: float = 0.4,
        decay_stage_ratio: float = 0.5,
        initial_lr: float = 1e-6,
        base_lr: float = 1e-4,
        final_lr: float = 1e-6,
        decay_type: str = 'exp',
    ):
        warmup_stage_ratio, left = self.round_ratio(warmup_stage_ratio, 1)
        constant_stage_ratio, left = self.round_ratio(constant_stage_ratio, left)
        decay_stage_ratio, left = self.round_ratio(decay_stage_ratio, left)
        assert left == 0

        # stage computation
        self.max_steps = max_steps

        if self.max_steps is None:
            raise ValueError(
                "TriStage learning rate schedule requires setting `max_steps` "
                "in the trainer"
            )

        self.warmup_stage_steps = math.floor(max_steps * warmup_stage_ratio)
        self.constant_stage_steps = math.floor(max_steps * constant_stage_ratio)
        self.decay_stage_steps = math.floor(max_steps * decay_stage_ratio)
        self.initial_lr = initial_lr
        self.base_lr = base_lr
        self.final_lr = final_lr

        # warmup_stage lin_space
        self.warmup_stage_space = (
            torch.linspace(
                self.initial_lr, 
                self.base_lr, 
                steps=self.warmup_stage_steps
            ).cpu().numpy().tolist()
        )
        if decay_type == 'exp':
            self.decay_stage_space = (
                torch.logspace(
                    math.log(self.base_lr),
                    math.log(self.final_lr),
                    steps=self.decay_stage_steps + 2,
                    base=math.e,
                ).cpu().numpy().tolist()
            )
        elif decay_type == 'linear':
            self.decay_stage_space = (
                torch.linspace(
                    self.base_lr, 
                    self.final_lr, 
                    steps=self.decay_stage_steps + 2
                ).cpu().numpy().tolist()
            )

    def __call__(self, step_count: int):
        if step_count < self.warmup_stage_steps:
            desired_lr = self.warmup_stage_space[step_count]
        elif step_count <= self.warmup_stage_steps + self.constant_stage_steps:
            desired_lr = self.base_lr
        elif step_count <= self.max_steps:
            desired_lr = self.decay_stage_space[
                step_count - (self.warmup_stage_steps + self.constant_stage_steps)
            ]
        else:
            desired_lr = self.final_lr

        factor = desired_lr / self.base_lr
        return factor
