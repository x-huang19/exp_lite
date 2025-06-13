import numpy as np

class CosineSchedulerV2:
    def __init__(
        self,
        init_lr, base_lr, final_lr,
        warmup_steps, stage1_steps,
        stage2_steps, max_steps
    ):
        self.base_lr = base_lr

        warmup_schedule = np.array([])
        if warmup_steps > 0:
            warmup_schedule = np.linspace(init_lr, base_lr, warmup_steps)
        schedule_fn = lambda iters: final_lr + 0.5 * (base_lr - final_lr) * (1 + np.cos(np.pi * iters / len(iters)))
        iters_stage1 = np.arange(stage1_steps-warmup_steps)
        schedule_stage1 = schedule_fn(iters_stage1)
        iters_stage2 = np.arange(stage2_steps+1)
        schedule_stage2 = schedule_fn(iters_stage2)

        self.schedule = np.concatenate((warmup_schedule, schedule_stage1, schedule_stage2))
        assert len(self.schedule) == max_steps + 1, \
            f"len(self.schedule) != max_steps+1: {len(self.schedule)}, {max_steps+1}"

    def __call__(self, step):
        return self.schedule[step] / self.base_lr