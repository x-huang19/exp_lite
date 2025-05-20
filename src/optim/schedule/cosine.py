import numpy as np

class CosineScheduler:
    def __init__(
        self,
        base_lr, 
        init_lr,
        final_lr, 
        max_steps, 
        warmup_steps,
    ):
        self.base_lr = base_lr
        self.schedule = self.get_schedule(init_lr, base_lr, final_lr, max_steps, warmup_steps)

    def get_schedule(self, init, base, final, max_steps, warmup_steps):
        warmup_schedule = np.array([])
        if warmup_steps > 0:
            warmup_schedule = np.linspace(init, base, warmup_steps)

        iters = np.arange(max_steps - warmup_steps + 1)
        schedule = final + 0.5 * (base - final) * (1 + np.cos(np.pi * iters / len(iters)))

        schedule = np.concatenate((warmup_schedule, schedule))
        assert len(schedule) == max_steps + 1, \
            f"len(self.schedule) != max_steps+1: {len(schedule)}, {max_steps+1}"
        return schedule

    def __call__(self, step):
        return self.schedule[step] / self.base_lr