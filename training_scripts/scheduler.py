"""
Learning Rate Scheduler.

Implements cosine decay with linear warmup, matching the standard
LLM pre-training schedule.
"""

import math


class CosineWarmupScheduler:
    """
    Cosine annealing with linear warmup.
    
    Schedule:
      steps 0 → warmup_steps:     linear ramp from 0 to peak LR
      steps warmup → max_steps:    cosine decay from peak LR to min LR
    """

    def __init__(
        self,
        optimizer,
        warmup_steps: int = 2000,
        max_steps: int = 100000,
        peak_lr: float = 3e-4,
        min_lr: float = 3e-5,
    ):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.peak_lr = peak_lr
        self.min_lr = min_lr
        self.current_step = 0

    def get_lr(self, step: int = None) -> float:
        """Compute learning rate for a given step."""
        if step is None:
            step = self.current_step

        if step < self.warmup_steps:
            # Linear warmup
            return self.peak_lr * (step + 1) / self.warmup_steps
        elif step >= self.max_steps:
            return self.min_lr
        else:
            # Cosine decay
            progress = (step - self.warmup_steps) / (self.max_steps - self.warmup_steps)
            cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            return self.min_lr + (self.peak_lr - self.min_lr) * cosine_factor

    def step(self):
        """Update learning rate for all parameter groups."""
        lr = self.get_lr(self.current_step)
        for group in self.optimizer.param_groups:
            # Scale relative to peak LR (preserves per-group LR ratios)
            ratio = group.get("lr", self.peak_lr) / self.peak_lr if self.current_step == 0 else 1.0
            if self.current_step == 0:
                group["_lr_ratio"] = group.get("lr", self.peak_lr) / self.peak_lr
            group["lr"] = lr * group.get("_lr_ratio", 1.0)
        self.current_step += 1
        return lr

    def state_dict(self) -> dict:
        return {"current_step": self.current_step}

    def load_state_dict(self, state: dict):
        self.current_step = state["current_step"]
