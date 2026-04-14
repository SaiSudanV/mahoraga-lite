"""
LiquidFormer Training Loop.

Full training pipeline with:
  - Mixed precision (FP16/BF16)
  - Gradient accumulation
  - Gradient checkpointing
  - Periodic evaluation and checkpointing
  - Logging (console + JSON for analyzer)
"""

import os
import sys
import time
import json
import math

import torch
import torch.nn as nn
from torch.amp import autocast
from torch.cuda.amp import GradScaler
from tqdm import tqdm
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import LiquidFormerConfig
from architecture.liquidformer import LiquidFormer
from data.dataset import create_dataloaders
from training_scripts.optimizer import create_optimizer
from training_scripts.scheduler import CosineWarmupScheduler
from training_scripts.multi_gpu_patch import apply_super_patch


class Trainer:
    """
    Training engine for LiquidFormer.
    
    Handles the full training loop including mixed precision,
    gradient accumulation, evaluation, checkpointing, and metric logging.
    """

    def __init__(
        self,
        config: LiquidFormerConfig,
        model: Optional[LiquidFormer] = None,
        resume_from: Optional[str] = None,
    ):
        self.config = config
        self.tc = config.training
        self.device = self._get_device()

        # Build or load model
        if model is not None:
            self.model = model.to(self.device)
        elif resume_from:
            print(f"Resuming from {resume_from}")
            self.model = LiquidFormer.from_pretrained(resume_from, device=str(self.device))
        else:
            self.model = LiquidFormer.from_config(config.model).to(self.device)

        self.is_parallel = False
        if torch.cuda.device_count() > 1:
            self.model = apply_super_patch(self.model)
            self.is_parallel = True

        # Optimizer and scheduler
        self.optimizer = create_optimizer(self.model, self.tc)
        self.scheduler = CosineWarmupScheduler(
            self.optimizer,
            warmup_steps=self.tc.warmup_steps,
            max_steps=self.tc.max_steps,
            peak_lr=self.tc.learning_rate,
            min_lr=self.tc.min_learning_rate,
        )

        # Mixed precision
        self.use_amp = self.tc.mixed_precision != "fp32" and torch.cuda.is_available()
        self.scaler = GradScaler(enabled=self.use_amp)
        self.amp_dtype = torch.bfloat16 if self.tc.mixed_precision == "bf16" else torch.float16

        # Compile model (PyTorch 2.x)
        if getattr(self.tc, "compile_model", False) and hasattr(torch, "compile"):
            print("Compiling model with torch.compile()...")
            self.model = torch.compile(self.model)

        # Logging
        os.makedirs(self.tc.output_dir, exist_ok=True)
        os.makedirs(self.tc.log_dir, exist_ok=True)
        self.log_file = os.path.join(self.tc.log_dir, "training_log.jsonl")
        self.metrics_history = []

        # State
        self.global_step = 0
        self.best_val_loss = float("inf")

    def _get_device(self) -> torch.device:
        if torch.cuda.is_available():
            device = torch.device("cuda")
            print(f"Using GPU: {torch.cuda.get_device_name(0)}")
            print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            device = torch.device("cpu")
            print("Using CPU (training will be slow)")
        return device

    def train(self, data_path: str):
        """
        Main training loop.
        
        Args:
            data_path: path to processed training data
        """
        # Create dataloaders
        micro_batch = max(1, self.tc.batch_size // self.tc.gradient_accumulation_steps)
        train_loader, val_loader = create_dataloaders(
            data_path,
            seq_length=self.config.model.context_len,
            batch_size=micro_batch,
            num_workers=self.config.data.num_workers,
        )

        print(f"\n{'='*60}")
        print(f"Training LiquidFormer")
        print(f"{'='*60}")
        print(f"  Steps: {self.tc.max_steps:,}")
        print(f"  Batch size: {self.tc.batch_size} (micro={micro_batch} x accum={self.tc.gradient_accumulation_steps})")
        print(f"  Peak LR: {self.tc.learning_rate}")
        print(f"  Mixed precision: {self.tc.mixed_precision}")
        print(f"  Device: {self.device}")
        print(f"{'='*60}\n")

        self.model.train()
        train_iter = iter(train_loader)
        accumulated_loss = 0.0
        step_start = time.time()

        pbar = tqdm(range(self.global_step, self.tc.max_steps), desc="Training")

        for step in pbar:
            self.global_step = step

            # ── Gradient accumulation loop ──────────────────────────────
            self.optimizer.zero_grad(set_to_none=True)

            for micro_step in range(self.tc.gradient_accumulation_steps):
                try:
                    input_ids, targets = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader)
                    input_ids, targets = next(train_iter)

                input_ids = input_ids.to(self.device)
                targets = targets.to(self.device)

                # Forward with mixed precision
                with autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                    _, loss, _ = self.model(input_ids, targets=targets)
                    if loss.dim() > 0:
                        loss = loss.mean()
                    loss = loss / self.tc.gradient_accumulation_steps

                # Backward
                self.scaler.scale(loss).backward()
                accumulated_loss += loss.item()

            # ── Gradient clipping + optimizer step ──────────────────────
            if self.tc.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                grad_norm = nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.tc.grad_clip
                ).item()
            else:
                grad_norm = 0.0

            self.scaler.step(self.optimizer)
            self.scaler.update()
            lr = self.scheduler.step()

            # ── Logging ─────────────────────────────────────────────────
            if step % self.tc.log_interval == 0:
                step_time = time.time() - step_start
                tokens_per_sec = (self.tc.batch_size * self.config.model.context_len) / max(step_time, 1e-6)

                metrics = {
                    "step": step,
                    "loss": accumulated_loss,
                    "lr": lr,
                    "grad_norm": grad_norm,
                    "tokens_per_sec": tokens_per_sec,
                    "time": step_time,
                }

                pbar.set_postfix(
                    loss=f"{accumulated_loss:.4f}",
                    lr=f"{lr:.2e}",
                    tok_s=f"{tokens_per_sec:.0f}",
                )

                self._log_metrics(metrics)
                self.metrics_history.append(metrics)
                accumulated_loss = 0.0
                step_start = time.time()

            # ── Evaluation ──────────────────────────────────────────────
            if step > 0 and step % self.tc.eval_interval == 0:
                val_loss = self.evaluate(val_loader)
                print(f"\n  Step {step}: val_loss = {val_loss:.4f} | best = {self.best_val_loss:.4f}")

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint("best")
                    print(f"  New best! Saved checkpoint.")

                self.model.train()

            # ── Periodic checkpoint ─────────────────────────────────────
            if step > 0 and step % self.tc.save_interval == 0:
                self.save_checkpoint(f"step_{step}")

        # Final save
        self.save_checkpoint("final")
        print(f"\nTraining complete! Best val loss: {self.best_val_loss:.4f}")

    @torch.no_grad()
    def evaluate(self, val_loader) -> float:
        """Run evaluation and return average loss."""
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        for input_ids, targets in val_loader:
            input_ids = input_ids.to(self.device)
            targets = targets.to(self.device)

            with autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                _, loss, _ = self.model(input_ids, targets=targets)
                if loss.dim() > 0:
                    loss = loss.mean()

            total_loss += loss.item()
            n_batches += 1

            if n_batches >= getattr(self.tc, 'eval_iters', 50):
                break

        return total_loss / max(n_batches, 1)

    def save_checkpoint(self, name: str):
        """Save full training state."""
        save_dir = os.path.join(self.tc.output_dir, name)
        os.makedirs(save_dir, exist_ok=True)

        # Save model
        model_to_save = self.model.module if self.is_parallel else self.model
        model_to_save.save_pretrained(save_dir, config=self.config.model)

        # Save training state
        state = {
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "config": self.config._to_dict(),
        }
        torch.save(state, os.path.join(save_dir, "training_state.pt"))

        # Save LTC stats for analyzer
        ltc_stats = model_to_save.get_ltc_stats()
        with open(os.path.join(save_dir, "ltc_stats.json"), "w") as f:
            json.dump(ltc_stats, f, indent=2)

    def _log_metrics(self, metrics: dict):
        """Append metrics to JSONL log file."""
        with open(self.log_file, "a") as f:
            f.write(json.dumps(metrics) + "\n")


def train_model(
    config: Optional[LiquidFormerConfig] = None,
    data_path: str = "data/processed",
    resume_from: Optional[str] = None,
):
    """
    Convenience function to train a model.
    
    Args:
        config: model/training config (uses Phase 1 defaults if None)
        data_path: path to processed training data
        resume_from: checkpoint directory to resume from
    """
    from config import get_phase1_config

    if config is None:
        config = get_phase1_config()

    trainer = Trainer(config, resume_from=resume_from)
    trainer.train(data_path)
    return trainer


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train LiquidFormer")
    parser.add_argument("--data", default="data/processed", help="Path to processed training data")
    parser.add_argument("--resume", default=None, help="Checkpoint to resume from")
    parser.add_argument("--small", action="store_true", help="Use small config for testing")
    args = parser.parse_args()

    if args.small:
        from config import get_small_config
        config = get_small_config()
        config.training.max_steps = 100
        config.training.eval_interval = 50
        config.training.save_interval = 50
        config.training.log_interval = 5
    else:
        from config import get_phase1_config
        config = get_phase1_config()

    train_model(config=config, data_path=args.data, resume_from=args.resume)
