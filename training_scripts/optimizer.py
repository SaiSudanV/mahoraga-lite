"""
AdamW Optimizer Configuration.

Provides parameter grouping with weight decay exclusions
and optional LTC-specific learning rate settings.
"""

import torch
from typing import Optional

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TrainingConfig


def create_optimizer(
    model: torch.nn.Module,
    config: TrainingConfig,
    ltc_lr_multiplier: float = 1.0,
) -> torch.optim.AdamW:
    """
    Create AdamW optimizer with proper parameter grouping.
    
    Groups:
      1. Regular parameters with weight decay
      2. Bias, norm, and embedding parameters WITHOUT weight decay
      3. LTC tau parameters with optional separate LR (for self-improvement)
    
    Args:
        model: the LiquidFormer model
        config: training configuration
        ltc_lr_multiplier: multiply LR for LTC tau params (Tier 3 tuning)
    """
    # Separate parameters into groups
    decay_params = []
    no_decay_params = []
    tau_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # LTC tau parameters get their own group
        if "tau_bias" in name or "tau_net" in name:
            tau_params.append(param)
        # No weight decay for biases, norms, and embeddings
        elif param.dim() < 2 or "norm" in name or "emb" in name or "bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {
            "params": decay_params,
            "weight_decay": config.weight_decay,
            "lr": config.learning_rate,
        },
        {
            "params": no_decay_params,
            "weight_decay": 0.0,
            "lr": config.learning_rate,
        },
        {
            "params": tau_params,
            "weight_decay": 0.0,
            "lr": config.learning_rate * ltc_lr_multiplier,
            "name": "ltc_tau",
        },
    ]

    # Filter empty groups
    param_groups = [g for g in param_groups if g["params"]]

    optimizer = torch.optim.AdamW(
        param_groups,
        betas=(config.beta1, config.beta2),
        eps=1e-8,
        fused=torch.cuda.is_available(),  # Faster on CUDA
    )

    total = sum(p.numel() for g in param_groups for p in g["params"])
    decay_count = sum(p.numel() for p in decay_params)
    tau_count = sum(p.numel() for p in tau_params)
    print(f"Optimizer: {total:,} params | {decay_count:,} with decay | {tau_count:,} tau params")

    return optimizer
