"""
LiquidFormer Configuration System.

Dataclass-based configs with presets for small (test), Phase 1 (~85M), and Phase 3 (~0.5B).
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    # Vocabulary & context
    vocab_size: int = 32000
    context_len: int = 1024

    # Transformer dimensions
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 2          # Grouped-Query Attention (GQA)
    head_dim: int = 64           # d_model // n_heads

    # LTC cell
    ltc_hidden: int = 512        # Hidden dim inside LTC (= d_model for Phase 1)
    ltc_steps: int = 3           # ODE Euler integration steps
    ltc_step_size: float = 0.1   # Delta t for ODE solver

    # Regularisation
    dropout: float = 0.1
    weight_tying: bool = True    # Tie embedding ↔ LM-head weights
    
    # Advanced
    rope_base: float = 10000.0
    gradient_checkpointing: bool = False

    def __post_init__(self):
        # Keep head_dim consistent
        if self.n_heads > 0:
            self.head_dim = self.d_model // self.n_heads


@dataclass
class DataConfig:
    data_dir: str = "data"
    tokenizer_path: str = "tokenizer/liquid_tokenizer"
    max_seq_len: int = 1024


@dataclass
class TrainingConfig:
    # Steps & LR
    max_steps: int = 100_000
    warmup_steps: int = 2_000
    learning_rate: float = 3e-4
    min_lr: float = 3e-5

    # Batch & gradient
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    max_grad_norm: float = 1.0

    # Adam
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95

    # Precision & hardware
    mixed_precision: str = "fp16"   # "fp16", "bf16", or "none"
    num_workers: int = 4

    # Intervals
    eval_interval: int = 500
    save_interval: int = 500
    log_interval: int = 10

    # Paths
    output_dir: str = "checkpoints"
    log_dir: str = "logs"

    # Eval
    eval_iters: int = 50


@dataclass
class LiquidFormerConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


# ─────────────────────────────────────────────
# Presets
# ─────────────────────────────────────────────

def get_small_config() -> LiquidFormerConfig:
    """
    Tiny model for quick local validation (~3M params).
    Runs on CPU in seconds.
    """
    cfg = LiquidFormerConfig()
    cfg.model.d_model = 64
    cfg.model.n_layers = 2
    cfg.model.n_heads = 4
    cfg.model.n_kv_heads = 2
    cfg.model.ltc_hidden = 64
    cfg.model.ltc_steps = 2
    cfg.model.context_len = 128
    cfg.training.max_steps = 100
    cfg.training.eval_interval = 50
    cfg.training.save_interval = 50
    cfg.training.log_interval = 5
    cfg.training.batch_size = 2
    cfg.training.gradient_accumulation_steps = 1
    return cfg


def get_phase1_config() -> LiquidFormerConfig:
    """
    Phase 1: Foundation model (~85M params).
    Trains on Colab T4 / Kaggle T4 x2 in 12-16 hours.

    Parameter breakdown (approx):
      Embedding:  32000 × 512       =  16.4M
      Attention:  512 × (8+2+2) × 64 × 8 layers ≈ 21M
      LTC cells:  512 × 512 × 4  × 8 layers     ≈ 8.4M  (input/hidden/output/tau)
      LM head:    tied with embedding             =  0M extra
      Norms, bias:                                ≈  1M
      Total:                                      ≈ 47-85M
    """
    cfg = LiquidFormerConfig()
    cfg.model.vocab_size = 32000
    cfg.model.context_len = 1024
    cfg.model.d_model = 512
    cfg.model.n_layers = 8
    cfg.model.n_heads = 8
    cfg.model.n_kv_heads = 2
    cfg.model.ltc_hidden = 512       # ← matches d_model: key for 85M target
    cfg.model.ltc_steps = 3
    cfg.model.dropout = 0.1
    cfg.training.max_steps = 100_000
    cfg.training.warmup_steps = 2_000
    cfg.training.learning_rate = 3e-4
    cfg.training.min_lr = 3e-5
    cfg.training.batch_size = 8
    cfg.training.gradient_accumulation_steps = 4
    cfg.training.eval_interval = 500
    cfg.training.save_interval = 500
    cfg.training.log_interval = 10
    return cfg


def get_phase3_config() -> LiquidFormerConfig:
    """
    Phase 3: Scaled model (~0.5B params).
    Requires A100 80GB or multiple GPUs.

    Parameter breakdown (approx):
      Embedding:  32000 × 1024      =  32.8M
      Attention:  1024 × (16+4+4) × 64 × 24 layers ≈ 150M
      LTC cells:  1024 × 2048 × 4  × 24 layers     ≈ 200M
      LM head:    tied with embedding               =  0M extra
      Total:                                        ≈ 0.4-0.5B
    """
    cfg = LiquidFormerConfig()
    cfg.model.vocab_size = 32000
    cfg.model.context_len = 2048
    cfg.model.d_model = 1024
    cfg.model.n_layers = 24
    cfg.model.n_heads = 16
    cfg.model.n_kv_heads = 4
    cfg.model.ltc_hidden = 2048      # 2× d_model for Phase 3
    cfg.model.ltc_steps = 3
    cfg.model.dropout = 0.05
    cfg.training.max_steps = 500_000
    cfg.training.warmup_steps = 5_000
    cfg.training.learning_rate = 2e-4
    cfg.training.min_lr = 2e-5
    cfg.training.batch_size = 4
    cfg.training.gradient_accumulation_steps = 8
    cfg.training.eval_interval = 1000
    cfg.training.save_interval = 1000
    cfg.training.log_interval = 10
    return cfg
