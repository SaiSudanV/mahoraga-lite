"""
LiquidFormer — Full Model Assembly.

Combines:
  - Token embedding (with optional weight tying to LM head)
  - N × LiquidFormer blocks (attention + LTC)
  - Final RMSNorm
  - Language model head (logits)

Supports:
  - Gradient checkpointing for memory-efficient training
  - KV-cache for efficient autoregressive generation
  - from_config() and from_pretrained() constructors
"""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from typing import Optional, Tuple, List, Dict
import os
import json

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ModelConfig

from .attention import precompute_rope_freqs
from .liquid_block import LiquidFormerBlock
from .normalization import RMSNorm


class LiquidFormer(nn.Module):
    """
    LiquidFormer Language Model.
    
    A hybrid architecture using Liquid Time-Constant cells in place of 
    standard FFN layers, combined with Grouped-Query Attention and RoPE.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # ── Token Embedding ─────────────────────────────────────────────────
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)

        # ── LiquidFormer Blocks ─────────────────────────────────────────────
        self.blocks = nn.ModuleList([
            LiquidFormerBlock(
                d_model=config.d_model,
                n_heads=config.n_heads,
                n_kv_heads=config.n_kv_heads,
                ltc_hidden=config.ltc_hidden,
                ltc_steps=config.ltc_steps,
                ltc_step_size=config.ltc_step_size,
                dropout=config.dropout,
            )
            for _ in range(config.n_layers)
        ])

        # ── Final Norm + LM Head ───────────────────────────────────────────
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: share embedding and LM head weights
        if config.weight_tying:
            self.lm_head.weight = self.token_emb.weight

        # ── Precompute RoPE frequencies ─────────────────────────────────────
        head_dim = config.d_model // config.n_heads
        self.register_buffer(
            "rope_freqs",
            precompute_rope_freqs(head_dim, config.context_len * 2, config.rope_base),
            persistent=False,
        )

        # Gradient checkpointing flag
        self.use_gradient_checkpointing = config.gradient_checkpointing

        self._init_weights()
        self._print_params()

    def _init_weights(self):
        """Initialize weights with scaled normal distribution."""
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
        if not self.config.weight_tying:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def _print_params(self):
        """Print parameter count."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"LiquidFormer initialized:")
        print(f"  Total parameters:     {total:>12,}")
        print(f"  Trainable parameters: {trainable:>12,}")
        print(f"  Layers: {self.config.n_layers}, d_model: {self.config.d_model}")
        print(f"  Heads: {self.config.n_heads}Q / {self.config.n_kv_heads}KV")
        print(f"  LTC hidden: {self.config.ltc_hidden}, steps: {self.config.ltc_steps}")

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List]]:
        """
        Forward pass.
        
        Args:
            input_ids: (batch, seq_len) token IDs
            targets: (batch, seq_len) target token IDs for loss computation
            kv_caches: list of (k_cache, v_cache) per layer for generation
            
        Returns:
            logits: (batch, seq_len, vocab_size)
            loss: scalar loss if targets provided, else None
            new_kv_caches: updated KV caches
        """
        batch, seq_len = input_ids.shape

        # Token embeddings
        x = self.token_emb(input_ids)  # (batch, seq_len, d_model)

        # Pass through all blocks
        new_kv_caches = []
        for i, block in enumerate(self.blocks):
            kv_cache = kv_caches[i] if kv_caches is not None else None

            if self.use_gradient_checkpointing and self.training:
                # Gradient checkpointing saves memory at the cost of recomputation
                x, new_kv = grad_checkpoint(
                    block, x, self.rope_freqs, kv_cache, None,
                    use_reentrant=False,
                )
            else:
                x, new_kv = block(x, self.rope_freqs, kv_cache=kv_cache)

            new_kv_caches.append(new_kv)

        # Final norm
        x = self.final_norm(x)

        # LM Head → logits
        logits = self.lm_head(x)  # (batch, seq_len, vocab_size)

        # Compute loss if targets provided
        loss = None
        if targets is not None:
            # Shift: predict next token
            shift_logits = logits[:, :-1, :].contiguous()
            shift_targets = targets[:, 1:].contiguous()
            loss = nn.functional.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_targets.view(-1),
                ignore_index=-1,  # Padding token
            )

        return logits, loss, new_kv_caches

    def get_num_params(self, non_embedding: bool = True) -> int:
        """Count parameters, optionally excluding embeddings."""
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.token_emb.weight.numel()
        return n_params

    def get_ltc_stats(self) -> List[Dict]:
        """
        Collect tau statistics from all LTC cells.
        Used by the Neural Schema Update analyzer.
        """
        stats = []
        for i, block in enumerate(self.blocks):
            tau_stats = block.ltc_cell.get_tau_stats()
            tau_stats["layer"] = i
            stats.append(tau_stats)
        return stats

    # ── Serialization ───────────────────────────────────────────────────────

    def save_pretrained(self, save_dir: str, config: Optional[ModelConfig] = None):
        """Save model weights and config."""
        os.makedirs(save_dir, exist_ok=True)
        # Save weights
        torch.save(self.state_dict(), os.path.join(save_dir, "model.pt"))
        # Save config
        cfg = config or self.config
        with open(os.path.join(save_dir, "config.json"), "w") as f:
            json.dump(cfg.__dict__, f, indent=2)
        print(f"Model saved to {save_dir}")

    @classmethod
    def from_pretrained(cls, load_dir: str, device: str = "cpu") -> "LiquidFormer":
        """Load model from saved weights and config."""
        with open(os.path.join(load_dir, "config.json")) as f:
            config_dict = json.load(f)
        config = ModelConfig(**config_dict)
        model = cls(config)
        state_dict = torch.load(
            os.path.join(load_dir, "model.pt"),
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(state_dict)
        return model.to(device)

    @classmethod
    def from_config(cls, config: ModelConfig) -> "LiquidFormer":
        """Create a new model from config."""
        return cls(config)
