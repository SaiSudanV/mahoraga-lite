"""
LiquidFormer Block — Single transformer block with LTC dynamics.

Architecture (pre-norm):
  x → RMSNorm → GQ-Attention → + residual
    → RMSNorm → LTC Cell Bank → + residual
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple
from .attention import GroupedQueryAttention
from .ltc_cell import LTCCell
from .normalization import RMSNorm


class LiquidFormerBlock(nn.Module):
    """
    Single LiquidFormer block combining attention and LTC dynamics.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        ltc_hidden: int,
        ltc_steps: int = 3,
        ltc_step_size: float = 0.1,
        dropout: float = 0.0,
    ):
        super().__init__()

        # Pre-norm for attention
        self.attn_norm = RMSNorm(d_model)
        self.attention = GroupedQueryAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            dropout=dropout,
        )

        # Pre-norm for LTC (replaces FFN norm)
        self.ltc_norm = RMSNorm(d_model)
        self.ltc_cell = LTCCell(
            d_model=d_model,
            ltc_hidden=ltc_hidden,
            num_steps=ltc_steps,
            step_size=ltc_step_size,
            dropout=dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        rope_freqs: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass through one LiquidFormer block.
        
        Args:
            x: (batch, seq_len, d_model)
            rope_freqs: precomputed RoPE frequencies
            kv_cache: optional KV cache for inference
            mask: optional attention mask
            
        Returns:
            x: (batch, seq_len, d_model)
            new_kv_cache: updated KV cache
        """
        # Attention with residual
        residual = x
        x = self.attn_norm(x)
        x, new_kv_cache = self.attention(x, rope_freqs, kv_cache=kv_cache, mask=mask)
        x = residual + x

        # LTC dynamics with residual (replaces FFN)
        residual = x
        x = self.ltc_norm(x)
        x = self.ltc_cell(x)
        x = residual + x

        return x, new_kv_cache
