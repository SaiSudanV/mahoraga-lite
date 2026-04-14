"""
Grouped-Query Attention with Rotary Positional Embeddings (RoPE).

Key features:
  - Grouped-Query Attention: 12 Q-heads share 4 KV-heads (3:1 ratio)
    → 3x memory savings during inference vs standard MHA
  - RoPE: rotation-based positional encoding applied to Q and K
    → Generalizes to longer sequences than trained on
  - KV-Cache: efficient autoregressive generation
  - Flash Attention: uses PyTorch's scaled_dot_product_attention
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


# ── Rotary Positional Embeddings ────────────────────────────────────────────

def precompute_rope_freqs(
    dim: int, max_seq_len: int, base: float = 10000.0, device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    Precompute the complex exponential frequencies for RoPE.
    
    Args:
        dim: head dimension (must be even)
        max_seq_len: maximum sequence length to precompute for
        base: base frequency for the sinusoidal pattern

    Returns:
        Complex tensor of shape (max_seq_len, dim // 2)
    """
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
    t = torch.arange(max_seq_len, device=device)
    freqs = torch.outer(t, freqs)  # (max_seq_len, dim // 2)
    # Return as complex: cos(theta) + i*sin(theta)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rope(
    x: torch.Tensor, freqs: torch.Tensor
) -> torch.Tensor:
    """
    Apply rotary positional embedding to a tensor.
    
    Args:
        x: (batch, seq_len, n_heads, head_dim)
        freqs: (seq_len, head_dim // 2) complex tensor
    
    Returns:
        Rotated tensor, same shape as x
    """
    # Reshape x to complex: treat pairs of values as (real, imag)
    x_complex = torch.view_as_complex(
        x.float().reshape(*x.shape[:-1], -1, 2)
    )
    # Broadcast freqs: (1, seq_len, 1, head_dim//2)
    freqs = freqs.unsqueeze(0).unsqueeze(2)
    # Element-wise complex multiplication = rotation
    x_rotated = torch.view_as_real(x_complex * freqs).flatten(-2)
    return x_rotated.type_as(x)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    Repeat KV heads to match the number of query heads.
    
    Args:
        x: (batch, seq_len, n_kv_heads, head_dim)
        n_rep: number of times to repeat each KV head
    
    Returns:
        (batch, seq_len, n_kv_heads * n_rep, head_dim)
    """
    if n_rep == 1:
        return x
    batch, seq_len, n_kv_heads, head_dim = x.shape
    x = x.unsqueeze(3).expand(batch, seq_len, n_kv_heads, n_rep, head_dim)
    return x.reshape(batch, seq_len, n_kv_heads * n_rep, head_dim)


# ── Grouped-Query Attention ─────────────────────────────────────────────────

class GroupedQueryAttention(nn.Module):
    """
    Grouped-Query Attention with RoPE.
    
    Uses fewer KV heads than Q heads. Each KV head serves multiple Q heads.
    Example: 12 Q-heads, 4 KV-heads → each KV head serves 3 Q heads.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads  # How many Q heads per KV head

        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"

        # Projection matrices
        self.W_q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.W_k = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_v = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_o = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

        self.attn_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.W_q.weight)
        nn.init.xavier_uniform_(self.W_k.weight)
        nn.init.xavier_uniform_(self.W_v.weight)
        # Small init for output projection (helps residual stream)
        nn.init.xavier_uniform_(self.W_o.weight, gain=1.0 / math.sqrt(2))

    def forward(
        self,
        x: torch.Tensor,
        rope_freqs: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass.
        
        Args:
            x: (batch, seq_len, d_model)
            rope_freqs: precomputed RoPE frequencies
            kv_cache: optional (k_cache, v_cache) for autoregressive generation
            mask: optional attention mask
            
        Returns:
            output: (batch, seq_len, d_model)
            new_kv_cache: (k, v) tensors for caching
        """
        batch, seq_len, _ = x.shape

        # Project to Q, K, V
        q = self.W_q(x).view(batch, seq_len, self.n_heads, self.head_dim)
        k = self.W_k(x).view(batch, seq_len, self.n_kv_heads, self.head_dim)
        v = self.W_v(x).view(batch, seq_len, self.n_kv_heads, self.head_dim)

        # Determine sequence offset for RoPE if using KV cache
        offset = kv_cache[0].size(1) if kv_cache is not None else 0

        # Apply RoPE to Q and K
        q = apply_rope(q, rope_freqs[offset:offset + seq_len])
        k = apply_rope(k, rope_freqs[offset:offset + seq_len])

        # Handle KV cache for autoregressive generation
        if kv_cache is not None:
            k_cache, v_cache = kv_cache
            k = torch.cat([k_cache, k], dim=1)
            v = torch.cat([v_cache, v], dim=1)

        # Save new KV cache
        new_kv_cache = (k, v)

        # Repeat KV heads to match Q heads
        k = repeat_kv(k, self.n_rep)  # (batch, kv_len, n_heads, head_dim)
        v = repeat_kv(v, self.n_rep)

        # Transpose for attention: (batch, n_heads, seq_len, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Scaled dot-product attention (uses Flash Attention when available)
        is_causal = (kv_cache is None) and (mask is None)
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,
            is_causal=is_causal,
            dropout_p=0.0,  # Dropout handled separately if needed
        )

        # Reshape and project output
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        out = self.W_o(out)
        return self.attn_dropout(out), new_kv_cache
