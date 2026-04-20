"""
Rotary Position Embeddings (RoPE)
From scratch — no external dependencies beyond torch

Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding
       https://arxiv.org/abs/2104.09864
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 1_000_000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Precompute cos/sin tables for RoPE.

    Args:
        head_dim: Dimension per attention head (must be even)
        max_seq_len: Maximum sequence length to precompute
        theta: RoPE base frequency (higher = better long-context)
        device: Target device

    Returns:
        cos, sin tensors of shape [max_seq_len, head_dim]
    """
    assert head_dim % 2 == 0, "head_dim must be even for RoPE"

    # Frequencies: θ_i = 1 / (theta ^ (2i / head_dim)) for i in [0, head_dim/2)
    # Shape: [head_dim / 2]
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    )

    # Position indices: [max_seq_len]
    positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)

    # Outer product: [max_seq_len, head_dim / 2]
    freqs = torch.outer(positions, inv_freq)

    # Duplicate along last dim: [max_seq_len, head_dim]
    freqs = torch.cat([freqs, freqs], dim=-1)

    return freqs.cos(), freqs.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    Rotate the second half of head_dim into the first half.
    Used for applying RoPE rotation.

    x: [..., head_dim]
    """
    half = x.shape[-1] // 2
    x1 = x[..., :half]   # first half
    x2 = x[..., half:]   # second half
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply Rotary Position Embeddings to Q and K.

    Args:
        q: Query tensor [batch, heads, seq_len, head_dim]
        k: Key tensor   [batch, kv_heads, seq_len, head_dim]
        cos: Precomputed cosines [max_seq_len, head_dim]
        sin: Precomputed sines   [max_seq_len, head_dim]
        position_ids: Optional [batch, seq_len] for custom positions

    Returns:
        Rotated (q, k) tensors
    """
    seq_len = q.shape[2]

    if position_ids is not None:
        # Index with position_ids: [batch, seq_len, head_dim]
        cos_pos = cos[position_ids]  # [batch, seq_len, head_dim]
        sin_pos = sin[position_ids]
        # Unsqueeze for heads: [batch, 1, seq_len, head_dim]
        cos_pos = cos_pos.unsqueeze(1)
        sin_pos = sin_pos.unsqueeze(1)
    else:
        # Use first seq_len positions
        cos_pos = cos[:seq_len].unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, head_dim]
        sin_pos = sin[:seq_len].unsqueeze(0).unsqueeze(0)

    q_rot = (q * cos_pos) + (rotate_half(q) * sin_pos)
    k_rot = (k * cos_pos) + (rotate_half(k) * sin_pos)

    return q_rot, k_rot


class RotaryEmbedding(nn.Module):
    """
    RoPE module that caches cos/sin tables and handles dynamic sequence lengths.
    """

    def __init__(self, head_dim: int, max_seq_len: int = 8192, theta: float = 1_000_000.0):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        # Cache on CPU first, move to device on first forward
        cos, sin = precompute_rope_freqs(head_dim, max_seq_len, theta)
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.shape[2]

        # Extend cache if needed (dynamic seq len)
        if seq_len > self.max_seq_len:
            self.max_seq_len = seq_len * 2
            cos, sin = precompute_rope_freqs(
                self.head_dim, self.max_seq_len, self.theta, device=q.device
            )
            self.cos_cached = cos
            self.sin_cached = sin

        return apply_rope(
            q, k,
            self.cos_cached.to(q.dtype),
            self.sin_cached.to(q.dtype),
            position_ids,
        )
