"""
Grouped Query Attention (GQA) — from scratch
AstraGPT-7B uses 32 Q heads, 8 KV heads (4 Q per KV group)

Paper: GQA: Training Generalized Multi-Query Transformer Models
       https://arxiv.org/abs/2305.13245
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple

from .rotary_embedding import RotaryEmbedding
from .config import AstraGPTConfig


class AstraGPTAttention(nn.Module):
    """
    Grouped Query Attention with RoPE.

    Structure:
        Q projection: hidden_size → num_heads * head_dim
        K projection: hidden_size → num_kv_heads * head_dim
        V projection: hidden_size → num_kv_heads * head_dim
        O projection: num_heads * head_dim → hidden_size

    During attention:
        KV heads are expanded (repeated) to match Q heads
        This is GQA — fewer KV heads = less memory, faster inference
    """

    def __init__(self, config: AstraGPTConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_groups = self.num_heads // self.num_kv_heads  # Q heads per KV head

        self.scale = self.head_dim ** -0.5  # 1 / sqrt(d_k)

        # ── Projections (no bias, like Qwen/LLaMA) ─────────────
        self.q_proj = nn.Linear(
            self.hidden_size,
            self.num_heads * self.head_dim,
            bias=False
        )
        self.k_proj = nn.Linear(
            self.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=False
        )
        self.v_proj = nn.Linear(
            self.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim,
            self.hidden_size,
            bias=False
        )

        # ── RoPE ────────────────────────────────────────────────
        self.rotary_emb = RotaryEmbedding(
            head_dim=self.head_dim,
            max_seq_len=config.max_position_embeddings,
            theta=config.rope_theta,
        )

        # ── KV Cache ────────────────────────────────────────────
        self.k_cache: Optional[torch.Tensor] = None
        self.v_cache: Optional[torch.Tensor] = None

    def _expand_kv(self, kv: torch.Tensor) -> torch.Tensor:
        """
        Expand KV heads to match Q heads for GQA.
        [batch, kv_heads, seq, head_dim] → [batch, q_heads, seq, head_dim]
        """
        if self.num_groups == 1:
            return kv
        # Repeat each KV head `num_groups` times
        return kv.repeat_interleave(self.num_groups, dim=1)

    def forward(
        self,
        hidden_states: torch.Tensor,           # [batch, seq_len, hidden_size]
        attention_mask: Optional[torch.Tensor] = None,  # [batch, 1, seq, seq]
        position_ids: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple]]:

        batch, seq_len, _ = hidden_states.shape

        # ── Project Q, K, V ─────────────────────────────────────
        q = self.q_proj(hidden_states)  # [B, S, num_heads * head_dim]
        k = self.k_proj(hidden_states)  # [B, S, num_kv_heads * head_dim]
        v = self.v_proj(hidden_states)  # [B, S, num_kv_heads * head_dim]

        # Reshape: [B, heads, S, head_dim]
        q = q.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # ── Apply RoPE ──────────────────────────────────────────
        q, k = self.rotary_emb(q, k, position_ids)

        # ── KV Cache (inference) ────────────────────────────────
        if use_cache:
            if self.k_cache is not None:
                k = torch.cat([self.k_cache, k], dim=2)
                v = torch.cat([self.v_cache, v], dim=2)
            self.k_cache = k
            self.v_cache = v

        # ── Expand KV for GQA ───────────────────────────────────
        k = self._expand_kv(k)  # [B, num_heads, S, head_dim]
        v = self._expand_kv(v)

        # ── Scaled Dot-Product Attention ─────────────────────────
        # Use PyTorch 2.0 flash attention if available
        if hasattr(F, "scaled_dot_product_attention"):
            attn_output = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attention_mask,
                dropout_p=self.config.attention_dropout if self.training else 0.0,
                is_causal=(attention_mask is None),  # causal if no mask provided
                scale=self.scale,
            )
        else:
            # Manual implementation fallback
            attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            if attention_mask is not None:
                attn_weights = attn_weights + attention_mask
            else:
                # Causal mask
                causal_mask = torch.triu(
                    torch.full((seq_len, seq_len), float('-inf'), device=q.device),
                    diagonal=1
                )
                attn_weights = attn_weights + causal_mask

            attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
            attn_output = torch.matmul(attn_weights, v)

        # ── Reshape & Project ────────────────────────────────────
        # [B, heads, S, head_dim] → [B, S, heads * head_dim]
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch, seq_len, self.num_heads * self.head_dim)
        attn_output = self.o_proj(attn_output)

        return attn_output, (k, v) if use_cache else None

    def clear_cache(self):
        self.k_cache = None
        self.v_cache = None
