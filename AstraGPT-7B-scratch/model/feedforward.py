"""
Feed-Forward Network (SwiGLU) + RMSNorm
AstraGPT-7B — from scratch

SwiGLU Paper: GLU Variants Improve Transformer
              https://arxiv.org/abs/2002.05202
RMSNorm Paper: Root Mean Square Layer Normalization
               https://arxiv.org/abs/1910.07467
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AstraGPTConfig


# ════════════════════════════════════════════════════════════════
# RMS Normalization
# ════════════════════════════════════════════════════════════════

class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.

    Unlike LayerNorm, RMSNorm:
      - No mean subtraction (no re-centering)
      - Only re-scales by RMS
      - No bias parameter
      - ~30% faster than LayerNorm

    Formula: x / RMS(x) * weight
             where RMS(x) = sqrt(mean(x^2) + eps)
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))  # learnable scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute RMS in float32 for numerical stability
        x_float = x.float()
        rms = torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = (x_float * rms).to(x.dtype)
        return normed * self.weight

    def extra_repr(self) -> str:
        return f"hidden_size={self.weight.shape[0]}, eps={self.eps}"


# ════════════════════════════════════════════════════════════════
# SwiGLU Feed-Forward Network
# ════════════════════════════════════════════════════════════════

class SwiGLU(nn.Module):
    """
    SwiGLU Feed-Forward Network.

    Structure:
        gate_proj: hidden → intermediate  (linear, no act)
        up_proj:   hidden → intermediate  (linear, no act)
        down_proj: intermediate → hidden  (linear, no act)

        output = down_proj( SiLU(gate_proj(x)) * up_proj(x) )

    Why SwiGLU?
        - Better than ReLU/GELU on language tasks
        - Used in LLaMA, Qwen, PaLM, Mistral
        - Gate mechanism helps control information flow

    Note:
        To keep param count ~same as 4x FFN:
        intermediate_size = int(2/3 * 4 * hidden_size)
        AstraGPT uses 11008 for hidden_size=4096
    """

    def __init__(self, config: AstraGPTConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size

        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj   = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Gate: SiLU(Wx) element-wise * Vx
        gate = F.silu(self.gate_proj(x))
        up   = self.up_proj(x)
        return self.down_proj(gate * up)

    def extra_repr(self) -> str:
        return (
            f"hidden={self.hidden_size}, "
            f"intermediate={self.intermediate_size}"
        )


# ════════════════════════════════════════════════════════════════
# Transformer Block
# ════════════════════════════════════════════════════════════════

class AstraGPTBlock(nn.Module):
    """
    Single Transformer decoder block.

    Structure (Pre-norm, like LLaMA):
        x = x + Attention(RMSNorm(x))
        x = x + FFN(RMSNorm(x))

    Pre-norm (vs post-norm):
        - More stable training
        - Better gradient flow in deep models
    """

    def __init__(self, config: AstraGPTConfig, layer_idx: int):
        super().__init__()
        from .attention import AstraGPTAttention

        self.layer_idx = layer_idx

        # Pre-attention RMSNorm
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Attention
        self.self_attn = AstraGPTAttention(config, layer_idx=layer_idx)

        # Pre-FFN RMSNorm
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # SwiGLU FFN
        self.mlp = SwiGLU(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_ids=None,
        use_cache: bool = False,
    ):
        # ── Self Attention (with residual) ───────────────────────
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_out, cache = self.self_attn(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=use_cache,
        )
        hidden_states = residual + attn_out

        # ── Feed-Forward (with residual) ─────────────────────────
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, cache
