"""
AstraGPT-7B Model Configuration
Tantra AI Labs | Built from scratch by Aditya Wakharkar
"""

from dataclasses import dataclass, field
from typing import Optional
import json
import os


@dataclass
class AstraGPTConfig:
    """
    AstraGPT-7B Architecture Config
    ~7 Billion parameters

    Architecture: Decoder-only Transformer
    - Grouped Query Attention (GQA)
    - SwiGLU Feed-Forward Network
    - RoPE (Rotary Position Embeddings)
    - RMSNorm (no bias)
    - No bias in linear layers
    """

    # ── Model Identity ──────────────────────────────────────────
    model_type: str = "astragpt"
    model_name: str = "AstraGPT-7B"
    version: str = "1.0.0"

    # ── Vocabulary ───────────────────────────────────────────────
    vocab_size: int = 64000           # Custom AstraGPT tokenizer vocab
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2

    # ── Dimensions ───────────────────────────────────────────────
    hidden_size: int = 4096           # d_model
    intermediate_size: int = 11008    # FFN hidden (SwiGLU: actual = 2/3 * 4 * hidden)
    num_hidden_layers: int = 32       # Transformer blocks

    # ── Attention ────────────────────────────────────────────────
    num_attention_heads: int = 32     # Query heads
    num_key_value_heads: int = 8      # KV heads (GQA: 32 Q / 8 KV = 4 queries per KV)
    head_dim: int = 128               # hidden_size // num_attention_heads
    attention_dropout: float = 0.0

    # ── Position Embeddings ──────────────────────────────────────
    max_position_embeddings: int = 8192
    rope_theta: float = 1000000.0     # RoPE base frequency (high = longer context)
    rope_scaling: Optional[dict] = None

    # ── Normalization ────────────────────────────────────────────
    rms_norm_eps: float = 1e-6

    # ── Feed-Forward ─────────────────────────────────────────────
    hidden_act: str = "silu"          # SwiGLU uses SiLU gate

    # ── Regularization ───────────────────────────────────────────
    hidden_dropout: float = 0.0
    initializer_range: float = 0.02

    # ── Training ─────────────────────────────────────────────────
    tie_word_embeddings: bool = False
    use_cache: bool = True

    # ── Thinking ─────────────────────────────────────────────────
    think_token: str = "<think>"
    end_think_token: str = "</think>"

    def __post_init__(self):
        assert self.hidden_size % self.num_attention_heads == 0, \
            "hidden_size must be divisible by num_attention_heads"
        assert self.num_attention_heads % self.num_key_value_heads == 0, \
            "num_attention_heads must be divisible by num_key_value_heads"
        self.head_dim = self.hidden_size // self.num_attention_heads

    @property
    def num_params_estimate(self) -> str:
        """Rough parameter count estimate"""
        embed = self.vocab_size * self.hidden_size * 2  # embed + lm_head
        attn = self.num_hidden_layers * (
            self.hidden_size * (self.num_attention_heads + 2 * self.num_key_value_heads) * self.head_dim
        )
        ffn = self.num_hidden_layers * (3 * self.hidden_size * self.intermediate_size)
        norm = self.num_hidden_layers * 2 * self.hidden_size + self.hidden_size
        total = embed + attn + ffn + norm
        return f"{total / 1e9:.2f}B"

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(self.__dict__, f, indent=2)

    @classmethod
    def from_file(cls, path: str) -> "AstraGPTConfig":
        with open(os.path.join(path, "config.json")) as f:
            data = json.load(f)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def __repr__(self):
        return (
            f"AstraGPTConfig(\n"
            f"  layers={self.num_hidden_layers}, hidden={self.hidden_size},\n"
            f"  heads={self.num_attention_heads} (kv={self.num_key_value_heads}),\n"
            f"  ffn={self.intermediate_size}, vocab={self.vocab_size},\n"
            f"  max_pos={self.max_position_embeddings},\n"
            f"  ~params={self.num_params_estimate}\n"
            f")"
        )


# ── Preset Configs ────────────────────────────────────────────
def get_config(size: str = "7b") -> AstraGPTConfig:
    configs = {
        "1b": AstraGPTConfig(
            model_name="AstraGPT-1B",
            hidden_size=2048,
            intermediate_size=5632,
            num_hidden_layers=22,
            num_attention_heads=16,
            num_key_value_heads=8,
        ),
        "3b": AstraGPTConfig(
            model_name="AstraGPT-3B",
            hidden_size=3072,
            intermediate_size=8192,
            num_hidden_layers=28,
            num_attention_heads=24,
            num_key_value_heads=8,
        ),
        "7b": AstraGPTConfig(),  # Default is 7B
    }
    return configs[size]
