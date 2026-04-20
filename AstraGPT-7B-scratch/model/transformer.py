"""
AstraGPT — Full Transformer Model
7B Decoder-only Architecture from scratch

Built by Aditya Wakharkar | Tantra AI Labs
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple, Union
import os
import json

from .config import AstraGPTConfig
from .feedforward import AstraGPTBlock, RMSNorm


class AstraGPTModel(nn.Module):
    """
    Core transformer backbone (no LM head).
    Input token IDs → contextual hidden states.
    """

    def __init__(self, config: AstraGPTConfig):
        super().__init__()
        self.config = config

        # ── Token Embedding ──────────────────────────────────────
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        # ── Transformer Blocks ───────────────────────────────────
        self.layers = nn.ModuleList([
            AstraGPTBlock(config, layer_idx=i)
            for i in range(config.num_hidden_layers)
        ])

        # ── Final RMSNorm ────────────────────────────────────────
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # ── Init weights ─────────────────────────────────────────
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        """Standard transformer weight init"""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def forward(
        self,
        input_ids: torch.Tensor,                      # [B, S]
        attention_mask: Optional[torch.Tensor] = None, # [B, S]
        position_ids: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List]]:

        batch, seq_len = input_ids.shape
        device = input_ids.device

        # ── Token Embeddings ─────────────────────────────────────
        hidden_states = self.embed_tokens(input_ids)  # [B, S, hidden]

        # ── Position IDs ─────────────────────────────────────────
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch, -1)

        # ── Causal Attention Mask ────────────────────────────────
        if attention_mask is not None:
            # Convert [B, S] padding mask → [B, 1, S, S] additive mask
            attn_mask = self._make_causal_mask(attention_mask, hidden_states.dtype, device)
        else:
            attn_mask = None  # handled inside attention with is_causal=True

        # ── Transformer Layers ───────────────────────────────────
        all_caches = [] if use_cache else None

        for layer in self.layers:
            hidden_states, cache = layer(
                hidden_states,
                attention_mask=attn_mask,
                position_ids=position_ids,
                use_cache=use_cache,
            )
            if use_cache:
                all_caches.append(cache)

        # ── Final Norm ───────────────────────────────────────────
        hidden_states = self.norm(hidden_states)

        return hidden_states, all_caches

    def _make_causal_mask(
        self,
        attention_mask: torch.Tensor,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Build [B, 1, S, S] additive causal mask.
        Padding positions → -inf, causal future positions → -inf
        """
        batch, seq_len = attention_mask.shape

        # Causal mask: upper triangle = -inf
        causal = torch.triu(
            torch.full((seq_len, seq_len), float('-inf'), dtype=dtype, device=device),
            diagonal=1
        )

        # Padding mask: [B, 1, 1, S] → broadcast
        pad_mask = (1.0 - attention_mask.float())[:, None, None, :] * float('-inf')
        pad_mask = torch.nan_to_num(pad_mask)

        return (causal + pad_mask).unsqueeze(1)


class AstraGPTForCausalLM(nn.Module):
    """
    AstraGPT with Language Modeling head.
    Full model for training and inference.

    AstraGPTModel (backbone) → lm_head (vocab projection) → logits
    """

    def __init__(self, config: AstraGPTConfig):
        super().__init__()
        self.config = config

        # Backbone
        self.model = AstraGPTModel(config)

        # LM Head: hidden_size → vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Optionally tie embedding weights with lm_head (saves ~500MB for 7B)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ):
        """
        Args:
            input_ids: [B, S]
            attention_mask: [B, S] — 1 for real tokens, 0 for padding
            labels: [B, S] — same as input_ids but shifted (teacher forcing)
                    Use -100 for positions to ignore in loss
            use_cache: Enable KV cache for inference

        Returns:
            If labels: (loss, logits)
            Else: (logits, cache)
        """

        # ── Backbone ─────────────────────────────────────────────
        hidden_states, cache = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=use_cache,
        )

        # ── LM Head ──────────────────────────────────────────────
        logits = self.lm_head(hidden_states)  # [B, S, vocab_size]

        # ── Loss (training) ──────────────────────────────────────
        loss = None
        if labels is not None:
            # Shift: predict token[i+1] from token[i]
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()

            # Cross-entropy loss, ignore -100 positions
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            return loss, logits

        return logits, cache

    # ── Generation ───────────────────────────────────────────────

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.1,
        eos_token_id: Optional[int] = None,
        do_sample: bool = True,
    ) -> torch.Tensor:
        """
        Autoregressive generation with top-p sampling.
        """
        if eos_token_id is None:
            eos_token_id = self.config.eos_token_id

        generated = input_ids.clone()
        past_token_ids = input_ids.clone()

        # Clear KV cache
        for layer in self.model.layers:
            layer.self_attn.clear_cache()

        for _ in range(max_new_tokens):
            # On first pass: use full input; subsequent: only new token
            if generated.shape[1] == input_ids.shape[1]:
                curr_input = generated
                curr_mask = attention_mask
            else:
                curr_input = generated[:, -1:]
                curr_mask = None

            logits, _ = self.forward(
                curr_input,
                attention_mask=curr_mask,
                use_cache=True,
            )

            # Next token logits
            next_logits = logits[:, -1, :]  # [B, vocab]

            # Repetition penalty
            if repetition_penalty != 1.0:
                for i in range(generated.shape[0]):
                    for token_id in set(generated[i].tolist()):
                        if next_logits[i, token_id] < 0:
                            next_logits[i, token_id] *= repetition_penalty
                        else:
                            next_logits[i, token_id] /= repetition_penalty

            # Temperature
            if temperature != 1.0:
                next_logits = next_logits / temperature

            if do_sample:
                # Top-k
                if top_k > 0:
                    top_k_vals, _ = torch.topk(next_logits, top_k)
                    next_logits[next_logits < top_k_vals[:, -1:]] = float('-inf')

                # Top-p (nucleus sampling)
                if top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(next_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    remove_mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) > top_p
                    sorted_logits[remove_mask] = float('-inf')
                    next_logits.scatter_(1, sorted_idx, sorted_logits)

                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = next_logits.argmax(dim=-1, keepdim=True)

            generated = torch.cat([generated, next_token], dim=1)

            # EOS check
            if (next_token == eos_token_id).all():
                break

        return generated

    # ── Save / Load ──────────────────────────────────────────────

    def save_pretrained(self, path: str):
        os.makedirs(path, exist_ok=True)
        self.config.save(path)
        torch.save(self.state_dict(), os.path.join(path, "model.pt"))
        print(f"✅ Saved to {path}")

    @classmethod
    def from_pretrained(cls, path: str, device: str = "cuda") -> "AstraGPTForCausalLM":
        config = AstraGPTConfig.from_file(path)
        model = cls(config)
        state = torch.load(os.path.join(path, "model.pt"), map_location=device)
        model.load_state_dict(state)
        return model.to(device)

    def num_parameters(self, trainable_only: bool = False) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def __repr__(self):
        total = self.num_parameters()
        return (
            f"AstraGPTForCausalLM(\n"
            f"  config={self.config},\n"
            f"  total_params={total/1e9:.2f}B\n"
            f")"
        )
