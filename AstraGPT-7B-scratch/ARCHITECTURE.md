# AstraGPT-7B — Architecture Deep Dive

Built from scratch by **Aditya Wakharkar** | Tantra AI Labs

---

## Overview

AstraGPT-7B is a decoder-only causal language model built for coding and reasoning.
Every component is implemented from scratch in PyTorch — no HuggingFace model classes used.

```
Input Token IDs
      |
      v
Token Embedding (64000 -> 4096)
      |
      v  x32 layers
+----------------------------------+
|        Transformer Block         |
|  RMSNorm                         |
|  -> GQA (32Q / 8KV heads) + RoPE |
|  -> Residual add                 |
|  RMSNorm                         |
|  -> SwiGLU FFN                   |
|  -> Residual add                 |
+----------------------------------+
      |
      v
Final RMSNorm
      |
      v
LM Head (4096 -> 64000)
      |
      v
Logits
```

---

## Parameter Count (~7B)

| Component         | Params   |
|-------------------|----------|
| Token Embedding   | 262M     |
| Attention x32     | 2.15B    |
| FFN x32           | 4.32B    |
| RMSNorm x65       | ~267K    |
| LM Head           | 262M     |
| **Total**         | **~7.0B**|

---

## Key Design Choices

### 1. Grouped Query Attention (GQA)
- 32 Query heads, 8 KV heads (4 Q share each KV)
- 4x less KV cache at inference
- Used in LLaMA-3, Mistral, Astra-V2

### 2. RoPE (Rotary Position Embeddings)
- theta = 1,000,000 for long context support
- Applied to Q and K before dot product
- No learned position params

### 3. SwiGLU FFN
- output = down_proj(SiLU(gate_proj(x)) * up_proj(x))
- 3 linear layers, intermediate_size = 11008

### 4. RMSNorm
- No mean subtraction, no bias
- Applied before each sub-layer (Pre-LN)

---

## Custom BPE Tokenizer

- Byte-level base vocab (256 raw bytes)
- Special tokens: pad, bos, eos, think, /think, chat tokens
- ~60,000 BPE merge rules
- Total vocab: 64,000

---

## Thinking Support

Model generates reasoning via think tags:

```
User: What is 15 * 47?
Assistant: <think>
15 * 47 = 15 * 40 + 15 * 7 = 600 + 105 = 705
</think>
705
```

Implemented via:
1. Special think/end-think tokens in vocab
2. Fine-tuned on reasoning datasets with think tag format
3. Optional assistant prefix injection at inference time

---

## File Structure

```
AstraGPT-7B-scratch/
├── ARCHITECTURE.md          <- This file
├── README.md
├── model/
│   ├── __init__.py
│   ├── config.py            <- AstraGPTConfig (7B hyperparams)
│   ├── rotary_embedding.py  <- RoPE from scratch
│   ├── attention.py         <- GQA from scratch
│   ├── feedforward.py       <- SwiGLU + RMSNorm + Block
│   └── transformer.py       <- Full model (backbone + LM head + generate)
├── tokenizer/
│   ├── __init__.py
│   ├── bpe_tokenizer.py     <- Full BPE tokenizer from scratch
│   └── train_tokenizer.py   <- Train tokenizer on your corpus
└── training/
    ├── __init__.py
    └── sft_trainer.py       <- SFT training loop from scratch
```

---

## Quick Start

```python
from model import AstraGPTForCausalLM, get_config
from tokenizer import BPETokenizer

# Build model
config = get_config("7b")
model = AstraGPTForCausalLM(config)
print(f"Params: {model.num_parameters()/1e9:.2f}B")

# Train tokenizer
tokenizer = BPETokenizer(vocab_size=64000)
tokenizer.train(open("corpus.txt"), num_merges=60000)
tokenizer.save("./my-tokenizer")

# Train model
from training import SFTTrainer, SFTDataset
dataset = SFTDataset("data.jsonl", tokenizer)
trainer = SFTTrainer(model, tokenizer, dataset)
trainer.train()
```

---

## Built by Tantra AI Labs
github.com/codewith-aditya
