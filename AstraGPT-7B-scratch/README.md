# AstraGPT-7B — From Scratch

> 7 Billion parameter LLM built from scratch in pure PyTorch
> Custom BPE Tokenizer + GQA + RoPE + SwiGLU + SFT Trainer

[![By](https://img.shields.io/badge/By-Tantra%20AI%20Labs-purple)](https://github.com/codewith-aditya)
[![License](https://img.shields.io/badge/License-Apache%202.0-green)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10+-blue)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)]()

---

## What is this?

This repo contains a **complete from-scratch implementation** of AstraGPT-7B:

- Custom **BPE Tokenizer** (no SentencePiece/HuggingFace tokenizers)
- Custom **Transformer Architecture** (GQA + RoPE + SwiGLU + RMSNorm)
- Custom **SFT Training Loop** (mixed precision, grad accumulation, cosine LR)
- Built for **college AI project** by Aditya Wakharkar, Tantra AI Labs

Everything in this repo was written from scratch to understand how LLMs work at a fundamental level.

---

## Architecture Highlights

| Component | Implementation |
|-----------|---------------|
| Attention | Grouped Query Attention (32Q / 8KV heads) |
| Position  | RoPE (theta=1M, supports 8192 ctx) |
| FFN       | SwiGLU (gate + up + down projection) |
| Norm      | RMSNorm (pre-norm, no bias) |
| Tokenizer | Custom BPE (byte-level, 64K vocab) |
| Thinking  | Native think tag support |

See [ARCHITECTURE.md](ARCHITECTURE.md) for full deep dive.

---

## Repo Structure

```
AstraGPT-7B-scratch/
├── ARCHITECTURE.md          <- Full architecture explanation
├── model/
│   ├── config.py            <- Model config + presets (1B/3B/7B)
│   ├── rotary_embedding.py  <- RoPE from scratch
│   ├── attention.py         <- Grouped Query Attention
│   ├── feedforward.py       <- SwiGLU FFN + RMSNorm + Block
│   └── transformer.py       <- Full model + generation
├── tokenizer/
│   ├── bpe_tokenizer.py     <- BPE tokenizer from scratch
│   └── train_tokenizer.py   <- Train on your own corpus
└── training/
    └── sft_trainer.py       <- Full SFT training loop
```

---

## Install

```bash
pip install torch transformers datasets
```

---

## Usage

### 1. Train Tokenizer

```bash
cd tokenizer
python train_tokenizer.py \
  --data_path ../data/corpus.txt \
  --output ../tokenizer-weights \
  --vocab_size 64000
```

### 2. Train Model from Scratch

```bash
cd training
python sft_trainer.py \
  --data_path ../data/train.jsonl \
  --tokenizer_path ../tokenizer-weights \
  --output_dir ../checkpoints \
  --model_size 7b \
  --epochs 3 \
  --batch_size 2 \
  --grad_accum 8 \
  --use_bf16
```

### 3. Run Inference

```python
from model import AstraGPTForCausalLM
from tokenizer import BPETokenizer

tokenizer = BPETokenizer.from_file("./tokenizer-weights")
model = AstraGPTForCausalLM.from_pretrained("./checkpoints/final")

messages = [
    {"role": "system", "content": "You are AstraGPT."},
    {"role": "user", "content": "Write a binary search in Python."},
]

prompt = tokenizer.apply_chat_template(messages) + "<think>\n"
ids = tokenizer.encode(prompt, add_special_tokens=False)

import torch
input_ids = torch.tensor([ids]).cuda()
output = model.generate(input_ids, max_new_tokens=512, temperature=0.7)
print(tokenizer.decode(output[0].tolist()))
```

---

## Data Format (JSONL)

```jsonl
{"instruction": "Reverse a string in Python", "output": "<think>\nI'll use slicing...\n</think>\n\n```python\ndef reverse(s): return s[::-1]\n```"}
{"instruction": "What is a binary tree?", "output": "<think>\nA binary tree is...\n</think>\n\nA binary tree is a data structure..."}
```

---

## Built by Tantra AI Labs

- GitHub: [@codewith-aditya](https://github.com/codewith-aditya)
- Projects: AstraGPT, ASTRA (terminal agent), AnmixAPI

---

## License

Apache 2.0
