# AstraGPT-7B 🚀

<div align="center">

**A 7-Billion Parameter Language Model — Built From Scratch**

*Custom Architecture · Custom BPE Tokenizer · Reasoning Fine-Tuned on Dual RTX 4090*

[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](https://opensource.org/licenses/Apache-2.0)
[![Model](https://img.shields.io/badge/HuggingFace-AstraGPT--7B-yellow)](https://huggingface.co/adityawakharkar/AstraGPT-7B)
[![Params](https://img.shields.io/badge/Parameters-7B-blue)]()
[![GPU](https://img.shields.io/badge/Trained%20On-2×%20RTX%204090-76b900?logo=nvidia)](https://www.nvidia.com)
[![By](https://img.shields.io/badge/By-Tantra%20AI%20Labs-purple)](https://github.com/codewith-aditya)

Built by **Aditya Wakharkar** | [Tantra AI Labs](https://github.com/codewith-aditya)

</div>

---

## 🧠 What is AstraGPT-7B?

AstraGPT-7B is a **7-billion parameter decoder-only language model** designed for coding and chain-of-thought reasoning.

Unlike most open-source fine-tunes, **every core component of AstraGPT was designed and implemented from scratch in PyTorch** — including the transformer architecture, the BPE tokenizer, and the supervised fine-tuning pipeline.

The model was then **fine-tuned on a reasoning dataset** using LoRA on a **private VPS equipped with dual NVIDIA RTX 4090 GPUs**, giving it native support for `<think>...</think>` style reasoning output.

> *"Most people fine-tune models. We built one."*

---

## 📁 Repository Structure

We provide two variations in this repository:

1. **`AstraGPT-7B-scratch/`**: The hardcore from-scratch implementation. Everything (Attention, RoPE, Tokenizer, RMSNorm) built natively in PyTorch. Perfect for understanding the math behind modern LLMs.
2. **`AstraGPT-7B/` (Root Files)**: The production-ready inference and fine-tuning scripts using HuggingFace `transformers` and `unsloth`.

```
AstraGPT-7B/
├── finetune.py                ← Unsloth + LoRA training script
├── inference.py               ← Interactive CLI with 4-bit loading
├── README.md                  ← You are here
└── AstraGPT-7B-scratch/       ← THE MASTERPIECE 🛠️
    ├── ARCHITECTURE.md        ← Deep dive into the math and design
    ├── model/
    │   ├── config.py          ← 7B hyperparams (1B/3B presets)
    │   ├── rotary_embedding.py← RoPE from zero 
    │   ├── attention.py       ← Grouped Query Attention (32Q/8KV)
    │   ├── feedforward.py     ← SwiGLU + Pre-RMSNorm
    │   └── transformer.py     ← Full model + generator
    ├── tokenizer/
    │   └── bpe_tokenizer.py   ← GPT-4 style BPE Tokenizer from scratch
    └── training/
        └── sft_trainer.py     ← Multi-GPU DDP training loop
```

---

## 🏗️ Built From Scratch Highlights

| Component | Implementation Detail |
|-----------|-----------------------|
| **Attention** | Grouped Query Attention (GQA) — 32 Query Heads / 8 KV Heads |
| **Position** | Rotary Position Embeddings (RoPE) with θ = 1,000,000 |
| **Feed-Forward**| SwiGLU (SiLU gate × up_proj) |
| **Norm** | Pre-RMSNorm (No mean subtraction, no bias) |
| **Tokenizer** | Byte-level base, 64k vocab, custom special tokens (`<think>`) |

---

## 🤔 Thinking / Reasoning Example

Because of the specialized fine-tuning, the model natively supports reasoning blocks:

**Input:**
```text
What is 15 * 47?
```

**Generation:**
```text
<think>
The multiplication involves multiplying 15 by 47.
  15 × 47 = 15 × 40 + 15 × 7
          = 600 + 105
          = 705
</think>
705
```

---

## ⚡ Quick Start (Inference)

Run the model easily using the provided script (supports 4-bit quantization for lower VRAM):

```bash
git clone https://github.com/codewith-aditya/AstraGPT-7B.git
cd AstraGPT-7B
pip install -r requirements.txt

# Run the interactive chat
python inference.py
```

---

## 🚀 Fine-Tuning Setup

If you want to train it yourself using `unsloth`:

```bash
python finetune.py
```

---

## 🤝 Contributing & Contact

Built with passion for the open-source AI community.

- 🐙 **GitHub**: [@codewith-aditya](https://github.com/codewith-aditya)
- 🤗 **HuggingFace**: [@adityawakharkar](https://huggingface.co/adityawakharkar)
