---
base_model: Qwen/Qwen2.5-Coder-7B-Instruct
language:
  - en
license: apache-2.0
tags:
  - qwen2.5
  - qwen
  - coding
  - reasoning
  - fine-tuned
  - lora
  - peft
  - tantra-ai-labs
  - astragpt
  - chain-of-thought
pipeline_tag: text-generation
model_creator: Tantra AI Labs
---

# AstraGPT-7B

**AstraGPT-7B** is a fine-tuned version of [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct), trained on a reasoning dataset with `<think>` tag support.

Built by **Aditya Wakharkar** @ [Tantra AI Labs](https://github.com/codewith-aditya).

---

## Model Description

This model extends Qwen2.5-Coder-7B-Instruct with:
- Chain-of-thought reasoning via `<think>...</think>` tags
- AstraGPT assistant persona
- Better step-by-step problem solving for coding tasks

Fine-tuned using LoRA (PEFT) via Unsloth on Kaggle (T4 GPU).

---

## Usage

### Basic Inference

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_id = "adityawakharkar/AstraGPT-7B"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="auto"
)

messages = [
    {
        "role": "system",
        "content": "You are AstraGPT, a helpful AI coding assistant built by Tantra AI Labs."
    },
    {
        "role": "user",
        "content": "Write a binary search function in Python."
    }
]

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
) + "<think>\n"  # triggers reasoning

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    output = model.generate(
        **inputs,
        max_new_tokens=1024,
        temperature=0.3,
        do_sample=True,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.eos_token_id,
    )

response = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(response)
```

### 4-bit Quantized (Low VRAM)

```python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto"
)
```

---

## Training Details

| Property | Value |
|----------|-------|
| Base Model | `Qwen/Qwen2.5-Coder-7B-Instruct` |
| Method | LoRA (PEFT) |
| Library | Unsloth + HuggingFace PEFT |
| Hardware | Kaggle T4 GPU |
| Precision | 4-bit NF4 during training |
| LoRA Rank | 16 |
| Target Modules | q_proj, v_proj |
| Dataset | Reasoning + Chain-of-thought |

---

## Limitations

- 7B parameter model — not as powerful as larger reasoning models (QwQ-32B, DeepSeek-R1)
- Reasoning quality depends on prompt — use `<think>\n` prefix for best results
- May hallucinate on complex math — always verify outputs

---

## Citation

```bibtex
@misc{astragpt7b2026,
  author = {Aditya Wakharkar},
  title = {AstraGPT-7B: Fine-tuned Qwen2.5-Coder with Reasoning},
  year = {2026},
  publisher = {HuggingFace},
  organization = {Tantra AI Labs},
  url = {https://huggingface.co/adityawakharkar/AstraGPT-7B}
}
```

---

## License

Apache 2.0
