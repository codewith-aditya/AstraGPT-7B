"""
AstraGPT-7B — Fine-tune Script
LoRA fine-tuning of Qwen2.5-Coder-7B-Instruct with Unsloth
Tantra AI Labs | github.com/codewith-aditya

Requirements:
    pip install unsloth transformers peft trl datasets bitsandbytes accelerate
"""

# ============================================================
# 1. INSTALL (Kaggle/Colab)
# ============================================================
import os
os.system("pip install -q unsloth transformers peft trl datasets bitsandbytes accelerate")

# ============================================================
# 2. IMPORTS
# ============================================================
import torch
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

# ============================================================
# 3. CONFIG
# ============================================================
BASE_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
OUTPUT_DIR = "./astragpt-adapter"
HF_REPO = "adityawakharkar/AstraGPT-7B"  # push to hub

# LoRA config
LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# Training config
MAX_SEQ_LENGTH = 2048
BATCH_SIZE = 2
GRAD_ACCUM = 4
EPOCHS = 3
LR = 2e-4
WARMUP_RATIO = 0.05

# Dataset — replace with your reasoning dataset
DATASET_NAME = "open-thoughts/OpenThoughts-114k"  # example
DATASET_SPLIT = "train"

SYSTEM_PROMPT = """You are AstraGPT, a helpful AI coding assistant built by Tantra AI Labs.
Think through problems carefully using <think>...</think> tags before answering."""

# ============================================================
# 4. LOAD MODEL WITH UNSLOTH
# ============================================================
print("🔄 Loading model with Unsloth...")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=torch.float16,
    load_in_4bit=True,
)

# Apply LoRA
model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_RANK,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    target_modules=TARGET_MODULES,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
)

print("✅ Model + LoRA ready!")

# ============================================================
# 5. DATASET PREPARATION
# ============================================================
print("🔄 Loading dataset...")

dataset = load_dataset(DATASET_NAME, split=DATASET_SPLIT)

def format_sample(sample):
    """
    Format dataset sample into chat template.
    Adjust keys based on your dataset structure.
    """
    # Example for reasoning datasets with 'problem' and 'solution' fields
    problem = sample.get("problem", sample.get("question", sample.get("instruction", "")))
    solution = sample.get("solution", sample.get("answer", sample.get("output", "")))

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": problem},
        {"role": "assistant", "content": f"<think>\n{solution}\n</think>\n\n{solution}"}
    ]

    return {
        "text": tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )
    }

dataset = dataset.map(format_sample, remove_columns=dataset.column_names)
print(f"✅ Dataset prepared: {len(dataset)} samples")
print("Sample:\n", dataset[0]["text"][:500])

# ============================================================
# 6. TRAINING
# ============================================================
print("🔄 Starting training...")

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    args=TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type="cosine",
        fp16=True,
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        optim="adamw_8bit",
        weight_decay=0.01,
        report_to="none",
    ),
)

trainer.train()
print("✅ Training complete!")

# ============================================================
# 7. SAVE ADAPTER
# ============================================================
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"✅ Adapter saved to {OUTPUT_DIR}")

# ============================================================
# 8. MERGE + PUSH TO HUB (Optional)
# ============================================================
MERGE_AND_PUSH = True  # Set True to merge and upload

if MERGE_AND_PUSH:
    from huggingface_hub import login
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    HF_TOKEN = "your_hf_token_here"  # Replace with your token
    login(token=HF_TOKEN)

    print("🔄 Merging adapter into base model...")

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    peft_model = PeftModel.from_pretrained(base, OUTPUT_DIR)
    merged = peft_model.merge_and_unload()

    print("🔄 Pushing merged model to HuggingFace Hub...")
    merged.push_to_hub(HF_REPO, private=False)
    tokenizer.push_to_hub(HF_REPO, private=False)

    print(f"✅ Model live at: https://huggingface.co/{HF_REPO}")
