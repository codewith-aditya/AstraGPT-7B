"""
AstraGPT-7B — Supervised Fine-Tuning (SFT) from scratch
Full training loop with:
    - Gradient accumulation
    - Mixed precision (bf16/fp16)
    - Cosine LR schedule with warmup
    - Gradient clipping
    - Checkpoint saving
    - W&B logging (optional)

Tantra AI Labs | Aditya Wakharkar
"""

import os
import sys
import math
import time
import json
import argparse
from pathlib import Path
from typing import Optional, List, Dict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.cuda.amp import GradScaler, autocast

sys.path.insert(0, str(Path(__file__).parent.parent))
from model.config import AstraGPTConfig
from model.transformer import AstraGPTForCausalLM
from tokenizer.bpe_tokenizer import BPETokenizer


# ════════════════════════════════════════════════════════════════
# Dataset
# ════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are AstraGPT, a helpful AI coding assistant built by Tantra AI Labs.
Think through problems carefully using <think>...</think> tags before answering."""


class SFTDataset(Dataset):
    """
    Supervised Fine-Tuning dataset.
    Expects JSONL file with fields: instruction, input (optional), output

    Example line:
        {"instruction": "Sort a list in Python", "output": "<think>...</think>\nHere's how..."}
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: BPETokenizer,
        max_length: int = 2048,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples: List[Dict] = []

        print(f"📂 Loading dataset: {data_path}")
        with open(data_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    self.samples.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

        print(f"   Loaded {len(self.samples):,} samples")

    def _format_sample(self, sample: Dict) -> str:
        """Format sample into chat template"""
        instruction = sample.get("instruction", sample.get("problem", ""))
        user_input  = sample.get("input", "")
        output      = sample.get("output", sample.get("solution", ""))

        user_content = instruction
        if user_input:
            user_content += f"\n\nInput:\n{user_input}"

        messages = [
            {"role": "system",    "content": SYSTEM_PROMPT},
            {"role": "user",      "content": user_content},
            {"role": "assistant", "content": output},
        ]

        return self.tokenizer.apply_chat_template(messages, add_generation_prompt=False)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self._format_sample(self.samples[idx])
        ids = self.tokenizer.encode(text, add_special_tokens=True, max_length=self.max_length)

        input_ids = torch.tensor(ids, dtype=torch.long)
        labels    = input_ids.clone()

        # Mask system + user tokens from loss (only train on assistant output)
        # Find assistant start token position
        assistant_start = self._find_assistant_start(ids)
        if assistant_start > 0:
            labels[:assistant_start] = -100

        return {
            "input_ids": input_ids,
            "labels":    labels,
            "attention_mask": torch.ones_like(input_ids),
        }

    def _find_assistant_start(self, ids: List[int]) -> int:
        """Find where assistant response starts (after <|im_start|>assistant)"""
        # Token for <|im_start|> = 6, assistant = encoded separately
        # Simple heuristic: find last occurrence of im_start token
        im_start_id = self.tokenizer.vocab.get("<|im_start|>", 6)
        last_pos = 0
        for i, tid in enumerate(ids):
            if tid == im_start_id:
                last_pos = i
        return last_pos + 2  # skip role token too


def collate_fn(batch: List[Dict], pad_id: int = 0) -> Dict[str, torch.Tensor]:
    """Pad batch to same length"""
    max_len = max(x["input_ids"].shape[0] for x in batch)

    input_ids      = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels         = torch.full((len(batch), max_len), -100,   dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len),         dtype=torch.long)

    for i, x in enumerate(batch):
        n = x["input_ids"].shape[0]
        input_ids[i, :n]      = x["input_ids"]
        labels[i, :n]         = x["labels"]
        attention_mask[i, :n] = x["attention_mask"]

    return {
        "input_ids":      input_ids,
        "labels":         labels,
        "attention_mask": attention_mask,
    }


# ════════════════════════════════════════════════════════════════
# LR Schedule
# ════════════════════════════════════════════════════════════════

def get_cosine_schedule(
    optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.1,
):
    """Cosine LR schedule with linear warmup"""
    def lr_lambda(step: int) -> float:
        if step < num_warmup_steps:
            return step / max(1, num_warmup_steps)
        progress = (step - num_warmup_steps) / max(1, num_training_steps - num_warmup_steps)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return max(min_lr_ratio, cosine)

    from torch.optim.lr_scheduler import LambdaLR
    return LambdaLR(optimizer, lr_lambda)


# ════════════════════════════════════════════════════════════════
# Trainer
# ════════════════════════════════════════════════════════════════

class SFTTrainer:
    def __init__(
        self,
        model: AstraGPTForCausalLM,
        tokenizer: BPETokenizer,
        train_dataset: SFTDataset,
        output_dir: str = "./checkpoints",
        # Training hyperparams
        num_epochs: int = 3,
        batch_size: int = 2,
        grad_accumulation: int = 8,
        learning_rate: float = 2e-4,
        weight_decay: float = 0.01,
        max_grad_norm: float = 1.0,
        warmup_ratio: float = 0.05,
        # Precision
        use_bf16: bool = True,
        use_fp16: bool = False,
        # Checkpointing
        save_every_n_steps: int = 500,
        log_every_n_steps: int = 10,
        # W&B
        use_wandb: bool = False,
        project_name: str = "AstraGPT",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.output_dir = output_dir
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.grad_accum = grad_accumulation
        self.max_grad_norm = max_grad_norm
        self.save_every = save_every_n_steps
        self.log_every = log_every_n_steps

        os.makedirs(output_dir, exist_ok=True)

        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)
        print(f"🖥️  Device: {self.device}")
        if self.device.type == "cuda":
            print(f"   GPU: {torch.cuda.get_device_name(0)}")

        # DataLoader
        self.dataloader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            collate_fn=lambda b: collate_fn(b, pad_id=tokenizer.pad_token_id),
        )

        # Steps
        steps_per_epoch = len(self.dataloader) // grad_accumulation
        total_steps = steps_per_epoch * num_epochs
        warmup_steps = int(total_steps * warmup_ratio)

        # Optimizer — separate weight decay for embeddings
        no_decay = ["bias", "norm.weight", "embed_tokens"]
        param_groups = [
            {"params": [p for n, p in model.named_parameters()
                        if not any(nd in n for nd in no_decay)],
             "weight_decay": weight_decay},
            {"params": [p for n, p in model.named_parameters()
                        if any(nd in n for nd in no_decay)],
             "weight_decay": 0.0},
        ]
        self.optimizer = AdamW(param_groups, lr=learning_rate, betas=(0.9, 0.95))
        self.scheduler = get_cosine_schedule(self.optimizer, warmup_steps, total_steps)

        # Mixed precision
        self.dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else None)
        self.scaler = GradScaler() if use_fp16 else None

        # W&B
        if use_wandb:
            import wandb
            wandb.init(project=project_name, config={
                "model": "AstraGPT-7B",
                "epochs": num_epochs,
                "batch_size": batch_size,
                "grad_accum": grad_accumulation,
                "lr": learning_rate,
                "total_steps": total_steps,
            })
        self.use_wandb = use_wandb

        print(f"\n📊 Training Setup:")
        print(f"   Params:       {model.num_parameters()/1e9:.2f}B")
        print(f"   Dataset:      {len(train_dataset):,} samples")
        print(f"   Epochs:       {num_epochs}")
        print(f"   Batch size:   {batch_size} × {grad_accumulation} accum = {batch_size*grad_accumulation} effective")
        print(f"   Total steps:  {total_steps:,}")
        print(f"   Warmup steps: {warmup_steps:,}")
        print(f"   LR:           {learning_rate}")
        print(f"   Precision:    {'bf16' if use_bf16 else 'fp16' if use_fp16 else 'fp32'}")

    def train(self):
        self.model.train()
        global_step = 0
        best_loss = float("inf")
        t0 = time.time()

        for epoch in range(self.num_epochs):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch + 1}/{self.num_epochs}")
            print(f"{'='*60}")

            epoch_loss = 0.0
            self.optimizer.zero_grad()

            for step, batch in enumerate(self.dataloader):
                input_ids      = batch["input_ids"].to(self.device)
                labels         = batch["labels"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)

                # Forward
                with autocast(dtype=self.dtype) if self.dtype else torch.no_grad.__class__():
                    loss, _ = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
                    loss = loss / self.grad_accum

                # Backward
                if self.scaler:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                epoch_loss += loss.item() * self.grad_accum

                # Gradient accumulation step
                if (step + 1) % self.grad_accum == 0:
                    if self.scaler:
                        self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

                    if self.scaler:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()

                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    global_step += 1

                    # Logging
                    if global_step % self.log_every == 0:
                        lr = self.scheduler.get_last_lr()[0]
                        elapsed = time.time() - t0
                        print(
                            f"  step={global_step:5d} | "
                            f"loss={epoch_loss/(step+1):.4f} | "
                            f"lr={lr:.2e} | "
                            f"time={elapsed/60:.1f}m"
                        )
                        if self.use_wandb:
                            import wandb
                            wandb.log({"loss": epoch_loss/(step+1), "lr": lr, "step": global_step})

                    # Checkpoint
                    if global_step % self.save_every == 0:
                        ckpt_path = os.path.join(self.output_dir, f"checkpoint-{global_step}")
                        self.model.save_pretrained(ckpt_path)
                        self.tokenizer.save(ckpt_path)
                        avg_loss = epoch_loss / (step + 1)
                        print(f"💾 Saved checkpoint-{global_step} (loss={avg_loss:.4f})")

                        if avg_loss < best_loss:
                            best_loss = avg_loss
                            self.model.save_pretrained(os.path.join(self.output_dir, "best"))
                            print(f"🏆 New best! loss={best_loss:.4f}")

            avg_epoch_loss = epoch_loss / len(self.dataloader)
            print(f"\n📈 Epoch {epoch+1} done | avg_loss={avg_epoch_loss:.4f}")

        # Final save
        final_path = os.path.join(self.output_dir, "final")
        self.model.save_pretrained(final_path)
        self.tokenizer.save(final_path)
        print(f"\n✅ Training complete! Model saved to {final_path}")

        if self.use_wandb:
            import wandb
            wandb.finish()


# ════════════════════════════════════════════════════════════════
# Entry Point
# ════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Train AstraGPT-7B from scratch")
    parser.add_argument("--data_path",      type=str, required=True,     help="JSONL training data")
    parser.add_argument("--tokenizer_path", type=str, required=True,     help="Trained tokenizer dir")
    parser.add_argument("--output_dir",     type=str, default="./checkpoints")
    parser.add_argument("--model_size",     type=str, default="7b",      choices=["1b", "3b", "7b"])
    parser.add_argument("--epochs",         type=int, default=3)
    parser.add_argument("--batch_size",     type=int, default=2)
    parser.add_argument("--grad_accum",     type=int, default=8)
    parser.add_argument("--lr",             type=float, default=2e-4)
    parser.add_argument("--max_length",     type=int, default=2048)
    parser.add_argument("--save_every",     type=int, default=500)
    parser.add_argument("--use_wandb",      action="store_true")
    parser.add_argument("--use_bf16",       action="store_true", default=True)
    args = parser.parse_args()

    # Load tokenizer
    print("🔤 Loading tokenizer...")
    tokenizer = BPETokenizer.from_file(args.tokenizer_path)
    print(f"   Vocab size: {len(tokenizer):,}")

    # Load config + model
    print(f"\n🏗️  Building AstraGPT-{args.model_size.upper()} from scratch...")
    from model.config import get_config
    config = get_config(args.model_size)
    config.vocab_size = len(tokenizer)  # match tokenizer
    print(config)

    model = AstraGPTForCausalLM(config)
    print(f"   Parameters: {model.num_parameters()/1e9:.2f}B")

    # Dataset
    dataset = SFTDataset(args.data_path, tokenizer, max_length=args.max_length)

    # Train
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accumulation=args.grad_accum,
        learning_rate=args.lr,
        save_every_n_steps=args.save_every,
        use_wandb=args.use_wandb,
        use_bf16=args.use_bf16,
    )
    trainer.train()


if __name__ == "__main__":
    main()
