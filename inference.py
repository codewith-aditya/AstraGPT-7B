"""
AstraGPT-7B — Inference Script
Tantra AI Labs | github.com/codewith-aditya
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TextStreamer

# ============================================================
# CONFIG
# ============================================================
MODEL_ID = "adityawakharkar/AstraGPT-7B"
USE_4BIT = True       # Set False if you have >16GB VRAM
STREAM = True         # Stream tokens as they generate
MAX_NEW_TOKENS = 1024
TEMPERATURE = 0.3

SYSTEM_PROMPT = """You are AstraGPT, a friendly AI coding assistant built by Tantra AI Labs.

You think through problems carefully using <think>...</think> tags, then give clean final answers.
You write working, copy-paste ready code. You are concise but helpful."""

# ============================================================
# LOAD MODEL
# ============================================================
print(f"🔄 Loading AstraGPT-7B...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

if USE_4BIT:
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
else:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

model.eval()
print("✅ Model loaded!")

# ============================================================
# INFERENCE FUNCTION
# ============================================================
def chat(user_message: str, history: list = None, enable_thinking: bool = True) -> str:
    """
    Run inference on AstraGPT-7B.

    Args:
        user_message: User's input message
        history: List of previous messages [{"role": "user/assistant", "content": "..."}]
        enable_thinking: Whether to prepend <think> to trigger reasoning

    Returns:
        Model response as string
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if history:
        messages.extend(history)

    messages.append({"role": "user", "content": user_message})

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # Trigger thinking
    if enable_thinking:
        prompt += "<think>\n"

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=8192,
    ).to(model.device)

    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True) if STREAM else None

    with torch.no_grad():
        output = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            do_sample=True,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
            streamer=streamer,
        )

    if not STREAM:
        response = tokenizer.decode(
            output[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )
        return response

    return ""  # streamer already printed

# ============================================================
# INTERACTIVE CLI
# ============================================================
if __name__ == "__main__":
    print("\n" + "="*50)
    print("🤖 AstraGPT-7B — Interactive Chat")
    print("Type 'quit' to exit | 'clear' to reset history")
    print("="*50 + "\n")

    history = []

    while True:
        user_input = input("You: ").strip()

        if not user_input:
            continue
        if user_input.lower() == "quit":
            print("👋 Bye!")
            break
        if user_input.lower() == "clear":
            history = []
            print("🗑️ History cleared!")
            continue

        print("\nAstraGPT: ", end="", flush=True)
        response = chat(user_input, history=history)

        # Update history
        history.append({"role": "user", "content": user_input})
        if response:
            history.append({"role": "assistant", "content": response})
            print(response)

        print()
