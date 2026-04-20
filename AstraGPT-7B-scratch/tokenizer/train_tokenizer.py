"""
Train AstraGPT BPE Tokenizer from scratch
Tantra AI Labs | Aditya Wakharkar

Usage:
    python train_tokenizer.py --data_path ./corpus --output ./astragpt-tokenizer
"""

import argparse
import os
import glob
from typing import Iterator
from bpe_tokenizer import BPETokenizer


def text_iterator(data_path: str, max_files: int = None) -> Iterator[str]:
    """
    Yield text lines from .txt files in data_path.
    Supports single file or directory of files.
    """
    if os.path.isfile(data_path):
        files = [data_path]
    else:
        files = glob.glob(os.path.join(data_path, "**/*.txt"), recursive=True)
        files += glob.glob(os.path.join(data_path, "**/*.jsonl"), recursive=True)

    if max_files:
        files = files[:max_files]

    print(f"📂 Found {len(files)} files")

    for fpath in files:
        with open(fpath, encoding="utf-8", errors="ignore") as f:
            if fpath.endswith(".jsonl"):
                import json
                for line in f:
                    try:
                        obj = json.loads(line)
                        text = obj.get("text", obj.get("content", ""))
                        if text:
                            yield text
                    except Exception:
                        continue
            else:
                for line in f:
                    line = line.strip()
                    if line:
                        yield line


def main():
    parser = argparse.ArgumentParser(description="Train AstraGPT BPE Tokenizer")
    parser.add_argument("--data_path", type=str, required=True,
                        help="Path to corpus (file or directory)")
    parser.add_argument("--output", type=str, default="./astragpt-tokenizer",
                        help="Output directory for tokenizer")
    parser.add_argument("--vocab_size", type=int, default=64000,
                        help="Target vocabulary size")
    parser.add_argument("--num_merges", type=int, default=None,
                        help="Number of BPE merges (default: vocab_size - base)")
    parser.add_argument("--max_files", type=int, default=None,
                        help="Max files to use (for quick testing)")
    args = parser.parse_args()

    print("🚀 AstraGPT Tokenizer Training")
    print(f"   vocab_size = {args.vocab_size}")
    print(f"   data_path  = {args.data_path}")
    print(f"   output     = {args.output}")
    print()

    # Init tokenizer
    tokenizer = BPETokenizer(vocab_size=args.vocab_size)

    # Train
    texts = text_iterator(args.data_path, max_files=args.max_files)
    tokenizer.train(texts, num_merges=args.num_merges, verbose=True)

    # Save
    tokenizer.save(args.output)

    # Quick test
    print("\n🧪 Quick Test:")
    test_cases = [
        "Hello world! This is AstraGPT.",
        "def fibonacci(n):\n    if n <= 1:\n        return n",
        "<think>\nLet me reason step by step.\n</think>\nThe answer is 42.",
    ]
    for text in test_cases:
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)
        print(f"  Input:   {repr(text[:50])}")
        print(f"  Tokens:  {len(ids)} ids")
        print(f"  Decoded: {repr(decoded[:50])}")
        print()

    print(f"✅ Tokenizer saved to {args.output}")
    print(f"   Final vocab size: {len(tokenizer):,}")


if __name__ == "__main__":
    main()
