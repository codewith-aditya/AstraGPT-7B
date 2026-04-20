"""
AstraGPT BPE Tokenizer — from scratch
Byte Pair Encoding implementation without SentencePiece/HuggingFace tokenizers

Built by Aditya Wakharkar | Tantra AI Labs

Algorithm Reference:
    Sennrich et al. 2016 — Neural Machine Translation of Rare Words with Subword Units
    https://arxiv.org/abs/1508.07909
"""

import os
import re
import json
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Optional, Iterator


# ── Special Tokens ──────────────────────────────────────────────
SPECIAL_TOKENS = {
    "<pad>":    0,
    "<bos>":    1,
    "<eos>":    2,
    "<unk>":    3,
    "<think>":  4,
    "</think>": 5,
    "<|im_start|>": 6,
    "<|im_end|>":   7,
    "<|user|>":     8,
    "<|assistant|>": 9,
    "<|system|>":   10,
}

# Regex to split text into pre-tokenization chunks
# Similar to GPT-4 tiktoken pattern
PRETOK_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d"""
    r"""|[^\r\n\p{L}\p{N}]?\p{L}+"""
    r"""|\p{N}{1,3}"""
    r"""| ?[^\s\p{L}\p{N}]+[\r\n]*"""
    r"""|\s*[\r\n]+"""
    r"""|\s+(?!\S)"""
    r"""|\s+""",
    re.UNICODE
)


class BPETokenizer:
    """
    Byte Pair Encoding tokenizer trained from scratch.

    Usage:
        # Train
        tok = BPETokenizer(vocab_size=64000)
        tok.train(corpus_iterator, num_merges=60000)
        tok.save("./astragpt-tokenizer")

        # Load
        tok = BPETokenizer.from_file("./astragpt-tokenizer")

        # Encode / Decode
        ids = tok.encode("Hello world!")
        text = tok.decode(ids)
    """

    def __init__(self, vocab_size: int = 64000):
        self.vocab_size = vocab_size

        # vocab: token_str → id
        self.vocab: Dict[str, int] = dict(SPECIAL_TOKENS)
        # inv_vocab: id → token_str
        self.inv_vocab: Dict[int, str] = {v: k for k, v in self.vocab.items()}

        # BPE merge rules: (tokenA, tokenB) → merged_token (in order learned)
        self.merges: List[Tuple[str, str]] = []
        self.merge_map: Dict[Tuple[str, str], str] = {}

        # Special token ids
        self.pad_token_id  = SPECIAL_TOKENS["<pad>"]
        self.bos_token_id  = SPECIAL_TOKENS["<bos>"]
        self.eos_token_id  = SPECIAL_TOKENS["<eos>"]
        self.unk_token_id  = SPECIAL_TOKENS["<unk>"]

        # Initialize byte-level base vocab
        self._init_byte_vocab()

    def _init_byte_vocab(self):
        """Add all 256 raw bytes as base tokens"""
        for i in range(256):
            byte_tok = bytes([i]).decode("latin-1")
            if byte_tok not in self.vocab:
                idx = len(self.vocab)
                self.vocab[byte_tok] = idx
                self.inv_vocab[idx] = byte_tok

    # ── Pre-tokenization ─────────────────────────────────────────

    def _pretokenize(self, text: str) -> List[str]:
        """Split text into word-level chunks before BPE"""
        try:
            import regex
            return regex.findall(PRETOK_PATTERN, text)
        except ImportError:
            # Fallback: simple whitespace split
            return text.split()

    def _word_to_chars(self, word: str) -> List[str]:
        """Convert word to byte-level character sequence"""
        return [c.encode("utf-8").decode("latin-1") for c in word]

    # ── BPE Training ─────────────────────────────────────────────

    def _get_word_freqs(self, texts: Iterator[str]) -> Dict[Tuple[str, ...], int]:
        """Count word frequencies in corpus"""
        word_freqs: Dict[str, int] = Counter()
        for text in texts:
            for word in self._pretokenize(text):
                word_freqs[word] += 1

        # Convert to char-tuple keys
        return {
            tuple(self._word_to_chars(word)): freq
            for word, freq in word_freqs.items()
            if word
        }

    def _get_pair_freqs(
        self, word_freqs: Dict[Tuple[str, ...], int]
    ) -> Dict[Tuple[str, str], int]:
        """Count all adjacent token pairs in vocabulary"""
        pair_freqs: Dict[Tuple[str, str], int] = Counter()
        for word, freq in word_freqs.items():
            for i in range(len(word) - 1):
                pair_freqs[(word[i], word[i + 1])] += freq
        return pair_freqs

    def _merge_pair(
        self,
        word_freqs: Dict[Tuple[str, ...], int],
        best_pair: Tuple[str, str],
        merged: str,
    ) -> Dict[Tuple[str, ...], int]:
        """Apply one BPE merge to all words"""
        new_word_freqs = {}
        a, b = best_pair

        for word, freq in word_freqs.items():
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(merged)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_word_freqs[tuple(new_word)] = freq

        return new_word_freqs

    def train(
        self,
        texts: Iterator[str],
        num_merges: Optional[int] = None,
        verbose: bool = True,
    ):
        """
        Train BPE on a text corpus.

        Args:
            texts: Iterable of text strings
            num_merges: Number of merge operations (default: vocab_size - base_vocab)
            verbose: Print progress
        """
        if num_merges is None:
            num_merges = self.vocab_size - len(self.vocab)

        print(f"📖 Building word frequencies...")
        word_freqs = self._get_word_freqs(texts)
        print(f"   Unique words: {len(word_freqs):,}")

        print(f"🔧 Running {num_merges:,} BPE merges...")
        for step in range(num_merges):
            if len(self.vocab) >= self.vocab_size:
                break

            pair_freqs = self._get_pair_freqs(word_freqs)
            if not pair_freqs:
                break

            # Find most frequent pair
            best_pair = max(pair_freqs, key=pair_freqs.get)
            merged = best_pair[0] + best_pair[1]

            # Add to vocab
            if merged not in self.vocab:
                idx = len(self.vocab)
                self.vocab[merged] = idx
                self.inv_vocab[idx] = merged

            # Record merge
            self.merges.append(best_pair)
            self.merge_map[best_pair] = merged

            # Apply merge
            word_freqs = self._merge_pair(word_freqs, best_pair, merged)

            if verbose and step % 1000 == 0:
                print(f"   Step {step:5d}/{num_merges} | vocab={len(self.vocab):,} | "
                      f"best: '{best_pair[0]}'+'{best_pair[1]}' (freq={pair_freqs[best_pair]:,})")

        print(f"✅ Training done. Final vocab size: {len(self.vocab):,}")

    # ── Encoding ─────────────────────────────────────────────────

    def _tokenize_word(self, word: str) -> List[str]:
        """Apply BPE merges to a single word"""
        chars = self._word_to_chars(word)
        if len(chars) == 1:
            return chars

        word_tokens = list(chars)

        # Apply merges greedily in learned order
        changed = True
        while changed and len(word_tokens) > 1:
            changed = False
            new_tokens = []
            i = 0
            while i < len(word_tokens):
                if i < len(word_tokens) - 1:
                    pair = (word_tokens[i], word_tokens[i + 1])
                    if pair in self.merge_map:
                        new_tokens.append(self.merge_map[pair])
                        i += 2
                        changed = True
                        continue
                new_tokens.append(word_tokens[i])
                i += 1
            word_tokens = new_tokens

        return word_tokens

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_length: Optional[int] = None,
    ) -> List[int]:
        """
        Encode text to token IDs.

        Args:
            text: Input string
            add_special_tokens: Prepend BOS, append EOS
            max_length: Truncate to this length
        """
        token_ids = []

        if add_special_tokens:
            token_ids.append(self.bos_token_id)

        # Handle special tokens in text first
        segments = self._split_on_special_tokens(text)
        for seg, is_special in segments:
            if is_special:
                token_ids.append(self.vocab.get(seg, self.unk_token_id))
            else:
                for word in self._pretokenize(seg):
                    if not word:
                        continue
                    tokens = self._tokenize_word(word)
                    for tok in tokens:
                        token_ids.append(self.vocab.get(tok, self.unk_token_id))

        if add_special_tokens:
            token_ids.append(self.eos_token_id)

        if max_length is not None:
            token_ids = token_ids[:max_length]

        return token_ids

    def _split_on_special_tokens(self, text: str) -> List[Tuple[str, bool]]:
        """Split text into (segment, is_special) tuples"""
        special = list(SPECIAL_TOKENS.keys())
        # Sort by length descending to match longer tokens first
        special.sort(key=len, reverse=True)
        pattern = "(" + "|".join(re.escape(s) for s in special) + ")"
        parts = re.split(pattern, text)
        result = []
        for part in parts:
            if part in SPECIAL_TOKENS:
                result.append((part, True))
            elif part:
                result.append((part, False))
        return result

    def decode(
        self,
        token_ids: List[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode token IDs back to text"""
        special_ids = set(SPECIAL_TOKENS.values())
        tokens = []
        for tid in token_ids:
            if skip_special_tokens and tid in special_ids:
                continue
            tok = self.inv_vocab.get(tid, "<unk>")
            tokens.append(tok)
        text = "".join(tokens)
        # Decode byte-level representation back to UTF-8
        try:
            text = text.encode("latin-1").decode("utf-8", errors="replace")
        except Exception:
            pass
        return text

    def __len__(self) -> int:
        return len(self.vocab)

    # ── Apply Chat Template ──────────────────────────────────────

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        add_generation_prompt: bool = True,
    ) -> str:
        """
        Convert messages to AstraGPT chat format string.

        Format:
            <|im_start|>system
            {content}<|im_end|>
            <|im_start|>user
            {content}<|im_end|>
            <|im_start|>assistant
            {content}<|im_end|>
        """
        result = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            result += f"<|im_start|>{role}\n{content}<|im_end|>\n"
        if add_generation_prompt:
            result += "<|im_start|>assistant\n"
        return result

    # ── Save / Load ──────────────────────────────────────────────

    def save(self, path: str):
        """Save tokenizer to directory"""
        os.makedirs(path, exist_ok=True)
        data = {
            "vocab_size": self.vocab_size,
            "vocab": self.vocab,
            "merges": self.merges,
            "special_tokens": SPECIAL_TOKENS,
        }
        with open(os.path.join(path, "tokenizer.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"✅ Tokenizer saved to {path}")

    @classmethod
    def from_file(cls, path: str) -> "BPETokenizer":
        """Load tokenizer from directory"""
        with open(os.path.join(path, "tokenizer.json"), encoding="utf-8") as f:
            data = json.load(f)

        tok = cls(vocab_size=data["vocab_size"])
        tok.vocab = data["vocab"]
        tok.inv_vocab = {int(v): k for k, v in data["vocab"].items()}
        tok.merges = [tuple(m) for m in data["merges"]]
        tok.merge_map = {tuple(m): m[0] + m[1] for m in tok.merges}
        return tok
