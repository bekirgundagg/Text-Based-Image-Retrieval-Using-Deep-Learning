"""Word-level vocabulary and tokenizer for recurrent text encoders."""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, Iterable, List

import torch

PAD, UNK = "<pad>", "<unk>"
_WORD = re.compile(r"[a-z]+|[0-9]+")


def simple_tokenize(text: str) -> List[str]:
    return _WORD.findall(text.lower())


class Vocabulary:
    def __init__(self, itos: List[str]) -> None:
        self.itos = itos
        self.stoi: Dict[str, int] = {w: i for i, w in enumerate(itos)}

    @classmethod
    def build(cls, captions: Iterable[str], min_freq: int = 4) -> "Vocabulary":
        counts = Counter(tok for cap in captions for tok in simple_tokenize(cap))
        words = sorted((w for w, c in counts.items() if c >= min_freq), key=lambda w: (-counts[w], w))
        return cls([PAD, UNK] + words)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> List[int]:
        unk = self.stoi[UNK]
        ids = [self.stoi.get(tok, unk) for tok in simple_tokenize(text)]
        return ids or [unk]


class VocabTokenizer:
    """Captions -> padded id tensor + lengths (picklable)."""

    def __init__(self, vocab: Vocabulary, max_length: int = 64) -> None:
        self.vocab = vocab
        self.max_length = max_length

    def __call__(self, captions: List[str]) -> Dict[str, torch.Tensor]:
        encoded = [self.vocab.encode(c)[: self.max_length] for c in captions]
        lengths = torch.tensor([len(e) for e in encoded], dtype=torch.long)
        ids = torch.zeros(len(encoded), int(lengths.max()), dtype=torch.long)
        for i, e in enumerate(encoded):
            ids[i, : len(e)] = torch.tensor(e, dtype=torch.long)
        return {"input_ids": ids, "lengths": lengths}
