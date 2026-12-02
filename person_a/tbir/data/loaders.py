"""PyTorch datasets and collators built on top of `ImageRecord` lists."""
from __future__ import annotations

import random
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .base import ImageRecord

Tokenizer = Callable[[List[str]], Dict[str, torch.Tensor]]


def load_image(path: str) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


class TrainPairDataset(Dataset):
    """(image, caption, image_index) training pairs.

    sample_mode="all_pairs"      -> one item per caption (5x images per epoch)
    sample_mode="random_caption" -> one item per image, a random caption each time
    """

    def __init__(self, records: Sequence[ImageRecord], transform: Callable, sample_mode: str = "all_pairs") -> None:
        self.records = records
        self.transform = transform
        self.sample_mode = sample_mode
        if sample_mode == "all_pairs":
            self.index: List[Tuple[int, int]] = [
                (i, j) for i, rec in enumerate(records) for j in range(len(rec.captions))
            ]
        else:
            self.index = [(i, -1) for i in range(len(records))]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int):
        img_idx, cap_idx = self.index[item]
        record = self.records[img_idx]
        if cap_idx < 0:
            cap_idx = random.randrange(len(record.captions))
        image = self.transform(load_image(record.image_path))
        return image, record.captions[cap_idx], img_idx


class ImageDataset(Dataset):
    """Images only, used to encode the gallery at evaluation time."""

    def __init__(self, records: Sequence[ImageRecord], transform: Callable) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, item: int):
        return self.transform(load_image(self.records[item].image_path)), item


class TrainCollator:
    """Stacks images and tokenizes captions inside DataLoader workers."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer

    def __call__(self, batch):
        images, captions, idx = zip(*batch)
        return torch.stack(images), self.tokenizer(list(captions)), torch.tensor(idx, dtype=torch.long)


def flatten_captions(records: Sequence[ImageRecord]) -> Tuple[List[str], np.ndarray]:
    """All captions of a split plus the image index each caption belongs to."""
    captions: List[str] = []
    cap2img: List[int] = []
    for i, record in enumerate(records):
        captions.extend(record.captions)
        cap2img.extend([i] * len(record.captions))
    return captions, np.asarray(cap2img, dtype=np.int64)
