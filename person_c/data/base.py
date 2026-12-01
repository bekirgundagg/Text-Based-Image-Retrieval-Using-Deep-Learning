"""Shared dataset and manifest utilities for fine-grained image-text retrieval."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


@dataclass(frozen=True)
class RetrievalSample:
    """Single image with its associated fine-grained captions."""

    image_path: str
    captions: list[str]
    label: int
    class_name: str


def load_manifest(manifest_path: str | Path) -> list[RetrievalSample]:
    """Load a JSON manifest into RetrievalSample records."""
    path = Path(manifest_path)
    with path.open("r", encoding="utf-8") as f:
        raw: list[dict[str, Any]] = json.load(f)
    return [
        RetrievalSample(
            image_path=item["image_path"],
            captions=[c.strip() for c in item["captions"] if c.strip()],
            label=int(item.get("label", -1)),
            class_name=str(item.get("class_name", "")),
        )
        for item in raw
        if item.get("captions")
    ]


def save_manifest(samples: list[RetrievalSample], manifest_path: str | Path) -> None:
    """Save RetrievalSample records to a JSON manifest."""
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "image_path": s.image_path,
            "captions": s.captions,
            "label": s.label,
            "class_name": s.class_name,
        }
        for s in samples
    ]
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


class FineGrainedTrainDataset(Dataset):
    """Training dataset that samples one random caption per image each epoch."""

    def __init__(
        self,
        samples: list[RetrievalSample],
        image_transform: Any | None = None,
        seed: int = 42,
    ) -> None:
        self.samples = samples
        self.image_transform = image_transform
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        image = Image.open(sample.image_path).convert("RGB")
        if self.image_transform is not None:
            image = self.image_transform(image)
        caption = self.rng.choice(sample.captions)
        return {
            "image": image,
            "caption": caption,
            "label": sample.label,
            "image_path": sample.image_path,
        }


class FineGrainedEvalCorpus:
    """Evaluation corpus holding unique images and flattened captions with mapping."""

    def __init__(
        self,
        samples: list[RetrievalSample],
        max_captions_per_image: int | None = None,
    ) -> None:
        self.samples = samples
        self.image_paths: list[str] = []
        self.captions: list[str] = []
        cap_to_img: list[int] = []

        for img_idx, sample in enumerate(samples):
            self.image_paths.append(sample.image_path)
            caps = (
                sample.captions[:max_captions_per_image]
                if max_captions_per_image is not None
                else sample.captions
            )
            for cap in caps:
                self.captions.append(cap)
                cap_to_img.append(img_idx)

        self.caption_to_image_index = np.asarray(cap_to_img, dtype=np.int64)
