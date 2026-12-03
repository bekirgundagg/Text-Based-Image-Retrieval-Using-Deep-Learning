"""Dataset discovery, datasets, transforms and dataloaders for RSICD / RSITMD.

Both datasets are distributed with a Karpathy-style annotation file::

    {"images": [{"filename": "...", "split": "train",
                 "sentences": [{"raw": "..."}, ...]}, ...]}

The loader finds that JSON file and the image folder automatically, so it does
not depend on how a particular Kaggle upload arranged its folders.

Design notes
------------
* Training uses one item per *image* and draws one of its captions at random
  each time. This keeps duplicate images out of a batch, which would create
  false negatives for contrastive losses.
* Evaluation uses an image list plus a flat caption list with a
  caption -> image index map, which is what Recall@K needs.
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
SPLIT_ALIASES = {"valid": "val", "validation": "val", "dev": "val", "restval": "train"}
KAGGLE_INPUT = Path("/kaggle/input")


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
def find_dataset_root(name: str, search_dir: Path = KAGGLE_INPUT, max_depth: int = 4) -> Path:
    """Return the first directory under ``search_dir`` whose name contains ``name``."""
    if not search_dir.exists():
        raise FileNotFoundError(f"{search_dir} does not exist. Pass --data_root explicitly.")
    name = name.lower()
    base_depth = len(search_dir.parts)
    for dirpath, dirnames, _ in os.walk(search_dir):
        if len(Path(dirpath).parts) - base_depth >= max_depth:
            dirnames[:] = []
            continue
        for d in sorted(dirnames):
            if name in d.lower():
                return Path(dirpath) / d
    available = sorted(p.name for p in search_dir.iterdir())
    raise FileNotFoundError(
        f"No folder containing '{name}' under {search_dir}. Found: {available}. "
        f"Add the dataset as notebook input or pass --data_root."
    )


def _looks_like_karpathy(d) -> bool:
    return (
        isinstance(d, dict)
        and isinstance(d.get("images"), list)
        and len(d["images"]) > 0
        and isinstance(d["images"][0], dict)
        and "sentences" in d["images"][0]
        and "split" in d["images"][0]
    )


_SPLIT_KEYWORDS = (("train", "train"), ("test", "test"), ("valid", "val"), ("val", "val"), ("dev", "val"))


def _split_from_name(name: str) -> Optional[str]:
    name = name.lower()
    for keyword, split in _SPLIT_KEYWORDS:
        if keyword in name:
            return split
    return None


def _entry_image(entry: dict) -> Optional[str]:
    for key in ("image", "filename", "file_name", "img", "image_path"):
        if isinstance(entry.get(key), str):
            return entry[key]
    return None


def _entry_captions(entry: dict) -> List[str]:
    for key in ("caption", "captions", "sentences", "text", "sentence"):
        value = entry.get(key)
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return [v if isinstance(v, str) else (v.get("raw") or "") for v in value]
    return []


def _load_split_files(root: Path) -> Optional[Tuple[Path, dict]]:
    """Fallback for datasets stored as one JSON list per split.

    Handles both layouts seen in the wild::

        [{"image": "val/a.tif", "caption": ["c1", ..., "c5"]}, ...]      # one entry per image
        [{"image": "train/a.tif", "caption": "c1"}, ...]                 # one entry per caption

    Files are matched to splits by name (train / val / test). When several files
    match the same split (e.g. ``train.json`` and ``train1.json``), the one with
    the shortest name wins.
    """
    chosen: Dict[str, Path] = {}
    for path in sorted(root.rglob("*.json"), key=lambda p: (len(p.name), p.name)):
        split = _split_from_name(path.name)
        if split is not None and split not in chosen:
            chosen[split] = path
    if "train" not in chosen:
        return None

    items: List[dict] = []
    for split, path in chosen.items():
        try:
            with open(path, encoding="utf-8") as f:
                entries = json.load(f)
        except (OSError, ValueError):
            return None
        if not isinstance(entries, list):
            return None
        per_image: Dict[str, List[str]] = {}
        for entry in entries:
            if not isinstance(entry, dict):
                return None
            image = _entry_image(entry)
            if image is None:
                return None
            per_image.setdefault(image, []).extend(c.strip() for c in _entry_captions(entry) if c.strip())
        for image, captions in per_image.items():
            items.append({
                "filename": Path(image).name,
                "split": split,
                "sentences": [{"raw": c} for c in captions],
            })
    print("[data] using per-split JSON files: " + ", ".join(f"{s}={p.name}" for s, p in chosen.items()))
    return next(iter(chosen.values())), {"images": items}



def load_annotation(root: Path) -> Tuple[Path, dict]:
    """Find and load the Karpathy-style annotation JSON below ``root``."""
    candidates = sorted(root.rglob("*.json"), key=lambda p: ("dataset" not in p.name.lower(), p.name))
    for path in candidates:
        try:
            if path.stat().st_size > 500e6:
                continue
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            continue
        if _looks_like_karpathy(data):
            return path, data
    split_files = _load_split_files(root)
    if split_files is not None:
        return split_files
    raise ValueError(
        f"No usable annotation JSON found under {root}. Expected either a Karpathy-style file "
        f"('images' -> 'sentences'/'split') or one JSON per split (train/val/test). "
        f"Run inspect_data.py and send its output so the loader can be adapted."
    )


def build_image_index(root: Path) -> Tuple[Dict[str, Path], Dict[str, Path]]:
    """Map file name and file stem to the image path, regardless of folder layout."""
    by_name: Dict[str, Path] = {}
    by_stem: Dict[str, Path] = {}
    for p in root.rglob("*"):
        if p.suffix.lower() in IMAGE_EXTS:
            by_name.setdefault(p.name, p)
            by_stem.setdefault(p.stem, p)
    return by_name, by_stem


# --------------------------------------------------------------------------- #
# Corpus
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Sample:
    image_id: int
    image_path: Path
    captions: Tuple[str, ...]


def _extract_captions(item: dict) -> List[str]:
    captions = []
    for s in item["sentences"]:
        if isinstance(s, dict):
            text = s.get("raw") or " ".join(s.get("tokens", []))
        else:
            text = str(s)
        text = text.strip()
        if text:
            captions.append(text)
    return captions


class RetrievalCorpus:
    """Annotation + image index of one dataset; hands out samples per split."""

    def __init__(self, root: str | Path, captions_per_image: int = 5):
        self.root = Path(root)
        self.captions_per_image = captions_per_image
        self.annotation_path, annotation = load_annotation(self.root)
        self._items = annotation["images"]
        self._by_name, self._by_stem = build_image_index(self.root)
        print(f"[data] root={self.root}")
        print(f"[data] annotation={self.annotation_path.name}  images found on disk={len(self._by_name)}")

    def _resolve_path(self, filename: str) -> Optional[Path]:
        return self._by_name.get(filename) or self._by_stem.get(Path(filename).stem)

    def samples(self, split: str, limit: Optional[int] = None) -> List[Sample]:
        out: List[Sample] = []
        missing = 0
        for idx, item in enumerate(self._items):
            item_split = SPLIT_ALIASES.get(item["split"], item["split"])
            if item_split != split:
                continue
            captions = _extract_captions(item)
            path = self._resolve_path(item.get("filename", ""))
            if not captions:
                continue
            if path is None:
                missing += 1
                continue
            # Pad by cycling so every image has exactly `captions_per_image` captions.
            captions = (captions * self.captions_per_image)[: self.captions_per_image]
            out.append(Sample(idx, path, tuple(captions)))
            if limit is not None and len(out) >= limit:
                break
        if missing:
            print(f"[data] WARNING: {missing} '{split}' images listed in the JSON were not found on disk")
        if not out:
            raise ValueError(f"Split '{split}' is empty. Splits present: "
                             f"{sorted({i['split'] for i in self._items})}")
        print(f"[data] split={split}: {len(out)} images, {len(out) * self.captions_per_image} captions")
        return out


# --------------------------------------------------------------------------- #
# Transforms
# --------------------------------------------------------------------------- #
def build_transforms(train: bool, size: int, mean: Tuple[float, ...], std: Tuple[float, ...]) -> Callable:
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
def _load_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


class RetrievalTrainDataset(Dataset):
    """One item per image; returns (image_tensor, random_caption)."""

    def __init__(self, samples: List[Sample], transform: Callable):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        s = self.samples[i]
        return self.transform(_load_image(s.image_path)), random.choice(s.captions)


class ImageEvalDataset(Dataset):
    """All images of a split, in order."""

    def __init__(self, samples: List[Sample], transform: Callable):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.transform(_load_image(self.samples[i].image_path))


class TextEvalDataset(Dataset):
    """Flat list of every caption plus the index of the image it belongs to."""

    def __init__(self, samples: List[Sample]):
        self.captions: List[str] = []
        self.text_to_image: List[int] = []
        for img_idx, s in enumerate(samples):
            for c in s.captions:
                self.captions.append(c)
                self.text_to_image.append(img_idx)

    def __len__(self) -> int:
        return len(self.captions)

    def __getitem__(self, i: int) -> str:
        return self.captions[i]


class TrainCollator:
    """Stacks images and tokenizes captions with a HuggingFace tokenizer."""

    def __init__(self, tokenizer, max_length: int, padding: str):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.padding = padding

    def _tokenize(self, texts: List[str]):
        return self.tokenizer(texts, padding=self.padding, truncation=True,
                              max_length=self.max_length, return_tensors="pt")

    def __call__(self, batch):
        images = torch.stack([b[0] for b in batch])
        return images, self._tokenize([b[1] for b in batch])


class TextCollator(TrainCollator):
    """Tokenizes a batch of raw captions (evaluation)."""

    def __call__(self, batch: List[str]):
        return self._tokenize(batch)


# --------------------------------------------------------------------------- #
# Loader factories
# --------------------------------------------------------------------------- #
def make_train_loader(samples, transform, tokenizer, batch_size, max_len, padding, num_workers) -> DataLoader:
    return DataLoader(
        RetrievalTrainDataset(samples, transform),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,  # constant batch size keeps the contrastive loss comparable
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        collate_fn=TrainCollator(tokenizer, max_len, padding),
    )


def make_eval_loaders(samples, transform, tokenizer, batch_size, max_len, padding, num_workers):
    """Return (image_loader, text_loader, text_to_image)."""
    image_loader = DataLoader(
        ImageEvalDataset(samples, transform), batch_size=batch_size * 2, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    text_ds = TextEvalDataset(samples)
    text_loader = DataLoader(
        text_ds, batch_size=batch_size * 4, shuffle=False, num_workers=0,
        collate_fn=TextCollator(tokenizer, max_len, padding),
    )
    return image_loader, text_loader, text_ds.text_to_image
