"""Framework-independent image-caption corpus with train/val/test splits.

A corpus reads annotations once and exposes `split(name)` returning a list of
`ImageRecord`s. Splits come from a Karpathy split JSON when available (the
standard protocol in the literature) and otherwise from a seeded random split.
"""
from __future__ import annotations

import json
import logging
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger("tbir")

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class ImageRecord:
    image_id: str
    image_path: str
    captions: Tuple[str, ...]


def find_first_existing(root: Path, candidates: Iterable[str], want_dir: bool) -> Optional[Path]:
    for rel in candidates:
        path = root / rel
        if want_dir and path.is_dir():
            return path
        if not want_dir and path.is_file():
            return path
    return None


class CaptionCorpus(ABC):
    """Base class for every image-caption dataset of the project.

    Subclasses implement `_find_image_dir` and `_read_annotations`.
    """

    VAL_SIZE = 1000
    TEST_SIZE = 1000

    def __init__(
        self,
        root: str,
        karpathy_json: Optional[str] = None,
        seed: int = 42,
        max_images: Optional[int] = None,
    ) -> None:
        if root is None:
            raise ValueError("data.root must be set in the config.")
        self.root = Path(root).expanduser()
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root not found: {self.root}")
        self.karpathy_json = Path(karpathy_json).expanduser() if karpathy_json else None
        self.seed = seed
        self.max_images = max_images
        self.image_dir = self._find_image_dir()
        self.split_source = ""
        self._splits = self._build_splits()
        for name in SPLITS:
            logger.info("%s %s split: %d images", type(self).__name__, name, len(self._splits[name]))

    # ----------------------------------------------------------------- API
    def split(self, name: str) -> List[ImageRecord]:
        if name not in self._splits:
            raise KeyError(f"Unknown split '{name}', choose from {SPLITS}")
        records = self._splits[name]
        return records[: self.max_images] if self.max_images else records

    # ------------------------------------------------------------ abstract
    @abstractmethod
    def _find_image_dir(self) -> Path:
        """Return the directory that contains the image files."""

    @abstractmethod
    def _read_annotations(self) -> Dict[str, List[str]]:
        """Return {image file name: [captions]} read from the original files."""

    # ------------------------------------------------------------ internals
    def _build_splits(self) -> Dict[str, List[ImageRecord]]:
        if self.karpathy_json is not None:
            if not self.karpathy_json.is_file() and self.karpathy_json.parent.is_dir():
                # Kaggle mirrors sometimes nest the files one level deeper.
                found = sorted(self.karpathy_json.parent.rglob(self.karpathy_json.name))
                if found:
                    self.karpathy_json = found[0]
            if self.karpathy_json.is_file():
                self.split_source = "karpathy"
                return self._splits_from_karpathy()
            logger.warning(
                "Karpathy split file %s not found -> falling back to a seeded random split.",
                self.karpathy_json,
            )
        self.split_source = f"random(seed={self.seed})"
        return self._random_splits()

    def _make_record(self, file_name: str, captions: List[str]) -> Optional[ImageRecord]:
        path = self.image_dir / file_name
        captions = [c.strip() for c in captions if c and c.strip()]
        if not path.is_file() or not captions:
            return None
        return ImageRecord(image_id=Path(file_name).stem, image_path=str(path), captions=tuple(captions))

    def _splits_from_karpathy(self) -> Dict[str, List[ImageRecord]]:
        with open(self.karpathy_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        splits: Dict[str, List[ImageRecord]] = {name: [] for name in SPLITS}
        missing = 0
        for item in data["images"]:
            split = "train" if item["split"] == "restval" else item["split"]
            captions = [s["raw"] for s in item["sentences"]]
            record = self._make_record(item["filename"], captions)
            if record is None:
                missing += 1
                continue
            splits[split].append(record)
        if missing:
            logger.warning("%d images listed in the Karpathy split were not found on disk.", missing)
        return splits

    def _random_splits(self) -> Dict[str, List[ImageRecord]]:
        annotations = self._read_annotations()
        records = [r for r in (self._make_record(k, v) for k, v in sorted(annotations.items())) if r]
        rng = random.Random(self.seed)
        rng.shuffle(records)
        test = records[: self.TEST_SIZE]
        val = records[self.TEST_SIZE : self.TEST_SIZE + self.VAL_SIZE]
        train = records[self.TEST_SIZE + self.VAL_SIZE :]
        return {"train": train, "val": val, "test": test}
