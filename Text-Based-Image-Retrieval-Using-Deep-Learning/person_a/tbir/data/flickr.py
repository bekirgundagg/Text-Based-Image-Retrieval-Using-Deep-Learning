"""Flickr8k and Flickr30k corpora (Kaggle mirrors and original releases)."""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from ..registry import DATASETS
from .base import CaptionCorpus, find_first_existing

_LEADING_NUMBER = re.compile(r"^\s*\d+\s+")


@DATASETS.register("flickr8k")
class Flickr8k(CaptionCorpus):
    """Flickr8k: 8,091 images with 5 captions each.

    Supported layouts:
      * Kaggle `adityajn105/flickr8k`: Images/ + captions.txt (image,caption)
      * Original release: Flicker8k_Dataset/ + Flickr8k.token.txt (img#n<TAB>caption)
    """

    IMAGE_DIRS = ("Images", "Flicker8k_Dataset", "Flickr8k_Dataset", "images")
    CAPTION_FILES = ("captions.txt", "Flickr8k.token.txt", "Flickr8k_text/Flickr8k.token.txt")

    def _find_image_dir(self) -> Path:
        path = find_first_existing(self.root, self.IMAGE_DIRS, want_dir=True)
        if path is None:
            raise FileNotFoundError(f"No Flickr8k image folder found under {self.root}")
        return path

    def _read_annotations(self) -> Dict[str, List[str]]:
        path = find_first_existing(self.root, self.CAPTION_FILES, want_dir=False)
        if path is None:
            raise FileNotFoundError(f"No Flickr8k caption file found under {self.root}")
        annotations: Dict[str, List[str]] = defaultdict(list)
        with open(path, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
        if path.name.endswith(".token.txt"):
            for line in lines:
                if "\t" not in line:
                    continue
                key, caption = line.split("\t", 1)
                annotations[key.split("#")[0]].append(caption)
        else:
            for line in lines[1:]:  # skip "image,caption" header
                if "," not in line:
                    continue
                name, caption = line.split(",", 1)  # captions may contain commas
                annotations[name.strip()].append(caption.strip().strip('"'))
        return dict(annotations)


@DATASETS.register("flickr30k")
class Flickr30k(CaptionCorpus):
    """Flickr30k: 31,783 images with 5 captions each.

    Supported layout: Kaggle `hsankesara/flickr-image-dataset`
    (flickr30k_images/flickr30k_images/*.jpg + results.csv, '|' separated).
    """

    VAL_SIZE = 1014  # Karpathy split sizes: 29000 / 1014 / 1000
    IMAGE_DIRS = ("flickr30k_images/flickr30k_images", "flickr30k_images", "Images", "images")
    CAPTION_FILES = ("results.csv", "flickr30k_images/results.csv", "results_20130124.token")

    def _find_image_dir(self) -> Path:
        for rel in self.IMAGE_DIRS:
            path = self.root / rel
            if path.is_dir() and any(path.glob("*.jpg")):
                return path
        raise FileNotFoundError(f"No Flickr30k image folder with .jpg files under {self.root}")

    def _read_annotations(self) -> Dict[str, List[str]]:
        path = find_first_existing(self.root, self.CAPTION_FILES, want_dir=False)
        if path is None:
            raise FileNotFoundError(f"No Flickr30k caption file found under {self.root}")
        annotations: Dict[str, List[str]] = defaultdict(list)
        with open(path, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
        if path.suffix == ".token":
            for line in lines:
                if "\t" in line:
                    key, caption = line.split("\t", 1)
                    annotations[key.split("#")[0]].append(caption)
            return dict(annotations)
        for line in lines[1:]:  # skip "image_name| comment_number| comment"
            parts = [p.strip() for p in line.split("|", 2)]
            if len(parts) == 3:
                name, caption = parts[0], parts[2]
            elif len(parts) == 2:  # a known malformed row merges number and comment
                name, caption = parts[0], _LEADING_NUMBER.sub("", parts[1])
            else:
                continue
            annotations[name].append(caption)
        return dict(annotations)
