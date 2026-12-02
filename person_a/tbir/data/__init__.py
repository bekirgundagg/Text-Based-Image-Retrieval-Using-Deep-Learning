"""Dataset corpora. Importing this package registers every corpus.

Teammates: add your corpus module to the import list below.
"""
from typing import Any, Dict

from ..registry import DATASETS
from .base import CaptionCorpus, ImageRecord
from . import flickr  # noqa: F401  (registers flickr8k, flickr30k)


def build_corpus(data_cfg: Dict[str, Any], seed: int = 42) -> CaptionCorpus:
    cls = DATASETS.get(data_cfg["name"])
    return cls(
        root=data_cfg["root"],
        karpathy_json=data_cfg.get("karpathy_json"),
        seed=seed,
        max_images=data_cfg.get("max_images"),
    )


__all__ = ["CaptionCorpus", "ImageRecord", "build_corpus"]
