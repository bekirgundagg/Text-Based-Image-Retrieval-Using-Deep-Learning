"""Retrieval models. Importing this package registers every model.

Teammates: add your model module to the import list below.
"""
from typing import Any, Dict, List, Optional

from ..registry import MODELS
from .base import BaseRetrievalModel
from . import clip_model, vsepp  # noqa: F401  (registers "clip", "vsepp")


def build_model(model_cfg: Dict[str, Any], train_captions: Optional[List[str]] = None,
                build_state: Optional[Dict[str, Any]] = None) -> BaseRetrievalModel:
    cls = MODELS.get(model_cfg["name"])
    return cls.from_config(model_cfg, train_captions=train_captions, build_state=build_state)


__all__ = ["BaseRetrievalModel", "build_model"]
