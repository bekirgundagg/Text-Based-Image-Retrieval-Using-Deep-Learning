"""Common interface that every retrieval model of the project implements."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn

TextInputs = Dict[str, torch.Tensor]


class BaseRetrievalModel(nn.Module, ABC):
    """Dual-encoder style model mapping images and texts to one space.

    Both encoders must return L2-normalised embeddings so that the dot
    product equals cosine similarity.
    """

    # ----------------------------------------------------------- encoders
    @abstractmethod
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) -> (B, D), L2-normalised."""

    @abstractmethod
    def encode_text(self, text_inputs: TextInputs) -> torch.Tensor:
        """Tokenized batch -> (B, D), L2-normalised."""

    # ---------------------------------------------------- preprocessing
    @property
    @abstractmethod
    def tokenizer(self) -> Callable[[List[str]], TextInputs]:
        """A picklable callable: list of captions -> dict of tensors."""

    @abstractmethod
    def image_transform(self, train: bool) -> Callable:
        """torchvision transform for training or evaluation images."""

    # ------------------------------------------------------- construction
    @classmethod
    @abstractmethod
    def from_config(
        cls,
        cfg: Dict[str, Any],
        train_captions: Optional[List[str]] = None,
        build_state: Optional[Dict[str, Any]] = None,
    ) -> "BaseRetrievalModel":
        """Create the model from its YAML section.

        `train_captions` lets a model build a vocabulary; `build_state` is what
        `build_state()` returned at training time (stored in checkpoints).
        """

    # ---------------------------------------------------------- optional
    def logit_scale(self) -> Optional[torch.Tensor]:
        """Learnable inverse temperature for InfoNCE, or None."""
        return None

    def build_state(self) -> Dict[str, Any]:
        """Non-tensor state needed to rebuild the model (e.g. a vocabulary)."""
        return {}

    def param_groups(self, base_lr: float) -> List[Dict[str, Any]]:
        """Optimizer parameter groups; override for per-module learning rates."""
        return [{"params": [p for p in self.parameters() if p.requires_grad], "lr": base_lr}]

    def forward(self, images: torch.Tensor, text_inputs: TextInputs):
        return self.encode_image(images), self.encode_text(text_inputs)
