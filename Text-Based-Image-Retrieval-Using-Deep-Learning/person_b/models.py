"""Retrieval models.

Every model implements the same interface, so the trainer does not need to know
which one it is running:

* ``encode_image(images)``  -> L2-normalised image embeddings (B, D)
* ``encode_text(tokens)``   -> L2-normalised text embeddings (B, D)
* ``compute_loss(images, tokens)`` -> scalar training loss
* ``parameter_groups(...)`` -> optimizer parameter groups
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50
from transformers import AutoModel, AutoTokenizer

from config import Config
from losses import info_nce, sigmoid_loss

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
Tokens = Dict[str, torch.Tensor]


def _decay_groups(named_params: Iterable[Tuple[str, nn.Parameter]], lr: float, weight_decay: float) -> List[dict]:
    """Weight decay on matrices only; biases, norms and scalars are left alone."""
    decay, no_decay = [], []
    for _, p in named_params:
        if p.requires_grad:
            (decay if p.ndim >= 2 else no_decay).append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "lr": lr, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
    return groups


class RetrievalModel(nn.Module):
    """Common interface of all retrieval models."""

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def encode_text(self, tokens: Tokens) -> torch.Tensor:
        raise NotImplementedError

    def compute_loss(self, images: torch.Tensor, tokens: Tokens) -> torch.Tensor:
        raise NotImplementedError

    def parameter_groups(self, lr: float, lr_head: float, weight_decay: float) -> List[dict]:
        return _decay_groups(self.named_parameters(), lr, weight_decay)


# --------------------------------------------------------------------------- #
# Baseline: ResNet-50 + DistilBERT trained with InfoNCE
# --------------------------------------------------------------------------- #
class DualEncoder(RetrievalModel):
    """image -> ResNet-50 -> Linear;  text -> DistilBERT [CLS] -> Linear."""

    def __init__(self, embed_dim: int = 512, text_model: str = "distilbert-base-uncased",
                 init_temperature: float = 0.07):
        super().__init__()
        self.image_encoder = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        image_dim = self.image_encoder.fc.in_features
        self.image_encoder.fc = nn.Identity()

        self.text_encoder = AutoModel.from_pretrained(text_model)
        text_dim = self.text_encoder.config.hidden_size

        self.image_proj = nn.Linear(image_dim, embed_dim)
        self.text_proj = nn.Linear(text_dim, embed_dim)
        # Learnable temperature, stored in log space as in CLIP.
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temperature)))

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.image_proj(self.image_encoder(images)), dim=-1)

    def encode_text(self, tokens: Tokens) -> torch.Tensor:
        hidden = self.text_encoder(
            input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"]
        ).last_hidden_state
        return F.normalize(self.text_proj(hidden[:, 0]), dim=-1)  # DistilBERT has no pooler

    def compute_loss(self, images: torch.Tensor, tokens: Tokens) -> torch.Tensor:
        img = self.encode_image(images)
        txt = self.encode_text(tokens)
        scale = self.logit_scale.clamp(max=math.log(100.0)).exp()
        return info_nce(img, txt, scale)

    def parameter_groups(self, lr: float, lr_head: float, weight_decay: float) -> List[dict]:
        backbone = list(self.image_encoder.named_parameters()) + list(self.text_encoder.named_parameters())
        heads = (list(self.image_proj.named_parameters()) + list(self.text_proj.named_parameters())
                 + [("logit_scale", self.logit_scale)])
        return _decay_groups(backbone, lr, weight_decay) + _decay_groups(heads, lr_head, weight_decay)


# --------------------------------------------------------------------------- #
# SigLIP fine-tuning
# --------------------------------------------------------------------------- #
def _as_tensor(x) -> torch.Tensor:
    """Some transformers versions return an output object instead of a tensor."""
    return x if isinstance(x, torch.Tensor) else x.pooler_output


class SigLIPRetrieval(RetrievalModel):
    """Pretrained SigLIP fine-tuned end to end with its pairwise sigmoid loss."""

    def __init__(self, name: str = "google/siglip-base-patch16-224"):
        super().__init__()
        self.model = AutoModel.from_pretrained(name)

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        return F.normalize(_as_tensor(self.model.get_image_features(pixel_values=images)), dim=-1)

    def encode_text(self, tokens: Tokens) -> torch.Tensor:
        # SigLIP was trained with fixed-length padding and no attention mask.
        return F.normalize(_as_tensor(self.model.get_text_features(input_ids=tokens["input_ids"])), dim=-1)

    def compute_loss(self, images: torch.Tensor, tokens: Tokens) -> torch.Tensor:
        img = self.encode_image(images).float()
        txt = self.encode_text(tokens).float()
        logits = img @ txt.t() * self.model.logit_scale.exp() + self.model.logit_bias
        return sigmoid_loss(logits)


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
@dataclass
class ModelBundle:
    """A model with the preprocessing it needs."""
    model: RetrievalModel
    tokenizer: object
    image_size: int
    image_mean: Tuple[float, ...]
    image_std: Tuple[float, ...]
    text_padding: str  # "longest" (dynamic) or "max_length" (fixed)


def build_model(cfg: Config) -> ModelBundle:
    if cfg.model == "dual_encoder":
        tokenizer = AutoTokenizer.from_pretrained(cfg.text_model)
        model = DualEncoder(cfg.embed_dim, cfg.text_model)
        return ModelBundle(model, tokenizer, 224, IMAGENET_MEAN, IMAGENET_STD, "longest")
    if cfg.model == "siglip":
        tokenizer = AutoTokenizer.from_pretrained(cfg.siglip_model)
        model = SigLIPRetrieval(cfg.siglip_model)
        size = model.model.config.vision_config.image_size
        return ModelBundle(model, tokenizer, size, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), "max_length")
    raise ValueError(f"Unknown model '{cfg.model}'")
