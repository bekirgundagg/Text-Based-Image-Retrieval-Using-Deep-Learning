"""VSE++ (Faghri et al., 2018): CNN image encoder + GRU text encoder.

Image tower: ImageNet-pretrained ResNet-50 -> global average pooled 2048-d
feature -> linear projection. Text tower: word embeddings -> single-layer GRU
-> last hidden state. Trained with the hinge triplet loss using the hardest
in-batch negative (see `losses.HingeTripletLoss`).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence
from torchvision import models as tv_models

from ..registry import MODELS
from .base import BaseRetrievalModel, TextInputs
from .transforms import IMAGENET_MEAN, IMAGENET_STD, build_transform
from .vocab import VocabTokenizer, Vocabulary


class ResNetImageEncoder(nn.Module):
    def __init__(self, embed_dim: int, pretrained: bool = True, finetune: bool = True) -> None:
        super().__init__()
        weights = tv_models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = tv_models.resnet50(weights=weights)
        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.finetune = finetune
        self.backbone.requires_grad_(finetune)
        self.proj = nn.Linear(feat_dim, embed_dim)

    def train(self, mode: bool = True) -> "ResNetImageEncoder":
        super().train(mode)
        if not self.finetune:  # keep BatchNorm statistics fixed when frozen
            self.backbone.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.proj(self.backbone(images))


class GRUTextEncoder(nn.Module):
    def __init__(self, vocab_size: int, word_dim: int, embed_dim: int, num_layers: int = 1) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, word_dim, padding_idx=0)
        self.gru = nn.GRU(word_dim, embed_dim, num_layers=num_layers, batch_first=True)
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = pack_padded_sequence(
            self.embedding(input_ids), lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, hidden = self.gru(packed)
        return hidden[-1]


@MODELS.register("vsepp")
class VSEPP(BaseRetrievalModel):
    def __init__(self, vocab: Vocabulary, embed_dim: int = 1024, word_dim: int = 300,
                 pretrained_cnn: bool = True, finetune_cnn: bool = True,
                 backbone_lr_mult: float = 0.1, image_size: int = 224, max_length: int = 64) -> None:
        super().__init__()
        self.vocab = vocab
        self.image_size = image_size
        self.backbone_lr_mult = backbone_lr_mult
        self.image_encoder = ResNetImageEncoder(embed_dim, pretrained_cnn, finetune_cnn)
        self.text_encoder = GRUTextEncoder(len(vocab), word_dim, embed_dim)
        self._tokenizer = VocabTokenizer(vocab, max_length)

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], train_captions: Optional[List[str]] = None,
                    build_state: Optional[Dict[str, Any]] = None) -> "VSEPP":
        if build_state and "vocab" in build_state:
            vocab = Vocabulary(build_state["vocab"])
        elif train_captions:
            vocab = Vocabulary.build(train_captions, cfg.get("min_word_freq", 4))
        else:
            raise ValueError("VSE++ needs train captions or a saved vocabulary.")
        return cls(
            vocab=vocab,
            embed_dim=cfg.get("embed_dim", 1024),
            word_dim=cfg.get("word_dim", 300),
            pretrained_cnn=cfg.get("pretrained_cnn", True),
            finetune_cnn=cfg.get("finetune_cnn", True),
            backbone_lr_mult=cfg.get("backbone_lr_mult", 0.1),
            image_size=cfg.get("image_size", 224),
            max_length=cfg.get("max_length", 64),
        )

    @property
    def tokenizer(self) -> VocabTokenizer:
        return self._tokenizer

    def image_transform(self, train: bool):
        return build_transform(self.image_size, IMAGENET_MEAN, IMAGENET_STD, train)

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.image_encoder(images).float(), dim=-1)

    def encode_text(self, text_inputs: TextInputs) -> torch.Tensor:
        out = self.text_encoder(text_inputs["input_ids"], text_inputs["lengths"])
        return F.normalize(out.float(), dim=-1)

    def build_state(self) -> Dict[str, Any]:
        return {"vocab": self.vocab.itos}

    def param_groups(self, base_lr: float) -> List[Dict[str, Any]]:
        backbone = [p for p in self.image_encoder.backbone.parameters() if p.requires_grad]
        backbone_ids = {id(p) for p in backbone}
        rest = [p for p in self.parameters() if p.requires_grad and id(p) not in backbone_ids]
        groups = [{"params": rest, "lr": base_lr}]
        if backbone:
            groups.append({"params": backbone, "lr": base_lr * self.backbone_lr_mult})
        return groups
