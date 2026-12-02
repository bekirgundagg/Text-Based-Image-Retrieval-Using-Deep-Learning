"""CLIP (Radford et al., 2021) wrapper based on Hugging Face transformers."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from ..registry import MODELS
from .base import BaseRetrievalModel, TextInputs
from .transforms import CLIP_MEAN, CLIP_STD, build_transform

FREEZE_OPTIONS = ("none", "vision", "text")


class CLIPTokenizerWrapper:
    """Picklable tokenizer callable for DataLoader workers."""

    def __init__(self, name: str, max_length: int = 77) -> None:
        from transformers import CLIPTokenizerFast

        self.tokenizer = CLIPTokenizerFast.from_pretrained(name)
        self.max_length = max_length

    def __call__(self, captions: List[str]) -> TextInputs:
        enc = self.tokenizer(
            captions, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        )
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}


def _as_tensor(output: Any, key: str) -> torch.Tensor:
    """transformers versions differ in what get_*_features returns."""
    if torch.is_tensor(output):
        return output
    for attr in (key, "pooler_output"):
        value = getattr(output, attr, None)
        if value is not None:
            return value
    raise TypeError(f"Unexpected CLIP output type: {type(output)}")


@MODELS.register("clip")
class CLIPRetrieval(BaseRetrievalModel):
    """Pre-trained CLIP image/text towers fine-tuned with InfoNCE.

    freeze="vision" keeps the ViT frozen and trains the text tower and both
    projection heads (an ablation of which tower benefits from fine-tuning).
    """

    def __init__(self, pretrained: str = "openai/clip-vit-base-patch32", freeze: str = "none",
                 image_size: int = 224) -> None:
        super().__init__()
        from transformers import CLIPModel

        if freeze not in FREEZE_OPTIONS:
            raise ValueError(f"freeze must be one of {FREEZE_OPTIONS}")
        self.pretrained = pretrained
        self.image_size = image_size
        self.clip = CLIPModel.from_pretrained(pretrained)
        self._tokenizer = CLIPTokenizerWrapper(pretrained)
        if freeze == "vision":
            self.clip.vision_model.requires_grad_(False)
        elif freeze == "text":
            self.clip.text_model.requires_grad_(False)

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], train_captions: Optional[List[str]] = None,
                    build_state: Optional[Dict[str, Any]] = None) -> "CLIPRetrieval":
        return cls(
            pretrained=cfg.get("pretrained", "openai/clip-vit-base-patch32"),
            freeze=cfg.get("freeze", "none"),
            image_size=cfg.get("image_size", 224),
        )

    @property
    def tokenizer(self) -> CLIPTokenizerWrapper:
        return self._tokenizer

    def image_transform(self, train: bool):
        return build_transform(self.image_size, CLIP_MEAN, CLIP_STD, train)

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        out = self.clip.get_image_features(pixel_values=images)
        return F.normalize(_as_tensor(out, "image_embeds"), dim=-1)

    def encode_text(self, text_inputs: TextInputs) -> torch.Tensor:
        out = self.clip.get_text_features(
            input_ids=text_inputs["input_ids"], attention_mask=text_inputs["attention_mask"]
        )
        return F.normalize(_as_tensor(out, "text_embeds"), dim=-1)

    def logit_scale(self) -> torch.Tensor:
        return self.clip.logit_scale.exp().clamp(max=100.0)
