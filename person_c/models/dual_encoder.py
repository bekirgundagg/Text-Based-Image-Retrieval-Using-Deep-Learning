"""ConvNeXt + BERT Dual-Encoder for fine-grained image-text retrieval."""

from __future__ import annotations

import math
from typing import Any

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class ConvNeXtBertDualEncoder(nn.Module):
    """Dual-encoder pairing a ConvNeXt vision backbone with a BERT text encoder."""

    def __init__(
        self,
        vision_model_name: str = "convnext_small.fb_in22k_ft_in1k",
        text_model_name: str = "bert-base-uncased",
        embed_dim: int = 512,
        init_temperature: float = 0.07,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.vision_encoder = timm.create_model(
            vision_model_name, pretrained=pretrained, num_classes=0
        )
        vision_dim = self.vision_encoder.num_features

        self.text_encoder = AutoModel.from_pretrained(text_model_name)
        text_dim = self.text_encoder.config.hidden_size

        self.vision_proj = nn.Sequential(
            nn.Linear(vision_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.logit_scale = nn.Parameter(
            torch.tensor(math.log(1.0 / init_temperature), dtype=torch.float32)
        )

    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Encode images into L2-normalized embeddings."""
        feats = self.vision_encoder(pixel_values)
        proj = self.vision_proj(feats)
        return F.normalize(proj, dim=-1)

    def encode_text(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Encode tokenized captions into L2-normalized embeddings."""
        outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_hidden = outputs.last_hidden_state[:, 0]
        proj = self.text_proj(cls_hidden)
        return F.normalize(proj, dim=-1)

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute symmetric InfoNCE contrastive loss and similarity logits."""
        img_emb = self.encode_image(pixel_values)
        txt_emb = self.encode_text(input_ids, attention_mask)

        scale = self.logit_scale.exp().clamp(max=100.0)
        logits_per_image = scale * (img_emb @ txt_emb.t())
        logits_per_text = logits_per_image.t()

        targets = torch.arange(img_emb.size(0), device=img_emb.device)
        loss_i2t = F.cross_entropy(logits_per_image, targets)
        loss_t2i = F.cross_entropy(logits_per_text, targets)
        loss = 0.5 * (loss_i2t + loss_t2i)

        return {
            "loss": loss,
            "image_embeds": img_emb,
            "text_embeds": txt_emb,
            "logits_per_image": logits_per_image,
        }


def build_tokenizer(text_model_name: str = "bert-base-uncased") -> Any:
    """Load the matching HuggingFace tokenizer."""
    return AutoTokenizer.from_pretrained(text_model_name)
