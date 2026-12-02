"""Contrastive objectives for image-text embedding learning.

Both losses receive the image index of every pair in the batch. When the same
image appears twice in a batch (two of its captions were sampled), those
pairs are *not* treated as negatives of each other (false-negative masking).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import LOSSES


def _same_image_mask(image_idx: torch.Tensor) -> torch.Tensor:
    return image_idx[:, None] == image_idx[None, :]


@LOSSES.register("infonce")
class InfoNCELoss(nn.Module):
    """Symmetric cross-entropy over in-batch similarities (CLIP objective).

    If the model provides a learnable `logit_scale` it is used, otherwise a
    fixed temperature from the config.
    """

    def __init__(self, temperature: float = 0.05) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        img_emb: torch.Tensor,
        txt_emb: torch.Tensor,
        image_idx: torch.Tensor,
        logit_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        scale = logit_scale if logit_scale is not None else 1.0 / self.temperature
        logits = scale * img_emb.float() @ txt_emb.float().t()
        n = logits.size(0)
        eye = torch.eye(n, dtype=torch.bool, device=logits.device)
        false_neg = _same_image_mask(image_idx) & ~eye
        logits = logits.masked_fill(false_neg, float("-inf"))
        labels = torch.arange(n, device=logits.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


@LOSSES.register("hinge")
class HingeTripletLoss(nn.Module):
    """Bidirectional hinge-based triplet ranking loss (VSE / VSE++).

    max_violation=True  -> VSE++ (hardest in-batch negative only)
    max_violation=False -> VSE0 (sum over all negatives)
    warmup_epochs=N     -> sum over negatives for the first N epochs, then
                           hardest negatives (stabilises early training when
                           the text encoder starts from random weights)
    """

    def __init__(self, margin: float = 0.2, max_violation: bool = True, reduction: str = "sum",
                 warmup_epochs: int = 0) -> None:
        super().__init__()
        if reduction not in ("sum", "mean"):
            raise ValueError("reduction must be 'sum' or 'mean'")
        self.margin = margin
        self.max_violation = max_violation
        self.reduction = reduction
        self.warmup_epochs = warmup_epochs
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def forward(
        self,
        img_emb: torch.Tensor,
        txt_emb: torch.Tensor,
        image_idx: torch.Tensor,
        logit_scale: Optional[torch.Tensor] = None,  # unused, keeps a common API
    ) -> torch.Tensor:
        scores = img_emb.float() @ txt_emb.float().t()  # (B, B), row = image
        diag = scores.diag()
        positives = _same_image_mask(image_idx)
        # image i as query, caption j as negative
        cost_caption = (self.margin + scores - diag.view(-1, 1)).clamp(min=0)
        # caption j as query, image i as negative
        cost_image = (self.margin + scores - diag.view(1, -1)).clamp(min=0)
        cost_caption = cost_caption.masked_fill(positives, 0.0)
        cost_image = cost_image.masked_fill(positives, 0.0)
        if self.max_violation and self.epoch >= self.warmup_epochs:
            cost_caption = cost_caption.max(dim=1).values
            cost_image = cost_image.max(dim=0).values
        total = cost_caption.sum() + cost_image.sum()
        return total / scores.size(0) if self.reduction == "mean" else total


def build_loss(loss_cfg: Dict[str, Any]) -> nn.Module:
    params = {k: v for k, v in loss_cfg.items() if k != "name"}
    return LOSSES.get(loss_cfg["name"])(**params)
