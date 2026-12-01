"""Contrastive losses for image-text retrieval."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def info_nce(image_emb: torch.Tensor, text_emb: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    """Symmetric InfoNCE (CLIP-style) on L2-normalised embeddings of shape (B, D).

    Pair i of the batch is the positive; every other pair is a negative.
    """
    logits = logit_scale * image_emb.float() @ text_emb.float().t()
    targets = torch.arange(logits.size(0), device=logits.device)
    return (F.cross_entropy(logits, targets) + F.cross_entropy(logits.t(), targets)) / 2


def sigmoid_loss(logits: torch.Tensor) -> torch.Tensor:
    """Pairwise sigmoid loss of SigLIP.

    ``logits`` is the (B, B) matrix scale * <img, txt> + bias. The diagonal holds
    positives (label +1), everything else is a negative (label -1). Each pair is
    an independent binary problem; the sum is divided by the batch size.
    """
    logits = logits.float()
    n = logits.size(0)
    labels = 2 * torch.eye(n, device=logits.device) - 1
    return -F.logsigmoid(labels * logits).sum() / n
