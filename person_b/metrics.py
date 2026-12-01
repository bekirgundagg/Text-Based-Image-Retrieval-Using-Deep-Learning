"""Retrieval metrics: Recall@K in both directions and the mean recall."""
from __future__ import annotations

from typing import Dict, Sequence

import torch


def compute_retrieval_metrics(
    sim: torch.Tensor,
    text_to_image: Sequence[int],
    ks: Sequence[int] = (1, 5, 10),
) -> Dict[str, float]:
    """Compute Recall@K (in percent) from a similarity matrix.

    Args:
        sim: (num_images, num_texts) similarity scores.
        text_to_image: for each text, the index of its ground-truth image.
        ks: cut-offs for Recall@K.

    Image -> text counts a hit when *any* of the image's captions is in the top K.
    Text -> image counts a hit when the caption's image is in the top K.
    ``mean_recall`` is the average of all six recalls (standard in RS retrieval).
    """
    device = sim.device
    gt = torch.as_tensor(list(text_to_image), device=device)
    num_images = sim.size(0)

    # image -> text: rank of the best-ranked ground-truth caption
    order = sim.argsort(dim=1, descending=True)
    hits = gt[order] == torch.arange(num_images, device=device).unsqueeze(1)
    i2t_rank = hits.int().argmax(dim=1)

    # text -> image: rank of the ground-truth image
    order_t = sim.t().argsort(dim=1, descending=True)
    t2i_rank = (order_t == gt.unsqueeze(1)).int().argmax(dim=1)

    out: Dict[str, float] = {}
    for k in ks:
        out[f"i2t_r{k}"] = (i2t_rank < k).float().mean().item() * 100
    for k in ks:
        out[f"t2i_r{k}"] = (t2i_rank < k).float().mean().item() * 100
    out["mean_recall"] = sum(out.values()) / len(out)
    return out
