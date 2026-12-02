"""Retrieval metrics (Recall@K, median/mean rank, rSum).

Works on a NumPy similarity matrix so it is framework independent and easy to
unit test. Conventions follow the standard Flickr/COCO retrieval protocol:

* text-to-image (t2i): every caption is a query, its single source image is
  the only relevant item.
* image-to-text (i2t): every image is a query, any of its (usually 5) captions
  counts as a hit; the rank of the best-ranked correct caption is used.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

KS: Sequence[int] = (1, 5, 10)


def t2i_ranks(sim: np.ndarray, cap2img: np.ndarray) -> np.ndarray:
    """0-based rank of the correct image for each caption. sim: (n_img, n_cap)."""
    n_cap = sim.shape[1]
    correct = sim[cap2img, np.arange(n_cap)]  # (n_cap,)
    return (sim > correct[None, :]).sum(axis=0)


def i2t_ranks(sim: np.ndarray, cap2img: np.ndarray) -> np.ndarray:
    """0-based rank of the best correct caption for each image."""
    n_img = sim.shape[0]
    is_pos = cap2img[None, :] == np.arange(n_img)[:, None]  # (n_img, n_cap)
    if not is_pos.any(axis=1).all():
        raise ValueError("Every image needs at least one caption.")
    best_pos = np.where(is_pos, sim, -np.inf).max(axis=1)  # (n_img,)
    return (sim > best_pos[:, None]).sum(axis=1)


def _summarise(ranks: np.ndarray, prefix: str) -> Dict[str, float]:
    out = {f"{prefix}_R@{k}": float(np.mean(ranks < k) * 100.0) for k in KS}
    out[f"{prefix}_medr"] = float(np.floor(np.median(ranks)) + 1)
    out[f"{prefix}_meanr"] = float(np.mean(ranks) + 1)
    return out


def retrieval_metrics(sim: np.ndarray, cap2img: np.ndarray) -> Dict[str, float]:
    """Compute all retrieval metrics from an (n_img, n_cap) similarity matrix."""
    sim = np.asarray(sim, dtype=np.float32)
    cap2img = np.asarray(cap2img, dtype=np.int64)
    if sim.ndim != 2 or sim.shape[1] != cap2img.shape[0]:
        raise ValueError("sim must be (n_img, n_cap) and match cap2img length.")
    metrics = {}
    metrics.update(_summarise(t2i_ranks(sim, cap2img), "t2i"))
    metrics.update(_summarise(i2t_ranks(sim, cap2img), "i2t"))
    metrics["rsum"] = float(sum(metrics[f"{d}_R@{k}"] for d in ("t2i", "i2t") for k in KS))
    return metrics
