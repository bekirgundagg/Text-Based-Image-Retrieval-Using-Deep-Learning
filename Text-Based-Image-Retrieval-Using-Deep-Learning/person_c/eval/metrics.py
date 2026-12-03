"""Standard cross-modal retrieval metrics (Image-to-Text and Text-to-Image).

Designed to be drop-in compatible with a shared team skeleton.
"""

from __future__ import annotations

import numpy as np


def compute_retrieval_metrics(
    similarity_matrix: np.ndarray,
    caption_to_image_index: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute I2T and T2I retrieval metrics from an (N_img, N_cap) similarity matrix.

    Args:
        similarity_matrix: Array of shape (N_images, N_captions) where higher means
            more similar.
        caption_to_image_index: Optional 1D array of shape (N_captions,) mapping each
            caption column to its ground-truth image row index. If None, assumes a
            1-to-1 diagonal alignment (N_images == N_captions).

    Returns:
        Dictionary with keys:
            i2t_r1, i2t_r5, i2t_r10, i2t_medr, i2t_meanr,
            t2i_r1, t2i_r5, t2i_r10, t2i_medr, t2i_meanr,
            rsum
    """
    sim = np.asarray(similarity_matrix, dtype=np.float64)
    n_img, n_cap = sim.shape

    if caption_to_image_index is None:
        if n_img != n_cap:
            raise ValueError(
                "caption_to_image_index is required when n_images != n_captions "
                f"(got {n_img} vs {n_cap})."
            )
        cap_to_img = np.arange(n_img, dtype=np.int64)
    else:
        cap_to_img = np.asarray(caption_to_image_index, dtype=np.int64)
        if cap_to_img.shape[0] != n_cap:
            raise ValueError(
                f"caption_to_image_index length ({cap_to_img.shape[0]}) != n_captions ({n_cap})."
            )

    # Image-to-Text (for each image, find the highest-ranked matching caption)
    i2t_ranks = np.empty(n_img, dtype=np.float64)
    for img_idx in range(n_img):
        order = np.argsort(-sim[img_idx])
        gt_caps = np.where(cap_to_img == img_idx)[0]
        if gt_caps.size == 0:
            raise ValueError(f"Image {img_idx} has no ground-truth captions.")
        # Best (minimum) 0-based rank among ground-truth captions for this image
        positions = np.where(np.isin(order, gt_caps))[0]
        i2t_ranks[img_idx] = float(positions[0])

    # Text-to-Image (for each caption, find rank of its ground-truth image)
    t2i_ranks = np.empty(n_cap, dtype=np.float64)
    for cap_idx in range(n_cap):
        order = np.argsort(-sim[:, cap_idx])
        gt_img = cap_to_img[cap_idx]
        pos = np.where(order == gt_img)[0][0]
        t2i_ranks[cap_idx] = float(pos)

    def _summarize(ranks: np.ndarray, prefix: str) -> dict[str, float]:
        return {
            f"{prefix}_r1": 100.0 * float(np.mean(ranks < 1)),
            f"{prefix}_r5": 100.0 * float(np.mean(ranks < 5)),
            f"{prefix}_r10": 100.0 * float(np.mean(ranks < 10)),
            f"{prefix}_medr": float(np.median(ranks) + 1.0),
            f"{prefix}_meanr": float(np.mean(ranks) + 1.0),
        }

    metrics = {}
    metrics.update(_summarize(i2t_ranks, "i2t"))
    metrics.update(_summarize(t2i_ranks, "t2i"))
    metrics["rsum"] = (
        metrics["i2t_r1"]
        + metrics["i2t_r5"]
        + metrics["i2t_r10"]
        + metrics["t2i_r1"]
        + metrics["t2i_r5"]
        + metrics["t2i_r10"]
    )
    return metrics
