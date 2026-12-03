"""Unit tests for eval/metrics.py."""

import numpy as np
import pytest

from eval.metrics import compute_retrieval_metrics


def test_perfect_diagonal_retrieval():
    sim = np.eye(5, dtype=np.float64)
    metrics = compute_retrieval_metrics(sim)
    assert metrics["i2t_r1"] == pytest.approx(100.0)
    assert metrics["t2i_r1"] == pytest.approx(100.0)
    assert metrics["i2t_medr"] == pytest.approx(1.0)
    assert metrics["t2i_medr"] == pytest.approx(1.0)
    assert metrics["rsum"] == pytest.approx(600.0)


def test_multi_caption_per_image():
    # 2 images, 2 captions per image (4 captions total)
    # Image 0 matches captions 0, 1; Image 1 matches captions 2, 3.
    sim = np.array(
        [
            [0.9, 0.2, 0.1, 0.0],
            [0.1, 0.0, 0.8, 0.7],
        ],
        dtype=np.float64,
    )
    cap_to_img = np.array([0, 0, 1, 1], dtype=np.int64)
    metrics = compute_retrieval_metrics(sim, cap_to_img)
    assert metrics["i2t_r1"] == pytest.approx(100.0)
    assert metrics["t2i_r1"] == pytest.approx(100.0)
    assert metrics["i2t_medr"] == pytest.approx(1.0)
    assert metrics["t2i_medr"] == pytest.approx(1.0)


def test_imperfect_retrieval():
    # Image 0's true caption (0) is ranked 2nd (index 1 in 0-based -> rank 2)
    # Image 1's true caption (1) is ranked 1st (rank 1)
    sim = np.array(
        [
            [0.3, 0.8],
            [0.1, 0.9],
        ],
        dtype=np.float64,
    )
    metrics = compute_retrieval_metrics(sim)
    assert metrics["i2t_r1"] == pytest.approx(50.0)
    assert metrics["i2t_r5"] == pytest.approx(100.0)
    assert metrics["i2t_medr"] == pytest.approx(1.5)
    assert metrics["t2i_r1"] == pytest.approx(100.0)
