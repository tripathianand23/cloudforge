"""Unit tests for Geospatial Reliability Layer."""

from __future__ import annotations

import numpy as np

from src.evaluation.reliability_report import compute_reliability_score


def test_reliability_score_range() -> None:
    h, w = 64, 64
    pred = np.random.rand(h, w, 3).astype(np.float32)
    ref = np.random.rand(h, w, 3).astype(np.float32)
    conf = np.random.rand(h, w).astype(np.float32)
    mask = np.ones((h, w), dtype=np.float32)
    result = compute_reliability_score(conf, pred, ref, mask)
    assert 0 <= result["overall_reliability"] <= 100
    assert "cloud_coverage_pct" in result
