"""Geospatial Reliability Layer report generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.utils.geo_utils import compute_ndvi
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def compute_reliability_score(
    confidence: np.ndarray,
    pred: np.ndarray,
    ref: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    """Compute Overall Reliability Score (0–100) and component scores."""
    cloud_pixels = mask > 0.5
    mean_conf = float(confidence[cloud_pixels].mean()) if cloud_pixels.any() else 0.0
    ndvi_pred = compute_ndvi(pred[..., 1], pred[..., 2])
    ndvi_ref = compute_ndvi(ref[..., 1], ref[..., 2])
    ndvi_score = float(1.0 - np.abs(ndvi_pred - ndvi_ref)[cloud_pixels].mean()) if cloud_pixels.any() else 0.0
    overall = 100 * (0.4 * mean_conf + 0.6 * max(0, ndvi_score))
    return {
        "mean_confidence": mean_conf,
        "ndvi_preservation": ndvi_score,
        "overall_reliability": overall,
        "cloud_coverage_pct": float(100 * cloud_pixels.mean()),
    }


def generate_reliability_report(output_dir: Path, **kwargs: Any) -> Path:
    """Generate HTML/JSON reliability report for analysts."""
    logger.info("Generating reliability report in %s", output_dir)
    # TODO(Phase 5): Full report with land-cover stratification and PDF export.
    raise NotImplementedError("Reliability report will be implemented in Phase 5.")
