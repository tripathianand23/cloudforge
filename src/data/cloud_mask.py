"""Hybrid cloud masking for CloudForge.

Combines heuristic brightness/NDSI-style thresholds with a lightweight
CNN classifier (transferable from Sentinel-2 cloud-probability labels)
and morphological post-processing.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def heuristic_cloud_mask(reflectance: np.ndarray, threshold: float = 0.35) -> np.ndarray:
    """Fast baseline cloud mask from visible/NIR brightness heuristic.

    Args:
        reflectance: HxWx3 TOA reflectance (G, R, NIR).
        threshold: Brightness threshold in [0, 1].

    Returns:
        Soft cloud probability mask HxW in [0, 1].
    """
    brightness = reflectance.mean(axis=-1)
    return np.clip((brightness - threshold) / (1.0 - threshold + 1e-8), 0, 1).astype(np.float32)


def generate_cloud_mask(
    reflectance: np.ndarray,
    config: dict[str, Any] | None = None,
    use_cnn: bool = True,
) -> np.ndarray:
    """Generate final cloud mask with heuristic + optional CNN fusion.

    Args:
        reflectance: HxWx3 TOA reflectance.
        config: Cloud mask config (thresholds, morph params).
        use_cnn: Whether to blend CNN probability map.

    Returns:
        Binary/soft cloud mask HxW after morphological cleanup.

    Raises:
        NotImplementedError: CNN path until Phase 3.
    """
    logger.info("Generating hybrid cloud mask")
    mask = heuristic_cloud_mask(reflectance)
    if use_cnn:
        # TODO(Phase 3): Load CNN checkpoint → soft prob → blend with heuristic.
        raise NotImplementedError("CNN cloud mask will be implemented in Phase 3.")
    # TODO(Phase 3): Morphological dilation + hole filling.
    return mask
