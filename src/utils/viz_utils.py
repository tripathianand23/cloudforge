"""Visualization utilities for CloudForge outputs."""

from __future__ import annotations

from typing import Any

import numpy as np


def overlay_confidence(
    rgb: np.ndarray,
    confidence: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Blend an RGB image with a confidence heatmap.

    Args:
        rgb: HWC float array in [0, 1].
        confidence: HxW confidence in [0, 1].
        alpha: Blend weight for heatmap.

    Returns:
        Blended RGB visualization array.
    """
    # TODO(Phase 5): Implement colormap overlay (green=high, red=low confidence).
    heat = np.stack([1 - confidence, confidence, np.zeros_like(confidence)], axis=-1)
    return (1 - alpha) * rgb + alpha * heat


def make_comparison_grid(images: dict[str, Any], titles: list[str] | None = None) -> np.ndarray:
    """Create a horizontal comparison grid from named image arrays.

    Args:
        images: Mapping of label to HWC arrays.
        titles: Optional titles (unused in scaffold).

    Returns:
        Concatenated grid array.

    Raises:
        NotImplementedError: Until Phase 5 evaluation visuals are implemented.
    """
    raise NotImplementedError("Comparison grid generation is planned for Phase 5.")
