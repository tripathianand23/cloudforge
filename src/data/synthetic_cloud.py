"""Synthetic cloud injection for CloudForge fallback training.

Generates physically plausible cloudy observations from clear tiles
when paired LISS-IV cloudy/cloud-free data is insufficient.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def inject_synthetic_clouds(
    clear_reflectance: np.ndarray,
    tau_range: tuple[float, float] = (0.3, 2.5),
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply synthetic cloud contamination to a clear reflectance tile.

    Args:
        clear_reflectance: HxWx3 clear TOA reflectance.
        tau_range: Optical depth range for Perlin cloud mask.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (cloudy_reflectance, cloud_mask).

    Raises:
        NotImplementedError: Until Phase 3 implementation.
    """
    logger.info("Injecting synthetic clouds with tau_range=%s", tau_range)
    # TODO(Phase 3): Perlin mask → exp(-τ) transmittance → path radiance model.
    raise NotImplementedError("Synthetic cloud injection will be implemented in Phase 3.")
