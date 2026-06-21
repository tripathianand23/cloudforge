"""Automated evaluation report generator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def generate_evaluation_report(
    metrics: dict[str, Any],
    output_path: Path,
    format: str = "html",
) -> Path:
    """Generate markdown/HTML evaluation report with visual grids."""
    logger.info("Writing evaluation report to %s", output_path)
    # TODO(Phase 5): Side-by-side grids, per-tile tables, aggregate stats.
    raise NotImplementedError("Report generator will be implemented in Phase 5.")
