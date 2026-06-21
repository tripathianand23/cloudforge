"""Inference service layer for CloudForge API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.utils.config import InferConfig
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class InferenceService:
    """Handles model loading and tile inference with GRL outputs."""

    def __init__(self, config: InferConfig) -> None:
        self.config = config
        self.model = None

    def load_model(self) -> None:
        """Load checkpoint from config."""
        logger.info("Loading model from %s", self.config.checkpoint)
        # TODO(Phase 6): torch.load + CloudForgeNet.eval().

    def infer_tile(self, tile_path: Path) -> dict[str, Any]:
        """Run full inference pipeline on a georeferenced tile."""
        raise NotImplementedError("InferenceService will be implemented in Phase 6.")
