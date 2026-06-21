"""PyTorch training orchestration for CloudForge."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.utils.config import TrainConfig
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class CloudForgeTrainer:
    """Training pipeline with progressive stages and MLflow tracking."""

    def __init__(self, config: TrainConfig) -> None:
        self.config = config
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def train(self) -> Path:
        """Run full progressive training schedule.

        Returns:
            Path to best checkpoint.

        Raises:
            NotImplementedError: Until Phase 4 implementation.
        """
        logger.info("Starting training experiment=%s", self.config.experiment_name)
        # TODO(Phase 4): Wire dataset, model, losses, MLflow, checkpoint on val_sam.
        raise NotImplementedError("Trainer will be implemented in Phase 4.")
