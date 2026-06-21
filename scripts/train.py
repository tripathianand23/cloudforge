#!/usr/bin/env python3
"""Train CloudForge models with progressive stages and MLflow logging."""

from __future__ import annotations

import argparse

from src.training.trainer import CloudForgeTrainer
from src.utils.config import TrainConfig
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Run training pipeline."""
    parser = argparse.ArgumentParser(description="CloudForge training")
    parser.add_argument("--config", default="configs/train_config.yaml")
    args = parser.parse_args()
    config = TrainConfig.from_yaml(args.config)
    trainer = CloudForgeTrainer(config)
    logger.info("Training baseline=%s", config.baseline)
    trainer.train()


if __name__ == "__main__":
    main()
