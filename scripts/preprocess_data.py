#!/usr/bin/env python3
"""Preprocess raw satellite data into CloudForge training tiles."""

from __future__ import annotations

import argparse

from src.utils.config import DataConfig
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Run data preprocessing pipeline."""
    parser = argparse.ArgumentParser(description="CloudForge data preprocessing")
    parser.add_argument("--config", default="configs/data_config.yaml")
    args = parser.parse_args()
    config = DataConfig.from_yaml(args.config)
    logger.info("Preprocessing with data_root=%s patch_size=%d", config.data_root, config.patch_size)
    # TODO(Phase 3): Wire loaders, coregistration, tiling, cloud mask, DVC outs.
    raise NotImplementedError("Preprocessing will be implemented in Phase 3.")


if __name__ == "__main__":
    main()
