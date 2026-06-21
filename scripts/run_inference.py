#!/usr/bin/env python3
"""Run CloudForge inference on a single tile."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.utils.config import InferConfig
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Run inference on a georeferenced tile."""
    parser = argparse.ArgumentParser(description="CloudForge inference")
    parser.add_argument("--input", required=True, help="Path to cloudy GeoTIFF tile")
    parser.add_argument("--config", default="configs/infer_config.yaml")
    args = parser.parse_args()
    config = InferConfig.from_yaml(args.config)
    logger.info("Inference on %s checkpoint=%s", args.input, config.checkpoint)
    # TODO(Phase 6): InferenceService.infer_tile().
    raise NotImplementedError("Inference script will be implemented in Phase 6.")


if __name__ == "__main__":
    main()
