"""Logging configuration for CloudForge."""

from __future__ import annotations

import logging
import sys


def get_logger(name: str = "cloudforge", level: int = logging.INFO) -> logging.Logger:
    """Return a configured CloudForge logger.

    Args:
        name: Logger name (typically ``cloudforge`` or submodule).
        level: Logging level.

    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger
