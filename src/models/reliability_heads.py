"""Geospatial Reliability Layer output heads."""

from __future__ import annotations

import torch
import torch.nn as nn


class ReliabilityHeads(nn.Module):
    """Spectral consistency, uncertainty, and explainability output heads."""

    def __init__(self, in_channels: int = 64) -> None:
        super().__init__()
        self.confidence_head = nn.Conv2d(in_channels, 1, 1)
        self.spectral_head = nn.Conv2d(in_channels, 1, 1)
        # TODO(Phase 4): Land-cover risk head from index deviation features.

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        """Produce confidence and spectral proxy maps."""
        return {
            "confidence": torch.sigmoid(self.confidence_head(features)),
            "spectral_proxy": self.spectral_head(features),
        }
