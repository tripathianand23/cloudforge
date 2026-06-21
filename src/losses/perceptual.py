"""VGG-based perceptual loss adapted for 3-band remote sensing."""

from __future__ import annotations

import torch
import torch.nn as nn


class PerceptualLoss(nn.Module):
    """Feature-space perceptual distance (low weight — secondary to SAM)."""

    def __init__(self) -> None:
        super().__init__()
        # TODO(Phase 4): Load VGG features; replicate 3-ch to 3-ch input.

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute perceptual loss."""
        raise NotImplementedError("Perceptual loss will be implemented in Phase 4.")
