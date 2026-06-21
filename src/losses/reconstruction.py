"""Masked L1/L2 reconstruction losses."""

from __future__ import annotations

import torch
import torch.nn as nn


class ReconstructionLoss(nn.Module):
    """Weighted L1 + L2 loss masked to cloud and clear regions."""

    def __init__(self, l1_weight: float = 1.0, l2_weight: float = 0.1, cloud_weight: float = 1.0, clear_weight: float = 0.1) -> None:
        super().__init__()
        self.l1_weight = l1_weight
        self.l2_weight = l2_weight
        self.cloud_weight = cloud_weight
        self.clear_weight = clear_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Compute masked reconstruction loss."""
        w = mask * self.cloud_weight + (1 - mask) * self.clear_weight
        l1 = (w * (pred - target).abs()).mean()
        l2 = (w * (pred - target).pow(2)).mean()
        return self.l1_weight * l1 + self.l2_weight * l2
