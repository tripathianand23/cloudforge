"""Uncertainty regularization for confidence calibration."""

from __future__ import annotations

import torch
import torch.nn as nn


class UncertaintyRegularizationLoss(nn.Module):
    """Encourage confidence to correlate with reconstruction error."""

    def forward(
        self,
        confidence: torch.Tensor,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Penalize high confidence where error is large."""
        error = (pred - target).pow(2).mean(dim=1, keepdim=True)
        return (confidence * error).mean()
