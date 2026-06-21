"""Temporal consistency loss against prior clear acquisition."""

from __future__ import annotations

import torch
import torch.nn as nn


class TemporalConsistencyLoss(nn.Module):
    """Penalize unrealistic drift from temporal reference in low-change regions."""

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        pred: torch.Tensor,
        temporal_ref: torch.Tensor,
        change_confidence: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute gated temporal consistency loss."""
        diff = (pred - temporal_ref).abs()
        if change_confidence is not None:
            w = 1.0 - change_confidence
            return (w * diff).mean()
        return diff.mean()
