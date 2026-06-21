"""Spectral Angle Mapper (SAM) loss for vegetation/water fidelity."""

from __future__ import annotations

import torch
import torch.nn as nn


class SAMLoss(nn.Module):
    """Differentiable spectral angle mapper loss in radians."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """Compute mean SAM across pixels.

        Args:
            pred: (B, C, H, W) predicted reflectance.
            target: (B, C, H, W) reference reflectance.

        Returns:
            Scalar SAM loss (mean angle).
        """
        b, c, h, w = pred.shape
        p = pred.permute(0, 2, 3, 1).reshape(-1, c)
        t = target.permute(0, 2, 3, 1).reshape(-1, c)
        dot = (p * t).sum(dim=1)
        norm = p.norm(dim=1) * t.norm(dim=1) + eps
        angle = torch.acos(torch.clamp(dot / norm, -1 + eps, 1 - eps))
        return angle.mean()
