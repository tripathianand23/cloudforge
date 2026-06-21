"""Differentiable SSIM loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SSIMLoss(nn.Module):
    """Structural Similarity loss (1 - SSIM)."""

    def __init__(self, window_size: int = 11) -> None:
        super().__init__()
        self.window_size = window_size

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute 1 - SSIM (simplified global version for scaffold)."""
        mu_p = pred.mean(dim=(-2, -1), keepdim=True)
        mu_t = target.mean(dim=(-2, -1), keepdim=True)
        sigma_p = F.mse_loss(pred, mu_p, reduction="none").mean(dim=(-2, -1), keepdim=True)
        sigma_t = F.mse_loss(target, mu_t, reduction="none").mean(dim=(-2, -1), keepdim=True)
        sigma_pt = ((pred - mu_p) * (target - mu_t)).mean(dim=(-2, -1), keepdim=True)
        c1, c2 = 0.01**2, 0.03**2
        ssim = ((2 * mu_p * mu_t + c1) * (2 * sigma_pt + c2)) / (
            (mu_p**2 + mu_t**2 + c1) * (sigma_p + sigma_t + c2)
        )
        return (1 - ssim).mean()
