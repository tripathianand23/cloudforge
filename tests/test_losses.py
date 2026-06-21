"""Unit tests for CloudForge loss functions."""

from __future__ import annotations

import torch

from src.losses.reconstruction import ReconstructionLoss
from src.losses.spectral import SAMLoss
from src.losses.ssim_loss import SSIMLoss


def test_sam_loss_gradient_flow() -> None:
    pred = torch.rand(2, 3, 32, 32, requires_grad=True)
    target = torch.rand(2, 3, 32, 32)
    loss = SAMLoss()(pred, target)
    loss.backward()
    assert pred.grad is not None


def test_reconstruction_loss_nonzero() -> None:
    pred = torch.zeros(1, 3, 16, 16)
    target = torch.ones(1, 3, 16, 16)
    mask = torch.ones(1, 1, 16, 16)
    loss = ReconstructionLoss()(pred, target, mask)
    assert loss.item() > 0


def test_ssim_loss_range() -> None:
    pred = torch.rand(1, 3, 32, 32)
    target = torch.rand(1, 3, 32, 32)
    loss = SSIMLoss()(pred, target)
    assert 0 <= loss.item() <= 2
