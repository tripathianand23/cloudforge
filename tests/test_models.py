"""Unit tests for CloudForge models."""

from __future__ import annotations

import pytest
import torch

from src.models.cloudforge_net import CloudForgeNet


@pytest.fixture
def sample_batch() -> dict[str, torch.Tensor]:
    b, h, w = 2, 256, 256
    return {
        "I_cloudy": torch.rand(b, 3, h, w),
        "M": torch.rand(b, 1, h, w),
        "S": torch.rand(b, 2, h, w),
        "I_ref": torch.rand(b, 3, h, w),
        "D": torch.rand(b, 2, h, w),
    }


def test_cloudforge_net_forward_shapes(sample_batch: dict[str, torch.Tensor]) -> None:
    model = CloudForgeNet()
    out = model(sample_batch)
    assert out["reconstruction"].shape == (2, 3, 256, 256)
    assert out["confidence"].shape == (2, 1, 256, 256)
