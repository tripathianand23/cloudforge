"""Baseline model factory for CloudForge comparison experiments."""

from __future__ import annotations

from typing import Literal

import torch.nn as nn

from src.models.unet_backbone import UNetBackbone

BaselineName = Literal["unet", "cgan", "transformer", "diffusion", "cloudforge_net"]


def build_baseline(name: BaselineName, in_channels: int = 64, **kwargs: object) -> nn.Module:
    """Instantiate a baseline model by name.

    Args:
        name: One of unet, cgan, transformer, diffusion, cloudforge_net.
        in_channels: Input channel width after stem projection.
        **kwargs: Architecture-specific overrides.

    Returns:
        PyTorch module for the requested baseline.

    Raises:
        NotImplementedError: For baselines not yet implemented in Phase 4.
    """
    if name == "unet":
        return UNetBackbone(in_channels=in_channels)
    # TODO(Phase 4): Implement cgan, transformer, diffusion baselines.
    raise NotImplementedError(f"Baseline '{name}' will be implemented in Phase 4.")
