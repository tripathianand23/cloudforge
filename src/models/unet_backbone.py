"""U-Net encoder-decoder backbone for CloudForge."""

from __future__ import annotations

import torch
import torch.nn as nn


class ResBlock(nn.Module):
    """Residual convolution block with GroupNorm and SiLU."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class UNetBackbone(nn.Module):
    """4-stage U-Net encoder-decoder with skip connections.

    Input: (B, C_in, 256, 256)
    Output: (B, C_out, 256, 256), skip features for fusion blocks.
    """

    def __init__(self, in_channels: int = 64, base_channels: int = 64, out_channels: int = 3) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        # TODO(Phase 4): Implement full encoder/decoder with shape comments.
        self.stem = nn.Conv2d(in_channels, base_channels, 3, padding=1)
        self.out_conv = nn.Conv2d(base_channels, out_channels, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Forward pass returning coarse output and skip features."""
        h = self.stem(x)  # (B, 64, 256, 256)
        skips: list[torch.Tensor] = [h]
        out = self.out_conv(h)  # (B, 3, 256, 256) — placeholder
        return out, skips
