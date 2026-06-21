"""CloudForge-Net: Hybrid U-Net + cross-attention + DDIM refiner."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.models.cross_attention_fusion import CrossAttentionFusion
from src.models.diffusion_refiner import DiffusionRefiner
from src.models.reliability_heads import ReliabilityHeads
from src.models.unet_backbone import UNetBackbone
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class CloudForgeNet(nn.Module):
    """CloudForge-Net hybrid architecture (Tier B deliverable).

    Input stem channels (default 11):
        LISS-IV(3) + mask(1) + SAR(2) + temporal(3) + DEM(2)

    Outputs:
        reconstruction, confidence, spectral_proxy, attention_maps (Phase 4)
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__()
        cfg = config or {}
        stem_in = cfg.get("stem_in_channels", 11)
        base = cfg.get("base_channels", 64)
        ddim_steps = cfg.get("ddim_steps", 4)

        self.input_stem = nn.Conv2d(stem_in, base, 1)
        self.backbone = UNetBackbone(in_channels=base, base_channels=base)
        self.sar_fusion = CrossAttentionFusion(dim=base)
        self.temporal_fusion = CrossAttentionFusion(dim=base)
        self.refiner = DiffusionRefiner(channels=base, ddim_steps=ddim_steps)
        self.reliability = ReliabilityHeads(in_channels=base)
        logger.info("Initialized CloudForgeNet stem_in=%d base=%d ddim=%d", stem_in, base, ddim_steps)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        mc_dropout: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Forward pass for multi-modal cloud removal.

        Args:
            batch: Dict with keys I_cloudy, M, S, I_ref, D.
            mc_dropout: Enable dropout for uncertainty estimation.

        Returns:
            Dict with reconstruction and reliability outputs.
        """
        if mc_dropout:
            self.train()  # keep dropout active at inference
        x = torch.cat(
            [batch["I_cloudy"], batch["M"], batch["S"], batch["I_ref"], batch["D"]],
            dim=1,
        )  # (B, 11, H, W)
        h = self.input_stem(x)  # (B, 64, H, W)
        coarse, skips = self.backbone(h)
        _ = skips  # fusion uses skips in Phase 4
        # TODO(Phase 4): SAR/temporal encoder branches + cross-attention at decoder stages.
        refined = self.refiner(coarse, batch["I_cloudy"], batch["M"])
        rel = self.reliability(h)
        return {
            "reconstruction": refined,
            "coarse": coarse,
            "confidence": rel["confidence"],
            "spectral_proxy": rel["spectral_proxy"],
        }
