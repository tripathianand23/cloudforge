"""Cross-attention fusion blocks for SAR and temporal modalities."""

from __future__ import annotations

import torch
import torch.nn as nn


class CrossAttentionFusion(nn.Module):
    """Multi-head cross-attention: Q from decoder, KV from auxiliary encoder.

    Shapes:
        decoder_feat: (B, C, H, W)
        aux_feat: (B, C_aux, H, W)
        output: (B, C, H, W) residual addition
    """

    def __init__(self, dim: int = 64, num_heads: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, dim * 2)
        self.out_proj = nn.Linear(dim, dim)
        # TODO(Phase 4): Full multi-head attention over flattened spatial tokens.

    def forward(self, decoder_feat: torch.Tensor, aux_feat: torch.Tensor) -> torch.Tensor:
        """Fuse auxiliary features into decoder via cross-attention."""
        b, c, h, w = decoder_feat.shape
        _ = (b, c, h, w)  # shape assertions in Phase 4 tests
        # TODO(Phase 4): Implement attention + return decoder_feat + fused residual.
        return decoder_feat
