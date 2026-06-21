"""Adversarial GAN loss for optional Stage S6 fine-tuning."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdversarialLoss(nn.Module):
    """Hinge loss for PatchGAN discriminator."""

    def __init__(self, loss_type: str = "hinge") -> None:
        super().__init__()
        self.loss_type = loss_type

    def forward(self, pred_logits: torch.Tensor, target_is_real: bool = True) -> torch.Tensor:
        """Compute adversarial loss on discriminator logits."""
        if self.loss_type == "hinge":
            if target_is_real:
                return F.relu(1.0 - pred_logits).mean()
            return F.relu(1.0 + pred_logits).mean()
        raise NotImplementedError(f"Loss type {self.loss_type} not implemented.")
