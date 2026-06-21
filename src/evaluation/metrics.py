"""Evaluation metrics for CloudForge cloud removal."""

from __future__ import annotations

import numpy as np


def psnr(pred: np.ndarray, target: np.ndarray, max_val: float = 1.0) -> float:
    """Peak Signal-to-Noise Ratio."""
    mse = np.mean((pred - target) ** 2)
    if mse == 0:
        return float("inf")
    return float(10 * np.log10(max_val**2 / mse))


def rmse(pred: np.ndarray, target: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((pred - target) ** 2)))


def sam_degrees(pred: np.ndarray, target: np.ndarray, eps: float = 1e-8) -> float:
    """Spectral Angle Mapper in degrees (primary metric)."""
    p = pred.reshape(-1, pred.shape[-1])
    t = target.reshape(-1, target.shape[-1])
    dot = (p * t).sum(axis=1)
    norm = np.linalg.norm(p, axis=1) * np.linalg.norm(t, axis=1) + eps
    angles = np.arccos(np.clip(dot / norm, -1 + eps, 1 - eps))
    return float(np.degrees(angles.mean()))


def cra(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, sam_threshold_deg: float = 5.0) -> float:
    """Cloud Reconstruction Accuracy — fraction of cloud pixels within SAM threshold."""
    p = pred[mask > 0.5]
    t = target[mask > 0.5]
    if len(p) == 0:
        return 0.0
    per_pixel_sam = sam_degrees(p, t)  # simplified; TODO Phase 5 per-pixel
    _ = per_pixel_sam
    # TODO(Phase 5): Per-pixel SAM threshold counting.
    return 0.0


def compute_all_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute mandatory metric suite."""
    metrics = {
        "psnr": psnr(pred, target),
        "rmse": rmse(pred, target),
        "sam": sam_degrees(pred, target),
    }
    if mask is not None:
        metrics["cra"] = cra(pred, target, mask)
    # TODO(Phase 5): SSIM, LPIPS, SCC
    return metrics
