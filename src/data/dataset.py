"""PyTorch Dataset for CloudForge multi-modal training."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.config_loader import DataPipelineConfig
from src.utils.geo_utils import CloudForgeDataError, read_metadata_sidecar
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def _parse_date(value: str | None) -> datetime | None:
    """Parse ISO acquisition date strings."""
    if not value:
        return None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y%m%d"):
        try:
            return datetime.strptime(value[:10], fmt)
        except ValueError:
            continue
    logger.warning("Could not parse date: %s", value)
    return None


def encode_delta_days(delta_days: int | float, max_delta_days: int) -> float:
    """Normalize delta-day encoding to [0, 1] for model conditioning."""
    return float(np.clip(float(delta_days) / max(float(max_delta_days), 1), 0.0, 1.0))


def select_temporal_reference(
    target_date: str | None,
    candidates: list[dict[str, Any]],
    max_delta_days: int = 60,
    prefer_cloud_free: bool = True,
) -> tuple[dict[str, Any] | None, int | None, float | None]:
    """Select nearest cloud-free temporal reference for a target acquisition.

    Args:
        target_date: ISO date string for the cloudy acquisition.
        candidates: List of dicts with ``acquisition_date``, ``reflectance`` or ``npz_path``,
            and optional ``cloud_fraction``.
        max_delta_days: Maximum allowed absolute delta in days.
        prefer_cloud_free: Prefer lower ``cloud_fraction`` when dates tie.

    Returns:
        Tuple of (reference record, delta_days, delta_days_norm).
    """
    target_dt = _parse_date(target_date)
    if target_dt is None or not candidates:
        return None, None, None

    best: dict[str, Any] | None = None
    best_delta: int | None = None
    best_score = float("inf")

    for cand in candidates:
        cand_dt = _parse_date(cand.get("acquisition_date"))
        if cand_dt is None:
            continue
        delta = abs((cand_dt - target_dt).days)
        if delta > max_delta_days:
            continue
        cloud_frac = float(cand.get("cloud_fraction", 1.0))
        if prefer_cloud_free and cloud_frac > 0.05:
            continue
        score = delta + (cloud_frac * 0.01 if prefer_cloud_free else 0.0)
        if score < best_score:
            best_score = score
            best = cand
            best_delta = delta

    if best is None or best_delta is None:
        return None, None, None
    norm = encode_delta_days(best_delta, max_delta_days)
    return best, best_delta, norm


def _load_npz_arrays(path: Path) -> dict[str, np.ndarray]:
    """Load arrays from a compressed NPZ tile."""
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _index_tiles(tiles_dir: Path) -> list[dict[str, Any]]:
    """Index NPZ tiles and optional JSON sidecars in a directory."""
    records: list[dict[str, Any]] = []
    for npz_path in sorted(tiles_dir.glob("*.npz")):
        sidecar_path = npz_path.with_suffix(".json")
        meta: dict[str, Any] = {}
        if sidecar_path.exists():
            meta = read_metadata_sidecar(sidecar_path)
        records.append(
            {
                "npz_path": npz_path,
                "sidecar_path": sidecar_path if sidecar_path.exists() else None,
                "tile_id": meta.get("tile_id", npz_path.stem),
                "metadata": meta,
            }
        )
    return records


def _assign_split(index: int, total: int, cfg: DataPipelineConfig) -> str:
    """Deterministic pseudo-random split assignment by index."""
    rng = np.random.default_rng(cfg.seed)
    perm = rng.permutation(total)
    rank = int(np.where(perm == index)[0][0])
    train_end = int(total * cfg.train_split)
    val_end = train_end + int(total * cfg.val_split)
    if rank < train_end:
        return "train"
    if rank < val_end:
        return "val"
    return "test"


class CloudForgeDataset(Dataset):
    """Multi-modal cloud removal dataset for LISS-IV + SAR (+ DEM, temporal).

    Each sample provides:
        - ``optical_cloudy``: cloudy LISS-IV reflectance (3, H, W)
        - ``cloud_mask``: cloud mask (1, H, W)
        - ``sar_vvvh``: Sentinel-1 VV/VH dB (2, H, W)
        - ``temporal_ref``: prior clear reference (3, H, W)
        - ``delta_days``: normalized scalar encoding in [0, 1]
        - ``dem_features``: elevation + slope (2, H, W)
        - ``optical_clear``: ground-truth clear image (3, H, W)
        - ``meta``: metadata dict (CRS, transform, tile_id, dates)
    """

    def __init__(
        self,
        tiles_dir: Path | str,
        split: str = "train",
        config: DataPipelineConfig | None = None,
        temporal_catalog: list[dict[str, Any]] | None = None,
        return_torch: bool = True,
    ) -> None:
        """Initialize dataset from processed tiles directory.

        Args:
            tiles_dir: Directory containing ``*.npz`` and ``*.json`` sidecars.
            split: One of ``train``, ``val``, ``test``.
            config: Data pipeline configuration.
            temporal_catalog: Optional list of reference acquisitions for temporal pairing.
            return_torch: If True, convert arrays to ``torch.Tensor``.
        """
        self.cfg = config or DataPipelineConfig.from_yaml()
        self.tiles_dir = Path(tiles_dir)
        self.split = split
        self.temporal_catalog = temporal_catalog or []
        self.return_torch = return_torch

        if not self.tiles_dir.exists():
            raise CloudForgeDataError(f"Tiles directory not found: {self.tiles_dir}")

        all_records = _index_tiles(self.tiles_dir)
        if not all_records:
            raise CloudForgeDataError(f"No NPZ tiles found in {self.tiles_dir}")

        total = len(all_records)
        self.samples = [
            rec
            for i, rec in enumerate(all_records)
            if _assign_split(i, total, self.cfg) == split
        ]
        logger.info(
            "CloudForgeDataset split=%s loaded %d/%d tiles from %s",
            split,
            len(self.samples),
            total,
            self.tiles_dir,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def _resolve_temporal_reference(
        self,
        meta: dict[str, Any],
        arrays: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, float]:
        """Resolve temporal reference array and delta-day encoding."""
        if "temporal_ref" in arrays:
            delta_norm = encode_delta_days(
                meta.get("delta_days", 0),
                self.cfg.temporal.max_delta_days,
            )
            return arrays["temporal_ref"].astype(np.float32), delta_norm

        ref_record, delta, delta_norm = select_temporal_reference(
            target_date=meta.get("acquisition_date"),
            candidates=self.temporal_catalog,
            max_delta_days=self.cfg.temporal.max_delta_days,
            prefer_cloud_free=self.cfg.temporal.prefer_cloud_free,
        )
        if ref_record is None or delta_norm is None:
            shape = arrays["reflectance"].shape
            return np.zeros(shape, dtype=np.float32), 0.0

        if "reflectance" in ref_record:
            return ref_record["reflectance"].astype(np.float32), delta_norm
        ref_path = ref_record.get("npz_path")
        if ref_path:
            ref_arrays = _load_npz_arrays(Path(ref_path))
            clear_key = "clear_reflectance" if "clear_reflectance" in ref_arrays else "reflectance"
            return ref_arrays[clear_key].astype(np.float32), delta_norm
        return np.zeros_like(arrays["reflectance"], dtype=np.float32), 0.0

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.samples[index]
        arrays = _load_npz_arrays(record["npz_path"])
        meta = dict(record.get("metadata", {}))

        optical_cloudy = arrays["reflectance"].astype(np.float32)
        optical_clear = arrays.get(
            "clear_reflectance",
            arrays.get("reflectance_target", optical_cloudy),
        ).astype(np.float32)

        cloud_mask = arrays.get("cloud_mask")
        if cloud_mask is None:
            cloud_prob = arrays.get("cloud_probability")
            threshold = self.cfg.raw.get("cloud_mask", {}).get("heuristic_threshold", 0.35)
            if cloud_prob is not None:
                cloud_mask = (cloud_prob >= threshold).astype(np.float32)
            else:
                cloud_mask = np.zeros(optical_cloudy.shape[1:], dtype=np.float32)
        if cloud_mask.ndim == 2:
            cloud_mask = cloud_mask[np.newaxis, ...]

        sar = arrays.get("backscatter")
        if sar is None:
            sar = np.zeros((2, *optical_cloudy.shape[1:]), dtype=np.float32)

        dem = arrays.get("dem_features")
        if dem is None:
            dem = np.zeros((2, *optical_cloudy.shape[1:]), dtype=np.float32)

        temporal_ref, delta_days = self._resolve_temporal_reference(meta, arrays)

        sample: dict[str, Any] = {
            "optical_cloudy": optical_cloudy,
            "cloud_mask": cloud_mask.astype(np.float32),
            "sar_vvvh": sar.astype(np.float32),
            "temporal_ref": temporal_ref,
            "delta_days": delta_days,
            "dem_features": dem.astype(np.float32),
            "optical_clear": optical_clear,
            "meta": {
                **meta,
                "tile_id": record.get("tile_id"),
                "crs": meta.get("crs"),
                "transform": meta.get("transform"),
            },
        }

        if self.return_torch:
            sample = {
                **{k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in sample.items() if k != "meta"},
                "delta_days": torch.tensor(delta_days, dtype=torch.float32),
                "meta": sample["meta"],
            }
        return sample


def build_temporal_catalog_from_tiles(tiles_dir: Path | str) -> list[dict[str, Any]]:
    """Build a temporal reference catalog from tile sidecars in a directory."""
    tiles_dir = Path(tiles_dir)
    catalog: list[dict[str, Any]] = []
    for sidecar in sorted(tiles_dir.glob("*.json")):
        with open(sidecar, encoding="utf-8") as f:
            meta = json.load(f)
        npz_path = sidecar.with_suffix(".npz")
        catalog.append(
            {
                "acquisition_date": meta.get("reference_date") or meta.get("acquisition_date"),
                "cloud_fraction": meta.get("cloud_fraction", 0.0),
                "npz_path": str(npz_path) if npz_path.exists() else None,
                "tile_id": meta.get("tile_id"),
            }
        )
    return catalog
