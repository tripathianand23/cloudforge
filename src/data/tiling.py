"""Spatial tiling utilities for CloudForge."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.data.config_loader import DataPipelineConfig
from src.utils.geo_utils import (
    GeorefRaster,
    tile_transform,
    write_metadata_sidecar,
)
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def _iter_windows(
    height: int,
    width: int,
    patch_size: int,
    overlap: int,
) -> list[tuple[int, int]]:
    """Return top-left (row, col) offsets for overlapping windows."""
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    if overlap < 0 or overlap >= patch_size:
        raise ValueError("overlap must be in [0, patch_size)")
    step = patch_size - overlap
    offsets: list[tuple[int, int]] = []
    for row in range(0, height, step):
        for col in range(0, width, step):
            if row + patch_size > height:
                row = max(0, height - patch_size)
            if col + patch_size > width:
                col = max(0, width - patch_size)
            if (row, col) not in offsets:
                offsets.append((row, col))
        if height <= patch_size:
            break
    if width <= patch_size and offsets:
        return offsets
    return offsets


def _crop_array(
    array: np.ndarray,
    row: int,
    col: int,
    patch_size: int,
) -> np.ndarray:
    """Crop a CHW or HW array to a patch window."""
    if array.ndim == 2:
        return array[row : row + patch_size, col : col + patch_size]
    return array[:, row : row + patch_size, col : col + patch_size]


def _valid_fraction(
    arrays: dict[str, np.ndarray],
    nodata: float | None = None,
) -> float:
    """Estimate valid pixel fraction using the first array."""
    first = next(iter(arrays.values()))
    flat = first.reshape(-1) if first.ndim == 2 else first.reshape(first.shape[0], -1)[0]
    if nodata is None:
        valid = np.isfinite(flat)
    else:
        valid = flat != nodata
    return float(valid.mean())


def tile_scene(
    scene: dict[str, Any],
    patch_size: int = 256,
    overlap: int = 32,
    output_dir: Path | str | None = None,
    tile_id_prefix: str = "tile",
    config: DataPipelineConfig | None = None,
) -> list[dict[str, Any]]:
    """Tile a georeferenced multi-modal scene into overlapping patches.

    Args:
        scene: Scene dictionary containing at minimum ``reflectance`` (3,H,W),
            ``crs``, ``transform``, and optional ``backscatter``, ``cloud_mask``,
            ``dem_features``, ``temporal_ref``, ``clear_reflectance``, ``metadata``.
        patch_size: Patch height and width in pixels.
        overlap: Overlap between adjacent patches in pixels.
        output_dir: If set, writes ``.npz`` tiles and ``.json`` sidecars.
        tile_id_prefix: Prefix for generated tile identifiers.
        config: Pipeline config for ``min_valid_fraction``.

    Returns:
        List of tile metadata dicts with arrays and georeferencing.
    """
    cfg = config or DataPipelineConfig.from_yaml()
    if patch_size is None:
        patch_size = cfg.tiling.patch_size
    if overlap is None:
        overlap = cfg.tiling.overlap
    min_valid = cfg.tiling.min_valid_fraction

    reflectance = scene["reflectance"]
    if reflectance.ndim != 3:
        raise ValueError("scene['reflectance'] must have shape (3, H, W)")
    _, height, width = reflectance.shape
    base_transform = scene["transform"]
    crs = scene["crs"]
    scene_meta = dict(scene.get("metadata", {}))

    optional_keys = [
        "backscatter",
        "cloud_mask",
        "cloud_probability",
        "dem_features",
        "temporal_ref",
        "clear_reflectance",
    ]
    optional_arrays = {k: scene[k] for k in optional_keys if k in scene and scene[k] is not None}

    tiles: list[dict[str, Any]] = []
    output_path = Path(output_dir) if output_dir else None
    if output_path:
        output_path.mkdir(parents=True, exist_ok=True)

    for idx, (row, col) in enumerate(_iter_windows(height, width, patch_size, overlap)):
        arrays = {"reflectance": _crop_array(reflectance, row, col, patch_size)}
        for key, arr in optional_arrays.items():
            arrays[key] = _crop_array(np.asarray(arr), row, col, patch_size)

        if _valid_fraction(arrays) < min_valid:
            logger.debug("Skipping tile (%d,%d): valid fraction below threshold.", row, col)
            continue

        tform = tile_transform(base_transform, col, row)
        tile_id = f"{tile_id_prefix}_{idx:05d}_r{row}_c{col}"

        cloud_mask = arrays.get("cloud_mask")
        if cloud_mask is None and "cloud_probability" in arrays:
            threshold = cfg.raw.get("cloud_mask", {}).get("heuristic_threshold", 0.35)
            cloud_mask = (arrays["cloud_probability"] >= threshold).astype(np.float32)
            arrays["cloud_mask"] = cloud_mask

        sidecar = {
            "tile_id": tile_id,
            "crs": crs,
            "transform": list(tform),
            "row_offset": row,
            "col_offset": col,
            "patch_size": patch_size,
            "overlap": overlap,
            "cloud_fraction": float(np.mean(arrays["cloud_mask"])) if "cloud_mask" in arrays else None,
            **{k: scene_meta.get(k) for k in ("acquisition_date", "reference_date", "delta_days", "aoi_id")},
        }

        tile_record: dict[str, Any] = {
            "tile_id": tile_id,
            "reflectance": arrays["reflectance"],
            "crs": crs,
            "transform": tform,
            "metadata": sidecar,
        }
        for key in optional_keys:
            if key in arrays:
                tile_record[key] = arrays[key]

        if output_path:
            npz_path = output_path / f"{tile_id}.npz"
            save_dict = {k: v for k, v in tile_record.items() if isinstance(v, np.ndarray)}
            np.savez_compressed(npz_path, **save_dict)
            write_metadata_sidecar(output_path / f"{tile_id}.json", sidecar)
            tile_record["npz_path"] = str(npz_path)
            tile_record["sidecar_path"] = str(output_path / f"{tile_id}.json")

        tiles.append(tile_record)

    logger.info("Generated %d tiles (patch=%d, overlap=%d)", len(tiles), patch_size, overlap)
    return tiles


def merge_tiles_to_georef(
    tiles: list[dict[str, Any]],
    key: str = "reflectance",
) -> GeorefRaster:
    """Merge tiles back into a single georeferenced raster (simple stitch, no blending).

    Intended for debugging — production inference should use overlap blending.
    """
    if not tiles:
        raise ValueError("No tiles to merge.")
    sorted_tiles = sorted(tiles, key=lambda t: (t["metadata"]["row_offset"], t["metadata"]["col_offset"]))
    patch = sorted_tiles[0][key].shape[-1]
    max_row = max(t["metadata"]["row_offset"] for t in sorted_tiles) + patch
    max_col = max(t["metadata"]["col_offset"] for t in sorted_tiles) + patch
    channels = sorted_tiles[0][key].shape[0] if sorted_tiles[0][key].ndim == 3 else 1
    canvas = np.zeros((channels, max_row, max_col), dtype=np.float32)
    for tile in sorted_tiles:
        data = tile[key]
        row, col = tile["metadata"]["row_offset"], tile["metadata"]["col_offset"]
        if data.ndim == 2:
            canvas[0, row : row + patch, col : col + patch] = data
        else:
            canvas[:, row : row + patch, col : col + patch] = data
    base = sorted_tiles[0]["transform"]
    origin_row = sorted_tiles[0]["metadata"]["row_offset"]
    origin_col = sorted_tiles[0]["metadata"]["col_offset"]
    # Adjust to full canvas origin
    full_transform = tile_transform(
        sorted_tiles[0]["transform"],
        -sorted_tiles[0]["metadata"]["col_offset"],
        -sorted_tiles[0]["metadata"]["row_offset"],
    )
    _ = base, origin_row, origin_col  # reserved for future overlap-aware merge
    return GeorefRaster(
        data=canvas,
        crs=sorted_tiles[0]["crs"],
        transform=full_transform,
        metadata={"merged_tiles": len(tiles)},
    )
