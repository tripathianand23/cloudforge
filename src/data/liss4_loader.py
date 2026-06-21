"""LISS-IV imagery loader for CloudForge."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

from src.data.config_loader import DataPipelineConfig, Liss4PreprocessConfig
from src.utils.geo_utils import (
    CloudForgeDataError,
    CloudForgeGeoError,
    GeorefRaster,
    read_geotiff,
    validate_crs,
    validate_transform,
)
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

# Typical ESUN (W/m²/µm/sr) for LISS-IV bands — used when metadata lacks calibration.
_DEFAULT_ESUN = {
    "green": 1974.3,
    "red": 1862.0,
    "nir": 1121.5,
}


def _load_calibration(scene_path: Path) -> dict[str, Any]:
    """Load optional calibration JSON sidecar adjacent to scene."""
    candidates = [
        scene_path.with_suffix(".json"),
        scene_path / "calibration.json",
        scene_path.parent / f"{scene_path.stem}_calib.json",
    ]
    if scene_path.is_dir():
        candidates.insert(0, scene_path / "metadata.json")
    for candidate in candidates:
        if candidate.exists():
            with open(candidate, encoding="utf-8") as f:
                return json.load(f)
    return {}


def dn_to_toa_reflectance(
    dn: np.ndarray,
    calibration: dict[str, Any],
    band_name: str,
    solar_zenith_deg: float | None = None,
) -> np.ndarray:
    """Convert digital numbers to top-of-atmosphere reflectance.

    Supports:
    - Pre-calibrated float inputs (``reflectance_scale`` absent and dtype float)
    - Linear scaling: ``(DN - offset) / scale``
    - Radiance + ESUN: ``(π * L * d²) / (ESUN * cos(θs))`` with ``d=1 AU``
    """
    if dn.dtype in (np.float32, np.float64) and np.nanmax(dn) <= 1.5:
        logger.debug("Band %s appears pre-scaled reflectance; skipping DN conversion.", band_name)
        return np.clip(dn.astype(np.float32), 0.0, 1.0)

    band_cal = calibration.get("bands", {}).get(band_name, {})
    scale = band_cal.get("scale", calibration.get("reflectance_scale", 10000.0))
    offset = band_cal.get("offset", calibration.get("reflectance_offset", 0.0))

    if band_cal.get("radiance") or calibration.get("output_type") == "radiance":
        esun = float(band_cal.get("esun", _DEFAULT_ESUN.get(band_name, 1500.0)))
        d_au = float(calibration.get("earth_sun_distance_au", 1.0))
        zenith = solar_zenith_deg if solar_zenith_deg is not None else float(
            calibration.get("solar_zenith_deg", 45.0)
        )
        cos_z = float(np.cos(np.deg2rad(max(zenith, 0.1))))
        radiance = (dn.astype(np.float32) - offset) / scale
        reflectance = (np.pi * radiance * d_au**2) / (esun * cos_z)
    else:
        reflectance = (dn.astype(np.float32) - offset) / scale

    return np.clip(reflectance, 0.0, 1.0)


def check_orthorectification(
    crs: str,
    transform: rasterio.Affine,
    cfg: Liss4PreprocessConfig,
) -> None:
    """Validate that imagery appears orthorectified and georeferenced."""
    validate_crs(crs)
    aff = validate_transform(
        transform,
        expected_gsd=cfg.expected_gsd_m,
        tolerance_m=cfg.gsd_tolerance_m,
    )
    if abs(float(aff.b)) > 1e-3 or abs(float(aff.d)) > 1e-3:
        logger.warning(
            "Non-zero rotation/skew in transform (b=%.6f, d=%.6f); verify orthorectification.",
            aff.b,
            aff.d,
        )
    if aff.c == 0.0 and aff.f == 0.0:
        raise CloudForgeGeoError(
            "Transform origin is (0,0); imagery may be ungeoreferenced."
        )


def _resolve_band_paths(scene_path: Path) -> list[tuple[str, Path]]:
    """Resolve Green, Red, NIR band file paths from scene directory or stack file."""
    if scene_path.is_file():
        return [("stack", scene_path)]

    patterns = {
        "green": ["*band2*", "*B2*", "*green*", "*G*"],
        "red": ["*band3*", "*B3*", "*red*", "*R*"],
        "nir": ["*band4*", "*B4*", "*nir*", "*NIR*"],
    }
    resolved: list[tuple[str, Path]] = []
    for band_name, globs in patterns.items():
        matched: Path | None = None
        for pattern in globs:
            hits = sorted(scene_path.glob(pattern))
            hits = [h for h in hits if h.suffix.lower() in {".tif", ".tiff", ".jp2"}]
            if hits:
                matched = hits[0]
                break
        if matched is None:
            raise CloudForgeDataError(
                f"Could not locate LISS-IV {band_name} band under {scene_path}"
            )
        resolved.append((band_name, matched))
    return resolved


def _read_liss4_stack(scene_path: Path) -> GeorefRaster:
    """Read a 3-band LISS-IV stack GeoTIFF."""
    raster = read_geotiff(scene_path)
    if raster.count == 1:
        raise CloudForgeDataError(
            f"Expected multi-band LISS-IV stack at {scene_path}, found 1 band."
        )
    if raster.count < 3:
        raise CloudForgeDataError(
            f"LISS-IV stack at {scene_path} has {raster.count} bands; need >= 3."
        )
    raster.data = raster.data[:3].astype(np.float32)
    return raster


def _read_liss4_bands(scene_path: Path) -> GeorefRaster:
    """Read and stack separate LISS-IV band files."""
    band_paths = _resolve_band_paths(scene_path)
    if band_paths[0][0] == "stack":
        return _read_liss4_stack(band_paths[0][1])

    arrays: list[np.ndarray] = []
    ref_crs: str | None = None
    ref_transform = None
    for band_name, band_path in band_paths:
        with rasterio.open(band_path) as src:
            if ref_crs is None:
                ref_crs = validate_crs(src.crs)
                ref_transform = src.transform
            elif validate_crs(src.crs) != ref_crs:
                raise CloudForgeGeoError(f"CRS mismatch across LISS-IV bands at {scene_path}")
            arrays.append(src.read(1).astype(np.float32))
    assert ref_crs is not None and ref_transform is not None
    stack = np.stack(arrays, axis=0)
    return GeorefRaster(
        data=stack,
        crs=ref_crs,
        transform=ref_transform,
        metadata={"source_path": str(scene_path), "layout": "separate_bands"},
    )


def load_liss4_scene(
    scene_path: Path | str,
    config: DataPipelineConfig | None = None,
) -> dict[str, Any]:
    """Load and preprocess a LISS-IV scene to TOA reflectance.

    Args:
        scene_path: Directory with per-band GeoTIFFs or a 3-band stack file.
        config: Data pipeline configuration; loads ``data_config.yaml`` if omitted.

    Returns:
        Dictionary with ``reflectance`` (3,H,W), ``crs``, ``transform``, ``georef``,
        and ``metadata`` including acquisition fields when present in sidecar.
    """
    cfg = config or DataPipelineConfig.from_yaml()
    scene_path = Path(scene_path)
    if not scene_path.exists():
        raise CloudForgeDataError(f"LISS-IV scene not found: {scene_path}")

    logger.info("Loading LISS-IV scene from %s", scene_path)
    raster = _read_liss4_bands(scene_path)
    calibration = _load_calibration(scene_path)

    if cfg.liss4.orthorectification_check:
        check_orthorectification(raster.crs, raster.transform, cfg.liss4)

    band_names = ["green", "red", "nir"]
    if cfg.liss4.toa_reflectance:
        zenith = calibration.get("solar_zenith_deg")
        reflectance = np.stack(
            [
                dn_to_toa_reflectance(raster.data[i], calibration, band_names[i], zenith)
                for i in range(3)
            ],
            axis=0,
        )
    else:
        reflectance = np.clip(raster.data[:3], 0.0, 1.0).astype(np.float32)

    metadata = {
        **calibration,
        **raster.metadata,
        "sensor": "LISS-IV",
        "crs": raster.crs,
        "transform": list(raster.transform),
        "shape": [3, raster.height, raster.width],
    }

    return {
        "reflectance": reflectance,
        "crs": raster.crs,
        "transform": raster.transform,
        "georef": GeorefRaster(reflectance, raster.crs, raster.transform, metadata=metadata),
        "metadata": metadata,
    }


def generate_liss4_tiles(
    scene: dict[str, Any],
    patch_size: int | None = None,
    overlap: int | None = None,
    config: DataPipelineConfig | None = None,
) -> list[dict[str, Any]]:
    """Generate in-memory LISS-IV tile descriptors from a loaded scene.

    This is a convenience wrapper; prefer :func:`src.data.tiling.tile_scene` for
    full multi-modal tiling with sidecar export.
    """
    from src.data.tiling import tile_scene

    cfg = config or DataPipelineConfig.from_yaml()
    patch_size = patch_size or cfg.tiling.patch_size
    overlap = overlap or cfg.tiling.overlap
    return tile_scene(scene, patch_size=patch_size, overlap=overlap, config=cfg)
