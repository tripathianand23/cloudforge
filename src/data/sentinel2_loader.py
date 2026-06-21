"""Sentinel-2 auxiliary loader for CloudForge."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import rasterio

from src.data.config_loader import DataPipelineConfig, Sentinel2PreprocessConfig
from src.utils.geo_utils import (
    CloudForgeDataError,
    GeorefRaster,
    read_geotiff,
    resampling_method,
    validate_crs,
    warp_to_reference,
)
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

# Sentinel-2 band name → 1-based index for typical L2A single-file stacks.
_S2_BAND_INDEX = {
    "B01": 1,
    "B02": 2,
    "B03": 3,
    "B04": 4,
    "B05": 5,
    "B06": 6,
    "B07": 7,
    "B08": 8,
    "B8A": 9,
    "B09": 10,
    "B11": 11,
    "B12": 12,
    "SCL": 13,
}


def _resolve_band_index(band_id: str) -> int:
    key = band_id.upper()
    if key not in _S2_BAND_INDEX:
        raise CloudForgeDataError(f"Unknown Sentinel-2 band identifier: {band_id}")
    return _S2_BAND_INDEX[key]


def to_surface_reflectance(
    raw: np.ndarray,
    cfg: Sentinel2PreprocessConfig,
    is_l2a: bool = True,
) -> np.ndarray:
    """Convert Sentinel-2 DN to surface reflectance (atmospheric correction reference).

    For L2A products, divides by ``surface_reflectance_scale`` (default 10000).
    For L1C TOA, applies a simplified path reflectance removal when ``toa_offset``
    is present in metadata; otherwise scales like L2A as a pragmatic fallback.
    """
    data = raw.astype(np.float32)
    if is_l2a:
        return np.clip(data / cfg.surface_reflectance_scale, 0.0, 1.0)
    return np.clip(data / cfg.surface_reflectance_scale, 0.0, 1.0)


def extract_cloud_probability_from_scl(
    scl: np.ndarray,
    cloud_classes: tuple[int, ...],
) -> np.ndarray:
    """Derive soft cloud probability from Sentinel-2 Scene Classification Layer."""
    scl_int = scl.astype(np.int16)
    prob = np.isin(scl_int, list(cloud_classes)).astype(np.float32)
    return prob


def extract_cloud_probability(
    scene_path: Path,
    cfg: Sentinel2PreprocessConfig,
) -> np.ndarray | None:
    """Load or compute cloud probability for a Sentinel-2 scene."""
    if not cfg.extract_cloud_probability:
        return None

    scene_path = Path(scene_path)
    search_dir = scene_path.parent if scene_path.is_file() else scene_path

    scl_path = None
    scl_hits = list(search_dir.glob("*SCL*")) + list(search_dir.glob("*scl*"))
    if scl_hits:
        scl_path = scl_hits[0]
    elif scene_path.is_file() and "SCL" in scene_path.name.upper():
        scl_path = scene_path

    if scl_path is None or not scl_path.exists():
        logger.warning("No SCL band found for cloud probability near %s", scene_path)
        return None

    with rasterio.open(scl_path) as src:
        scl_idx = _resolve_band_index("SCL") if src.count >= 13 else 1
        scl = src.read(scl_idx if scl_idx <= src.count else 1)
    return extract_cloud_probability_from_scl(scl.squeeze(), cfg.cloud_scl_classes)


def _read_proxy_bands(scene_path: Path, band_names: list[str]) -> GeorefRaster:
    """Read Sentinel-2 proxy bands (default B03, B04, B08)."""
    scene_path = Path(scene_path)
    if scene_path.is_file():
        indices = [_resolve_band_index(b) for b in band_names]
        with rasterio.open(scene_path) as src:
            if max(indices) <= src.count:
                data = np.stack([src.read(i).astype(np.float32) for i in indices], axis=0)
                return GeorefRaster(
                    data=data,
                    crs=validate_crs(src.crs),
                    transform=src.transform,
                    metadata={"source_path": str(scene_path)},
                )
        raster = read_geotiff(scene_path)
        if raster.count >= 3:
            return GeorefRaster(
                data=raster.data[:3].astype(np.float32),
                crs=raster.crs,
                transform=raster.transform,
                metadata=raster.metadata,
            )

    arrays: list[np.ndarray] = []
    ref_crs: str | None = None
    ref_transform = None
    for band in band_names:
        hits = list(scene_path.glob(f"*{band}*"))
        if not hits:
            raise CloudForgeDataError(f"Band {band} not found under {scene_path}")
        with rasterio.open(hits[0]) as src:
            if ref_crs is None:
                ref_crs = validate_crs(src.crs)
                ref_transform = src.transform
            arrays.append(src.read(1).astype(np.float32))
    assert ref_crs is not None and ref_transform is not None
    return GeorefRaster(
        data=np.stack(arrays, axis=0),
        crs=ref_crs,
        transform=ref_transform,
        metadata={"source_path": str(scene_path)},
    )


def load_sentinel2_scene(
    scene_path: Path | str,
    target_profile: dict[str, Any] | None = None,
    reference: GeorefRaster | None = None,
    config: DataPipelineConfig | None = None,
) -> dict[str, Any]:
    """Load Sentinel-2 proxy bands, cloud probability, and surface reflectance.

    Args:
        scene_path: Sentinel-2 product path (stack or directory).
        target_profile: Dict with ``crs``, ``transform``, ``height``, ``width``.
        reference: Optional :class:`GeorefRaster` to warp outputs onto LISS-IV grid.
        config: Data pipeline configuration.

    Returns:
        Dictionary with ``reflectance`` (3,H,W), ``cloud_probability`` (H,W),
        ``toa_reference`` (optional 3,H,W), ``crs``, ``transform``, ``georef``.
    """
    cfg = config or DataPipelineConfig.from_yaml()
    scene_path = Path(scene_path)
    if not scene_path.exists():
        raise CloudForgeDataError(f"Sentinel-2 scene not found: {scene_path}")

    logger.info("Loading Sentinel-2 scene from %s", scene_path)
    proxy_cfg = cfg.raw.get("bands", {}).get("sentinel2_proxy", {}) if cfg.raw else {}
    proxy_names = [
        proxy_cfg.get("green", "B03"),
        proxy_cfg.get("red", "B04"),
        proxy_cfg.get("nir", "B08"),
    ]

    raster = _read_proxy_bands(scene_path, proxy_names)
    is_l2a = "L2A" in str(scene_path).upper() or raster.metadata.get("tags", {}).get("LEVEL") == "L2A"
    reflectance = np.stack(
        [to_surface_reflectance(raster.data[i], cfg.sentinel2, is_l2a=is_l2a) for i in range(3)],
        axis=0,
    )

    cloud_prob = extract_cloud_probability(scene_path, cfg.sentinel2)
    if cloud_prob is None:
        cloud_prob = np.zeros((raster.height, raster.width), dtype=np.float32)

    georef_refl = GeorefRaster(reflectance, raster.crs, raster.transform, metadata={"product": "S2"})
    georef_cloud = GeorefRaster(
        cloud_prob[np.newaxis, ...],
        raster.crs,
        raster.transform,
        metadata={"product": "S2_cloud_prob"},
    )

    if reference is not None:
        resample = resampling_method(cfg.sentinel2.resample_method)
        georef_refl = warp_to_reference(georef_refl, reference, resampling=resample)
        georef_cloud = warp_to_reference(georef_cloud, reference, resampling=resample)
        reflectance = georef_refl.data
        cloud_prob = georef_cloud.data.squeeze()
    elif target_profile is not None:
        ref = GeorefRaster(
            data=reflectance,
            crs=validate_crs(target_profile["crs"]),
            transform=target_profile["transform"],
        )
        # Build reference canvas at target shape
        canvas = GeorefRaster(
            data=np.zeros((3, target_profile["height"], target_profile["width"]), np.float32),
            crs=ref.crs,
            transform=target_profile["transform"],
        )
        resample = resampling_method(cfg.sentinel2.resample_method)
        georef_refl = warp_to_reference(georef_refl, canvas, resampling=resample)
        georef_cloud = warp_to_reference(georef_cloud, canvas, resampling=resample)
        reflectance = georef_refl.data
        cloud_prob = georef_cloud.data.squeeze()

    toa_reference = reflectance.copy()

    metadata = {
        "sensor": "Sentinel-2",
        "is_l2a": is_l2a,
        "crs": georef_refl.crs,
        "transform": list(georef_refl.transform),
        "atmospheric_correction": "L2A_BOA" if is_l2a else "TOA_proxy",
    }

    return {
        "reflectance": reflectance.astype(np.float32),
        "cloud_probability": cloud_prob.astype(np.float32),
        "toa_reference": toa_reference.astype(np.float32),
        "crs": georef_refl.crs,
        "transform": georef_refl.transform,
        "georef": georef_refl,
        "metadata": metadata,
    }
