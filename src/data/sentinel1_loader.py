"""Sentinel-1 SAR loader for CloudForge."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from scipy.ndimage import uniform_filter

from src.data.config_loader import DataPipelineConfig, Sentinel1PreprocessConfig
from src.utils.geo_utils import (
    CloudForgeDataError,
    GeorefRaster,
    read_geotiff,
    validate_crs,
    warp_to_reference,
)
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def calibrate_to_sigma0(
    dn: np.ndarray,
    calibration: dict[str, float] | None = None,
) -> np.ndarray:
    """Convert Sentinel-1 DN to sigma0 (linear backscatter).

    Uses ``sigma0 = (DN / cal_factor)^2`` when ``cal_factor`` provided, else
    assumes DN already represents linear sigma0.
    """
    cal = calibration or {}
    if cal.get("already_sigma0") or cal.get("unit") == "sigma0":
        return np.clip(dn.astype(np.float32), 1e-10, None)

    cal_factor = float(cal.get("cal_factor", cal.get("calibration_constant", 0.0)))
    if cal_factor > 0:
        sigma0 = (dn.astype(np.float32) / cal_factor) ** 2
    else:
        # dB input fallback: convert to linear
        if np.nanmean(dn) < 0:
            sigma0 = np.power(10.0, dn.astype(np.float32) / 10.0)
        else:
            sigma0 = np.clip(dn.astype(np.float32), 1e-10, None)
    return np.clip(sigma0, 1e-10, None)


def lee_filter(
    sigma0: np.ndarray,
    window_size: int = 7,
    n_looks: float = 4.0,
) -> np.ndarray:
    """Apply Lee speckle filter to linear sigma0."""
    if window_size % 2 == 0:
        window_size += 1
    sigma0 = np.clip(sigma0.astype(np.float32), 1e-10, None)

    mean = uniform_filter(sigma0, size=window_size, mode="reflect")
    mean_sq = uniform_filter(sigma0**2, size=window_size, mode="reflect")
    var = np.maximum(mean_sq - mean**2, 0.0)

    cv = np.sqrt(var) / (mean + 1e-10)
    cv_i = 1.0 / np.sqrt(n_looks)
    cu = cv_i
    cu2 = cu**2
    ci = cv**2

    w = np.where(
        ci <= cu2,
        0.0,
        (1.0 - cu2 / (ci + 1e-10)) / (1.0 + cu2),
    )
    filtered = mean + w * (sigma0 - mean)
    return np.clip(filtered.astype(np.float32), 1e-10, None)


def refined_lee_filter(
    sigma0: np.ndarray,
    window_size: int = 7,
    n_looks: float = 4.0,
) -> np.ndarray:
    """Apply a simplified Refined Lee filter (two-pass Lee)."""
    first = lee_filter(sigma0, window_size=window_size, n_looks=n_looks)
    return lee_filter(first, window_size=max(3, window_size - 2), n_looks=n_looks)


def apply_speckle_filter(
    sigma0: np.ndarray,
    cfg: Sentinel1PreprocessConfig,
) -> np.ndarray:
    """Dispatch speckle filter according to configuration."""
    name = cfg.speckle_filter.lower()
    if name in {"none", "off"}:
        return sigma0
    if name == "lee":
        return lee_filter(sigma0, cfg.lee_window_size, cfg.lee_n_looks)
    if name in {"refined_lee", "refined-lee", "rlee"}:
        return refined_lee_filter(sigma0, cfg.lee_window_size, cfg.lee_n_looks)
    raise CloudForgeDataError(f"Unsupported speckle filter: {cfg.speckle_filter}")


def terrain_correction(
    sigma0: np.ndarray,
    slope_deg: np.ndarray | None,
    aspect_deg: np.ndarray | None,
    look_azimuth_deg: float = 34.0,
) -> np.ndarray:
    """Apply simplified radiometric terrain correction (RTC) flattening.

    Divides sigma0 by ``cos(local_incidence)`` with incidence derived from slope,
    aspect, and sensor look azimuth.
    """
    if slope_deg is None:
        logger.debug("No slope provided; skipping terrain correction.")
        return sigma0

    slope_rad = np.deg2rad(slope_deg.astype(np.float32))
    aspect_rad = np.deg2rad(aspect_deg.astype(np.float32) if aspect_deg is not None else 0.0)
    look_rad = np.deg2rad(look_azimuth_deg)

    local_incidence = np.arccos(
        np.clip(
            np.cos(slope_rad) * np.cos(look_rad - aspect_rad),
            1e-3,
            1.0,
        )
    )
    cos_inc = np.cos(local_incidence)
    corrected = sigma0 / np.clip(cos_inc, 0.1, None)
    return np.clip(corrected.astype(np.float32), 1e-10, None)


def linear_to_db(sigma0: np.ndarray) -> np.ndarray:
    """Convert linear sigma0 to decibels."""
    return (10.0 * np.log10(np.clip(sigma0.astype(np.float32), 1e-10, None))).astype(np.float32)


def _read_vv_vh(scene_path: Path) -> GeorefRaster:
    """Read VV and VH bands from Sentinel-1 product."""
    scene_path = Path(scene_path)
    if scene_path.is_file():
        raster = read_geotiff(scene_path)
        if raster.count >= 2:
            raster.data = raster.data[:2]
            return raster
        raise CloudForgeDataError(f"Expected >=2 bands for VV/VH at {scene_path}")

    vv_candidates = sorted(scene_path.glob("*VV*")) + sorted(scene_path.glob("*vv*"))
    vh_candidates = sorted(scene_path.glob("*VH*")) + sorted(scene_path.glob("*vh*"))
    tifs = [p for p in scene_path.glob("*.tif*")]
    if len(tifs) >= 2 and not vv_candidates:
        raster = read_geotiff(tifs[0])
        combined = read_geotiff(tifs[1])
        stack = np.stack([raster.data.squeeze(), combined.data.squeeze()], axis=0)
        return GeorefRaster(stack, raster.crs, raster.transform, metadata={"source": str(scene_path)})

    if not vv_candidates or not vh_candidates:
        raise CloudForgeDataError(f"Could not locate VV/VH bands under {scene_path}")

    with rasterio.open(vv_candidates[0]) as vv_src, rasterio.open(vh_candidates[0]) as vh_src:
        crs = validate_crs(vv_src.crs)
        if validate_crs(vh_src.crs) != crs:
            raise CloudForgeDataError("VV/VH CRS mismatch in Sentinel-1 product.")
        vv = vv_src.read(1).astype(np.float32)
        vh = vh_src.read(1).astype(np.float32)
        return GeorefRaster(
            data=np.stack([vv, vh], axis=0),
            crs=crs,
            transform=vv_src.transform,
            metadata={"vv": str(vv_candidates[0]), "vh": str(vh_candidates[0])},
        )


def load_sentinel1_scene(
    scene_path: Path | str,
    dem_path: Path | str | None = None,
    reference: GeorefRaster | None = None,
    config: DataPipelineConfig | None = None,
) -> dict[str, Any]:
    """Load and preprocess Sentinel-1 VV/VH backscatter.

    Pipeline: sigma0 calibration → speckle filter → terrain correction → dB.

    Args:
        scene_path: Sentinel-1 GRD GeoTIFF or product directory.
        dem_path: Optional DEM used to derive slope/aspect for RTC.
        reference: Optional LISS-IV reference grid for co-registration.
        config: Data pipeline configuration.

    Returns:
        Dictionary with ``backscatter`` (2,H,W) in dB if configured, ``crs``,
        ``transform``, ``georef``, and ``metadata``.
    """
    cfg = config or DataPipelineConfig.from_yaml()
    scene_path = Path(scene_path)
    if not scene_path.exists():
        raise CloudForgeDataError(f"Sentinel-1 scene not found: {scene_path}")

    logger.info("Loading Sentinel-1 scene from %s", scene_path)
    raster = _read_vv_vh(scene_path)

    calibration_meta: dict[str, float] = {}
    if raster.metadata.get("tags"):
        calibration_meta = {}

    sigma0 = np.stack(
        [calibrate_to_sigma0(raster.data[i], calibration_meta) for i in range(2)],
        axis=0,
    )
    sigma0 = np.stack(
        [apply_speckle_filter(sigma0[i], cfg.sentinel1) for i in range(2)],
        axis=0,
    )

    slope_deg: np.ndarray | None = None
    aspect_deg: np.ndarray | None = None
    if cfg.sentinel1.terrain_correction and dem_path is not None:
        from src.data.dem_loader import load_dem_features

        target_profile = {
            "crs": raster.crs,
            "transform": raster.transform,
            "height": raster.height,
            "width": raster.width,
        }
        dem_feats = load_dem_features(Path(dem_path), target_profile, config=cfg)
        slope_deg = dem_feats["slope"]
        aspect_deg = dem_feats["aspect"]

    if cfg.sentinel1.terrain_correction:
        sigma0 = np.stack(
            [
                terrain_correction(
                    sigma0[i],
                    slope_deg,
                    aspect_deg,
                    cfg.sentinel1.look_azimuth_deg,
                )
                for i in range(2)
            ],
            axis=0,
        )

    if cfg.sentinel1.output_db:
        backscatter = np.stack([linear_to_db(sigma0[i]) for i in range(2)], axis=0)
    else:
        backscatter = sigma0.astype(np.float32)

    georef = GeorefRaster(
        data=backscatter,
        crs=raster.crs,
        transform=raster.transform,
        metadata={"sensor": "Sentinel-1", "unit": "dB" if cfg.sentinel1.output_db else "sigma0"},
    )

    if reference is not None:
        from src.data.coregistration import coregister_to_liss4

        georef_dict = coregister_to_liss4(
            liss4={"georef": reference, "crs": reference.crs, "transform": reference.transform},
            auxiliary={"georef": georef, "data": backscatter},
            max_rmse_pixels=cfg.coregistration.max_rmse_pixels,
        )
        backscatter = georef_dict["data"]
        georef = georef_dict["georef"]

    metadata = {
        **georef.metadata,
        "crs": georef.crs,
        "transform": list(georef.transform),
        "calibration": cfg.sentinel1.calibration,
        "speckle_filter": cfg.sentinel1.speckle_filter,
        "terrain_correction": cfg.sentinel1.terrain_correction,
    }

    return {
        "backscatter": backscatter,
        "crs": georef.crs,
        "transform": georef.transform,
        "georef": georef,
        "metadata": metadata,
    }
