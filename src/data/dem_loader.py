"""Digital Elevation Model loader for CloudForge."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling

from src.data.config_loader import DataPipelineConfig, DemPreprocessConfig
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


def compute_slope_aspect(
    elevation: np.ndarray,
    transform: rasterio.Affine,
    nodata: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute slope and aspect in degrees from elevation (GDAL-style geometry).

    Uses georeferenced pixel spacing from the affine transform.
    """
    elev = elevation.astype(np.float32)
    if nodata is not None:
        elev = np.where(elev == nodata, np.nan, elev)

    x_res = abs(float(transform.a))
    y_res = abs(float(transform.e))
    dy, dx = np.gradient(elev, y_res, x_res)
    slope_rad = np.arctan(np.hypot(dx, dy))
    aspect_rad = np.arctan2(dy, -dx)
    slope_deg = np.degrees(slope_rad)
    aspect_deg = (np.degrees(aspect_rad) + 360.0) % 360.0
    slope_deg = np.nan_to_num(slope_deg, nan=0.0).astype(np.float32)
    aspect_deg = np.nan_to_num(aspect_deg, nan=0.0).astype(np.float32)
    return slope_deg, aspect_deg


def normalize_elevation(elevation: np.ndarray, nodata: float | None = None) -> np.ndarray:
    """Min-max normalize elevation to [0, 1] per array."""
    elev = elevation.astype(np.float32)
    mask = np.ones_like(elev, dtype=bool)
    if nodata is not None:
        mask = elev != nodata
    valid = elev[mask]
    if valid.size == 0:
        return np.zeros_like(elev, dtype=np.float32)
    vmin, vmax = float(valid.min()), float(valid.max())
    if vmax - vmin < 1e-6:
        return np.zeros_like(elev, dtype=np.float32)
    out = (elev - vmin) / (vmax - vmin)
    out = np.clip(out, 0.0, 1.0)
    if nodata is not None:
        out = np.where(mask, out, 0.0)
    return out.astype(np.float32)


def resample_dem_to_target(
    dem: GeorefRaster,
    target_profile: dict[str, Any],
    resampling_name: str = "bilinear",
) -> GeorefRaster:
    """Resample DEM onto a target CRS, transform, and shape."""
    canvas = GeorefRaster(
        data=np.zeros((1, target_profile["height"], target_profile["width"]), np.float32),
        crs=validate_crs(target_profile["crs"]),
        transform=target_profile["transform"],
        nodata=dem.nodata,
    )
    resampling = resampling_method(resampling_name)
    return warp_to_reference(dem, canvas, resampling=resampling)


def load_dem_features(
    dem_path: Path | str,
    target_profile: dict[str, Any],
    reference: GeorefRaster | None = None,
    config: DataPipelineConfig | None = None,
) -> dict[str, Any]:
    """Load DEM, resample to target grid, and derive slope/aspect features.

    Args:
        dem_path: Path to DEM GeoTIFF.
        target_profile: Target grid specification with crs/transform/height/width.
        reference: Optional reference :class:`GeorefRaster` (overrides profile canvas).
        config: Data pipeline configuration.

    Returns:
        Dictionary with ``elevation``, ``slope``, ``aspect``, ``dem_features`` (2,H,W),
        ``crs``, ``transform``, and ``georef`` for the feature stack.
    """
    cfg = config or DataPipelineConfig.from_yaml()
    dem_path = Path(dem_path)
    if not dem_path.exists():
        raise CloudForgeDataError(f"DEM not found: {dem_path}")

    logger.info("Loading DEM from %s", dem_path)
    dem = read_geotiff(dem_path)
    if dem.count > 1:
        dem.data = dem.data[0:1]

    elevation = dem.data.squeeze().astype(np.float32)
    resampling_name = cfg.raw.get("preprocessing", {}).get("dem", {}).get(
        "resample_method", "bilinear"
    )

    if reference is not None:
        target_profile = {
            "crs": reference.crs,
            "transform": reference.transform,
            "height": reference.height,
            "width": reference.width,
        }
        dem_resampled = warp_to_reference(
            GeorefRaster(elevation, dem.crs, dem.transform, nodata=dem.nodata),
            reference,
            resampling=resampling_method(resampling_name),
        )
    else:
        dem_resampled = resample_dem_to_target(
            GeorefRaster(elevation, dem.crs, dem.transform, nodata=dem.nodata),
            target_profile,
            resampling_name=resampling_name,
        )

    elevation = dem_resampled.data.squeeze()
    transform = dem_resampled.transform
    crs = dem_resampled.crs

    slope_deg = np.zeros_like(elevation, dtype=np.float32)
    aspect_deg = np.zeros_like(elevation, dtype=np.float32)
    if cfg.dem.derive_slope or cfg.dem.derive_aspect:
        slope_deg, aspect_deg = compute_slope_aspect(elevation, transform, dem.nodata)

    if cfg.dem.normalize_elevation:
        elevation_norm = normalize_elevation(elevation, dem.nodata)
    else:
        elevation_norm = elevation.astype(np.float32)

    # Model-facing 2-channel stack: normalized elevation + slope (aspect optional in metadata)
    dem_features = np.stack(
        [
            elevation_norm,
            np.clip(slope_deg / 90.0, 0.0, 1.0).astype(np.float32),
        ],
        axis=0,
    )

    georef = GeorefRaster(
        data=dem_features,
        crs=crs,
        transform=transform,
        nodata=dem.nodata,
        metadata={"source": str(dem_path), "aspect_available": cfg.dem.derive_aspect},
    )

    metadata = {
        "crs": crs,
        "transform": list(transform),
        "derive_slope": cfg.dem.derive_slope,
        "derive_aspect": cfg.dem.derive_aspect,
        "normalize_elevation": cfg.dem.normalize_elevation,
    }

    return {
        "elevation": elevation_norm,
        "slope": slope_deg,
        "aspect": aspect_deg,
        "dem_features": dem_features,
        "crs": crs,
        "transform": transform,
        "georef": georef,
        "metadata": metadata,
    }
