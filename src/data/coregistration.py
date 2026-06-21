"""Multi-sensor co-registration for CloudForge."""

from __future__ import annotations

from typing import Any

import numpy as np
from rasterio.enums import Resampling

from src.data.config_loader import DataPipelineConfig
from src.utils.geo_utils import (
    CloudForgeGeoError,
    GeorefRaster,
    compute_registration_rmse_pixels,
    resampling_method,
    validate_crs,
    warp_to_reference,
)
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def _extract_georef(payload: dict[str, Any]) -> GeorefRaster:
    """Build a :class:`GeorefRaster` from a loader payload or georef dict."""
    if "georef" in payload and isinstance(payload["georef"], GeorefRaster):
        return payload["georef"]
    data = payload.get("data")
    if data is None:
        for key in ("reflectance", "backscatter", "dem_features", "cloud_probability"):
            if key in payload:
                val = payload[key]
                data = val[np.newaxis, ...] if val.ndim == 2 else val
                break
    if data is None:
        raise CloudForgeGeoError("Auxiliary payload missing raster data for co-registration.")
    crs = validate_crs(payload.get("crs"))
    transform = payload.get("transform")
    if transform is None:
        raise CloudForgeGeoError("Auxiliary payload missing transform.")
    return GeorefRaster(
        data=np.asarray(data, dtype=np.float32),
        crs=crs,
        transform=transform,
        nodata=payload.get("nodata"),
        metadata=dict(payload.get("metadata", {})),
    )


def _reference_georef(liss4: dict[str, Any]) -> GeorefRaster:
    """Extract LISS-IV reference georef."""
    if "georef" in liss4 and isinstance(liss4["georef"], GeorefRaster):
        return liss4["georef"]
    reflectance = liss4.get("reflectance")
    if reflectance is None:
        raise CloudForgeGeoError("LISS-IV reference missing reflectance data.")
    return GeorefRaster(
        data=np.asarray(reflectance, dtype=np.float32),
        crs=validate_crs(liss4.get("crs")),
        transform=liss4.get("transform"),
        metadata=dict(liss4.get("metadata", {})),
    )


def coregister_to_liss4(
    liss4: dict[str, Any],
    auxiliary: dict[str, Any],
    max_rmse_pixels: float | None = None,
    resampling: str = "bilinear",
    config: DataPipelineConfig | None = None,
) -> dict[str, Any]:
    """Co-register auxiliary rasters to the LISS-IV reference grid.

    Uses GDAL warp (via rasterio) to align auxiliary data to the LISS-IV CRS,
    transform, height, and width. Validates registration RMSE in pixels.

    Args:
        liss4: LISS-IV reference dict with ``georef`` or ``reflectance``/``crs``/``transform``.
        auxiliary: Auxiliary scene dict (S1, S2, DEM) with data arrays and georef metadata.
        max_rmse_pixels: Maximum allowed origin/GSD mismatch in pixels.
        resampling: Resampling kernel name (``bilinear``, ``cubic``, ``nearest``).
        config: Optional pipeline config for default RMSE threshold.

    Returns:
        Co-registered auxiliary payload with ``data``, ``georef``, ``crs``, ``transform``,
        and ``registration_rmse_pixels``.

    Raises:
        CloudForgeGeoError: If registration RMSE exceeds threshold.
    """
    cfg = config or DataPipelineConfig.from_yaml()
    max_rmse = max_rmse_pixels if max_rmse_pixels is not None else cfg.coregistration.max_rmse_pixels

    reference = _reference_georef(liss4)
    source = _extract_georef(auxiliary)

    logger.info(
        "Co-registering %s → LISS-IV grid (%dx%d, %s)",
        source.metadata.get("sensor", "auxiliary"),
        reference.width,
        reference.height,
        reference.crs,
    )

    resample = resampling_method(resampling)
    if source.metadata.get("product") == "S2_cloud_prob" or source.count == 1:
        resample = Resampling.nearest if resampling == "bilinear" else resample

    aligned = warp_to_reference(source, reference, resampling=resample)
    rmse_px = compute_registration_rmse_pixels(reference, aligned)

    if rmse_px > max_rmse:
        raise CloudForgeGeoError(
            f"Co-registration RMSE {rmse_px:.3f}px exceeds threshold {max_rmse}px."
        )

    logger.info("Co-registration RMSE: %.4f px", rmse_px)

    data = aligned.data
    if data.ndim == 3 and data.shape[0] == 1:
        data_squeezed = data.squeeze(0)
    else:
        data_squeezed = data

    result = {
        **auxiliary,
        "data": data if "data" in auxiliary else data,
        "georef": aligned,
        "crs": aligned.crs,
        "transform": aligned.transform,
        "registration_rmse_pixels": rmse_px,
    }

    # Preserve semantic keys for downstream consumers
    if "backscatter" in auxiliary or source.count == 2:
        result["backscatter"] = data if isinstance(data, np.ndarray) and data.ndim == 3 else aligned.data
    if "reflectance" in auxiliary or (source.count == 3 and "backscatter" not in auxiliary):
        result["reflectance"] = aligned.data
    if "dem_features" in auxiliary:
        result["dem_features"] = aligned.data
    if "cloud_probability" in auxiliary:
        cp = aligned.data.squeeze()
        result["cloud_probability"] = cp

    return result


def coregister_stack_to_liss4(
    liss4: dict[str, Any],
    auxiliaries: dict[str, dict[str, Any]],
    config: DataPipelineConfig | None = None,
) -> dict[str, dict[str, Any]]:
    """Co-register multiple auxiliary modalities to LISS-IV.

    Args:
        liss4: LISS-IV reference scene.
        auxiliaries: Mapping ``modality_name → loader payload`` (e.g. ``s1``, ``s2``, ``dem``).
        config: Pipeline configuration.

    Returns:
        Dict of co-registered auxiliary payloads keyed by modality name.
    """
    cfg = config or DataPipelineConfig.from_yaml()
    out: dict[str, dict[str, Any]] = {}
    resampling_map = {
        "s1": "bilinear",
        "s2": cfg.sentinel2.resample_method,
        "dem": "bilinear",
        "cloud": "nearest",
    }
    for name, payload in auxiliaries.items():
        out[name] = coregister_to_liss4(
            liss4=liss4,
            auxiliary=payload,
            resampling=resampling_map.get(name, "bilinear"),
            config=cfg,
        )
    return out
