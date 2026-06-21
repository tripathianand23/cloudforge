"""Geospatial helpers and custom exceptions for CloudForge."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class CloudForgeGeoError(Exception):
    """Raised when geospatial metadata or operations are invalid."""


class CloudForgeDataError(Exception):
    """Raised when input data fails validation or preprocessing checks."""


@dataclass
class GeorefRaster:
    """Georeferenced raster with channel-first layout ``(C, H, W)`` or ``(H, W)``."""

    data: np.ndarray
    crs: str
    transform: Affine
    nodata: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def height(self) -> int:
        """Raster height in pixels."""
        if self.data.ndim == 2:
            return int(self.data.shape[0])
        return int(self.data.shape[1])

    @property
    def width(self) -> int:
        """Raster width in pixels."""
        if self.data.ndim == 2:
            return int(self.data.shape[1])
        return int(self.data.shape[2])

    @property
    def count(self) -> int:
        """Number of channels."""
        if self.data.ndim == 2:
            return 1
        return int(self.data.shape[0])

    def profile(self) -> dict[str, Any]:
        """Return a rasterio-compatible profile dict."""
        count = self.count
        return {
            "driver": "GTiff",
            "height": self.height,
            "width": self.width,
            "count": count,
            "dtype": self.data.dtype.name,
            "crs": self.crs,
            "transform": self.transform,
            "nodata": self.nodata,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata (excluding array payload)."""
        return {
            "crs": self.crs,
            "transform": list(self.transform),
            "height": self.height,
            "width": self.width,
            "count": self.count,
            "nodata": self.nodata,
            "metadata": self.metadata,
        }


def validate_crs(crs: Any) -> str:
    """Validate and normalize a CRS identifier."""
    if crs is None:
        raise CloudForgeGeoError("CRS is required for georeferenced outputs.")
    crs_obj = CRS.from_user_input(crs)
    if not crs_obj:
        raise CloudForgeGeoError(f"Invalid CRS: {crs}")
    return crs_obj.to_string()


def validate_transform(
    transform: Any,
    expected_gsd: float | None = 5.8,
    tolerance_m: float = 2.0,
) -> Affine:
    """Validate an affine transform and optional ground sample distance."""
    if transform is None:
        raise CloudForgeGeoError("Affine transform is required.")
    aff = transform if isinstance(transform, Affine) else Affine.from_gdal(*transform)
    gsd_x = abs(float(aff.a))
    gsd_y = abs(float(aff.e))
    if expected_gsd is not None:
        if abs(gsd_x - expected_gsd) > tolerance_m or abs(gsd_y - expected_gsd) > tolerance_m:
            raise CloudForgeGeoError(
                f"Transform GSD ({gsd_x:.2f}, {gsd_y:.2f}) m differs from "
                f"expected {expected_gsd}m ± {tolerance_m}m."
            )
    if gsd_x <= 0 or gsd_y <= 0:
        raise CloudForgeGeoError("Transform pixel size must be positive.")
    return aff


def compute_ndvi(red: np.ndarray, nir: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Compute Normalized Difference Vegetation Index."""
    return (nir - red) / (nir + red + eps)


def read_geotiff(path: Path | str, band_indices: list[int] | None = None) -> GeorefRaster:
    """Read a GeoTIFF into a :class:`GeorefRaster` (channel-first)."""
    path = Path(path)
    if not path.exists():
        raise CloudForgeDataError(f"GeoTIFF not found: {path}")

    with rasterio.open(path) as src:
        if band_indices is None:
            bands = [src.read(i) for i in range(1, src.count + 1)]
        else:
            bands = [src.read(i) for i in band_indices]
        data = np.stack(bands, axis=0) if len(bands) > 1 else bands[0]
        crs = validate_crs(src.crs)
        transform = src.transform
        tags = src.tags()
        return GeorefRaster(
            data=data.astype(np.float32),
            crs=crs,
            transform=transform,
            nodata=src.nodata,
            metadata={"source_path": str(path), "tags": dict(tags)},
        )


def write_geotiff(path: Path | str, raster: GeorefRaster) -> None:
    """Write a :class:`GeorefRaster` to GeoTIFF preserving CRS and transform."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = raster.profile()
    profile["compress"] = "deflate"

    data = raster.data
    if data.ndim == 2:
        data = data[np.newaxis, ...]

    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        for key, value in raster.metadata.items():
            if key != "tags":
                dst.update_tags(**{key: str(value)})


def write_metadata_sidecar(path: Path | str, metadata: dict[str, Any]) -> None:
    """Write JSON metadata sidecar next to a tile artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)


def read_metadata_sidecar(path: Path | str) -> dict[str, Any]:
    """Read JSON metadata sidecar."""
    path = Path(path)
    if not path.exists():
        raise CloudForgeDataError(f"Metadata sidecar not found: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def resampling_method(name: str) -> Resampling:
    """Map config resampling name to rasterio enum."""
    mapping = {
        "nearest": Resampling.nearest,
        "bilinear": Resampling.bilinear,
        "cubic": Resampling.cubic,
        "cubic_spline": Resampling.cubic_spline,
        "lanczos": Resampling.lanczos,
        "average": Resampling.average,
    }
    key = name.lower()
    if key not in mapping:
        raise CloudForgeDataError(f"Unsupported resampling method: {name}")
    return mapping[key]


def reproject_raster(
    source: GeorefRaster,
    dst_crs: str,
    dst_transform: Affine,
    dst_width: int,
    dst_height: int,
    resampling: Resampling = Resampling.bilinear,
) -> GeorefRaster:
    """Reproject a raster onto a target grid using GDAL warp (via rasterio)."""
    src_crs = validate_crs(source.crs)
    dst_crs_norm = validate_crs(dst_crs)

    if source.data.ndim == 2:
        src_data = source.data[np.newaxis, ...]
    else:
        src_data = source.data

    count = src_data.shape[0]
    dst = np.zeros((count, dst_height, dst_width), dtype=np.float32)

    for band_idx in range(count):
        reproject(
            source=src_data[band_idx],
            destination=dst[band_idx],
            src_transform=source.transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs_norm,
            src_nodata=source.nodata,
            dst_nodata=source.nodata,
            resampling=resampling,
        )

    out = dst if count > 1 else dst[0]
    return GeorefRaster(
        data=out,
        crs=dst_crs_norm,
        transform=dst_transform,
        nodata=source.nodata,
        metadata={**source.metadata, "reprojected": True},
    )


def warp_to_reference(
    source: GeorefRaster,
    reference: GeorefRaster,
    resampling: Resampling = Resampling.bilinear,
) -> GeorefRaster:
    """Warp *source* onto the exact grid of *reference*."""
    return reproject_raster(
        source=source,
        dst_crs=reference.crs,
        dst_transform=reference.transform,
        dst_width=reference.width,
        dst_height=reference.height,
        resampling=resampling,
    )


def compute_registration_rmse_pixels(
    reference: GeorefRaster,
    aligned: GeorefRaster,
) -> float:
    """Estimate registration error in pixels from transform origin and GSD."""
    ref_t = reference.transform
    aln_t = aligned.transform
    gsd = abs(float(ref_t.a))
    if gsd <= 0:
        raise CloudForgeGeoError("Invalid reference GSD for RMSE computation.")
    dx = abs(float(ref_t.c) - float(aln_t.c))
    dy = abs(float(ref_t.f) - float(aln_t.f))
    dpx = abs(float(ref_t.a) - float(aln_t.a)) / gsd
    dpy = abs(float(ref_t.e) - float(aln_t.e)) / gsd
    origin_err = float(np.hypot(dx, dy) / gsd)
    return float(max(origin_err, dpx, dpy))


def tile_transform(base: Affine, col_off: int, row_off: int) -> Affine:
    """Compute affine transform for a tile given top-left pixel offset."""
    return base * Affine.translation(col_off, row_off)


def auto_utm_epsg(lon: float, lat: float) -> str:
    """Return UTM EPSG code for a lon/lat centroid."""
    zone = int((lon + 180) // 6) + 1
    is_north = lat >= 0
    epsg = 32600 + zone if is_north else 32700 + zone
    return f"EPSG:{epsg}"


def georef_to_metadata_dict(raster: GeorefRaster) -> dict[str, Any]:
    """Convert georef fields to JSON-serializable metadata."""
    base = raster.to_dict()
    return base
