"""Shared pytest fixtures for CloudForge data pipeline tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from src.data.config_loader import DataPipelineConfig


@pytest.fixture
def data_config() -> DataPipelineConfig:
    """Load project data configuration."""
    return DataPipelineConfig.from_yaml()


@pytest.fixture
def utm_transform() -> rasterio.Affine:
    """5.8 m LISS-IV-like geotransform with non-zero origin."""
    return from_origin(500000.0, 2000000.0, 5.8, 5.8)


@pytest.fixture
def tmp_geodata_dir(tmp_path: Path, utm_transform: rasterio.Affine) -> Path:
    """Create synthetic LISS-IV, S1, S2, DEM, and SCL GeoTIFFs."""
    crs = "EPSG:32643"
    height, width = 128, 128
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 3,
        "dtype": "float32",
        "crs": crs,
        "transform": utm_transform,
    }

    liss4_dir = tmp_path / "liss4"
    liss4_dir.mkdir()
    liss4_stack = liss4_dir / "liss4_stack.tif"
    rng = np.random.default_rng(42)
    reflectance = rng.uniform(0.05, 0.4, (3, height, width)).astype(np.float32)
    with rasterio.open(liss4_stack, "w", **profile) as dst:
        dst.write(reflectance)
    (liss4_dir / "metadata.json").write_text(
        '{"solar_zenith_deg": 30.0, "reflectance_scale": 1.0, "acquisition_date": "2024-03-15"}',
        encoding="utf-8",
    )

    s1_dir = tmp_path / "s1"
    s1_dir.mkdir()
    s1_profile = {**profile, "count": 2}
    sigma0 = rng.uniform(0.01, 0.5, (2, height, width)).astype(np.float32)
    with rasterio.open(s1_dir / "s1_vv_vh.tif", "w", **s1_profile) as dst:
        dst.write(sigma0)

    s2_dir = tmp_path / "s2"
    s2_dir.mkdir()
    s2_refl = rng.integers(500, 3500, (3, height, width), dtype=np.int16)
    s2_profile = {**profile, "dtype": "int16"}
    with rasterio.open(s2_dir / "s2_stack.tif", "w", **s2_profile) as dst:
        dst.write(s2_refl.astype(np.int16))
    scl = np.zeros((height, width), dtype=np.uint8)
    scl[20:40, 20:40] = 9  # cloud class
    scl_profile = {**profile, "count": 1, "dtype": "uint8"}
    with rasterio.open(s2_dir / "SCL.tif", "w", **scl_profile) as dst:
        dst.write(scl, 1)

    dem_path = tmp_path / "dem" / "dem.tif"
    dem_path.parent.mkdir()
    elev = rng.uniform(200.0, 800.0, (height, width)).astype(np.float32)
    dem_profile = {**profile, "count": 1}
    with rasterio.open(dem_path, "w", **dem_profile) as dst:
        dst.write(elev, 1)

    return tmp_path
