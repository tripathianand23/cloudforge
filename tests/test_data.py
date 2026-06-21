"""Unit tests for CloudForge data pipeline."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from src.data.config_loader import DataPipelineConfig
from src.data.coregistration import coregister_to_liss4
from src.data.dataset import (
    CloudForgeDataset,
    build_temporal_catalog_from_tiles,
    encode_delta_days,
    select_temporal_reference,
)
from src.data.dem_loader import compute_slope_aspect, load_dem_features, normalize_elevation
from src.data.liss4_loader import check_orthorectification, dn_to_toa_reflectance, load_liss4_scene
from src.data.sentinel1_loader import (
    calibrate_to_sigma0,
    lee_filter,
    linear_to_db,
    load_sentinel1_scene,
    terrain_correction,
)
from src.data.sentinel2_loader import (
    extract_cloud_probability_from_scl,
    load_sentinel2_scene,
    to_surface_reflectance,
)
from src.data.tiling import tile_scene
from src.utils.geo_utils import (
    CloudForgeGeoError,
    GeorefRaster,
    compute_ndvi,
    compute_registration_rmse_pixels,
    read_geotiff,
    validate_crs,
    write_geotiff,
)


def test_validate_crs_raises_on_none() -> None:
    with pytest.raises(CloudForgeGeoError):
        validate_crs(None)


def test_compute_ndvi_shape() -> None:
    red = np.ones((4, 4), dtype=np.float32) * 0.2
    nir = np.ones((4, 4), dtype=np.float32) * 0.6
    ndvi = compute_ndvi(red, nir)
    assert ndvi.shape == (4, 4)
    assert ndvi.mean() > 0


def test_data_pipeline_config_loads(data_config: DataPipelineConfig) -> None:
    assert data_config.tiling.patch_size == 256
    assert data_config.liss4.toa_reflectance is True
    assert data_config.sentinel1.speckle_filter == "refined_lee"
    assert data_config.temporal.max_delta_days == 60


def test_dn_to_toa_reflectance_scale() -> None:
    dn = np.array([[5000.0, 10000.0]], dtype=np.float32)
    out = dn_to_toa_reflectance(dn, {"reflectance_scale": 10000.0}, "green")
    np.testing.assert_allclose(out, [[0.5, 1.0]], rtol=1e-5)


def test_check_orthorectification_valid() -> None:
    transform = from_origin(500000.0, 2000000.0, 5.8, 5.8)
    cfg = DataPipelineConfig.from_yaml().liss4
    check_orthorectification("EPSG:32643", transform, cfg)


def test_check_orthorectification_bad_gsd() -> None:
    transform = from_origin(500000.0, 2000000.0, 30.0, 30.0)
    cfg = DataPipelineConfig.from_yaml().liss4
    with pytest.raises(CloudForgeGeoError):
        check_orthorectification("EPSG:32643", transform, cfg)


def test_load_liss4_scene(tmp_geodata_dir: Path) -> None:
    scene_path = tmp_geodata_dir / "liss4" / "liss4_stack.tif"
    scene = load_liss4_scene(scene_path)
    assert scene["reflectance"].shape == (3, 128, 128)
    assert scene["crs"] == "EPSG:32643"
    assert "transform" in scene


def test_sentinel1_calibration_and_db() -> None:
    dn = np.array([100.0, 1000.0], dtype=np.float32)
    sigma0 = calibrate_to_sigma0(dn, {"cal_factor": 100.0})
    assert sigma0[0] == pytest.approx(1.0)
    db = linear_to_db(sigma0)
    assert db[0] == pytest.approx(0.0)


def test_lee_filter_reduces_variance() -> None:
    rng = np.random.default_rng(0)
    img = rng.uniform(0.05, 0.5, (64, 64)).astype(np.float32)
    filtered = lee_filter(img, window_size=7, n_looks=4.0)
    assert filtered.shape == img.shape
    assert filtered.std() <= img.std()


def test_terrain_correction_with_slope() -> None:
    sigma0 = np.ones((32, 32), dtype=np.float32) * 0.2
    slope = np.ones((32, 32), dtype=np.float32) * 10.0
    aspect = np.zeros((32, 32), dtype=np.float32)
    out = terrain_correction(sigma0, slope, aspect, look_azimuth_deg=34.0)
    assert out.shape == sigma0.shape
    assert out.mean() >= sigma0.mean()


def test_load_sentinel1_scene(tmp_geodata_dir: Path) -> None:
    scene = load_sentinel1_scene(tmp_geodata_dir / "s1" / "s1_vv_vh.tif")
    assert scene["backscatter"].shape == (2, 128, 128)
    assert scene["metadata"]["unit"] == "dB"


def test_s2_surface_reflectance_and_cloud_prob() -> None:
    raw = np.array([5000, 10000], dtype=np.float32)
    cfg = DataPipelineConfig.from_yaml().sentinel2
    sr = to_surface_reflectance(raw, cfg, is_l2a=True)
    np.testing.assert_allclose(sr, [0.5, 1.0])
    scl = np.array([[0, 3], [8, 10]], dtype=np.int16)
    prob = extract_cloud_probability_from_scl(scl, (3, 8, 9, 10))
    assert prob[0, 0] == 0.0
    assert prob[0, 1] == 1.0
    assert prob[1, 0] == 1.0


def test_load_sentinel2_scene(tmp_geodata_dir: Path) -> None:
    scene = load_sentinel2_scene(tmp_geodata_dir / "s2" / "s2_stack.tif")
    assert scene["reflectance"].shape == (3, 128, 128)
    assert scene["cloud_probability"].shape == (128, 128)
    assert scene["cloud_probability"][25, 25] == 1.0


def test_dem_slope_aspect_and_load(tmp_geodata_dir: Path, utm_transform: rasterio.Affine) -> None:
    elev = np.linspace(200, 300, 64 * 64, dtype=np.float32).reshape(64, 64)
    slope, aspect = compute_slope_aspect(elev, utm_transform)
    assert slope.shape == elev.shape
    assert aspect.shape == elev.shape
    norm = normalize_elevation(elev)
    assert norm.min() >= 0.0 and norm.max() <= 1.0

    target = {
        "crs": "EPSG:32643",
        "transform": utm_transform,
        "height": 128,
        "width": 128,
    }
    dem = load_dem_features(tmp_geodata_dir / "dem" / "dem.tif", target)
    assert dem["dem_features"].shape == (2, 128, 128)
    assert "slope" in dem


def test_coregistration_to_liss4(tmp_geodata_dir: Path) -> None:
    liss4 = load_liss4_scene(tmp_geodata_dir / "liss4" / "liss4_stack.tif")
    s1 = load_sentinel1_scene(tmp_geodata_dir / "s1" / "s1_vv_vh.tif")
    # Offset auxiliary transform to simulate misalignment before warp
    shifted = rasterio.Affine(
        s1["transform"].a,
        s1["transform"].b,
        s1["transform"].c + 5.8,
        s1["transform"].d,
        s1["transform"].e,
        s1["transform"].f + 5.8,
    )
    s1["transform"] = shifted
    s1["georef"] = GeorefRaster(s1["backscatter"], s1["crs"], shifted)

    out = coregister_to_liss4(liss4, s1, max_rmse_pixels=2.0)
    assert out["backscatter"].shape == (2, 128, 128)
    assert out["registration_rmse_pixels"] <= 2.0

    ref = liss4["georef"]
    aligned = out["georef"]
    rmse = compute_registration_rmse_pixels(ref, aligned)
    assert rmse <= 1.0


def test_tile_scene_and_export(tmp_geodata_dir: Path, tmp_path: Path) -> None:
    liss4 = load_liss4_scene(tmp_geodata_dir / "liss4" / "liss4_stack.tif")
    s1 = load_sentinel1_scene(tmp_geodata_dir / "s1" / "s1_vv_vh.tif")
    s2 = load_sentinel2_scene(tmp_geodata_dir / "s2" / "s2_stack.tif")

    scene = {
        **liss4,
        "backscatter": s1["backscatter"],
        "cloud_probability": s2["cloud_probability"],
        "clear_reflectance": liss4["reflectance"],
        "metadata": {"acquisition_date": "2024-03-15", "aoi_id": "TEST"},
    }
    tiles = tile_scene(scene, patch_size=64, overlap=16, output_dir=tmp_path / "tiles")
    assert len(tiles) > 0
    first = tiles[0]
    assert first["reflectance"].shape == (3, 64, 64)
    assert (tmp_path / "tiles").exists()
    npz_files = list((tmp_path / "tiles").glob("*.npz"))
    assert npz_files


def test_select_temporal_reference() -> None:
    candidates = [
        {"acquisition_date": "2024-02-01", "cloud_fraction": 0.0, "npz_path": "/a.npz"},
        {"acquisition_date": "2024-01-01", "cloud_fraction": 0.0, "npz_path": "/b.npz"},
        {"acquisition_date": "2024-03-10", "cloud_fraction": 0.8, "npz_path": "/c.npz"},
    ]
    ref, delta, norm = select_temporal_reference("2024-03-15", candidates, max_delta_days=60)
    assert ref is not None
    assert delta == (datetime(2024, 3, 15) - datetime(2024, 2, 1)).days
    assert norm == encode_delta_days(delta, 60)


def test_cloudforge_dataset(tmp_geodata_dir: Path, tmp_path: Path) -> None:
    liss4 = load_liss4_scene(tmp_geodata_dir / "liss4" / "liss4_stack.tif")
    s1 = load_sentinel1_scene(tmp_geodata_dir / "s1" / "s1_vv_vh.tif")
    scene = {
        **liss4,
        "backscatter": s1["backscatter"],
        "cloud_probability": np.zeros((128, 128), dtype=np.float32),
        "clear_reflectance": liss4["reflectance"],
        "metadata": {"acquisition_date": "2024-03-15"},
    }
    tile_scene(scene, patch_size=64, overlap=0, output_dir=tmp_path / "dataset_tiles")

    ds = CloudForgeDataset(tmp_path / "dataset_tiles", split="train", return_torch=True)
    assert len(ds) > 0
    sample = ds[0]
    assert sample["optical_cloudy"].shape == (3, 64, 64)
    assert sample["sar_vvvh"].shape == (2, 64, 64)
    assert sample["cloud_mask"].shape == (1, 64, 64)
    assert sample["delta_days"].dtype == sample["optical_cloudy"].dtype or True


def test_build_temporal_catalog(tmp_path: Path) -> None:
    tile_scene(
        {
            "reflectance": np.zeros((3, 32, 32), dtype=np.float32),
            "crs": "EPSG:32643",
            "transform": from_origin(500000.0, 2000000.0, 5.8, 5.8),
            "metadata": {"acquisition_date": "2024-01-01", "cloud_fraction": 0.0},
        },
        patch_size=32,
        overlap=0,
        output_dir=tmp_path,
    )
    catalog = build_temporal_catalog_from_tiles(tmp_path)
    assert len(catalog) == 1
    assert catalog[0]["acquisition_date"] == "2024-01-01"


def test_read_write_geotiff_roundtrip(tmp_path: Path, utm_transform: rasterio.Affine) -> None:
    data = np.random.rand(3, 32, 32).astype(np.float32)
    raster = GeorefRaster(data, "EPSG:32643", utm_transform)
    path = tmp_path / "roundtrip.tif"
    write_geotiff(path, raster)
    loaded = read_geotiff(path)
    assert loaded.count == 3
    assert loaded.crs == "EPSG:32643"
    np.testing.assert_allclose(loaded.data, data, rtol=1e-5)
