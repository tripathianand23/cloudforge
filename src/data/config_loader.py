"""Data pipeline configuration loader for CloudForge."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.utils.config import CONFIG_DIR, load_yaml


@dataclass(frozen=True)
class DataPathsConfig:
    """Filesystem paths for raw and processed data."""

    data_root: Path
    raw_liss4: Path
    raw_sentinel1: Path
    raw_sentinel2: Path
    raw_dem: Path
    processed_tiles: Path
    metadata_dir: Path
    demo_tiles: Path


@dataclass(frozen=True)
class CrsConfig:
    """Coordinate reference system policy."""

    target: str
    fallback: str


@dataclass(frozen=True)
class TilingConfig:
    """Spatial tiling parameters."""

    patch_size: int
    overlap: int
    min_valid_fraction: float


@dataclass(frozen=True)
class Liss4PreprocessConfig:
    """LISS-IV preprocessing options."""

    toa_reflectance: bool
    orthorectification_check: bool
    expected_gsd_m: float = 5.8
    gsd_tolerance_m: float = 2.0


@dataclass(frozen=True)
class Sentinel1PreprocessConfig:
    """Sentinel-1 preprocessing options."""

    calibration: str
    speckle_filter: str
    terrain_correction: bool
    output_db: bool
    lee_window_size: int = 7
    lee_n_looks: float = 4.0
    look_azimuth_deg: float = 34.0


@dataclass(frozen=True)
class Sentinel2PreprocessConfig:
    """Sentinel-2 preprocessing options."""

    extract_cloud_probability: bool
    resample_method: str
    surface_reflectance_scale: float = 10000.0
    cloud_scl_classes: tuple[int, ...] = (3, 8, 9, 10, 11)


@dataclass(frozen=True)
class DemPreprocessConfig:
    """DEM derivative options."""

    derive_slope: bool
    derive_aspect: bool
    normalize_elevation: bool


@dataclass(frozen=True)
class CoregistrationConfig:
    """Multi-sensor co-registration thresholds."""

    max_rmse_pixels: float
    reference: str


@dataclass(frozen=True)
class TemporalConfig:
    """Temporal reference pairing policy."""

    max_delta_days: int
    prefer_cloud_free: bool


@dataclass(frozen=True)
class DataPipelineConfig:
    """Complete data pipeline configuration from ``data_config.yaml``."""

    paths: DataPathsConfig
    crs: CrsConfig
    tiling: TilingConfig
    liss4: Liss4PreprocessConfig
    sentinel1: Sentinel1PreprocessConfig
    sentinel2: Sentinel2PreprocessConfig
    dem: DemPreprocessConfig
    coregistration: CoregistrationConfig
    temporal: TemporalConfig
    train_split: float
    val_split: float
    test_split: float
    seed: int
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> DataPipelineConfig:
        """Load and parse the data pipeline configuration file."""
        cfg_path = Path(path or CONFIG_DIR / "data_config.yaml")
        cfg = load_yaml(cfg_path)
        paths = cfg["paths"]
        pre = cfg["preprocessing"]
        splits = cfg["splits"]
        s2 = pre["sentinel2"]
        cloud_scl = s2.get("cloud_scl_classes", [3, 8, 9, 10, 11])
        return cls(
            paths=DataPathsConfig(
                data_root=Path(paths["data_root"]),
                raw_liss4=Path(paths["raw_liss4"]),
                raw_sentinel1=Path(paths["raw_sentinel1"]),
                raw_sentinel2=Path(paths["raw_sentinel2"]),
                raw_dem=Path(paths["raw_dem"]),
                processed_tiles=Path(paths["processed_tiles"]),
                metadata_dir=Path(paths["metadata_dir"]),
                demo_tiles=Path(paths["demo_tiles"]),
            ),
            crs=CrsConfig(target=cfg["crs"]["target"], fallback=cfg["crs"]["fallback"]),
            tiling=TilingConfig(
                patch_size=cfg["tiling"]["patch_size"],
                overlap=cfg["tiling"]["overlap"],
                min_valid_fraction=cfg["tiling"]["min_valid_fraction"],
            ),
            liss4=Liss4PreprocessConfig(
                toa_reflectance=pre["liss4"]["toa_reflectance"],
                orthorectification_check=pre["liss4"]["orthorectification_check"],
                expected_gsd_m=float(pre["liss4"].get("expected_gsd_m", 5.8)),
                gsd_tolerance_m=float(pre["liss4"].get("gsd_tolerance_m", 2.0)),
            ),
            sentinel1=Sentinel1PreprocessConfig(
                calibration=pre["sentinel1"]["calibration"],
                speckle_filter=pre["sentinel1"]["speckle_filter"],
                terrain_correction=pre["sentinel1"]["terrain_correction"],
                output_db=pre["sentinel1"]["output_db"],
                lee_window_size=int(pre["sentinel1"].get("lee_window_size", 7)),
                lee_n_looks=float(pre["sentinel1"].get("lee_n_looks", 4.0)),
                look_azimuth_deg=float(pre["sentinel1"].get("look_azimuth_deg", 34.0)),
            ),
            sentinel2=Sentinel2PreprocessConfig(
                extract_cloud_probability=pre["sentinel2"]["extract_cloud_probability"],
                resample_method=pre["sentinel2"]["resample_method"],
                surface_reflectance_scale=float(
                    pre["sentinel2"].get("surface_reflectance_scale", 10000.0)
                ),
                cloud_scl_classes=tuple(int(c) for c in cloud_scl),
            ),
            dem=DemPreprocessConfig(
                derive_slope=pre["dem"]["derive_slope"],
                derive_aspect=pre["dem"]["derive_aspect"],
                normalize_elevation=pre["dem"]["normalize_elevation"],
            ),
            coregistration=CoregistrationConfig(
                max_rmse_pixels=cfg["coregistration"]["max_rmse_pixels"],
                reference=cfg["coregistration"]["reference"],
            ),
            temporal=TemporalConfig(
                max_delta_days=cfg["temporal"]["max_delta_days"],
                prefer_cloud_free=cfg["temporal"]["prefer_cloud_free"],
            ),
            train_split=float(splits["train"]),
            val_split=float(splits["val"]),
            test_split=float(splits["test"]),
            seed=int(splits["seed"]),
            raw=cfg,
        )
