"""CloudForge configuration loading and validation."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def _expand_env(value: Any) -> Any:
    """Expand ``${VAR:-default}`` placeholders in YAML string values."""
    if not isinstance(value, str):
        return value
    pattern = re.compile(r"\$\{([^:}]+)(?::-([^}]*))?\}")

    def repl(match: re.Match[str]) -> str:
        var, default = match.group(1), match.group(2) or ""
        return os.environ.get(var, default)

    return pattern.sub(repl, value)


def _expand_dict(obj: Any) -> Any:
    """Recursively expand environment variables in nested structures."""
    if isinstance(obj, dict):
        return {k: _expand_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_dict(v) for v in obj]
    return _expand_env(obj)


def load_yaml(path: Path | str) -> dict[str, Any]:
    """Load a YAML config file with environment variable expansion.

    Args:
        path: Path to the YAML file.

    Returns:
        Parsed and expanded configuration dictionary.
    """
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return _expand_dict(raw)


@dataclass
class LossWeightConfig:
    """Loss component weights for the hybrid training objective."""

    l1: float = 1.0
    l2: float = 0.1
    ssim: float = 0.5
    sam: float = 0.8
    perceptual: float = 0.1
    temporal: float = 0.3
    adversarial: float = 0.05
    uncertainty: float = 0.2


@dataclass
class TrainConfig:
    """Training pipeline configuration."""

    experiment_name: str
    seed: int
    baseline: str
    batch_size: int
    max_epochs: int
    learning_rate: float
    amp: bool
    loss_weights: LossWeightConfig
    checkpoint_dir: Path
    early_stopping_metric: str = "val_sam"
    mlflow_tracking_uri: str = "http://localhost:5000"

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> TrainConfig:
        """Load training config from YAML."""
        path = Path(path or CONFIG_DIR / "train_config.yaml")
        cfg = load_yaml(path)
        exp = cfg["experiment"]
        hw = cfg["hardware"]
        opt = cfg["optimization"]
        lw = cfg["loss_weights"]
        return cls(
            experiment_name=exp["name"],
            seed=exp["seed"],
            baseline=exp["baseline"],
            batch_size=opt["batch_size"],
            max_epochs=opt["max_epochs"],
            learning_rate=opt["learning_rate"],
            amp=hw["amp"],
            loss_weights=LossWeightConfig(**lw),
            checkpoint_dir=Path(cfg["checkpoint"]["dir"]),
            early_stopping_metric=opt.get("early_stopping_metric", "val_sam"),
            mlflow_tracking_uri=exp.get("mlflow_tracking_uri", "http://localhost:5000"),
        )


@dataclass
class DataConfig:
    """Data pipeline configuration."""

    data_root: Path
    patch_size: int
    overlap: int
    processed_tiles: Path
    train_split: float = 0.8
    val_split: float = 0.1
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> DataConfig:
        """Load data config from YAML."""
        path = Path(path or CONFIG_DIR / "data_config.yaml")
        cfg = load_yaml(path)
        paths = cfg["paths"]
        tiling = cfg["tiling"]
        splits = cfg["splits"]
        return cls(
            data_root=Path(paths["data_root"]),
            patch_size=tiling["patch_size"],
            overlap=tiling["overlap"],
            processed_tiles=Path(paths["processed_tiles"]),
            train_split=splits["train"],
            val_split=splits["val"],
            seed=splits["seed"],
        )


@dataclass
class ModelConfig:
    """Model architecture configuration."""

    tier: Literal["A", "B", "C"]
    architecture: str
    base_channels: int
    ddim_steps: int
    mc_dropout_samples: int
    cross_attention_enabled: bool
    diffusion_enabled: bool

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> ModelConfig:
        """Load model config from YAML."""
        path = Path(path or CONFIG_DIR / "model_config.yaml")
        cfg = load_yaml(path)
        arch = cfg["architecture"]
        diff = cfg["diffusion_refiner"]
        rel = cfg["reliability"]
        return cls(
            tier=cfg["tier"],
            architecture=arch["name"],
            base_channels=arch["base_channels"],
            ddim_steps=diff["ddim_steps"],
            mc_dropout_samples=rel["mc_dropout_samples"],
            cross_attention_enabled=cfg["cross_attention"]["enabled"],
            diffusion_enabled=diff["enabled"],
        )


@dataclass
class InferConfig:
    """Inference and deployment configuration."""

    checkpoint: Path
    quick_mode: bool
    ddim_steps: int
    mc_dropout_samples: int
    output_dir: Path
    write_geotiff: bool = True

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> InferConfig:
        """Load inference config from YAML."""
        path = Path(path or CONFIG_DIR / "infer_config.yaml")
        cfg = load_yaml(path)
        return cls(
            checkpoint=Path(cfg["model"]["checkpoint"]),
            quick_mode=cfg["inference"]["quick_mode"],
            ddim_steps=cfg["inference"]["ddim_steps"],
            mc_dropout_samples=cfg["uncertainty"]["num_samples"],
            output_dir=Path(cfg["output"]["output_dir"]),
            write_geotiff=cfg["output"]["write_geotiff"],
        )
