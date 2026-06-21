# CloudForge — System Architecture (Phase 2)

**Document ID:** `docs/05_system_architecture.md`  
**Version:** 1.0  
**Status:** Design only — no implementation code in this phase  
**Architecture:** **CloudForge-SARBridge** (implementation alias: **CloudForge-Net**, Tier B)  
**Date:** 2026-06-20

---

## Executive Summary

CloudForge is a config-driven, MLOps-ready system for **SAR-guided cloud removal and spectral reconstruction** of ISRO **LISS-IV** imagery (3-band G/R/NIR at 5.8 m). The selected Phase 1 architecture combines:

- Dual **U-Net encoders** (optical + SAR)
- **Cross-attention fusion** at decoder scales
- **4-step diffusion bridge** decoder (cloudy → clear, not noise → clear)
- **Geospatial Reliability Layer** (confidence, spectral consistency, explainability)
- **Clear-pixel preservation** via cloud-mask-gated blending

This document defines repository layout, configuration hierarchy, data/training/evaluation/deployment pipelines, and operational strategies for **DVC**, **MLflow**, and **CI/CD**. It is the authoritative blueprint for Phases 3–6 implementation.

---

## Table of Contents

1. [Complete Repository Structure](#1-complete-repository-structure)
2. [Configuration Architecture](#2-configuration-architecture)
3. [Data Flow Architecture](#3-data-flow-architecture)
4. [Training Architecture](#4-training-architecture)
5. [Evaluation Architecture](#5-evaluation-architecture)
6. [Deployment Architecture](#6-deployment-architecture)
7. [Pipeline Diagrams (Mermaid)](#7-pipeline-diagrams-mermaid)
8. [README Outline](#8-readme-outline)
9. [Config Design Specification](#9-config-design-specification)
10. [DVC Strategy](#10-dvc-strategy)
11. [MLflow Strategy](#11-mlflow-strategy)
12. [CI/CD Strategy](#12-cicd-strategy)
13. [Cross-Cutting Concerns](#13-cross-cutting-concerns)
14. [Phase Gate Checklist](#14-phase-gate-checklist)

---

## 1. Complete Repository Structure

### 1.1 Design Principles

| Principle | Rationale |
|-----------|-----------|
| **Config over code** | All paths, hyperparameters, and stage toggles live in YAML |
| **Separation of concerns** | `src/` (library), `scripts/` (CLI entrypoints), `api/` (HTTP), `dashboard/` (UI) |
| **Geospatial traceability** | Every tile carries CRS, affine transform, acquisition metadata |
| **Progressive training** | Stages S1–S6 map to frozen/unfrozen module groups |
| **Tier portability** | Tier A/B/C switch via `model_config.yaml` without code changes |
| **Testability** | Unit tests per layer; integration tests on synthetic mini-tiles |

### 1.2 Directory Tree

```
cloudforge/
│
├── configs/                              # Single source of truth for all pipelines
│   ├── data_config.yaml                  # Ingestion, tiling, splits, DVC remote name
│   ├── model_config.yaml                 # CloudForge-SARBridge / baselines / tiers
│   ├── train_config.yaml                 # Progressive stages, losses, MLflow, checkpoints
│   ├── infer_config.yaml                 # DDIM steps, UQ, GRL outputs, API limits
│   ├── eval_config.yaml                  # [NEW] Metric sets, ablation matrix, report templates
│   └── env/                              # [NEW] Environment-specific overrides (optional)
│       ├── local.yaml
│       ├── cluster.yaml
│       └── ci.yaml
│
├── data/                                 # DVC-tracked pipeline root (raw/processed gitignored)
│   ├── raw/                              # .gitignore — LISS-IV, S1, S2, DEM downloads
│   │   ├── liss4/
│   │   ├── sentinel1/
│   │   ├── sentinel2/
│   │   ├── sen12mscr/                    # Transfer-learning pretrain corpus
│   │   └── dem/
│   ├── processed/                        # .gitignore — tiles, masks, metadata sidecars
│   │   ├── tiles/
│   │   ├── metadata/
│   │   ├── splits/                       # train.txt, val.txt, test.txt (AOI-level)
│   │   └── demo/                         # Bundled demo tiles for judges (small, committable)
│   ├── dvc.yaml                          # preprocess → train → evaluate DAG
│   ├── params.yaml                       # [NEW] DVC params tracked for repro diffs
│   └── .dvc/                             # DVC cache metadata
│
├── models/                               # .gitignore except .gitkeep — trained weights
│   ├── checkpoints/
│   ├── pretrained/                       # DiffCR / DB-CR / DSen2-CR ported weights
│   └── exports/                          # ONNX / TorchScript (Phase 6)
│
├── reports/                              # .gitignore — generated artifacts
│   ├── eval/
│   ├── inference/
│   ├── reliability/
│   └── mlflow/                           # Local artifact mirror (optional)
│
├── src/                                  # Core Python library (importable package)
│   ├── __init__.py
│   ├── data/                             # Phase 3 — ingestion & dataset
│   │   ├── liss4_loader.py
│   │   ├── sentinel1_loader.py
│   │   ├── sentinel2_loader.py             # S2 proxy + SEN12MS-CR adapter
│   │   ├── dem_loader.py
│   │   ├── coregistration.py
│   │   ├── tiling.py
│   │   ├── cloud_mask.py
│   │   ├── synthetic_cloud.py
│   │   ├── sen12mscr_adapter.py          # [NEW] 3-band subset + S1 pairing
│   │   └── dataset.py                    # CloudForgeDataset (multi-modal batch schema)
│   │
│   ├── models/                           # Phase 4 — CloudForge-SARBridge
│   │   ├── unet_backbone.py              # Optical + SAR encoders, shared decoder stem
│   │   ├── cross_attention_fusion.py     # Mask-gated Q/K/V fusion blocks
│   │   ├── diffusion_bridge.py           # [RENAME] 4-step bridge decoder (was diffusion_refiner)
│   │   ├── cloudforge_net.py             # CloudForge-SARBridge assembly
│   │   ├── baselines.py                  # B1–B4 factory (U-Net, cGAN, ViT-window, diffusion-only)
│   │   ├── discriminator.py              # PatchGAN (Stage S6 optional)
│   │   └── reliability_heads.py            # Spectral, uncertainty, attention export
│   │
│   ├── losses/
│   │   ├── reconstruction.py             # L1 / Charbonnier, cloud-weighted
│   │   ├── spectral.py                   # SAM (primary metric alignment)
│   │   ├── ssim_loss.py
│   │   ├── perceptual.py
│   │   ├── temporal_consistency.py
│   │   ├── adversarial.py
│   │   └── uncertainty_reg.py
│   │
│   ├── training/
│   │   ├── trainer.py                    # Progressive stage orchestrator
│   │   ├── callbacks.py                  # Early stop, checkpoint, MLflow sync
│   │   └── stage_scheduler.py            # [NEW] Freeze/unfreeze module groups per stage
│   │
│   ├── evaluation/
│   │   ├── metrics.py                    # PSNR, SSIM, SAM, LPIPS, NDVI-RMSE, CRA
│   │   ├── ablation_runner.py            # [NEW] Baseline comparison matrix
│   │   ├── reliability_report.py         # GRL HTML/PDF
│   │   └── report_generator.py
│   │
│   └── utils/
│       ├── config.py                     # YAML → typed dataclasses + env expansion
│       ├── geo_utils.py                  # CRS, transforms, GeoTIFF I/O
│       ├── logging_utils.py
│       └── viz_utils.py                  # Attention / confidence overlays
│
├── scripts/                              # Thin CLI wrappers (no business logic)
│   ├── preprocess_data.py
│   ├── download_sen12mscr.py             # [NEW] Pretrain corpus fetch
│   ├── train.py
│   ├── evaluate.py
│   ├── run_inference.py
│   ├── export_model.py                   # [NEW] ONNX / TorchScript
│   └── generate_reliability_report.py
│
├── api/                                  # Phase 6 — FastAPI service
│   ├── main.py
│   ├── routers/
│   │   ├── health.py
│   │   ├── inference.py
│   │   └── jobs.py                       # [NEW] Async batch queue
│   ├── services/
│   │   ├── inference_service.py
│   │   └── geotiff_service.py            # [NEW] CRS-preserving I/O
│   └── schemas.py                        # Pydantic request/response models
│
├── dashboard/                            # Phase 6 — Streamlit judge demo
│   ├── app.py
│   └── pages/
│       ├── demo_inference.py
│       ├── metrics_viewer.py
│       └── reliability_viewer.py
│
├── notebooks/
│   └── exploratory_analysis.ipynb
│
├── tests/
│   ├── conftest.py                       # Synthetic 256² fixture tiles
│   ├── test_data.py
│   ├── test_models.py
│   ├── test_losses.py
│   ├── test_config.py                    # [NEW] YAML schema validation
│   ├── test_pipeline_contract.py         # [NEW] Batch schema + output shapes
│   └── test_reliability.py
│
├── docs/
│   ├── phase1/                           # Research, TDD, risk, architecture decision
│   ├── phase2/
│   │   └── README.md
│   ├── 05_system_architecture.md         # ← This document
│   ├── 01_problem_background.md          # Phase 7
│   ├── 02_literature_review.md
│   ├── 03_dataset_strategy.md
│   └── 04_transfer_learning.md
│
├── .github/
│   └── workflows/
│       ├── ci.yml                        # Lint + test on PR
│       ├── train-smoke.yml               # [NEW] 1-epoch CPU smoke on main
│       └── release.yml                   # [NEW] Tag → Docker push
│
├── Dockerfile
├── docker-compose.yml
├── .dvcignore
├── .gitignore
├── .pre-commit-config.yaml
├── pyproject.toml
├── requirements.txt
└── README.md
```

### 1.3 Module Dependency Graph

```mermaid
flowchart TB
    subgraph entrypoints [Entrypoints]
        SCR[scripts/*]
        API[api/]
        DASH[dashboard/]
    end

    subgraph core [src/ Library]
        CFG[utils/config]
        DATA[data/]
        MOD[models/]
        LOSS[losses/]
        TRN[training/]
        EVA[evaluation/]
        UTIL[utils/geo + viz + log]
    end

    SCR --> CFG
    SCR --> DATA
    SCR --> TRN
    API --> CFG
    API --> MOD
    API --> EVA
    DASH --> API

    TRN --> MOD
    TRN --> LOSS
    TRN --> DATA
    EVA --> MOD
    EVA --> DATA
    DATA --> UTIL
    MOD --> UTIL
```

### 1.4 Artifact Ownership

| Path | Git | DVC | MLflow | Notes |
|------|-----|-----|--------|-------|
| `configs/` | ✅ tracked | — | params logged | Versioned with code |
| `data/raw/` | ❌ ignored | ✅ tracked | — | Large downloads |
| `data/processed/` | ❌ ignored | ✅ tracked | — | Reproducible from preprocess |
| `data/processed/demo/` | ✅ small subset | optional | — | Judge offline demo |
| `models/checkpoints/` | ❌ ignored | ✅ tracked | artifacts | `best.pt` promoted explicitly |
| `reports/` | ❌ ignored | optional | artifacts | Eval / inference outputs |

---

## 2. Configuration Architecture

### 2.1 Config Layer Model

Configuration flows through four layers (lowest wins on conflict):

```
Layer 4: CLI flags (--epochs 5)           ← Runtime overrides (scripts only)
Layer 3: Environment variables            ← CLOUDFORGE_* secrets & paths
Layer 2: configs/env/{profile}.yaml       ← local | cluster | ci
Layer 1: configs/{domain}_config.yaml     ← Base defaults (Tier B)
```

### 2.2 Config File Responsibilities

| File | Domain | Consumed by |
|------|--------|-------------|
| `data_config.yaml` | Paths, CRS, bands, tiling, coreg, cloud mask, splits | `preprocess_data.py`, `dataset.py`, DVC preprocess |
| `model_config.yaml` | Architecture, tiers, cross-attn, diffusion bridge, baselines, GRL | `train.py`, `run_inference.py`, `evaluate.py` |
| `train_config.yaml` | Stages S1–S6, losses, optimizer, AMP, MLflow, checkpoints | `train.py`, DVC train |
| `infer_config.yaml` | DDIM steps, UQ, output GeoTIFF, API limits, demo | `run_inference.py`, `api/` |
| `eval_config.yaml` | Metric list, cloud-only vs full-scene, ablation matrix | `evaluate.py`, DVC evaluate |

### 2.3 Typed Config Loading (Design)

All configs deserialize into **immutable dataclasses** validated at load time:

```
CloudForgeConfig (root, optional)
├── DataConfig      ← data_config.yaml
├── ModelConfig     ← model_config.yaml
├── TrainConfig     ← train_config.yaml
├── InferConfig     ← infer_config.yaml
└── EvalConfig      ← eval_config.yaml
```

**Validation rules:**

- `patch_size % 32 == 0` (U-Net depth alignment)
- `overlap < patch_size / 2`
- `sum(splits) == 1.0`
- `early_stopping_metric` ∈ `{val_sam, val_psnr, val_ssim}`
- Progressive stage epochs sum ≤ `max_epochs`
- `tier` ∈ `{A, B, C}` gates `ddim_steps`, `mc_dropout_samples`

**Environment variable expansion:** `${VAR:-default}` syntax in YAML (shell-style).

### 2.4 Tier Presets

| Parameter | Tier A (Laptop) | Tier B (Hackathon) | Tier C (Research) |
|-----------|-----------------|--------------------|--------------------|
| Architecture | U-Net only | CloudForge-SARBridge | + wider backbone |
| DDIM / bridge steps | 0 (disabled) | 4 | 8 |
| Batch size | 2 | 8 | 16 |
| AMP | false | true | true |
| MC Dropout T | 0 | 10 | 20 |
| Discriminator | off | off (S6 optional) | on |
| Pretrain corpus | demo tiles | SEN12MS-CR 20k | full 122k |

### 2.5 Config ↔ Stage Matrix

| Stage | `train_config` section | `model_config` gates |
|-------|------------------------|----------------------|
| S1 Pretrain U-Net | `progressive_stages.s1_*` | `cross_attention.enabled: false`, `diffusion_bridge.enabled: false` |
| S2 Cross-attention | `s2_*` | `cross_attention.enabled: true` |
| S3 Diffusion bridge | `s3_*` | `diffusion_bridge.enabled: true`, encoder frozen |
| S4 Joint finetune | `s4_*` | all enabled, low LR |
| S5 LISS-IV domain | `s5_*`, `dataset: liss4` | same |
| S6 Adversarial | `s6_*` | `discriminator.enabled: true` |

---

## 3. Data Flow Architecture

### 3.1 Logical Data Planes

| Plane | Contents | Format |
|-------|----------|--------|
| **Raw** | LISS-IV L1/L2, S1 GRD, S2 L1C, DEM GeoTIFF | GeoTIFF / SAFE / COG |
| **Processed** | Co-registered stacks, masks, metadata sidecars | `.npz` or `.tif` + `.json` |
| **Training batch** | Tensors + mask + meta dict | PyTorch `CloudForgeBatch` |
| **Inference product** | Cloud-free GeoTIFF + confidence + report | GeoTIFF + HTML |

### 3.2 Batch Schema Contract

Every `CloudForgeDataset` sample MUST expose:

| Key | Shape | Dtype | Description |
|-----|-------|-------|-------------|
| `optical_cloudy` | `[3, H, W]` | float32 | LISS-IV G/R/NIR (TOA or surface refl) |
| `optical_clear` | `[3, H, W]` | float32 | Target (train/val only) |
| `sar_vvvh` | `[2, H, W]` | float32 | S1 VV/VH in dB |
| `cloud_mask` | `[1, H, W]` | float32 | 1 = reconstruct, 0 = preserve |
| `dem_features` | `[2, H, W]` | float32 | Optional: elevation + slope |
| `temporal_ref` | `[3, H, W]` | float32 | Optional: prior clear acquisition |
| `meta` | dict | — | CRS, transform, dates, AOI id |

Default: `H=W=256` from `data_config.tiling.patch_size`.

### 3.3 Ingestion Sources

| Source | Role | Priority |
|--------|------|----------|
| **SEN12MS-CR** | Pretrain (S2 B2/B3/B4 + S1) | P0 — Week 1 |
| **LISS-IV (Bhuvan/NRSC)** | Target domain finetune | P0 — Week 1 request |
| **Sentinel-1** | SAR guidance (paired) | P0 |
| **Copernicus DEM GLO-30** | Terrain conditioning | P1 — Week 2 |
| **Synthetic clouds** | Augment scarce LISS-IV pairs | P1 — always on for train |

### 3.4 Co-Registration Contract

- **Reference grid:** LISS-IV (5.8 m, target CRS = auto-UTM)
- **Max RMSE:** ≤ 1 pixel (`data_config.coregistration.max_rmse_pixels`)
- **Resampling:** bilinear (optical), cubic (DEM), nearest (masks)
- **Failure policy:** quarantine tile → `data/processed/rejects/` + log entry

### 3.5 Metadata Sidecar Schema

```json
{
  "tile_id": "IN-PB-2024-03-15_0123",
  "source_product_ids": {
    "liss4": "RS2A_LISS4_...",
    "sentinel1": "S1A_IW_GRDH_..."
  },
  "crs": "EPSG:32643",
  "transform": [5.8, 0.0, 500000.0, 0.0, -5.8, 2000000.0],
  "acquisition_date": "2024-03-15",
  "reference_date": "2024-02-20",
  "delta_days": 23,
  "cloud_fraction": 0.34,
  "split": "train",
  "synthetic_cloud": false
}
```

### 3.6 Split Strategy

- **Split unit:** AOI (scene), NOT patch — prevents spatial leakage
- **Ratios:** 80 / 10 / 10 (`data_config.splits`)
- **Stratification:** optional by `cloud_fraction` bin and biome tag

---

## 4. Training Architecture

### 4.1 CloudForge-SARBridge Forward Pass (Design)

```
Inputs → Optical Encoder ──┐
                           ├→ Cross-Attention (×3 scales) → Decoder → Coarse Î
         SAR Encoder ──────┘                                      ↓
         Cloud Mask ───────────────────────────────────→ Diffusion Bridge (4-step)
                                                                    ↓
                                              Clear-Pixel Blend → Final Î + GRL Heads
```

**Clear-pixel blend (inference + train consistency):**

`Î_final = M ⊙ Î_gen + (1 − M) ⊙ I_cloudy`

### 4.2 Progressive Training Stages

| Stage | Name | Data | Frozen | Trainable | Epochs (Tier B) | Exit criterion |
|-------|------|------|--------|-----------|-----------------|----------------|
| **S1** | U-Net pretrain | SEN12MS-CR 3-band | — | Optical encoder + decoder | 40 | val_sam plateau |
| **S2** | + Cross-attention | SEN12MS-CR | — | + SAR encoder + fusion | 20 | val_sam ↓ 5% |
| **S3** | + Diffusion bridge | SEN12MS-CR | Encoder, decoder | Bridge decoder only | 15 | val_psnr ↑ |
| **S4** | Joint finetune | SEN12MS-CR | — | All (LR × 0.1) | 15 | val_sam min |
| **S5** | LISS-IV domain | LISS-IV pairs | Bridge (optional) | Encoder top + heads | 20 | val_sam on LISS-IV |
| **S6** | Adversarial (opt) | LISS-IV | — | + Discriminator | 5 | visual QA |

### 4.3 Loss Composition

| Loss | Symbol | Weight (Tier B) | Applied region |
|------|--------|-----------------|----------------|
| Charbonnier / L1 | λ_l1 = 1.0 | Full frame, cloud-upweighted |
| SAM | λ_sam = 0.8 | Cloud + boundary ring |
| SSIM | λ_ssim = 0.5 | Full frame |
| Perceptual | λ_perc = 0.1 | Cloud only |
| Temporal | λ_temp = 0.3 | When temporal_ref present |
| SAR gradient | λ_sar = 0.2 | Cloud only |
| Uncertainty reg | λ_uq = 0.2 | Calibrate confidence |
| Adversarial | λ_adv = 0.05 | S6 only |

**Primary checkpoint metric:** `val_sam` (minimize) — NOT PSNR.

### 4.4 Transfer Learning Checkpoints

| Checkpoint | Source | Load into |
|------------|--------|-----------|
| `pretrained/diffcr_s2_3band.pt` | DiffCR (adapted) | Bridge decoder init |
| `pretrained/dsen2cr_encoder.pt` | DSen2-CR | Optical encoder init |
| `checkpoints/s4_sen12mscr_best.pt` | Internal S4 | S5 starting point |

### 4.5 Training Runtime Components

| Component | Responsibility |
|-----------|----------------|
| `Trainer` | Epoch loop, AMP, grad accumulation |
| `StageScheduler` | Module freeze/unfreeze per stage |
| `CheckpointCallback` | Top-k on `val_sam`, atomic saves |
| `MLflowCallback` | Params, metrics, artifact URIs |
| `EarlyStopping` | Patience 15 on `val_sam` |

### 4.6 Hardware & Throughput Targets (Tier B)

| Resource | Spec | Expected throughput |
|----------|------|---------------------|
| GPU | 1× RTX 4090 24 GB | ~2.5 it/s @ batch 8, 256² |
| CPU | 8 cores | 4 dataloader workers |
| RAM | 32 GB | prefetch 2 batches |
| Disk | NVMe 500 GB | local DVC cache |

**Total Tier B budget:** ~108 GPU-hours (~4.5 days) including baselines.

---

## 5. Evaluation Architecture

### 5.1 Evaluation Modes

| Mode | When | Ground truth | Metrics |
|------|------|--------------|---------|
| **Held-out test** | Phase 5 gate | Real clear reference | Full suite |
| **Cloud-only** | Primary reporting | Same | PSNR/SAM/SSIM on `M=1` |
| **Full-scene** | Secondary | Same | Includes preserved clear pixels |
| **No-reference** | Demo / ops | None | SAR coherence, NDVI plausibility |
| **Ablation** | Paper / judges | Test split | Baseline matrix B1–B5 |

### 5.2 Metric Suite

| Metric | Direction | Priority | Notes |
|--------|-----------|----------|-------|
| **SAM** | ↓ | **Primary** | Degrees; 3-band spectral angle |
| PSNR | ↑ | Secondary | Cloud-region only |
| SSIM | ↑ | Secondary | Structural |
| MAE | ↓ | Secondary | Per-band |
| LPIPS | ↓ | Tertiary | Perceptual (optional) |
| NDVI-RMSE | ↓ | Domain | Derived from R/NIR |
| CRA | ↑ | GRL | Cloud reconstruction agreement |
| SCC | ↑ | GRL | SAR cross-correlation in cloud mask |
| Latency | ↓ | Ops | ms/tile @ Tier B |
| FID | ↓ | Optional | vs. clear reference distribution |

### 5.3 Evaluation Outputs

```
reports/eval/{experiment_id}/
├── metrics.json              # Aggregate + per-tile
├── metrics_cloud_only.json
├── ablation_table.csv        # B1–B5 comparison
├── report.html               # Side-by-side RGB/NIR panels
├── reliability_summary.json
├── ndvi_maps/                # PNG overlays
└── failure_cases/            # Worst SAM tiles for review
```

### 5.4 Ablation Matrix (Mandatory for Judges)

| ID | Model | SAR | Cross-Attn | Bridge | DEM |
|----|-------|-----|------------|--------|-----|
| B1 | U-Net | ✗ | ✗ | ✗ | ✗ |
| B2 | cGAN | ✓ | ✗ | ✗ | ✗ |
| B3 | Window-ViT | ✓ | ✓ | ✗ | ✗ |
| B4 | Diffusion-only | ✓ | ✗ | ✓ | ✗ |
| **B5** | **CloudForge-SARBridge** | **✓** | **✓** | **✓** | **opt** |

### 5.5 Geospatial Reliability Layer (GRL) Evaluation

GRL outputs evaluated separately from pixel metrics:

| Output | Validation method |
|--------|-------------------|
| Confidence map C | Calibration curve vs. SAM error |
| Spectral consistency map | Correlation with per-pixel SAM |
| Attention heatmaps | Expert review (qualitative) |
| Risk classification | Confusion vs. high-SAM failures |

---

## 6. Deployment Architecture

### 6.1 Service Topology

```mermaid
flowchart LR
    subgraph client [Clients]
        USER[Analyst / Judge]
        BATCH[Batch Job CLI]
    end

    subgraph docker [docker-compose stack]
        API[FastAPI :8000]
        UI[Streamlit :8501]
        MLF[MLflow :5000]
        REDIS[(Redis optional)]
    end

    subgraph storage [Storage]
        VOL_DATA[(data/processed/demo)]
        VOL_MODEL[(models/checkpoints)]
        VOL_OUT[(reports/inference)]
    end

    USER --> UI
    USER --> API
    BATCH --> API
    UI --> API
    API --> VOL_MODEL
    API --> VOL_DATA
    API --> VOL_OUT
    API -.-> MLF
```

### 6.2 API Surface (Design)

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/health` | Model loaded, GPU available, version hash |
| `GET` | `/v1/config` | Active tier + DDIM steps (read-only) |
| `POST` | `/v1/infer` | Multipart: cloudy GeoTIFF + optional SAR → outputs |
| `POST` | `/v1/infer/batch` | Async job id |
| `GET` | `/v1/jobs/{id}` | Poll status + artifact URLs |
| `GET` | `/v1/demo/tiles` | List bundled demo AOIs |

### 6.3 Inference Modes

| Mode | Config flag | Latency (256²) | Quality |
|------|-------------|----------------|---------|
| **Quick** | `infer.quick_mode: true` | ~50 ms | U-Net coarse only |
| **Standard** | `quick_mode: false`, 4 bridge steps | ~300 ms | Tier B default |
| **High-UQ** | + MC Dropout T=10 | ~1.2 s | Confidence calibrated |

### 6.4 Output Product Bundle

Each successful inference returns:

1. `cloudfree_liss4.tif` — 3-band GeoTIFF, CRS preserved
2. `confidence.tif` — per-pixel C ∈ [0, 1]
3. `cloud_mask.tif` — input or refined mask
4. `reliability_report.html` — GRL summary
5. `metrics.json` — optional no-reference scores

### 6.5 Container Strategy

| Image | Base | Purpose |
|-------|------|---------|
| `cloudforge:cpu` | python:3.10-slim | Tier A demo, CI smoke |
| `cloudforge:gpu` | nvidia/cuda:12.x-runtime | Tier B production |
| `cloudforge:api` | extends gpu | FastAPI + model baked or mounted |

**Model mounting:** Prefer volume mount `models/checkpoints/best.pt` over bake-in for rapid iteration.

### 6.6 Security & Limits (Hackathon Scope)

- Max upload: 256 MB (`infer_config.api.max_upload_mb`)
- No auth (demo); document as Phase 7 hardening
- Input validation: CRS required, max 4096×4096 pixels
- Rate limit: 10 req/min (optional nginx sidecar)

---

## 7. Pipeline Diagrams (Mermaid)

### 7.1 Data Pipeline

```mermaid
flowchart TB
    subgraph sources [External Sources]
        L4[LISS-IV L1/L2]
        S1[Sentinel-1 GRD]
        S2[Sentinel-2 / SEN12MS-CR]
        DEM[Copernicus DEM 30m]
    end

    subgraph ingest [Ingestion Layer]
        LL[liss4_loader]
        SL[sentinel1_loader]
        S2L[sentinel2_loader / sen12mscr_adapter]
        DL[dem_loader]
    end

    subgraph process [Processing Layer]
        RAD[Radiometric Normalization]
        COREG[coregistration.py]
        CM[cloud_mask.py]
        SYN[synthetic_cloud.py]
        TILE[tiling.py]
    end

    subgraph store [Processed Store]
        TILES[(data/processed/tiles/)]
        META[(metadata sidecars JSON)]
        SPLITS[(splits train/val/test)]
    end

    L4 --> LL
    S1 --> SL
    S2 --> S2L
    DEM --> DL

    LL --> RAD
    SL --> RAD
    S2L --> RAD
    DL --> RAD

    RAD --> COREG
    COREG --> CM
    CM --> SYN
    SYN --> TILE

    TILE --> TILES
    TILE --> META
    TILE --> SPLITS
```

### 7.2 Model Pipeline

```mermaid
flowchart TB
    subgraph inputs [Model Inputs]
        OC[optical_cloudy 3ch]
        SAR[sar_vvvh 2ch]
        MK[cloud_mask 1ch]
        DEMI[dem_features 2ch opt]
        TR[temporal_ref 3ch opt]
    end

    subgraph encoders [Dual Encoders]
        OE[Optical U-Net Encoder]
        SE[SAR U-Net Encoder]
        TE[Temporal Encoder opt]
    end

    subgraph fusion [Fusion]
        CA1[Cross-Attention Scale 1/4]
        CA2[Cross-Attention Scale 1/8]
        CA3[Cross-Attention Scale 1/16]
        DEC[U-Net Decoder + Skips]
    end

    subgraph bridge [Diffusion Bridge]
        DB[4-Step Bridge Decoder]
        BLEND[Clear-Pixel Blend]
    end

    subgraph heads [GRL Heads]
        SPEC[Spectral Consistency]
        UQ[Uncertainty / MC Dropout]
        ATTN[Attention Export]
    end

    subgraph outputs [Outputs]
        OUT[cloudfree 3ch]
        CONF[confidence map]
        RPT[reliability tensors]
    end

    OC --> OE
    MK --> OE
    SAR --> SE
    TR --> TE

    OE --> CA1
    SE --> CA1
    TE --> CA1
    CA1 --> CA2 --> CA3 --> DEC

    DEC --> DB
    OC --> DB
    MK --> DB
    DB --> BLEND
    OC --> BLEND
    MK --> BLEND

    BLEND --> OUT
    BLEND --> SPEC
    BLEND --> UQ
    CA3 --> ATTN

    SPEC --> RPT
    UQ --> CONF
    ATTN --> RPT
```

### 7.3 Training Pipeline

```mermaid
flowchart TB
    subgraph config [Configuration]
        DC[data_config.yaml]
        MC[model_config.yaml]
        TC[train_config.yaml]
    end

    subgraph data [Data]
        DS[CloudForgeDataset]
        DL[DataLoader]
    end

    subgraph stages [Progressive Stages]
        S1[S1: U-Net Pretrain]
        S2[S2: + Cross-Attention]
        S3[S3: + Diffusion Bridge]
        S4[S4: Joint Finetune]
        S5[S5: LISS-IV Domain]
        S6[S6: Adversarial opt]
    end

    subgraph train [Training Loop]
        FWD[Forward Pass]
        LOSS[Multi-Loss Compute]
        BWD[Backward + AMP]
        ES[Early Stop val_sam]
    end

    subgraph track [Tracking]
        CKPT[Checkpoint best.pt]
        MLF[MLflow Experiment]
        DVC_OUT[DVC models/ outs]
    end

    DC --> DS
    MC --> S1
    TC --> S1

    DS --> DL
    DL --> S1

    S1 --> S2 --> S3 --> S4 --> S5 --> S6
    S6 --> FWD
    S5 --> FWD

    FWD --> LOSS --> BWD
    BWD --> ES
    ES --> CKPT
    ES --> MLF
    CKPT --> DVC_OUT
```

### 7.4 Evaluation Pipeline

```mermaid
flowchart TB
    subgraph inputs [Inputs]
        CKPT[best.pt checkpoint]
        TEST[test split tiles]
        EC[eval_config.yaml]
    end

    subgraph runner [Evaluation Runner]
        LOAD[Load Model Tier]
        INF[Inference cloud + clear regions]
        MET[metrics.py]
        ABL[ablation_runner.py]
        GRL[reliability_report.py]
    end

    subgraph metrics [Metric Groups]
        CLOUD[Cloud-Only SAM/PSNR/SSIM]
        FULL[Full-Scene Metrics]
        SPEC[NDVI-RMSE]
        OPS[Latency / VRAM]
    end

    subgraph outputs [Reports]
        JSON[metrics.json]
        CSV[ablation_table.csv]
        HTML[report.html]
        REL[reliability_summary.json]
        FAIL[failure_cases/]
    end

    CKPT --> LOAD
    TEST --> INF
    EC --> MET
    LOAD --> INF

    INF --> MET
    INF --> GRL
    MET --> CLOUD
    MET --> FULL
    MET --> SPEC
    MET --> OPS

    MET --> ABL
    ABL --> CSV

    CLOUD --> JSON
    FULL --> JSON
    GRL --> REL
    MET --> HTML
    MET --> FAIL
```

### 7.5 Deployment Pipeline

```mermaid
flowchart TB
    subgraph ci [CI/CD]
        GIT[Git Push / Tag]
        LINT[Ruff + Black + isort]
        TEST[pytest]
        BUILD[Docker Build]
        PUSH[Registry Push]
    end

    subgraph deploy [Runtime Deploy]
        COMPOSE[docker-compose up]
        API[FastAPI Service]
        DASH[Streamlit Dashboard]
        MLFS[MLflow Server]
    end

    subgraph infer [Inference Path]
        UP[Upload GeoTIFF]
        VAL[Validate CRS + Size]
        PRE[Preprocess Stack]
        MOD[CloudForge-SARBridge]
        POST[GRL + GeoTIFF Write]
        RESP[JSON + Artifact URLs]
    end

    subgraph monitor [Observability]
        HEALTH[/health]
        LOG[Structured Logs]
        MLFLOG[MLflow Inference Log]
    end

    GIT --> LINT --> TEST
    TEST --> BUILD --> PUSH
    PUSH --> COMPOSE

    COMPOSE --> API
    COMPOSE --> DASH
    COMPOSE --> MLFS

    UP --> API
    API --> VAL --> PRE --> MOD --> POST --> RESP
    DASH --> API

    API --> HEALTH
    API --> LOG
    POST --> MLFLOG
```

---

## 8. README Outline

The root `README.md` should follow this structure (content to be written in Phase 7; outline locked here):

```markdown
# CloudForge

## Tagline
Generative AI Cloud Removal & Reconstruction for LISS-IV Satellite Imagery

## Badges
CI status | Python 3.10+ | License | Phase status

## Overview (3 sentences)
- Problem: monsoon cloud gaps in LISS-IV block ISRO downstream products
- Solution: CloudForge-SARBridge — SAR-guided cross-attention + 4-step diffusion bridge
- Outcome: cloud-free 3-band GeoTIFF + confidence + reliability report

## Key Features
- Multi-modal: LISS-IV + Sentinel-1 (+ optional DEM)
- Spectral-first: SAM-optimized, NDVI-safe reconstruction
- GRL: confidence, risk, attention explainability
- MLOps: DVC + MLflow + Docker + CI

## Architecture Diagram
[Link to docs/05_system_architecture.md §7.2]

## Quickstart
### Prerequisites
### Install (pip install -e ".[dev]")
### Run tests
### Demo inference (Tier A, bundled tiles)
### Full pipeline (Tier B, GPU)

## Project Structure
[Condensed tree — link to §1.2]

## Configuration
- Four YAML files + env vars
- Tier A/B/C table
- Link to configs/

## Training (Summary)
- Progressive stages S1–S5
- SEN12MS-CR pretrain → LISS-IV finetune
- Primary metric: val_sam

## Evaluation
- Metric suite
- Ablation B1–B5
- Sample report screenshot

## Deployment
- docker-compose services
- API endpoints table
- Streamlit demo walkthrough

## Documentation Index
- Phase 1 research
- Phase 2 system architecture (this doc)
- Dataset / transfer learning docs

## Team & Acknowledgments
ISRO / NRSC data citation | SEN12MS-CR | DiffCR/DB-CR lineage

## License

## Citation (BibTeX placeholder)
```

---

## 9. Config Design Specification

### 9.1 File Format Rules

- **Format:** YAML 1.2, UTF-8, 2-space indent
- **No secrets in repo:** API keys via env only
- **Comments:** Allowed; document non-obvious keys inline
- **Version field:** Each config includes `schema_version: "1.0"`

### 9.2 Required Top-Level Keys

#### `data_config.yaml`

```yaml
schema_version: "1.0"
paths: { data_root, raw_*, processed_* }
crs: { target, fallback }
tiling: { patch_size, overlap, min_valid_fraction }
bands: { liss4, sentinel2_proxy, sentinel1 }
preprocessing: { liss4, sentinel1, sentinel2, dem }
coregistration: { max_rmse_pixels, reference }
cloud_mask: { heuristic_threshold, morph_* }
synthetic_cloud: { enabled, tau_range }
splits: { train, val, test, seed }
dvc: { remote }
```

#### `model_config.yaml`

```yaml
schema_version: "1.0"
tier: B
architecture: { name, base_channels, encoder_stages, ... }
input_stem: { in_channels, projection_channels }
cross_attention: { enabled, num_heads, dim, apply_at_decoder_stages }
diffusion_bridge: { enabled, steps, schedule, condition_on }
discriminator: { enabled, type }
reliability: { mc_dropout_samples, uncertainty_head, ... }
baselines: { unet, cgan, transformer, diffusion }
```

#### `train_config.yaml`

```yaml
schema_version: "1.0"
experiment: { name, seed, baseline, mlflow_* }
hardware: { device, amp, num_workers }
optimization: { batch_size, lr, scheduler, early_stopping_* }
progressive_stages: { s1..s6 }
loss_weights: { l1, sam, ssim, ... }
masking: { cloud_weight, clear_weight }
checkpoint: { dir, save_top_k, monitor, mode }
logging: { log_every_n_steps, val_check_interval }
```

#### `infer_config.yaml`

```yaml
schema_version: "1.0"
model: { checkpoint, tier, architecture }
inference: { quick_mode, ddim_steps, batch_size, device, amp }
uncertainty: { method, num_samples }
reliability: { generate_*, report_format, risk_thresholds }
output: { write_geotiff, preserve_crs, output_dir }
api: { host, port, max_upload_mb }
demo: { preloaded_tiles, target_latency_seconds }
```

#### `eval_config.yaml` (new)

```yaml
schema_version: "1.0"
metrics: [sam, psnr, ssim, mae, ndvi_rmse, lpips]
regions: [cloud_only, full_scene]
ablations: [unet, cgan, transformer, diffusion, cloudforge_net]
report: { format, max_samples, failure_case_count }
reference_checkpoint: models/checkpoints/best.pt
```

### 9.3 Environment Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `CLOUDFORGE_DATA_ROOT` | `data` | Root data path |
| `CLOUDFORGE_MODEL_TIER` | `B` | Tier preset selector |
| `CLOUDFORGE_MLFLOW_URI` | `http://localhost:5000` | Tracking server |
| `CLOUDFORGE_MLFLOW_EXPERIMENT` | `cloudforge` | Experiment name |
| `CLOUDFORGE_CONFIG_PROFILE` | — | Load `configs/env/{profile}.yaml` |
| `CLOUDFORGE_DVC_REMOTE` | `localstore` | DVC remote name |
| `CUDA_VISIBLE_DEVICES` | `0` | GPU selection |

### 9.4 Config Change Protocol

1. Bump `schema_version` on breaking changes
2. Update `tests/test_config.py` validation fixtures
3. Log diff in MLflow params on next train run
4. Document in `docs/05_system_architecture.md` changelog section

---

## 10. DVC Strategy

### 10.1 Objectives

- Reproduce **preprocess → train → evaluate** from a git commit + DVC lockfile
- Keep large binaries out of Git
- Support team members with **partial pulls** (demo subset vs. full corpus)

### 10.2 Remote Layout

| Remote name | Backend | Use case |
|-------------|---------|----------|
| `localstore` | `../cloudforge-dvc-store` | Default hackathon (local NAS) |
| `s3` | AWS S3 / MinIO | Team shared (Phase 6) |
| `gdrive` | Google Drive | Student free tier fallback |

Configure in `.dvc/config` (not committed with secrets):

```ini
['remote "localstore"']
    url = ../cloudforge-dvc-store

['remote "s3"']
    url = s3://cloudforge-artifacts/dvc
```

### 10.3 Pipeline DAG (`data/dvc.yaml`)

```yaml
stages:
  preprocess:
    cmd: python scripts/preprocess_data.py --config configs/data_config.yaml
    deps:
      - scripts/preprocess_data.py
      - configs/data_config.yaml
      - src/data/
    params:
      - configs/data_config.yaml:
          - tiling.patch_size
          - splits.seed
    outs:
      - data/processed/tiles/
      - data/processed/metadata/
      - data/processed/splits/

  download_pretrain:
    cmd: python scripts/download_sen12mscr.py --max-patches 20000
    outs:
      - data/raw/sen12mscr/

  train:
    cmd: python scripts/train.py --config configs/train_config.yaml
    deps:
      - scripts/train.py
      - configs/train_config.yaml
      - configs/model_config.yaml
      - src/
      - data/processed/tiles/
    params:
      - configs/train_config.yaml:
          - experiment.seed
          - progressive_stages
          - loss_weights.sam
    outs:
      - models/checkpoints/

  evaluate:
    cmd: python scripts/evaluate.py --config configs/eval_config.yaml
    deps:
      - scripts/evaluate.py
      - configs/eval_config.yaml
      - models/checkpoints/best.pt
      - src/evaluation/
      - data/processed/tiles/
    outs:
      - reports/eval/
    metrics:
      - reports/eval/metrics.json:
          - cloud_sam
          - cloud_psnr
          - cloud_ssim
```

### 10.4 `.dvcignore` Patterns

```
# Exclude caches and ephemeral
__pycache__
*.pyc
.pytest_cache
mlruns/
.venv/

# Exclude raw if re-downloadable (optional policy)
# data/raw/sentinel2/

# Never track
*.log
.env
```

### 10.5 Data Versioning Conventions

| Tag | Meaning |
|-----|---------|
| `data-v1.0-sen12-20k` | 20k SEN12MS-CR patches preprocessed |
| `data-v1.0-liss4-500` | 500 LISS-IV tiles |
| `model-v1.0-s4` | Post S4 SEN12MS-CR checkpoint |
| `model-v1.0-liss4` | Post S5 LISS-IV finetune |

**Rule:** Tag DVC pipeline + Git tag together for submission snapshots.

### 10.6 Reproducibility Workflow

```bash
git checkout <commit>
dvc pull                          # fetch data + models for commit
dvc repro evaluate                # rerun only stale stages
dvc metrics show                  # compare metric JSON across commits
dvc exp show                      # optional experiment table
```

### 10.7 Demo Data Policy

- **`data/processed/demo/`** — ≤ 50 MB, committed to Git (not DVC) for offline judges
- Includes 2–3 Indian AOI tiles + expected outputs + `metrics.json`

---

## 11. MLflow Strategy

### 11.1 Objectives

- Track all training runs with **params, metrics, artifacts, lineage**
- Compare progressive stages S1–S5 on one experiment
- Register **production candidate** model for API deployment

### 11.2 Tracking Server

| Setting | Value |
|---------|-------|
| Default URI | `http://localhost:5000` |
| Backend store | `./mlruns` (local) or PostgreSQL (team) |
| Artifact store | `./mlartifacts` or S3 sync with DVC remote |

Docker service in `docker-compose.yml`:

```yaml
mlflow:
  image: ghcr.io/mlflow/mlflow:v2.14.0
  ports: ["5000:5000"]
  volumes:
    - ./mlruns:/mlruns
  command: mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri /mlruns
```

### 11.3 Experiment Organization

| Experiment | Purpose |
|------------|---------|
| `cloudforge/pretrain-sen12mscr` | Stages S1–S4 |
| `cloudforge/finetune-liss4` | Stage S5 |
| `cloudforge/baselines` | B1–B4 runs |
| `cloudforge/ablations` | Component removal studies |
| `cloudforge/inference` | Production inference logs |

**Nested runs:** Parent = stage (S1..S5); child = individual epoch checkpoints (optional).

### 11.4 Logged Parameters (Minimum)

```
tier, architecture, patch_size, batch_size, lr, seed
stage_id, frozen_modules, trainable_modules
loss_weights.*, ddim_steps, cross_attention.enabled
data_version (DVC hash), git_commit
```

### 11.5 Logged Metrics

| Frequency | Metrics |
|-----------|---------|
| Every step | `train_loss`, `train_sam` |
| Every epoch | `val_sam`, `val_psnr`, `val_ssim`, `val_ndvi_rmse`, `lr` |
| Stage end | `test_sam`, `latency_ms`, `vram_mb` |
| GRL | `confidence_calibration_error` |

**Primary compare metric:** `val_sam` (sort ascending).

### 11.6 Artifacts

| Artifact | When |
|----------|------|
| `config_bundle/` | All YAML configs copied at run start |
| `checkpoints/best.pt` | On improvement |
| `sample_predictions/` | 8-tile PNG grid every 5 epochs |
| `attention_maps/` | Stage S2+ |
| `eval_report.html` | Linked post-eval |

### 11.7 Model Registry

| Stage | Registry action |
|-------|-----------------|
| S4 complete | Register `cloudforge-sen12mscr-bridge` → Staging |
| S5 complete | Register `cloudforge-liss4-v1` → Staging |
| Eval gate pass | Promote to **Production** |
| API deploy | Load Production by name + version |

**Signature inputs:** `optical_cloudy`, `sar_vvvh`, `cloud_mask`, `(optional) dem`

**Signature outputs:** `cloudfree`, `confidence`

### 11.8 MLflow ↔ DVC Integration

- Store `dvc.lock` hash in MLflow param `dvc_lock_hash`
- Store checkpoint path as DVC output; MLflow artifact path = symlink or copy
- On `dvc repro train`, auto-log via `MLflowCallback`

---

## 12. CI/CD Strategy

### 12.1 Pipeline Overview

| Workflow | Trigger | Purpose |
|----------|---------|---------|
| `ci.yml` | PR, push to `main`/`develop` | Lint + unit tests |
| `train-smoke.yml` | Push to `main` | 1-epoch CPU synthetic train |
| `release.yml` | Tag `v*` | Docker build + push |
| `dvc-metrics.yml` | Manual / weekly | Pull DVC metrics, comment on PR |

### 12.2 `ci.yml` (Mandatory)

```yaml
jobs:
  lint-and-test:
    runs-on: ubuntu-latest
    steps:
      - checkout
      - setup-python: "3.10"
      - pip install -e ".[dev]"
      - ruff check src api tests scripts
      - black --check src api tests scripts
      - isort --check-only src api tests scripts
      - pytest tests/ -v --tb=short
      - pytest tests/test_config.py   # schema validation
```

**No GPU in CI** — all model tests use `tier: A` synthetic tensors.

### 12.3 `train-smoke.yml`

- Runs on `main` after merge
- Executes S1 for **1 epoch**, 4 synthetic batches, CPU only
- Validates: checkpoint written, MLflow log created (artifact upload optional)
- Timeout: 15 minutes

### 12.4 `release.yml`

- Trigger: `v1.0.0` tag
- Build `cloudforge:gpu` Docker image
- Push to `ghcr.io/{org}/cloudforge:{tag}`
- Attach SBOM + model card markdown to GitHub Release

### 12.5 Pre-commit Hooks (Local CI)

```yaml
repos:
  - ruff
  - black
  - isort
  - trailing-whitespace
  - end-of-file-fixer
  - check-yaml
  - check-added-large-files: max 5MB
```

### 12.6 Branch Strategy

| Branch | Purpose |
|--------|---------|
| `main` | Stable, demo-ready |
| `develop` | Integration |
| `feature/*` | Phase work |
| `exp/*` | Ephemeral ML experiments (no merge without eval) |

### 12.7 Deployment CD (Hackathon Scope)

**Manual deploy** for demo:

```bash
git pull && dvc pull
docker-compose pull && docker-compose up -d
curl localhost:8000/health
```

**Future (Phase 7+):** GitHub Actions → SSH deploy to demo VM on tag.

### 12.8 Quality Gates

| Gate | Threshold |
|------|-----------|
| Unit tests | 100% pass |
| `test_models` shape contract | All tiers A/B forward pass |
| Config schema | All YAMLs validate |
| Eval gate (manual) | `cloud_sam` < 12° on LISS-IV test (target) |
| Latency | < 500 ms/tile Tier B standard mode |

---

## 13. Cross-Cutting Concerns

### 13.1 Logging

- Logger name: `cloudforge.{module}`
- Structured JSON logs in API; human-readable in training
- Log fields: `tile_id`, `stage`, `gpu_mem`, `sam`, `crs`

### 13.2 Error Taxonomy

| Exception | When |
|-----------|------|
| `CloudForgeConfigError` | Invalid YAML / schema |
| `CloudForgeDataError` | Missing bands, corrupt tile |
| `CloudForgeGeoError` | CRS mismatch, coreg failure |
| `CloudForgeModelError` | Checkpoint incompatibility |

### 13.3 Reproducibility Checklist

- [ ] Git commit hash logged
- [ ] DVC lock committed
- [ ] All configs in MLflow artifacts
- [ ] Seed fixed in `train_config.experiment.seed`
- [ ] `torch.backends.cudnn.deterministic` flag documented (optional)

### 13.4 Naming Alignment

| Context | Name |
|---------|------|
| Research / Phase 1 | **CloudForge-SARBridge** |
| Code / configs | `cloudforge_net` |
| Product | **CloudForge** |
| Tier C north star | CloudFormer-Diffusion (out of scope) |

---

## 14. Phase Gate Checklist

### Phase 2 → Phase 3 (Data Engineering)

- [x] System architecture document approved (`docs/05_system_architecture.md`)
- [ ] `eval_config.yaml` schema added to `configs/`
- [ ] DVC `params.yaml` and metrics block defined
- [ ] MLflow experiment names agreed by team
- [ ] Demo tile policy documented
- [ ] Bhoonidhi / SEN12MS-CR download plan assigned

### Phase 3 → Phase 4 (Models)

- [ ] `dvc repro preprocess` succeeds on ≥ 100 tiles
- [ ] Batch schema contract tests pass
- [ ] Co-registration QA report < 1 px RMSE

### Phase 4 → Phase 5 (Evaluation)

- [ ] `dvc repro train` produces `best.pt`
- [ ] `val_sam` < 10° on SEN12MS-CR val (transfer benchmark)

### Phase 5 → Phase 6 (Deployment)

- [ ] Ablation table B1–B5 complete
- [ ] LISS-IV test eval documented with limitations
- [ ] GRL calibration plot reviewed

---

## Document Changelog

| Version | Date | Author | Changes |
|---------|------|--------|---------|
| 1.0 | 2026-06-20 | CloudForge Team | Initial Phase 2 system architecture |

---

*This document is design-only. Implementation begins in Phase 3 (`src/data/`) upon gate approval.*
