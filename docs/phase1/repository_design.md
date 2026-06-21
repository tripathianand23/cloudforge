# CloudForge Repository Structure — Design Document

**Phase:** 2 preview (design only — no code scaffolded in Phase 1)  
**Principles:** Config-driven, typed, testable, MLOps-ready

---

## 1. Directory Layout

Matches master prompt Section 6 with Phase 1 additions marked `[P1]`:

```
cloudforge/
├── configs/                          # YAML + dataclass validation
│   ├── data_config.yaml              # Paths, CRS, tile size, band maps
│   ├── model_config.yaml             # Architecture variant (tier A/B/C)
│   ├── train_config.yaml             # Loss weights, epochs, AMP
│   └── infer_config.yaml             # DDIM steps, MC Dropout T
│
├── data/                             # DVC-tracked (raw/processed gitignored)
│   ├── raw/                          # .gitignore
│   ├── processed/                    # .gitignore
│   └── dvc.yaml                      # preprocess → train → evaluate stages
│
├── src/
│   ├── data/                         # Phase 3
│   │   ├── __init__.py
│   │   ├── liss4_loader.py           # TOA reflectance, tiling, CRS
│   │   ├── sentinel1_loader.py       # σ°, speckle filter, terrain corr
│   │   ├── sentinel2_loader.py       # Cloud prob, band resample
│   │   ├── dem_loader.py             # Slope/aspect
│   │   ├── coregistration.py         # S1/S2/DEM → LISS-IV grid
│   │   ├── tiling.py                 # 256² overlap, georef metadata
│   │   ├── cloud_mask.py             # Heuristic + CNN hybrid
│   │   ├── synthetic_cloud.py        # [P1] Fallback cloud injection
│   │   └── dataset.py                # PyTorch Dataset
│   │
│   ├── models/                       # Phase 4
│   │   ├── __init__.py
│   │   ├── unet_backbone.py
│   │   ├── cross_attention_fusion.py
│   │   ├── diffusion_refiner.py
│   │   ├── discriminator.py
│   │   ├── baselines.py              # [P1] B1–B4 factory
│   │   ├── reliability_heads.py      # [P1] Confidence + LC risk
│   │   └── cloudforge_net.py         # Main model
│   │
│   ├── losses/                       # Phase 4
│   │   ├── reconstruction.py
│   │   ├── perceptual.py
│   │   ├── spectral.py               # SAM loss
│   │   ├── ssim_loss.py
│   │   ├── adversarial.py
│   │   ├── temporal_consistency.py
│   │   └── uncertainty_reg.py        # [P1]
│   │
│   ├── training/                     # Phase 4
│   │   ├── trainer.py
│   │   └── callbacks.py
│   │
│   ├── evaluation/                   # Phase 5
│   │   ├── metrics.py                # PSNR, SSIM, SAM, LPIPS, SCC, CRA
│   │   ├── reliability_report.py     # [P1] GRL report generator
│   │   └── report_generator.py
│   │
│   └── utils/
│       ├── geo_utils.py              # CRS, transforms, exceptions
│       ├── viz_utils.py              # Attention/confidence overlays
│       └── logging_utils.py
│
├── api/                              # Phase 6
│   ├── main.py
│   ├── routers/{health,inference}.py
│   ├── services/inference_service.py
│   └── schemas.py
│
├── dashboard/                        # Phase 6
│   └── app.py
│
├── scripts/
│   ├── preprocess_data.py
│   ├── train.py
│   ├── evaluate.py
│   ├── run_inference.py
│   └── generate_reliability_report.py  # [P1]
│
├── notebooks/
│   └── exploratory_analysis.ipynb
│
├── tests/
│   ├── test_data.py
│   ├── test_models.py
│   ├── test_losses.py
│   └── test_reliability.py           # [P1]
│
├── docs/
│   ├── phase1/                       # ✅ This phase
│   ├── 01_problem_background.md      # Phase 7
│   ├── 02_literature_review.md
│   └── ...
│
├── .github/workflows/ci.yml          # Phase 6
├── Dockerfile
├── docker-compose.yml
├── .dvcignore
├── .gitignore
├── .pre-commit-config.yaml
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## 2. Configuration System Design

### 2.1 Approach

**Plain YAML + Pydantic/dataclass validation** (not Hydra initially — simpler for hackathon team).

```python
# src/utils/config.py (Phase 2)
@dataclass
class TrainConfig:
    loss_weights: LossWeightConfig
    epochs: int
    batch_size: int
    amp: bool
    baseline: Literal["unet", "cgan", "transformer", "diffusion", "cloudforge"]
```

### 2.2 Config hierarchy

```
data_config.yaml    → paths, CRS (EPSG:4326 → UTM auto), tile_size=256
model_config.yaml   → tier: B, ddim_steps: 4, mc_dropout_t: 10
train_config.yaml   → λ_SAM=0.8, λ_SSIM=0.5, progressive_stages
infer_config.yaml   → quick_mode: false, output_geotiff: true
```

### 2.3 Environment overrides

```
CLOUDFORGE_DATA_ROOT=/data
CLOUDFORGE_MODEL_TIER=B
CLOUDFORGE_MLFLOW_URI=http://localhost:5000
```

---

## 3. Data Flow Design

```
Bhoonidhi/Copernicus Raw
    ↓ [liss4_loader, sentinel1_loader, sentinel2_loader, dem_loader]
Radiometric + terrain correction
    ↓ [coregistration.py]
Common LISS-IV grid (preserve transform + CRS per tile)
    ↓ [cloud_mask.py + synthetic_cloud.py]
Cloud mask M + paired (cloudy, clear) for training
    ↓ [tiling.py]
256×256 patches with 32px overlap + metadata JSON sidecar
    ↓ [dataset.py]
PyTorch batches {I_cloudy, M, S, I_ref, D, I_clean}
    ↓ [cloudforge_net.py]
{Î_clean, C, R, attention_maps}
    ↓ [reliability_report.py]
PDF/HTML analyst report
```

**Metadata sidecar (per tile):**
```json
{
  "crs": "EPSG:32643",
  "transform": [5.8, 0, 500000, 0, -5.8, 2000000],
  "acquisition_date": "2024-03-15",
  "ref_date": "2024-02-20",
  "delta_days": 23,
  "cloud_fraction": 0.34
}
```

---

## 4. Training Pipeline Design

```
Stage S1: Pretrain backbone (U-Net) — SEN12MS-CR
Stage S2: Enable cross-attention modules
Stage S3: Train diffusion refiner (encoder frozen)
Stage S4: Joint fine-tune (lr × 0.1)
Stage S5: LISS-IV domain fine-tune
Stage S6 (optional): Adversarial fine-tune (λ_adv=0.05)
```

**Checkpoint policy:**
- Save best on val SAM (not PSNR)
- MLflow log: params, metrics, artifact paths
- DVC push model `.pt` to remote storage

---

## 5. Evaluation Pipeline Design

```
evaluate.py --checkpoint best.pt --split test
    → metrics.json (per-tile + aggregate)
    → report.html (side-by-side grids)
    → ablation_table.csv
    → reliability_summary.json
```

---

## 6. Deployment Pipeline Design

```yaml
# docker-compose.yml services
services:
  api:       FastAPI :8000
  dashboard: Streamlit :8501
  mlflow:    MLflow :5000
```

**API contract:**
- `POST /v1/infer` — multipart GeoTIFF → JSON metrics + GeoTIFF outputs
- `GET /health` — model loaded, GPU available
- `POST /v1/batch` — async job queue (background task)

---

## 7. Code Quality Standards (Phase 2+)

| Rule | Enforcement |
|------|-------------|
| Type hints | mypy (optional strict) |
| Docstrings | Google style on public API |
| Formatting | black + isort |
| Linting | ruff |
| Pre-commit | `.pre-commit-config.yaml` |
| Custom exceptions | `CloudForgeGeoError`, `CloudForgeDataError` |
| Logging | `logging.getLogger("cloudforge")` — no print |

---

## 8. DVC Pipeline Stages

```yaml
# data/dvc.yaml
stages:
  preprocess:
    cmd: python scripts/preprocess_data.py
    deps: [scripts/preprocess_data.py, configs/data_config.yaml]
    outs: [data/processed/tiles/]
  train:
    cmd: python scripts/train.py
    deps: [src/, configs/]
    outs: [models/checkpoints/]
  evaluate:
    cmd: python scripts/evaluate.py
    deps: [models/checkpoints/best.pt]
    outs: [reports/eval/]
```

---

## 9. Phase 2 Deliverables Checklist

- [ ] Initialize full directory scaffold (empty modules with docstrings)
- [ ] Write all 4 YAML configs with Tier B defaults
- [ ] `pyproject.toml` + `requirements.txt`
- [ ] `.gitignore`, `.dvcignore`, pre-commit
- [ ] README with quickstart
- [ ] Copy Phase 1 docs to `docs/phase1/`

---

*Design only — implementation begins Phase 2 upon user confirmation.*
