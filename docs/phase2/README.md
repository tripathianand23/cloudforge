# Phase 2 — Repository & Project Design

**Status:** Complete  
**Date:** 2026-06-20

---

## Primary Deliverable

**[System Architecture (Phase 2) — `docs/05_system_architecture.md`](../05_system_architecture.md)**

Authoritative design for repository structure, configuration, data/training/evaluation/deployment pipelines, DVC, MLflow, CI/CD, and Mermaid pipeline diagrams. **Design only — no implementation code.**

---

## Phase 2 Objective

Transform Phase 1 architecture decisions into a **production-grade project design**: directory structure, YAML-driven configuration, pipeline architecture, MLOps strategy, and phase gates — documented in `docs/05_system_architecture.md`.

---

## Assumptions

| Assumption | Impact |
|------------|--------|
| Python 3.10+ | pyproject.toml target |
| Tier B as default | Configs use 4-step DDIM, batch 8, SAM early-stop |
| Plain YAML + dataclasses | No Hydra (simpler for 4-person team) |
| Package layout: `src/` + `api/` | PYTHONPATH=project root |
| DVC local remote initially | Cloud remote configured in Phase 6 |

---

## Risks

| Risk | Mitigation in Phase 2 |
|------|----------------------|
| Scaffold drift from master prompt | Exact Section 6 structure + Phase 1 additions |
| Config hardcoding | All paths/hyperparams in YAML |
| Import path issues | pyproject.toml packages + pytest pythonpath |
| Over-implementation | TODO markers + NotImplementedError for Phase 3+ |

---

## Deliverables Checklist

- [x] **`docs/05_system_architecture.md`** — complete system design (this phase deliverable)
- [x] Repository structure specification (§1)
- [x] Configuration architecture (§2, §9)
- [x] Data / training / evaluation / deployment architecture (§3–§6)
- [x] Mermaid diagrams: Data, Model, Training, Evaluation, Deployment pipelines (§7)
- [x] README outline (§8)
- [x] DVC strategy (§10)
- [x] MLflow strategy (§11)
- [x] CI/CD strategy (§12)
- [x] Phase gate checklist (§14)
- [x] Supporting scaffold (configs, DVC stub, CI stub) — implementation in Phases 3–6

---

## Configuration System

Four YAML files drive all pipelines:

| File | Purpose |
|------|---------|
| `configs/data_config.yaml` | Paths, tiling, preprocessing, cloud mask, splits |
| `configs/model_config.yaml` | CloudForge-Net architecture, Tier B, baselines |
| `configs/train_config.yaml` | Loss weights (SAM=0.8), progressive stages, MLflow |
| `configs/infer_config.yaml` | DDIM steps, MC Dropout T=10, GRL outputs |

Load via:
```python
from src.utils.config import TrainConfig, ModelConfig, DataConfig, InferConfig
train_cfg = TrainConfig.from_yaml()
```

Environment overrides: `CLOUDFORGE_DATA_ROOT`, `CLOUDFORGE_MLFLOW_URI`, `CLOUDFORGE_MODEL_TIER`.

---

## Pipeline Designs

### Data Flow (Phase 3)

```
Raw → Loaders → Co-register → Cloud mask / synthetic → Tile 256² → Dataset
```

### Training Flow (Phase 4)

```
S1 U-Net pretrain → S2 +cross-attention → S3 +diffusion refiner → S4 joint → S5 LISS-IV → S6 optional GAN
Checkpoint: best val_sam
```

### Evaluation Flow (Phase 5)

```
Checkpoint → metrics (PSNR, SSIM, SAM, LPIPS, SCC, CRA) → HTML report → ablation CSV
```

### Deployment Flow (Phase 6)

```
docker-compose up → FastAPI :8000 → Streamlit :8501 → MLflow :5000
Upload GeoTIFF → infer → GeoTIFF + confidence + reliability report
```

---

## Test Coverage (Scaffold)

| Test file | Validates |
|-----------|-----------|
| `tests/test_data.py` | CRS validation, NDVI computation |
| `tests/test_models.py` | CloudForgeNet forward output shapes |
| `tests/test_losses.py` | SAM gradient flow, reconstruction, SSIM |
| `tests/test_reliability.py` | Reliability score range 0–100 |

Run: `pytest tests/ -v` (requires `pip install -e ".[dev]"` and torch).

---

## Recommended Improvements Before Phase 3

1. `pip install -e ".[dev]"` and run `pytest` to verify scaffold
2. `pre-commit install` for formatting hooks
3. Download SEN12MS-CR subset into `data/raw/`
4. Create Bhoonidhi account for LISS-IV samples
5. Initialize DVC: `dvc init && dvc repro` (after Phase 3 preprocess works)

---

## Phase 3 Gate

Proceed when:
- [ ] User confirms Phase 3 start
- [ ] At least one raw data source available locally
- [ ] `pytest tests/` passes

---

*Phase 2 complete. Next: Phase 3 — Data Engineering.*
