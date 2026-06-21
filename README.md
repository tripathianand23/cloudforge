# CloudForge

**Generative AI Cloud Removal & Reconstruction for LISS-IV Satellite Imagery**

> Spectral fidelity · Spatial fidelity · Temporal consistency · Geospatial correctness · Operational readiness

---

## Status

| Phase | Status | Description |
|-------|--------|-------------|
| Phase 1 | ✅ Complete | Research & architecture review |
| **Phase 2** | ✅ Complete | Repository scaffold, configs, MLOps boilerplate |
| Phase 3 | Pending | Data engineering (loaders, coreg, cloud mask) |
| Phase 4 | Pending | Model development & training |
| Phase 5 | Pending | Evaluation & ablations |
| Phase 6 | Pending | FastAPI, Streamlit, Docker deployment |
| Phase 7 | Pending | Documentation & presentation |

---

## Quickstart

```bash
# Clone and install
cd ~/Projects/cloudforge
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run tests (validates scaffold)
pytest tests/ -v

# Pre-commit hooks
pre-commit install

# Start API (scaffold — inference Phase 6)
uvicorn api.main:app --reload --port 8000

# Start dashboard (scaffold)
streamlit run dashboard/app.py
```

### Docker (Phase 6)

```bash
docker-compose up --build
# API: http://localhost:8000/docs
# Dashboard: http://localhost:8501
# MLflow: http://localhost:5000
```

---

## Project Structure

```
cloudforge/
├── configs/          # YAML configs (data, model, train, infer)
├── src/
│   ├── data/         # Loaders, coregistration, cloud mask (Phase 3)
│   ├── models/       # CloudForge-Net + baselines (Phase 4)
│   ├── losses/       # SAM, SSIM, temporal, UQ losses
│   ├── training/     # Trainer + callbacks
│   ├── evaluation/   # Metrics + GRL reports
│   └── utils/        # Config, geo, logging
├── api/              # FastAPI backend
├── dashboard/        # Streamlit demo
├── scripts/          # preprocess, train, evaluate, infer
├── tests/
└── docs/
    ├── phase1/       # TDD, risk, architecture decisions
    └── phase2/       # Repository design
```

---

## Architecture (Tier B)

**CloudForge-Net:** U-Net backbone + SAR/temporal cross-attention + 4-step DDIM refiner + Geospatial Reliability Layer

**Primary metric:** SAM (Spectral Angle Mapper) — not PSNR alone

**Configs:** All hyperparameters in `configs/` — no hardcoded paths

---

## Documentation

- **[Phase 2 — System Architecture](docs/05_system_architecture.md)** ← primary design doc
- [Phase 1 — Research & Architecture](docs/phase1/README.md)
- [Phase 2 — Repository Design (index)](docs/phase2/README.md)
- [Technical Design Document](docs/phase1/TDD.md)
- [Recommended Architecture](docs/phase1/recommended_architecture.md)
- [Geospatial Reliability Layer](docs/phase1/geospatial_reliability_layer.md)

---

## Next Step

Say **"Continue to Phase 3"** to implement geospatial data loaders, co-registration, tiling, and cloud masking in `src/data/`.

---

*CloudForge — Built for ISRO-scale vision, hackathon-feasible execution.*
