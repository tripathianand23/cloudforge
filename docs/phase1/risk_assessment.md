# CloudForge Risk Assessment Report

**Version:** 1.0  
**Review cadence:** Re-evaluate at each phase gate

---

## Risk Register

| ID | Category | Risk | Likelihood | Impact | Score | Mitigation | Owner | Gate |
|----|----------|------|------------|--------|-------|------------|-------|------|
| R01 | Data | Insufficient paired LISS-IV cloudy/cloud-free imagery | **High** | **Critical** | 🔴 | SEN12MS-CR pretrain + synthetic cloud injection + temporal pseudo-GT | Data lead | Phase 3 |
| R02 | Data | LISS-IV/S1/S2 co-registration errors > 1 pixel at 5.8 m | Medium | High | 🟠 | RMSE threshold on GCPs; sub-pixel refinement; QA overlays | Geo lead | Phase 3 |
| R03 | Scientific | Model optimizes aesthetics over SAM/NDVI | Medium | **Critical** | 🔴 | SAM-weighted loss; spectral head; ablation without perceptual term | Model lead | Phase 4 |
| R04 | Scientific | Temporal reference introduces change aliasing | Medium | High | 🟠 | Change-confidence map; penalize only low-change regions | Model lead | Phase 4 |
| R05 | Compute | Full diffusion training exceeds GPU budget | **High** | High | 🔴 | Hybrid 4-step DDIM only; Tier B config | MLOps | Phase 1 ✅ |
| R06 | Compute | OOM at 256×256 with multi-modal inputs | Medium | Medium | 🟡 | Gradient checkpointing; batch 4; AMP mixed precision | MLOps | Phase 4 |
| R07 | Engineering | CloudFormer-Diffusion scope creep | Medium | High | 🟠 | Freeze Tier C roadmap; implement CloudForge-Net only | All | Phase 1 ✅ |
| R08 | Evaluation | No ground truth for real LISS-IV test scenes | **High** | High | 🔴 | Synthetic val set + hold-out SEN12MS + expert visual QA | Eval lead | Phase 5 |
| R09 | Operational | Uncertainty maps poorly calibrated | Medium | Medium | 🟡 | MC Dropout + reliability calibration on val set | Model lead | Phase 5 |
| R10 | Legal/Data | Bhoonidhi terms restrict redistribution | Low | Medium | 🟡 | Process locally; DVC remote private; no public LISS-IV upload | Data lead | Phase 3 |
| R11 | Demo | Inference > 2 min breaks demo narrative | Medium | High | 🟠 | 4-step DDIM; model warm-load at API startup; 256² tiles | Backend | Phase 6 |
| R12 | Team | 4-week timeline with 4-person team | Medium | High | 🟠 | Strict phase gates; baseline U-Net by Week 1 end | PM | Ongoing |

---

## Top 5 Risks (Detailed)

### R01 — No Large LISS-IV Paired Dataset

**Description:** Unlike SEN12MS-CR, there is no public thousand-scene LISS-IV dataset with registered cloudy inputs and cloud-free references.

**Impact:** Model may fail to generalize to real LISS-IV radiometry; judges question domain validity.

**Mitigation plan:**
1. Pretrain all baselines on SEN12MS-CR (established benchmark).
2. Map S2 bands → LISS-IV G/R/NIR wavelength proxies.
3. Synthetic cloud generation with validated SAM statistics.
4. Fine-tune on maximum available Bhoonidhi scenes.
5. Report **domain gap metrics** (S2-pretrain vs. LISS-IV-finetune delta) transparently.

**Residual risk:** Medium — acceptable for hackathon with honest reporting.

---

### R03 — Spectral Corruption from Perceptual/Adversarial Loss

**Description:** LPIPS and GAN losses improve visual scores while increasing SAM on vegetation and water.

**Impact:** Fails ISRO scientist review; agriculture/forest use cases invalid.

**Mitigation:**
- Primary optimization target = SAM + NDVI/NIR consistency.
- Perceptual weight ≤ 0.1; adversarial only in final fine-tune epoch block.
- Ablation row: "without SAM loss" must show degraded vegetation signatures.

---

### R05 — Compute Overrun

**Description:** Full CloudFormer-Diffusion + 1000-step diffusion is 10–21 GPU-days.

**Mitigation (implemented in architecture decision):**
- CloudForge-Net hybrid with 4-step DDIM.
- Progressive training: U-Net → +cross-attention → +diffusion refiner.
- Early stopping on val SAM, not val LPIPS.

---

### R08 — Evaluation Without Ground Truth

**Description:** Real cloudy LISS-IV scenes lack cloud-free reference at same date.

**Mitigation:**
- **Primary quantitative eval** on SEN12MS-CR test split (fair baseline comparison).
- **LISS-IV eval** on synthetically clouded clear scenes (known GT).
- **Qualitative eval** on real scenes with spectral index plausibility checks.
- CRA metric only where GT exists (document explicitly).

---

### R11 — Demo Latency

**Mitigation:**
- API loads model once (lifespan hook).
- DDIM 4 steps ≈ 200–500 ms GPU.
- Streamlit pre-caches demo tile.
- "Quick mode" (U-Net only, ~50 ms) vs. "Quality mode" (full pipeline).

---

## Assumptions

| ID | Assumption | If false |
|----|------------|----------|
| A1 | ≥1 GPU with 16 GB VRAM available | Fall back to Tier A CPU demo with pretrained tiny model |
| A2 | Team can download SEN12MS-CR (~120 GB) | Use SEN12MS-CR subset (25 ROIs) |
| A3 | Python 3.10+, PyTorch 2.x, CUDA 11.8+ | Adjust Dockerfile base image |
| A4 | 4-week calendar | Cut Tier C, reduce ablation count |
| A5 | Judges value reliability layer | Emphasize in demo narrative (Phase 7) |

---

## Go / No-Go Gates

| Gate | Criteria | Status |
|------|----------|--------|
| G0 → Phase 2 | TDD + architecture approved | ✅ |
| G1 → Phase 3 | Repo scaffold + configs compile | Pending |
| G2 → Phase 4 | Data pipeline produces valid 256² tiles with CRS | Pending |
| G3 → Phase 5 | U-Net baseline SAM < 15° on SEN12MS-CR val | Pending |
| G4 → Phase 6 | Full pipeline inference < 2 min/tile | Pending |
| G5 → Demo | Reliability report generates with all 4 outputs | Pending |

---

## Recommended Improvements (Pre-Implementation)

1. **Secure Bhoonidhi credentials early** — download queue can take hours.
2. **Pre-download SEN12MS-CR subset** before Week 1 ends.
3. **Define 3 demo tiles now** (agriculture, urban, water/coast) for consistent judging narrative.
4. **Calibrate synthetic cloud generator** against 10 real cloudy LISS-IV patches manually.
5. **Set SAM as early-stopping metric**, not PSNR.

---

*End of Risk Assessment v1.0*
