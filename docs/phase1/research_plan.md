# CloudForge Research Plan

**Version:** 1.0  
**Policy:** Literature-driven architecture selection before any model implementation.

---

## 1. Research Questions

| RQ | Question | Hypothesis | Validation |
|----|----------|------------|------------|
| RQ1 | Can SEN12MS-CR pretrained models transfer to 3-band 5.8 m LISS-IV? | Yes, with band subsetting + fine-tune ΔSAM < 3° | Domain adaptation ablation |
| RQ2 | Does SAR cross-attention outperform channel concatenation? | Yes, ΔSAM ≥ 1° on thick cloud | B1 vs. CloudForge-Net (no diffusion) |
| RQ3 | Does 4-step DDIM refinement improve SAM without hurting speed? | Yes, ΔSSIM ≥ 0.02, latency < 500 ms | Step count ablation |
| RQ4 | Do uncertainty maps correlate with reconstruction error? | Pearson r ≥ 0.6 on val set | Calibration plot |
| RQ5 | Does temporal reference reduce false change in reconstruction? | Yes, temporal loss ↓ drift metric | With/without I_ref ablation |

---

## 2. Literature Review Protocol (2023–2026)

### 2.1 Search domains
- "SAR optical cloud removal diffusion"
- "Sentinel-2 cloud removal deep learning"
- "remote sensing inpainting uncertainty"
- "multi-temporal cloud removal transformer"
- "spectral angle mapper deep learning loss"

### 2.2 Method families to survey (verify citations independently)

| Family | Key ideas to extract | CloudForge adoption |
|--------|---------------------|---------------------|
| Classical | Temporal compositing, MRF | Baseline comparison only |
| GAN fusion | GLF-CR, cGAN+SAR | Baseline B2 |
| Transformer | Swin-IR, Restormer-RS | Baseline B3 |
| Diffusion | DMDiff, DB-CR, SAR-DeCR, CM-CR | Refiner design |
| Uncertainty | UnCRtainTS | GRL confidence head |
| Consistency models | CM-CR distillation | Tier C speed upgrade |

### 2.3 Gap statement (for paper/hackathon)

> Existing SAR-optical cloud removal methods achieve strong results on Sentinel-2 (10 m, 13 bands) but do not address **sub-6 m three-band LISS-IV** imagery with **analyst-grade reliability outputs**. CloudForge fills this gap via domain-adapted hybrid diffusion and a Geospatial Reliability Layer.

---

## 3. Experimental Protocol

### 3.1 Datasets

| Split | Source | Count | Purpose |
|-------|--------|-------|---------|
| Train | SEN12MS-CR | 80% ROIs | Pretrain |
| Val | SEN12MS-CR | 10% ROIs | Model selection |
| Test-S2 | SEN12MS-CR | 10% ROIs | Quantitative benchmark |
| Train-L4 | Bhoonidhi + synthetic | 500–2000 | Domain fine-tune |
| Test-L4 | Synthetic on clear LISS-IV | 100–200 | LISS-IV-specific metrics |
| Demo | 3 curated tiles | 3 | Presentation |

### 3.2 Synthetic Cloud Generation

**Method:** Cloud optical depth model + spatial Perlin noise mask

```
I_cloudy = I_clear * transmittance(M) + L_path * (1 - transmittance(M))
transmittance = exp(-τ * α(λ))   # τ from Perlin mask, α band-dependent
```

**Validation:**
- Compare cloudy SAM distribution to 10 real LISS-IV cloudy patches
- Adjust τ range until KS-test p > 0.05 on SAM histograms

### 3.3 Fallback Strategy (Staged)

```
┌─────────────────────────────────────────────────────────────┐
│ Stage 1: SEN12MS-CR Pretrain (all baselines)                │
│   → Establishes SAR fusion capability on known benchmark    │
├─────────────────────────────────────────────────────────────┤
│ Stage 2: Band + Resolution Adaptation                       │
│   → S2 13-band → {B03,B04,B08} → resample to 5.8 m proxy   │
├─────────────────────────────────────────────────────────────┤
│ Stage 3: Synthetic Cloud on Clear Proxy Tiles               │
│   → Creates unlimited paired training data                    │
├─────────────────────────────────────────────────────────────┤
│ Stage 4: LISS-IV Fine-tune (real Bhoonidhi, low-cloud)     │
│   → Domain radiometry alignment                              │
├─────────────────────────────────────────────────────────────┤
│ Stage 5: Evaluation                                         │
│   → SEN12MS-CR test (cross-domain) + LISS-IV synthetic test │
└─────────────────────────────────────────────────────────────┘
```

**If Stage 4 data < 100 tiles:** Rely on Stage 2–3; report as limitation.

---

## 4. Ablation Study Plan

| Exp ID | Configuration | Expected ΔSAM | Expected ΔSSIM | Expected ΔCRA |
|--------|--------------|---------------|----------------|---------------|
| A1 | U-Net only | baseline | baseline | baseline |
| A2 | A1 + cross-attention | −1.0 to −2.0° | +0.01–0.03 | +3–5% |
| A3 | A2 + DDIM refiner (4-step) | −0.5–1.0° | +0.02–0.04 | +2–4% |
| A4 | A3 − SAR | +1.5–3.0° | −0.02–0.05 | −5–10% |
| A5 | A3 − temporal ref | +0.5–1.5° | −0.01 | −2–5% |
| A6 | A3 − DEM | +0.3–0.8° | ~0 | −1–3% |
| A7 | A3 − SAM loss | +2.0–4.0° | +0.01 (misleading) | −8–15% |
| A8 | A3 − temporal loss | +0.5–1.0° | ~0 | −2–4% |
| A9 | DDIM steps: 2/4/8/16 | tradeoff curve | tradeoff curve | 4 optimal |
| A10 | MC Dropout T=5 vs 10 vs 20 | ~0 | ~0 | calibration r |

---

## 5. Baseline Comparison Analysis Template

Report table (fill during Phase 5):

| Model | PSNR↑ | SSIM↑ | RMSE↓ | SAM↓ | LPIPS↓ | SCC↑ | CRA↑ | Latency |
|-------|-------|-------|-------|------|--------|------|------|---------|
| B1 U-Net | | | | | | | | |
| B2 cGAN | | | | | | | | |
| B3 Transformer | | | | | | | | |
| B4 Diffusion | | | | | | | | |
| **B5 CloudForge-Net** | | | | | | | | |

**Primary ranking metric:** SAM (cloud-masked pixels)  
**Secondary:** CRA, SSIM  
**Tertiary:** LPIPS (report but do not optimize)

---

## 6. Geospatial Reliability Layer — Method Selection

See [geospatial_reliability_layer.md](./geospatial_reliability_layer.md) for full analysis.

**Selected approach (Tier B):**
- **Confidence:** MC Dropout (T=10), variance → uncertainty → confidence = 1 − u_norm
- **Land-cover risk:** Post-hoc index comparison (NDVI, NDWI, NDBI) in reconstructed vs. observable clear regions
- **Reliability score:** Weighted composite (0–100)

**Rejected for Tier B:**
- Deep ensembles (3× training cost)
- Full Bayesian NN (implementation complexity)
- Conformal prediction (needs larger calibration set)

**Tier C upgrade:** Deep ensemble + conformal calibration intervals.

---

## 7. Publication Roadmap

| Asset | Phase | Format |
|-------|-------|--------|
| Methodology section | 7 | `docs/18_methodology.md` |
| Ablation tables | 5 | `docs/19_ablation_plan.md` |
| Architecture figure | 2 | Mermaid + exported PNG |
| Qualitative figure grid | 5 | Auto-generated report |
| Demo video script | 7 | `docs/20_presentation_strategy.md` |

---

## 8. Timeline Alignment (4 Weeks)

| Week | Research activity |
|------|-------------------|
| 1 | Data audit; SEN12MS-CR subset download; synthetic cloud validator |
| 2 | B1–B2 baselines; cross-attention ablation A2 |
| 3 | B3–B5; diffusion ablation A9; GRL calibration |
| 4 | Full comparison table; error analysis; demo tiles |

---

## 9. Pre-Implementation Checklist

- [x] SOTA surveyed (2023–2026)
- [x] Gap identified (LISS-IV + reliability)
- [x] Architecture selected (CloudForge-Net)
- [x] Fallback data strategy defined
- [x] Ablation plan specified
- [x] Uncertainty method selected
- [ ] User confirms Phase 2 start

---

*End of Research Plan v1.0*
