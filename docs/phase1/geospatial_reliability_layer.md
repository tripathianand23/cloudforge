# Geospatial Reliability Layer (GRL) — Design Specification

**Status:** Mandatory differentiation feature  
**Tier B method:** MC Dropout + spectral-index consistency + structured report

---

## 1. Scientific Validity Assessment

### 1.1 Is this scientifically valid?

**Yes, with caveats.** Operational remote sensing requires not just reconstructed imagery but **traceable quality metadata**. ESA/Copernicus quality flags and UnCRtainTS (2023) establish precedent for pixel-wise uncertainty in cloud removal. However:

| Claim | Validity | Caveat |
|-------|----------|--------|
| Pixel confidence correlates with error | ✅ If calibrated on val set | MC Dropout estimates **epistemic** uncertainty, not aleatoric cloud ambiguity |
| Land-cover risk map | ✅ As **heuristic alert**, not classification | Without LC ground truth, use index-based proxies |
| Reliability score 0–100 | ✅ As composite index | Weights must be documented and ablated |
| "AI analyst summary" | ⚠️ Narrative layer | Must not overclaim; template-based + metrics |

### 1.2 Recommended improvements

1. **Calibrate confidence on validation set** — isotonic regression mapping MC variance → expected SAM error.
2. **Stratify reliability by land-cover proxy** (NDVI, NDWI, NDBI thresholds) rather than single global score.
3. **Flag "high change" regions** where temporal reference differs strongly — suppress false alarms.
4. **Never hide synthetic-training limitation** in report footer.

---

## 2. Four Mandatory Outputs

### OUTPUT 1: Cloud-Free Reconstructed LISS-IV Image

- GeoTIFF, 3-band float32 TOA reflectance
- Preserves CRS + affine from input sidecar
- Values clipped to physically valid [0, 1] (or reflectance scale used in training)

### OUTPUT 2: Pixel-Level Confidence Map

**Purpose:** Per-pixel model confidence for reconstructed regions.

| Value | Interpretation |
|-------|----------------|
| 0.85–1.00 | High confidence — suitable for quantitative analysis |
| 0.60–0.85 | Moderate — use with visual QA |
| < 0.60 | Low — recommend discard or manual review |

**Method (Tier B): MC Dropout**
```
At inference: enable dropout in fusion + refiner blocks
Run T=10 forward passes → {Î_1, ..., Î_T}
σ_pixel = std(Î_t) per pixel per band
u = mean(σ) normalized to [0,1]
C = 1 - u
```

**Why MC Dropout over alternatives:**

| Method | Accuracy | Complexity | Inference cost | Verdict |
|--------|----------|------------|----------------|---------|
| MC Dropout | Medium | Low | 10× | ✅ Tier B |
| Deep ensemble (3 models) | High | High | 3× | Tier C |
| Bayesian NN | High | Very high | 1× | ❌ Hackathon |
| Conformal prediction | High (coverage) | Medium | 1× + cal set | Tier C add-on |
| Single uncertainty head | Low-Medium | Low | 1× | Backup if 10× too slow |

**Fallback:** If demo latency exceeded, use T=5 MC Dropout + trained uncertainty head (1×) blending: `C = 0.6*C_MC + 0.4*C_head`.

### OUTPUT 3: Land-Cover Preservation / Change Risk Map

**Purpose:** Spatial map of reconstruction trust by surface type.

**Method:** Index-based proxy (no external LC model required for Tier B)

| Region type | Detection rule | Risk computation |
|-------------|---------------|------------------|
| Vegetation | NDVI > 0.3 | \|NDVI_pred − NDVI_ref\| in cloud mask |
| Water | NDWI > 0.2 | \|NDWI_pred − NDWI_ref\| |
| Urban | NDBI > 0.1 | \|NDBI_pred − NDBI_ref\| |
| Agriculture | 0.2 < NDVI < 0.6 + texture | Combined index + temporal drift |
| Bare soil | NDVI < 0.2 | SAM in cloud region |

**Risk color map:**
- 🟢 Green: deviation < τ_low (preserved)
- 🟡 Yellow: τ_low ≤ deviation < τ_high (moderate uncertainty)
- 🔴 Red: deviation ≥ τ_high (high reconstruction risk)

Default thresholds: τ_low = 0.05 index units; τ_high = 0.15 (tuned on val).

### OUTPUT 4: Reconstruction Reliability Report

**Format:** JSON + rendered PDF/HTML for analysts.

**Contents:**

1. **Cloud coverage %** — from mask M
2. **Mean reconstruction confidence** — mean(C) over cloud pixels
3. **Confidence by land-cover type** — stratified table
4. **Highest uncertainty regions** — bounding boxes of top 5% low-C pixels
5. **Spectral consistency score** — 1 − SAM/SAM_max mapped to [0,100]
6. **NDVI preservation score** — correlation in observable vs. reconstructed zones
7. **Water index preservation score** — NDWI same methodology
8. **Overall Reliability Score (0–100)**

**Overall Reliability Score formula:**

\[
R = 0.30 \cdot C_{\text{mean}} + 0.25 \cdot S_{\text{spectral}} + 0.20 \cdot S_{\text{NDVI}} + 0.15 \cdot S_{\text{water}} + 0.10 \cdot (1 - f_{\text{red}})
\]

where \(S_{\text{spectral}} = 100 \cdot \max(0, 1 - \text{SAM}/15°)\), \(f_{\text{red}}\) = fraction of red-risk pixels.

---

## 3. Explainability Components

| Artifact | Source | Use |
|----------|--------|-----|
| SAR attention heatmap | Cross-attention weights (SAR KV) | Show structural guidance |
| Temporal attention heatmap | Cross-attention weights (temporal KV) | Show prior image influence |
| Confidence overlay | C map | Operator QA |
| Before/after slider | Dashboard | Demo impact |

**One-click PDF export:** Combine metrics table + 4-panel figure (cloudy, clean, C, risk) + attention insets.

---

## 4. Implementation Effort Estimate

| Component | Effort | Phase |
|-----------|--------|-------|
| MC Dropout inference path | 0.5 day | 4 |
| Reliability heads (1×1 conv) | 0.5 day | 4 |
| Index-based risk map | 1 day | 5 |
| Report generator (HTML/PDF) | 1 day | 5 |
| Dashboard toggles + export | 1 day | 6 |
| Calibration on val set | 0.5 day | 5 |
| **Total** | **~4.5 days** | |

---

## 5. Hackathon Judging Impact

| Rubric item | GRL contribution |
|-------------|------------------|
| Innovation | Beyond inpainting — decision support |
| Technical depth | UQ + spectral indices + structured report |
| Impact | ISRO operators need trust, not pretty images |
| Presentation | Confidence heatmap + PDF = memorable demo |
| Feasibility | MC Dropout adds no training complexity |

**90-second money slide:** Cloudy → Clean + confidence overlay + "Reliability: 87/100" badge + NDVI preserved ✓

---

## 6. Validation Protocol

1. Plot confidence vs. SAM error on val set → target Pearson r ≥ 0.6
2. Show risk map flags known water body spectral corruption (qualitative)
3. Ablation: report score drops when SAR removed (proves multi-modal value)
4. User study (if time): 3 RS experts rate report usefulness (optional)

---

*GRL design approved for Tier B implementation.*
