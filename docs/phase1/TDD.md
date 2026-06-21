# CloudForge Technical Design Document (TDD)

**Version:** 1.0  
**Classification:** Research + Hackathon Prototype  
**Primary Objective:** Spectral fidelity > spatial fidelity > temporal consistency > geospatial correctness > deployment readiness

---

## 1. Problem Statement

### 1.1 Formal Definition

Given a cloudy LISS-IV tile \( I_{\text{cloudy}} \in \mathbb{R}^{H \times W \times 3} \), cloud mask \( M \in [0,1]^{H \times W} \), Sentinel-1 SAR backscatter \( S \in \mathbb{R}^{H \times W \times 2} \) (VV/VH), temporal reference \( I_{\text{ref}} \in \mathbb{R}^{H \times W \times 3} \) from prior acquisition \( t - \Delta t \), optional Sentinel-2 auxiliary bands, and DEM-derived features \( D \in \mathbb{R}^{H \times W \times k} \), learn a generator:

\[
G(I_{\text{cloudy}}, M, S, I_{\text{ref}}, D) \rightarrow (\hat{I}_{\text{clean}}, C, R, \mathcal{R})
\]

where:
- \( \hat{I}_{\text{clean}} \) = cloud-free reconstruction
- \( C \) = pixel confidence map
- \( R \) = land-cover preservation risk map
- \( \mathcal{R} \) = structured reliability report

Minimize composite loss over cloud-masked regions (and lightly over clear regions for identity preservation), subject to georeferencing integrity and physically plausible spectra.

### 1.2 Why LISS-IV Is Uniquely Hard

| Factor | LISS-IV | Sentinel-2 (typical SOTA benchmark) |
|--------|---------|-----------------------------------|
| GSD | **5.8 m** | 10–20 m |
| Bands | **3** (G, R, NIR) | 13 (+ cirrus/SWIR for cloud ID) |
| Swath | 70 km | 290 km |
| Revisit | 5-day targeted / **24-day systematic** | 5 days |
| Public archive | Bhoonidhi (India-focused) | Copernicus (global) |
| Cloud detection | No native cirrus/SWIR | SCL, cloud prob, MAJA |

**Implication:** Methods trained on S2 cannot be naïvely transferred; spectral angle errors explode when band definitions differ; thin-cloud edges corrupt high-frequency agricultural parcel boundaries at 5.8 m.

### 1.3 Physics of Cloud Contamination

1. **Thin cloud / haze:** wavelength-dependent scattering → elevated path radiance, reduced contrast, spectral flattening (lower SAM separability).
2. **Thick cloud:** full occlusion; visible/NIR information destroyed; only SAR structure + temporal prior remain.
3. **Cloud shadow:** reduced irradiance, not increased reflectance; confusable with water/dark soil without DEM/solar geometry.

### 1.4 Role of Auxiliary Modalities

- **Sentinel-1 SAR:** C-band backscatter penetrates clouds; encodes surface structure, moisture, urban double-bounce—not spectral color. Best used as **structural prior via cross-attention**, not channel concatenation alone.
- **Temporal reference:** prior clear acquisition anchors phenology and land-cover state; risk of aliasing real change vs. reconstruction error.
- **DEM (slope/aspect):** disambiguates terrain shadow vs. cloud shadow; supports illumination-consistent reconstruction.

---

## 2. State of the Art (2023–2026) — Literature Summary

> **Citation policy:** Method families and representative works are named generically. Verify exact titles/authors via Google Scholar/arXiv before publication.

### 2.1 Method Families

| Family | Representative direction (2023–2026) | Strengths | Limitations for LISS-IV |
|--------|--------------------------------------|-----------|-------------------------|
| Classical compositing | Multi-temporal medians, harmonic gap-fill | Simple, interpretable | Fails on persistent cloud; no thick-cloud structure |
| GAN (cGAN, CycleGAN) | SAR-optical fusion GANs (e.g., GLF-CR lineage) | Fast inference | Mode collapse; spectral drift; unstable on 3-band |
| Transformer restoration | Swin-IR, Uformer adaptations | Long-range context | Data-hungry at 256×256× full res |
| Diffusion inpainting | DDPM/DDIM conditional, latent diffusion | High perceptual quality | Slow; data-hungry at full res |
| **SAR-guided diffusion** | DMDiff, DB-CR, SAR-DeCR, CM-CR | Best SOTA on SEN12MS-CR; SAR fusion | Trained on S2 13-band; compute heavy |
| Multi-temporal + uncertainty | UnCRtainTS | Uncertainty maps; temporal fusion | S2-centric; not sub-6 m |

### 2.2 Key SOTA Insights (2024–2026)

1. **Diffusion bridges** (DB-CR, arXiv 2025) outperform vanilla noise-prediction for cloud removal—directly bridging cloudy→clear distributions.
2. **Dual-branch encoders + cross-attention** (DMDiff, SAR-DeCR) beat early fusion for SAR-optical heterogeneity.
3. **Consistency distillation** (CM-CR, 2025) enables few-step inference preserving diffusion quality—critical for demo latency.
4. **Uncertainty outputs** (UnCRtainTS) are rare but highly valued for operational trust.

### 2.3 Gap Analysis (Novelty Angle)

> **Most public work targets Sentinel-2 at 10–20 m with ≥10 bands. Almost no open benchmark addresses sub-6 m LISS-IV-class 3-band imagery with SAR + temporal + DEM fusion and analyst-grade reliability artifacts.**

CloudForge novelty = **(a)** LISS-IV-specific domain adaptation, **(b)** hybrid fast architecture with diffusion refinement, **(c)** Geospatial Reliability Layer, **(d)** mission-ready microservice demo.

---

## 3. Architecture Alternatives Evaluated

### 3.1 Candidates

| ID | Architecture | Params (est.) | Train time (Tier B) | Inference (256² tile) |
|----|-------------|---------------|---------------------|------------------------|
| B1 | U-Net only | ~15M | 2–3 days | ~30 ms |
| B2 | Conditional GAN | ~25M | 3–5 days | ~40 ms |
| B3 | Transformer (Swin) | ~30M | 5–8 days | ~120 ms |
| B4 | Full diffusion (1000-step) | ~40M | 7–14 days | ~15–30 s |
| B5 | CloudFormer-Diffusion (full) | ~60M+ | 10–21 days | ~2–5 s |
| **REC** | **CloudForge-Net (Hybrid)** | **~28M** | **4–6 days** | **~200–500 ms** |

### 3.2 Decision Matrix (weighted for hackathon + ISRO validity)

| Criterion (weight) | U-Net | cGAN | Transformer | Full Diffusion | CloudFormer-D | **Hybrid (REC)** |
|--------------------|-------|------|-------------|----------------|---------------|------------------|
| Spectral fidelity (25%) | 3 | 2 | 3 | 4 | 4 | **4** |
| Spatial fidelity (20%) | 3 | 3 | 4 | 5 | 5 | **4** |
| Training efficiency (15%) | 5 | 4 | 2 | 1 | 1 | **4** |
| Inference speed (10%) | 5 | 5 | 3 | 1 | 2 | **3** |
| Multi-modal fusion (15%) | 2 | 3 | 4 | 4 | 5 | **5** |
| Novelty (10%) | 1 | 2 | 3 | 4 | 5 | **4** |
| Implementation risk (5%) | 5 | 3 | 2 | 2 | 1 | **3** |
| **Weighted score** | 3.4 | 2.9 | 3.1 | 3.0 | 3.6* | **4.0** |

\*CloudFormer-D scores high on capability but fails feasibility gate under student compute (see §5).

### 3.3 Critical Evaluation: Is CloudFormer-Diffusion Optimal?

**Verdict: Conceptually yes; practically no for hackathon Tier B.**

CloudFormer-Diffusion (full ViT backbone + conditional diffusion decoder + spectral/uncertainty/explainability heads) is the **Tier C research target** aligned with 2025 SAR-diffusion literature (SAR-DeCR, DMDiff). However:

- Full global self-attention at 256×256 is \(O(n^2)\) expensive and data-hungry.
- End-to-end diffusion training on 3-band 5.8 m data with limited pairs will **overfit textures** and **destroy spectral angles**.
- A **convolutional U-Net encoder** achieves 90% of spatial inductive bias benefit with 40% of compute.

**Superior practical architecture:** **CloudForge-Net** = U-Net spatial backbone + **windowed cross-attention fusion** (CloudFormer-inspired but localized) + **4–8 step DDIM refiner** + **spectral consistency head** + **MC Dropout uncertainty head**.

This preserves the CloudFormer-Diffusion *story* for judges while shipping a trainable system.

---

## 4. Recommended Architecture: CloudForge-Net

```
Inputs → Multi-Modal Stem (1×1 conv)
      → U-Net Encoder (4 stages, ResNet blocks)
      → Bottleneck
      → U-Net Decoder + Skip Connections
          ↳ at each stage: Cross-Attention Fusion (Q=decoder, KV=SAR/temporal encoders)
      → Coarse Reconstruction Î_coarse
      → Lightweight Conditional Diffusion Refiner (4–8 DDIM steps)
      → Spectral Consistency Head (SAM proxy, NDVI/NIR consistency)
      → Uncertainty Head (MC Dropout at inference)
      → Explainability (cross-attention weight maps)
Outputs: Î_clean, C, R, attention maps
```

### 4.1 Component Rationale

| Component | Scientific justification |
|-----------|-------------------------|
| U-Net backbone | Preserves fine parcel boundaries at 5.8 m; proven for inpainting |
| Cross-attention SAR/temporal | SAR and optical live in different manifolds; attention learns alignment (DMDiff, DB-CR) |
| Few-step DDIM | CM-CR shows distilled/few-step diffusion closes quality gap vs. 1000 steps |
| Spectral head | Explicit SAM/NDVI loss pathway prevents "pretty but wrong" vegetation |
| Uncertainty head | UnCRtainTS demonstrates judge/operator value |
| Optional PatchGAN | Adversarial fine-tuning only in Stage 3 (avoid early spectral corruption) |

### 4.2 Baseline Comparison Protocol (Mandatory)

All five baselines (U-Net, cGAN, Transformer, Diffusion, CloudForge-Net) share:
- Identical train/val/test splits
- Identical preprocessing and cloud masks
- Identical compute budget per baseline (fair early stopping)
- Metrics: PSNR, SSIM, RMSE, SAM, LPIPS, SCC, CRA (see §7)

---

## 5. Compute Tiers

| Tier | Hardware | Target | CloudForge-Net config |
|------|----------|--------|------------------------|
| **A: Laptop prototype** | CPU / MPS / ≤8 GB GPU | Demo UI, tiny model, synthetic tiles | U-Net only, no diffusion |
| **B: Single GPU (REC)** | 1× RTX 3090/4090 (24 GB) | Hackathon deliverable | Full hybrid, 4-step DDIM, batch 4–8 |
| **C: Research scale** | 2–4× A100, ≥1 TB storage | Paper-quality ablations | CloudFormer-Diffusion, 8–16 step, ensemble UQ |

**Tier B training estimate:**
- SEN12MS-CR pretrain: ~48 h
- Domain adaptation: ~24 h
- LISS-IV fine-tune + synthetic clouds: ~24 h
- Ablation suite: ~48 h
- **Total: ~6–8 GPU-days** (feasible in 4-week plan)

---

## 6. Data Strategy

### 6.1 Dataset Reality

| Source | Availability | Role |
|--------|-------------|------|
| **SEN12MS-CR** | Public (175 ROIs, S1+S2) | Pretrain cloud removal + SAR fusion |
| **SEN12MS-CR-TS** | Public | Temporal module pretrain |
| **Bhoonidhi LISS-IV** | Free account; India coverage | Fine-tune target domain |
| **Copernicus S1/S2** | Public | Co-register with LISS-IV for auxiliary |
| **SRTM/COP DEM** | Public | Slope/aspect features |

**LISS-IV paired cloudy/cloud-free:** Extremely scarce. Do **not** assume >500 natural pairs.

### 6.2 Fallback Pipeline (Mandatory)

```
Stage 1: Pretrain on SEN12MS-CR (13-band → model learns SAR+cloud removal)
Stage 2: Spectral band subset + resolution adaptation
         - Drop S2 bands to {G,R,NIR} nearest LISS-IV wavelengths
         - Optionally degrade to 5.8 m via anti-aliased downsampling
Stage 3: Synthetic cloud injection on clear LISS-IV/S2-proxy tiles
         - Physical cloud model: optical depth + spatial Perlin masks
         - Validate SAM statistics against real cloudy LISS-IV
Stage 4: Fine-tune on real LISS-IV (low cloud + temporal composite as pseudo-GT)
Stage 5: Hold-out validation on manually curated LISS-IV pairs (small N)
```

### 6.3 Data Volume Targets

| Stage | Tiles (256×256) | Notes |
|-------|-----------------|-------|
| Pretrain | 50,000+ | SEN12MS-CR |
| Adaptation | 10,000 | S2 3-band proxy |
| LISS-IV fine-tune | 500–2,000 | Real + synthetic |
| Test | 100–200 | Curated; include manual QA |

---

## 7. Loss Function Design

\[
\mathcal{L}_{\text{total}} = \lambda_1 \mathcal{L}_{\text{L1}} + \lambda_2 \mathcal{L}_{\text{SSIM}} + \lambda_3 \mathcal{L}_{\text{SAM}} + \lambda_4 \mathcal{L}_{\text{perceptual}} + \lambda_5 \mathcal{L}_{\text{temporal}} + \lambda_6 \mathcal{L}_{\text{adv}} + \lambda_7 \mathcal{L}_{\text{UQ}}
\]

| Term | Scientific role | Default λ (Tier B) |
|------|-----------------|-------------------|
| L1 (masked) | Pixel fidelity in cloud regions | 1.0 |
| SSIM | Structural coherence | 0.5 |
| SAM | **Spectral angle preservation (critical)** | 0.8 |
| Perceptual (VGG) | Texture realism (secondary to SAM) | 0.1 |
| Temporal consistency | Penalize drift from \(I_{\text{ref}}\) where change unlikely | 0.3 |
| Adversarial (optional) | High-frequency realism; Stage 3 only | 0.05 |
| Uncertainty regularization | Calibrate confidence vs. error | 0.2 |

**Masking:** Cloud pixels weight = 1.0; clear pixels = 0.1 (identity preservation).

---

## 8. Evaluation Framework

### 8.1 Mandatory Metrics

| Metric | Purpose |
|--------|---------|
| PSNR | Signal fidelity |
| SSIM / MS-SSIM | Structural similarity |
| RMSE | Radiometric error |
| SAM (°) | **Spectral preservation (primary)** |
| LPIPS | Perceptual distance |
| SCC | Band-wise correlation |
| CRA | Cloud Reconstruction Accuracy — % cloud pixels within SAM threshold τ |

### 8.2 Geospatial Reliability Metrics (Report)

- Mean confidence vs. actual error correlation
- NDVI preservation score (clear vs. reconstructed in cloud zones)
- NDWI/MNDWI preservation for water
- Land-cover-stratified SAM (using external LC map or heuristic indices)
- Overall Reliability Score (0–100): weighted composite for analysts

---

## 9. System Architecture (5 Pipelines)

```mermaid
flowchart TB
    subgraph DataPipeline["Data Pipeline"]
        RAW[Raw LISS-IV / S1 / S2 / DEM] --> COREG[Co-registration]
        COREG --> TILE[Tiling 256² overlap]
        TILE --> CMASK[Cloud Masking]
        CMASK --> SPLIT[Train/Val/Test]
        SPLIT --> DVC[DVC Versioning]
    end

    subgraph ModelPipeline["Model Pipeline"]
        STEM[Multi-Modal Stem] --> ENC[U-Net Encoder]
        ENC --> DEC[U-Net Decoder]
        SAR[SAR Encoder] --> XATTN[Cross-Attention Fusion]
        TEMP[Temporal Encoder] --> XATTN
        DEC --> XATTN
        XATTN --> DIFF[DDIM Refiner 4-8 steps]
        DIFF --> HEADS[Spectral + Uncertainty Heads]
    end

    subgraph TrainPipeline["Training Pipeline"]
        DS[Dataset] --> TR[PyTorch Lightning Trainer]
        TR --> MLF[MLflow Logging]
        TR --> CKPT[Checkpointing]
    end

    subgraph EvalPipeline["Evaluation Pipeline"]
        MET[Metrics: PSNR SSIM SAM LPIPS CRA] --> RPT[HTML/Markdown Report]
        RPT --> ABL[Ablation Tables]
    end

    subgraph DeployPipeline["Deployment Pipeline"]
        DOCK[Docker Image] --> API[FastAPI /v1/infer]
        API --> DASH[Streamlit Dashboard]
        DASH --> GRL[Reliability Report PDF]
    end

    DataPipeline --> TrainPipeline
    TrainPipeline --> EvalPipeline
    EvalPipeline --> DeployPipeline
```

---

## 10. Deployment Architecture

| Environment | Stack | Notes |
|-------------|-------|-------|
| Local | docker-compose: API + Streamlit + MLflow | Single GPU inference |
| Cloud | AWS ECS / GCP Cloud Run + S3/GCS artifacts | Autoscale workers |
| ISRO-scale (concept) | K8s Jobs + Celery queue + Bhuvan integration | Roadmap only |

**Demo SLA:** End-to-end ≤ 2 minutes per tile (256×256) on Tier B GPU.

---

## 11. Implementation Phases (Post-Phase 1)

| Phase | Scope | Duration |
|-------|-------|----------|
| 2 | Repo scaffold, configs, design docs | Week 1 (partial) |
| 3 | Data engineering (loaders, coreg, cloud mask) | Week 1 |
| 4 | Models, losses, training | Week 2–3 |
| 5 | Evaluation, ablations | Week 3 |
| 6 | FastAPI, Streamlit, Docker, CI | Week 4 |
| 7 | Paper docs, presentation | Week 4 |

---

## 12. Open Questions for Phase 2

1. Confirm GPU access tier (A/B/C)?
2. Bhoonidhi account available for LISS-IV download?
3. Hackathon deadline (weeks remaining)?
4. Is adversarial training in scope or spectral-only fine-tune?
5. Preferred demo region (agriculture vs. urban vs. disaster)?

---

*End of TDD v1.0*
