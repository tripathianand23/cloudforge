# Recommended Final Architecture

**Decision:** Adopt **CloudForge-Net** (Hybrid U-Net + Cross-Attention + Few-Step DDIM) as Tier B deliverable.  
**Conceptual target:** CloudFormer-Diffusion retained as Tier C research north star.

---

## 1. Architecture Comparison

### 1.1 CloudFormer-Diffusion (Conceptual Target)

```
Multi-Modal Encoder → Vision Transformer Backbone → Cross-Attention Fusion
    → Temporal Fusion Module → SAR-Optical Fusion Module
    → Conditional Diffusion Reconstruction Decoder
    → Spectral Consistency Head → Uncertainty Head → Explainability Head
```

| Aspect | Assessment |
|--------|------------|
| Innovation | ⭐⭐⭐⭐⭐ Highest — full transformer + diffusion + multi-head outputs |
| Spectral fidelity | ⭐⭐⭐⭐ Strong if spectral head trained with SAM dominance |
| Training data need | ⭐⭐ Requires 50k+ tiles; risky on LISS-IV |
| Compute | ⭐ 10–21 GPU-days; OOM risk at 256² |
| Hackathon feasibility | ❌ **Fails Tier B gate** |
| Demo latency | ⭐⭐ 2–5 s/tile without distillation |

### 1.2 Hybrid U-Net Baseline (Master Prompt Original)

```
U-Net encoder-decoder + cross-attention SAR/temporal at decoder stages
    + lightweight 4–8 step DDIM refinement head
```

| Aspect | Assessment |
|--------|------------|
| Innovation | ⭐⭐⭐⭐ Sufficient — diffusion refinement + SAR cross-attention is 2025-aligned |
| Spectral fidelity | ⭐⭐⭐⭐ With SAM loss + spectral head |
| Training data need | ⭐⭐⭐⭐ Pretrain SEN12MS-CR viable |
| Compute | ⭐⭐⭐⭐ 4–6 GPU-days |
| Hackathon feasibility | ✅ **Passes Tier B gate** |
| Demo latency | ⭐⭐⭐⭐ ~200–500 ms/tile |

### 1.3 Verdict

> **CloudForge-Net (Hybrid) is the recommended final architecture for implementation.**  
> CloudFormer-Diffusion is rebranded as the **Tier C evolution path**, not the hackathon MVP.

**Naming for judges:**
- **Product:** CloudForge
- **Model (Tier B):** CloudForge-Net
- **Research vision (Tier C):** CloudFormer-Diffusion

---

## 2. CloudForge-Net — Final Specification

### 2.1 Inputs (11 channels at stem, projected to 64)

| Channel group | Channels | Source |
|---------------|----------|--------|
| LISS-IV TOA reflectance | 3 | G, R, NIR |
| Cloud mask | 1 | Hybrid heuristic + CNN |
| Sentinel-1 σ° (VV, VH) | 2 | dB, terrain-corrected |
| Temporal reference | 3 | Prior clear acquisition |
| DEM features | 2 | Elevation (normalized), slope |
| *(Optional)* Δt encoding | 1 | Days since reference / 365 |

### 2.2 Encoder-Decoder

- **4 downsample stages:** 64 → 128 → 256 → 512 channels
- **ResNet-style blocks** with GroupNorm + SiLU
- **Skip connections** to decoder

### 2.3 Cross-Attention Fusion (CloudFormer-inspired, localized)

At each decoder stage (3 blocks):
- **Query:** decoder feature map (flattened spatial tokens)
- **Key/Value:** SAR encoder + temporal encoder outputs (separate branches, 32 channels each)
- **Heads:** 4; **dim:** 64
- **Output:** residual add to decoder features

*Why not full ViT?* Windowed/local attention at decoder stages captures multi-modal alignment without global \(O(n^2)\) cost at 256×256.

### 2.4 Diffusion Refinement Head

- **Type:** Lightweight 3-layer conditional U-Net on 64-channel latent
- **Conditioning:** `[Î_coarse, I_cloudy, M]` concatenated
- **Schedule:** DDIM, **4 steps** (Tier B), 8 steps (Tier C)
- **Training:** Refiner trained after U-Net converges (progressive)

### 2.5 Output Heads

| Head | Output | Method |
|------|--------|--------|
| Reconstruction | 3-ch cloud-free image | Decoder + refiner |
| Spectral consistency | Scalar map (per-pixel SAM proxy) | 1×1 conv on features |
| Uncertainty | Confidence C ∈ [0,1] | MC Dropout (T=10 forward passes) |
| Explainability | Attention heatmaps | Store cross-attention weights |

### 2.6 Optional Discriminator

- PatchGAN (70×70 receptive field)
- **Active only in Stage 3 fine-tune**, λ_adv = 0.05
- Disabled for spectral ablation runs

---

## 3. Baseline Models (Mandatory Comparison)

| Baseline | Architecture | Purpose |
|----------|-------------|---------|
| B1: U-Net | Standard encoder-decoder, same stem | Lower bound |
| B2: cGAN | U-Net generator + PatchGAN | GAN comparison |
| B3: Transformer | Swin-T or window-attention U-Net replacement | Transformer comparison |
| B4: Diffusion-only | 4-step DDIM without U-Net coarse stage | Is diffusion refiner worth it? |
| B5: CloudForge-Net | Full hybrid | **Proposed** |

All baselines receive identical inputs (stem channels) for fair comparison.

---

## 4. Compute Tier Recommendations

### Tier A — Laptop Prototype
- U-Net only (B1), CPU/MPS
- Synthetic demo tiles bundled in repo
- Streamlit → local inference (no API)
- **Use:** UI development, judge walkthrough without GPU

### Tier B — Single GPU (RECOMMENDED)
- CloudForge-Net full pipeline
- SEN12MS-CR pretrain + LISS-IV fine-tune
- FastAPI + Streamlit + MLflow
- **Use:** Hackathon submission

### Tier C — Research Scale
- CloudFormer-Diffusion (ViT-B backbone)
- 8–16 DDIM steps; deep ensemble uncertainty
- Full ablation matrix
- **Use:** Post-hackathon paper

---

## 5. Training Complexity Estimate

| Stage | Task | GPU-hours (Tier B) |
|-------|------|-------------------|
| S1 | Pretrain U-Net on SEN12MS-CR | 24 |
| S2 | Add cross-attention, continue | 12 |
| S3 | Train diffusion refiner (frozen encoder) | 8 |
| S4 | Joint fine-tune (small LR) | 8 |
| S5 | LISS-IV domain adaptation | 16 |
| S6 | All baselines (5×) | 40 |
| **Total** | | **~108 GPU-hours (~4.5 days on 1 GPU)** |

Feasible within 4-week plan if baselines run in parallel on cloud bursts or sequentially with reduced epochs.

---

## 6. Dataset Requirements

| Requirement | Minimum | Ideal |
|-------------|---------|-------|
| SEN12MS-CR tiles | 20,000 | 50,000+ |
| LISS-IV real tiles | 200 | 1,000+ |
| Synthetic LISS-IV cloudy | 2,000 | 10,000 |
| Val with GT | 500 | 2,000 |
| Co-registered S1 pairs | 100% of optical tiles | — |

---

## 7. Why This Beats Alternatives for Judges

| Judge criterion | CloudForge-Net advantage |
|-----------------|---------------------------|
| Innovation | SAR cross-attention + few-step diffusion = 2025 SOTA alignment |
| Technical depth | 5 baselines + ablations + GRL |
| Scientific validity | SAM-primary optimization, NDVI/water indices |
| Feasibility | Trainable in 4 GPU-days core model |
| Impact | Operational demo with confidence + risk maps |
| Presentation | 2-min demo with reliability PDF export |

---

## 8. Tier Progression Roadmap

```
Week 1–2:  B1 U-Net baseline → CloudForge-Net (no refiner)
Week 3:    + Cross-attention → + DDIM refiner → GRL heads
Week 4:    API/Docker/demo → (post-hackathon) CloudFormer-D Tier C
```

---

*Architecture decision locked for Phase 2 unless user overrides compute tier.*
