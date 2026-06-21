# CloudForge — Phase 1: Research & Architecture Review

**Status:** Complete (no implementation code generated)  
**Date:** 2026-06-20  
**Team personas:** Remote Sensing · GenAI · CV · Geospatial · MLOps · Backend · Research · Hackathon Judge

---

## Phase 1 Objective

Before writing a single line of model or pipeline code, validate that CloudForge is **scientifically defensible**, **trainable on student-team compute**, and **differentiated for hackathon judging**—with spectral fidelity, spatial fidelity, temporal consistency, geospatial correctness, and operational readiness as primary objectives (not aesthetic cloud removal).

## Deliverables

| Document | Purpose |
|----------|---------|
| [TDD.md](./TDD.md) | Technical Design Document — problem, SOTA, architecture, data, training, evaluation, deployment |
| [risk_assessment.md](./risk_assessment.md) | Risk register with mitigations and go/no-go gates |
| [recommended_architecture.md](./recommended_architecture.md) | Architecture comparison, final selection, compute tiers |
| [research_plan.md](./research_plan.md) | Literature-driven research plan, fallback strategy, ablations |
| [repository_design.md](./repository_design.md) | Repository structure and configuration system (design only) |
| [red_team_review.md](./red_team_review.md) | Adversarial review from ISRO scientist, RS researcher, AI reviewer, judge |
| [geospatial_reliability_layer.md](./geospatial_reliability_layer.md) | Mandatory decision-support outputs (confidence, land-cover risk, reports) |

## Executive Summary (One Paragraph)

CloudForge addresses a genuine gap: **sub-6 m, 3-band LISS-IV optical reconstruction under cloud cover**, where public SOTA methods overwhelmingly target Sentinel-2 (10–20 m, 13 bands) and rarely ship **analyst-grade reliability artifacts**. After literature review (2023–2026), architecture comparison, compute/data feasibility, and red-team review, we recommend **CloudForge-Net**—a **Hybrid U-Net + cross-attention multi-modal fusion + 4–8 step DDIM refinement** backbone—rather than a full **CloudFormer-Diffusion** (ViT-global + full diffusion) stack, which exceeds hackathon training budgets. The conceptual CloudFormer-Diffusion target is preserved as a **Tier C research roadmap**, while **Tier B (single GPU)** is the hackathon deliverable. Training uses a **three-stage fallback**: pretrain on SEN12MS-CR (Sentinel-2 + SAR), domain-adapt to spectrally resampled LISS-IV proxy tiles, fine-tune on limited Bhoonidhi LISS-IV pairs augmented by **synthetic cloud injection**. A mandatory **Geospatial Reliability Layer** outputs confidence maps, land-cover preservation risk maps, and analyst reports via **MC Dropout + spectral-index consistency heads**—differentiating the demo from pure inpainting submissions.

## Phase 2 Gate Criteria

Proceed to repository scaffolding and implementation only when:

1. ✅ TDD approved (this phase)
2. ✅ Architecture selection justified against compute/data constraints
3. ✅ Fallback data strategy defined (SEN12MS-CR → LISS-IV)
4. ✅ Geospatial Reliability Layer method selected
5. ⬜ User confirms Phase 2 start

## Recommended Next Phase

**Phase 2 — Repository & Project Design:** scaffold structure, YAML configs, design data/training/evaluation/deployment flows. No model weights or full implementations until Phase 3+.
