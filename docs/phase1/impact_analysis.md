# CloudForge — Impact Analysis

**Purpose:** Map use cases to hackathon narrative and ISRO relevance.

---

## Use Case Matrix

| Use case | Problem | Current limitation | CloudForge solution | Expected impact |
|----------|---------|-------------------|---------------------|-----------------|
| **Disaster management** | Flood/landslide assessment blocked by monsoon clouds | Multi-day wait for clear pass; optical unusable | SAR-guided reconstruction within same overpass cycle + confidence map flags unreliable zones | Faster situational awareness; operators know where to trust imagery |
| **Agriculture** | Crop health (NDVI) monitoring interrupted by clouds during kharif/rabi | Gap-filled composites blur 5.8 m parcel boundaries; wrong NDVI → wrong advisory | SAM-preserving reconstruction at native GSD + NDVI preservation score in report | More accurate parcel-level advisories; reduced false drought alerts |
| **Forest monitoring** | Deforestation detection delayed by persistent cloud in Western Ghats/Northeast | Temporal gaps miss illegal logging events | Temporal reference + SAR structure recovery + change-risk map | Earlier detection window; audit trail via reliability PDF |
| **Urban planning** | High-res urban change detection (informal settlements, road expansion) | Cloud gaps force lower-res S2 fallback losing 5.8 m detail | LISS-IV-native reconstruction preserving NDBI/urban spectral signature | Infrastructure planning on consistent 5.8 m time series |
| **Environmental assessment** | Water body extent mapping during cloudy seasons | Cloud shadows confused with water; compositing shifts shorelines | DEM-assisted shadow disambiguation + NDWI preservation score | More stable hydrological masks for impact assessments |

---

## Stakeholder Value Proposition

| Stakeholder | Primary value | Key CloudForge artifact |
|-------------|--------------|---------------------------|
| ISRO/NRSC operator | Trustworthy fill gaps without blind acceptance | Reliability Report (Output 4) |
| State agriculture dept | Parcel-level NDVI continuity | NDVI preservation score |
| Disaster response cell | Same-day structural context under cloud | SAR attention maps + confidence |
| Research community | Novel sub-6 m 3-band benchmark direction | Open pipeline + ablation tables |
| Hackathon judges | Working demo + scientific rigor | 2-min Streamlit + 5 baselines |

---

## Demo Narrative (90-second arc)

1. **Hook (10s):** "India's highest public-resolution satellite — LISS-IV at 5.8 m — is useless when clouds cover 40% of the tile."
2. **Gap (15s):** "Existing AI fixes Sentinel-2 at 10 m with 13 bands. LISS-IV has 3 bands and no cirrus detector."
3. **Solution (20s):** "CloudForge fuses Sentinel-1 SAR structure, temporal priors, and DEM — with a diffusion refinement pass."
4. **Differentiator (20s):** "We don't just remove clouds — we tell you where to trust the result." *[Show confidence + risk map]*
5. **Proof (15s):** Live metrics: SAM 6.2°, Reliability 87/100, NDVI preserved.
6. **Vision (10s):** "Mission-ready microservice — scalable to Bhuvan batch processing."

---

*Impact analysis supports Phase 7 presentation strategy.*
