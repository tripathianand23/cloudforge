"""CloudForge Streamlit dashboard — mission-ready demo UI."""

from __future__ import annotations

# TODO(Phase 6): Tile upload, FastAPI inference, before/after slider, GRL toggles.

import streamlit as st

st.set_page_config(page_title="CloudForge", page_icon="🛰️", layout="wide")

st.title("CloudForge")
st.subheader("Generative AI Cloud Removal for LISS-IV Satellite Imagery")

st.info(
    "Dashboard scaffold ready. Phase 6 will connect to FastAPI backend for live inference, "
    "confidence maps, and reliability report export."
)

uploaded = st.file_uploader("Upload cloudy LISS-IV tile (GeoTIFF)", type=["tif", "tiff"])
if uploaded:
    st.warning("Inference pipeline not yet connected — continue to Phase 6.")
