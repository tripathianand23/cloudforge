"""Inference API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, File, UploadFile

from api.schemas import InferenceResponse

router = APIRouter()


@router.post("/infer", response_model=InferenceResponse)
async def infer(
    background_tasks: BackgroundTasks,
    cloudy_tile: UploadFile = File(...),
) -> InferenceResponse:
    """Run cloud removal inference on an uploaded GeoTIFF tile.

    TODO(Phase 6): Accept optional SAR/DEM/temporal references; return GeoTIFF + metrics.
    """
    _ = (background_tasks, cloudy_tile)
    raise NotImplementedError("Inference endpoint will be implemented in Phase 6.")
