"""Pydantic schemas for CloudForge API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class InferenceMetrics(BaseModel):
    """Reconstruction quality metrics."""

    psnr: float
    sam: float
    rmse: float
    overall_reliability: float = Field(ge=0, le=100)


class InferenceResponse(BaseModel):
    """Response from /v1/infer."""

    job_id: str | None = None
    status: str = "completed"
    metrics: InferenceMetrics | None = None
    reconstruction_url: str | None = None
    confidence_url: str | None = None
    report_url: str | None = None
