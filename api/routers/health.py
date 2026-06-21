"""Health check endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/health")
async def health_check(request: Request) -> dict[str, str | bool]:
    """Return service health and model load status."""
    return {
        "status": "ok",
        "model_loaded": getattr(request.app.state, "model_loaded", False),
    }
