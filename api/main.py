"""CloudForge FastAPI application."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI

from api.routers import health, inference
from src.utils.logging_utils import get_logger

logger = get_logger("cloudforge.api")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load model once at startup."""
    logger.info("CloudForge API starting — loading model checkpoint")
    # TODO(Phase 6): Load CloudForgeNet from infer_config checkpoint.
    app.state.model_loaded = False
    yield
    logger.info("CloudForge API shutting down")


app = FastAPI(
    title="CloudForge API",
    description="Generative AI Cloud Removal for LISS-IV Satellite Imagery",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(health.router, tags=["health"])
app.include_router(inference.router, prefix="/v1", tags=["inference"])
