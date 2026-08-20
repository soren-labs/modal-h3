from __future__ import annotations

from fastapi import FastAPI

from backend.modules.health import router as health_router
from backend.modules.jobs import router as jobs_router


def create_app() -> FastAPI:
    app = FastAPI(title="MiniMax H3 API", version="0.1.0")
    app.include_router(health_router)
    app.include_router(jobs_router)
    return app
