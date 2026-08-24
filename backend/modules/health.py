from __future__ import annotations

from fastapi import APIRouter

from backend.constants import API_APP_NAME, APP_NAME

router = APIRouter()


@router.get("/health")
def health() -> dict[str, str | bool]:
    return {
        "ok": True,
        "api": API_APP_NAME,
        "inference_app": APP_NAME,
        "gpu_started": False,
    }
