"""CPU-only scheduling API. Does not load SGLang or allocate a B300."""

from __future__ import annotations

import os

import modal

from backend.constants import API_APP_NAME, MEDIA_VOLUME_NAME

MEDIA_MOUNT = "/media"

api_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("fastapi==0.115.6", "python-multipart==0.0.20", "httpx==0.28.1")
    .env({"H3_API_DRY_RUN": os.environ.get("H3_API_DRY_RUN", "1")})
)

media_volume = modal.Volume.from_name(MEDIA_VOLUME_NAME, create_if_missing=True)
app = modal.App(API_APP_NAME)


@app.function(
    image=api_image,
    volumes={MEDIA_MOUNT: media_volume},
    cpu=1.0,
    memory=2048,
    min_containers=1,
    timeout=10 * 60,
    scaledown_window=int(os.environ.get("H3_API_KEEP_WARM_SECONDS", "3600")),
)
@modal.concurrent(max_inputs=16)
@modal.asgi_app()
def fastapi_app():
    from backend.api.app import create_app

    return create_app()
