from __future__ import annotations

import os
import uuid

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from backend.flows.generate_video import submit_generate
from backend.jobs.lifecycle import PRESET_TO_MODE
from backend.jobs.store import production_store
from backend.modules.media import MEDIA_ROOT, reload_media

router = APIRouter()


def _dry_run() -> bool:
    return os.environ.get("H3_API_DRY_RUN", "1") in {"1", "true", "TRUE", "yes"}


@router.post("/v1/videos", status_code=202)
async def create_video(
    prompt: str = Form(...),
    task: str = Form("t2va"),
    preset_name: str = Form("base_fast"),
    seed: int = Form(1101),
    first_frame: UploadFile | None = File(None),
    last_frame: UploadFile | None = File(None),
) -> dict:
    if preset_name not in PRESET_TO_MODE:
        raise HTTPException(400, f"unknown preset {preset_name}")
    if task not in {"t2va", "fl2va"}:
        raise HTTPException(400, "task must be t2va or fl2va")
    if not prompt.strip():
        raise HTTPException(400, "prompt must not be empty")
    first_bytes = await first_frame.read() if first_frame is not None else None
    last_bytes = await last_frame.read() if last_frame is not None else None
    if task == "t2va" and (first_bytes or last_bytes):
        raise HTTPException(400, "t2va does not accept keyframes")
    if task == "fl2va" and not (first_bytes or last_bytes):
        raise HTTPException(400, "fl2va requires a first frame, last frame, or both")

    job_id = uuid.uuid4().hex
    record = submit_generate(
        store=production_store(),
        job_id=job_id,
        prompt=prompt.strip(),
        task=task,
        preset_name=preset_name,
        seed=seed,
        first_frame=first_bytes,
        last_frame=last_bytes,
        first_filename=first_frame.filename if first_frame else None,
        last_filename=last_frame.filename if last_frame else None,
        dry_run=_dry_run(),
    )
    return {
        "job_id": record["job_id"],
        "status": record["status"],
        "phase": record["phase"],
        "status_url": f"/v1/videos/{record['job_id']}",
        "content_url": f"/v1/videos/{record['job_id']}/content",
    }


@router.get("/v1/videos/{job_id}")
def get_video(job_id: str) -> dict:
    record = production_store().get(job_id)
    if record is None:
        raise HTTPException(404, "job not found")
    return record


@router.delete("/v1/videos/{job_id}")
def cancel_video(job_id: str) -> dict:
    from backend.flows.generate_video import cancel_generate

    record = cancel_generate(production_store(), job_id)
    if record is None:
        raise HTTPException(404, "job not found")
    return record


@router.get("/v1/videos/{job_id}/content")
def download_video(job_id: str) -> FileResponse:
    record = production_store().get(job_id)
    if record is None:
        raise HTTPException(404, "job not found")
    if record.get("status") != "succeeded" or not record.get("output_path"):
        raise HTTPException(409, "output not ready")
    reload_media()
    path = MEDIA_ROOT / str(record["output_path"]).lstrip("/")
    if not path.is_file():
        raise HTTPException(404, "output file missing")
    return FileResponse(path, media_type="video/mp4", filename=f"{job_id}.mp4")
