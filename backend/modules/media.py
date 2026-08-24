from __future__ import annotations

from pathlib import Path
import os

MEDIA_ROOT = Path(os.environ.get("H3_MEDIA_ROOT", "/media"))


def save_job_asset(job_id: str, filename: str, payload: bytes) -> str:
    path = MEDIA_ROOT / "jobs" / job_id / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return str(path.relative_to(MEDIA_ROOT))


def reload_media() -> None:
    """Refresh this container's view of the shared media Volume."""
    try:
        import modal

        from backend.constants import MEDIA_VOLUME_NAME

        modal.Volume.from_name(MEDIA_VOLUME_NAME).reload()
    except Exception:
        # Local unit tests and dry-run have no Volume client.
        return
