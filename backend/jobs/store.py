"""Job records: Dict for live GET, JSON on the media Volume as backup."""

from __future__ import annotations

import json
import os
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Protocol

from backend.constants import JOBS_DICT_NAME
from backend.jobs.lifecycle import PHASE_TO_STATUS, JobPhase, JobStatus

MEDIA_ROOT = Path(os.environ.get("H3_MEDIA_ROOT", "/media"))


class JobStore(Protocol):
    def create(self, record: dict[str, Any]) -> dict[str, Any]: ...
    def get(self, job_id: str) -> dict[str, Any] | None: ...
    def append(
        self,
        job_id: str,
        phase: JobPhase,
        *,
        detail: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
        persist_volume: bool = False,
    ) -> dict[str, Any]: ...
    def update(self, job_id: str, fields: dict[str, Any]) -> dict[str, Any]: ...


def new_record(
    job_id: str,
    *,
    mode: str,
    task: str,
    preset_name: str,
    prompt: str,
    seed: int,
    num_inference_steps: int | None = None,
    duration_seconds: float | None = None,
    short_edge: int | None = None,
    aspect_ratio: str | None = None,
) -> dict[str, Any]:
    now = time.time()
    return {
        "job_id": job_id,
        "status": JobStatus.queued.value,
        "phase": JobPhase.created.value,
        "created_at": now,
        "mode": mode,
        "task": task,
        "preset_name": preset_name,
        "prompt": prompt,
        "seed": seed,
        "num_inference_steps": num_inference_steps,
        "duration_seconds": duration_seconds,
        "short_edge": short_edge,
        "aspect_ratio": aspect_ratio,
        "first_frame": None,
        "last_frame": None,
        "function_call_id": None,
        "output_path": None,
        "error": None,
        "volume_load_seconds": None,
        "events": [
            {
                "phase": JobPhase.created.value,
                "ts": now,
                "seconds_from_created": 0.0,
                "detail": {},
            }
        ],
    }


def apply_phase(
    record: dict[str, Any],
    phase: JobPhase,
    *,
    detail: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    updated = deepcopy(record)
    created_at = float(updated["created_at"])
    event = {
        "phase": phase.value,
        "ts": time.time(),
        "seconds_from_created": round(time.time() - created_at, 3),
        "detail": detail or {},
    }
    updated["events"].append(event)
    updated["phase"] = phase.value
    updated["status"] = PHASE_TO_STATUS[phase].value
    if extra:
        updated.update(extra)
    return updated


class MemoryJobStore:
    def __init__(self) -> None:
        self._records: dict[str, dict[str, Any]] = {}

    def create(self, record: dict[str, Any]) -> dict[str, Any]:
        job_id = record["job_id"]
        self._records[job_id] = deepcopy(record)
        return deepcopy(self._records[job_id])

    def get(self, job_id: str) -> dict[str, Any] | None:
        record = self._records.get(job_id)
        return deepcopy(record) if record is not None else None

    def append(
        self,
        job_id: str,
        phase: JobPhase,
        *,
        detail: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
        persist_volume: bool = False,
    ) -> dict[str, Any]:
        del persist_volume
        current = self._records[job_id]
        updated = apply_phase(current, phase, detail=detail, extra=extra)
        self._records[job_id] = updated
        return deepcopy(updated)

    def update(self, job_id: str, fields: dict[str, Any]) -> dict[str, Any]:
        self._records[job_id].update(fields)
        return deepcopy(self._records[job_id])


class DictVolumeJobStore:
    def __init__(
        self,
        mapping: Any,
        media_root: Path = MEDIA_ROOT,
        commit: Any | None = None,
    ) -> None:
        self._mapping = mapping
        self._media_root = media_root
        self._commit = commit

    def _path(self, job_id: str) -> Path:
        return self._media_root / "jobs" / job_id / "job.json"

    def _write_volume(self, record: dict[str, Any]) -> None:
        path = self._path(record["job_id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
        if self._commit is not None:
            self._commit()

    def create(self, record: dict[str, Any]) -> dict[str, Any]:
        self._mapping[record["job_id"]] = record
        self._write_volume(record)
        return deepcopy(record)

    def get(self, job_id: str) -> dict[str, Any] | None:
        try:
            record = self._mapping[job_id]
        except KeyError:
            path = self._path(job_id)
            if not path.is_file():
                return None
            return json.loads(path.read_text(encoding="utf-8"))
        return deepcopy(record)

    def append(
        self,
        job_id: str,
        phase: JobPhase,
        *,
        detail: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
        persist_volume: bool = False,
    ) -> dict[str, Any]:
        current = self.get(job_id)
        if current is None:
            raise KeyError(job_id)
        updated = apply_phase(current, phase, detail=detail, extra=extra)
        self._mapping[job_id] = updated
        if persist_volume or phase in {
            JobPhase.persisted,
            JobPhase.succeeded,
            JobPhase.failed,
            JobPhase.cancelled,
        }:
            self._write_volume(updated)
        return deepcopy(updated)

    def update(self, job_id: str, fields: dict[str, Any]) -> dict[str, Any]:
        current = self.get(job_id)
        if current is None:
            raise KeyError(job_id)
        current.update(fields)
        self._mapping[job_id] = current
        return deepcopy(current)


_STORE: JobStore | None = None


def production_store() -> JobStore:
    global _STORE
    if _STORE is not None:
        return _STORE
    import modal

    from backend.constants import MEDIA_VOLUME_NAME

    mapping = modal.Dict.from_name(JOBS_DICT_NAME, create_if_missing=True)
    volume = modal.Volume.from_name(MEDIA_VOLUME_NAME, create_if_missing=True)
    _STORE = DictVolumeJobStore(mapping, MEDIA_ROOT, commit=volume.commit)
    return _STORE


def set_store(store: JobStore | None) -> None:
    global _STORE
    _STORE = store
