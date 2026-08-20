from __future__ import annotations

from typing import Any

from backend.jobs.lifecycle import JobPhase, PRESET_TO_MODE
from backend.jobs.store import JobStore, new_record
from backend.modules.media import save_job_asset


def submit_generate(
    store: JobStore,
    *,
    job_id: str,
    prompt: str,
    task: str,
    preset_name: str,
    seed: int,
    first_frame: bytes | None,
    last_frame: bytes | None,
    first_filename: str | None,
    last_filename: str | None,
    dry_run: bool,
) -> dict[str, Any]:
    mode = PRESET_TO_MODE[preset_name]
    record = store.create(
        new_record(
            job_id,
            mode=mode,
            task=task,
            preset_name=preset_name,
            prompt=prompt,
            seed=seed,
        )
    )
    extra: dict[str, Any] = {}
    if first_frame:
        extra["first_frame"] = save_job_asset(
            job_id, first_filename or "first.png", first_frame
        )
    if last_frame:
        extra["last_frame"] = save_job_asset(
            job_id, last_filename or "last.png", last_frame
        )
    if extra:
        record = store.append(
            job_id, JobPhase.assets_ready, extra=extra, persist_volume=True
        )
    if dry_run:
        return _finish_dry_run(store, job_id)
    return _spawn_inference(store, record)


def _spawn_inference(store: JobStore, record: dict[str, Any]) -> dict[str, Any]:
    import modal

    from backend.constants import APP_NAME

    worker_cls = modal.Cls.from_name(APP_NAME, "H3Worker")
    worker = worker_cls(mode=record["mode"])
    call = worker.generate.spawn(
        preset_name=record["preset_name"],
        task=record["task"],
        prompt=record["prompt"],
        seed=int(record["seed"]),
        first_frame=record.get("first_frame"),
        last_frame=record.get("last_frame"),
        job_id=record["job_id"],
    )
    return store.append(
        record["job_id"],
        JobPhase.inference_spawned,
        extra={"function_call_id": call.object_id},
        persist_volume=True,
    )


def _finish_dry_run(store: JobStore, job_id: str) -> dict[str, Any]:
    store.append(job_id, JobPhase.inference_spawned, extra={"function_call_id": "dry-run"})
    store.append(
        job_id,
        JobPhase.worker_restore,
        extra={"volume_load_seconds": 0.0},
        detail={"dry_run": True},
    )
    store.append(job_id, JobPhase.worker_ready, detail={"dry_run": True})
    store.append(job_id, JobPhase.generating, detail={"dry_run": True})
    fake = f"jobs/{job_id}/video.mp4"
    return store.append(
        job_id,
        JobPhase.succeeded,
        extra={"output_path": fake},
        detail={"dry_run": True},
        persist_volume=True,
    )


def cancel_generate(store: JobStore, job_id: str) -> dict[str, Any] | None:
    record = store.get(job_id)
    if record is None:
        return None
    call_id = record.get("function_call_id")
    if call_id and call_id != "dry-run":
        import modal

        modal.FunctionCall.from_id(call_id).cancel()
    return store.append(job_id, JobPhase.cancelled, persist_volume=True)
