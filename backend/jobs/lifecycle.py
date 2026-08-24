from __future__ import annotations

from enum import StrEnum

from backend.generation import PRESET_TO_MODE

__all__ = [
    "JobStatus",
    "JobPhase",
    "TERMINAL_PHASES",
    "PHASE_TO_STATUS",
    "PRESET_TO_MODE",
]


class JobStatus(StrEnum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"


class JobPhase(StrEnum):
    created = "created"
    assets_ready = "assets_ready"
    inference_spawned = "inference_spawned"
    worker_scheduling = "worker_scheduling"
    worker_restore = "worker_restore"
    worker_ready = "worker_ready"
    generating = "generating"
    fetching_output = "fetching_output"
    persisted = "persisted"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"


TERMINAL_PHASES = {
    JobPhase.succeeded,
    JobPhase.failed,
    JobPhase.cancelled,
}

PHASE_TO_STATUS = {
    JobPhase.created: JobStatus.queued,
    JobPhase.assets_ready: JobStatus.queued,
    JobPhase.inference_spawned: JobStatus.queued,
    JobPhase.worker_scheduling: JobStatus.running,
    JobPhase.worker_restore: JobStatus.running,
    JobPhase.worker_ready: JobStatus.running,
    JobPhase.generating: JobStatus.running,
    JobPhase.fetching_output: JobStatus.running,
    JobPhase.persisted: JobStatus.running,
    JobPhase.succeeded: JobStatus.succeeded,
    JobPhase.failed: JobStatus.failed,
    JobPhase.cancelled: JobStatus.cancelled,
}
