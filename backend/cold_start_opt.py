"""Cold-start helpers: page-cache prefetch, raw Volume IO, and startup log phases.

These helpers never call CUDA or torch.load. Prefetch only opens safetensors and
reads them into the OS page cache so a later SGLang loader can hit local memory.
"""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

PREFETCH_FLAG_NAME = "h3_prefetch_weights"
PREFETCH_ENV = "H3_PREFETCH_WEIGHTS"
PREFETCH_WORKERS_ENV = "H3_PREFETCH_WORKERS"
DEFAULT_PREFETCH_WORKERS = 16
READ_CHUNK_BYTES = 8 * 1024 * 1024
SGLANG_STARTUP_LOG = Path("/tmp/h3-sglang-startup.log")

FL2VA_COMPONENTS = ("text_encoder", "transformer", "video_vae", "audio_vae")

PHASE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("fork_child_start", re.compile(r'"phase": "fork_child_start"')),
    ("cli_import_done", re.compile(r'"phase": "cli_import_done"')),
    ("dispatch_launch", re.compile(r'"phase": "dispatch_launch"')),
    ("pipeline_modules", re.compile(r"Loading pipeline modules", re.I)),
    ("scheduler_bound", re.compile(r"\bScheduler\b.*(start|ready|bound)|Starting scheduler", re.I)),
    ("cuda_ready", re.compile(r"\bcuda:0\b|Initializing CUDA|CUDA.*(init|available)", re.I)),
    ("load_order", re.compile(r"Memory-aware component load order", re.I)),
    ("load_text_encoder", re.compile(r"component: text_encoder|Loading.*text_encoder|Loaded text_encoder", re.I)),
    ("load_transformer", re.compile(r"component: transformer|Loading.*transformer|Loaded transformer", re.I)),
    ("load_video_vae", re.compile(r"component: video_vae|Loading.*video_vae|Loaded video_vae", re.I)),
    ("load_audio_vae", re.compile(r"component: audio_vae|Loading.*audio_vae|Loaded audio_vae", re.I)),
    ("health_listen", re.compile(r"Uvicorn running|Application startup complete|Listening on", re.I)),
)


def prefetch_workers() -> int:
    raw = os.environ.get(PREFETCH_WORKERS_ENV, str(DEFAULT_PREFETCH_WORKERS))
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_PREFETCH_WORKERS
    return max(1, min(value, 32))


def parse_bool_flag(value: str | None) -> bool | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off", ""}:
        return False
    return None


def prefetch_enabled(flag_path: Path | None = None) -> bool:
    env_value = parse_bool_flag(os.environ.get(PREFETCH_ENV))
    if env_value is not None:
        return env_value
    if flag_path is None:
        return False
    try:
        return flag_path.read_text(encoding="utf-8").strip() == "1"
    except FileNotFoundError:
        return False


def write_prefetch_flag(flag_path: Path, enabled: bool) -> None:
    flag_path.parent.mkdir(parents=True, exist_ok=True)
    flag_path.write_text("1" if enabled else "0", encoding="utf-8")


def fl2va_weight_files(model_root: Path) -> dict[str, list[Path]]:
    root = model_root / "FL2VA"
    groups: dict[str, list[Path]] = {}
    for name in FL2VA_COMPONENTS:
        directory = root / name
        if not directory.is_dir():
            groups[name] = []
            continue
        groups[name] = sorted(
            path for path in directory.rglob("*.safetensors") if path.is_file()
        )
    return groups


def flatten_weight_files(
    groups: dict[str, list[Path]], components: Iterable[str] | None = None
) -> list[Path]:
    names = tuple(components) if components is not None else FL2VA_COMPONENTS
    files: list[Path] = []
    for name in names:
        files.extend(groups.get(name, []))
    return files


def read_path_into_page_cache(
    path: Path, chunk_size: int = READ_CHUNK_BYTES
) -> int:
    """Sequentially read a file so the kernel can populate page cache.

    Bytes are discarded immediately. This must not call torch or CUDA.
    """

    read_bytes = 0
    fd = os.open(path, os.O_RDONLY)
    try:
        while True:
            chunk = os.read(fd, chunk_size)
            if not chunk:
                break
            read_bytes += len(chunk)
    finally:
        os.close(fd)
    return read_bytes


def prefetch_paths(
    paths: list[Path],
    workers: int = DEFAULT_PREFETCH_WORKERS,
    chunk_size: int = READ_CHUNK_BYTES,
) -> dict[str, Any]:
    started = time.perf_counter()
    bytes_read = 0
    errors: list[str] = []
    if not paths:
        return {
            "files": 0,
            "bytes_read": 0,
            "seconds": 0.0,
            "gib_per_second": 0.0,
            "workers": workers,
            "errors": errors,
        }

    def _one(path: Path) -> int:
        return read_path_into_page_cache(path, chunk_size=chunk_size)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(_one, path): path for path in paths}
        for future in as_completed(futures):
            path = futures[future]
            try:
                bytes_read += future.result()
            except Exception as exc:  # noqa: BLE001 - record and keep reading
                errors.append(f"{path}: {type(exc).__name__}: {exc}")

    elapsed = time.perf_counter() - started
    gib = bytes_read / (1024**3)
    return {
        "files": len(paths),
        "bytes_read": bytes_read,
        "seconds": elapsed,
        "gib_per_second": (gib / elapsed) if elapsed else 0.0,
        "workers": workers,
        "errors": errors,
    }


def prefetch_model_shards(
    model_root: Path,
    workers: int | None = None,
    components: Iterable[str] | None = None,
) -> dict[str, Any]:
    groups = fl2va_weight_files(model_root)
    paths = flatten_weight_files(groups, components)
    result = prefetch_paths(paths, workers=workers or prefetch_workers())
    result["components"] = {
        name: {
            "files": len(files),
            "bytes": sum(path.stat().st_size for path in files),
        }
        for name, files in groups.items()
        if components is None or name in set(components)
    }
    result["model_root"] = str(model_root)
    return result


def measure_raw_io(
    model_root: Path,
    worker_counts: tuple[int, ...] = (1, 8, 16),
) -> dict[str, Any]:
    """Benchmark concurrent safetensors reads. Later runs may be cache-warm."""

    groups = fl2va_weight_files(model_root)
    transformer = groups.get("transformer", [])
    all_files = flatten_weight_files(groups)
    measurements: list[dict[str, Any]] = []
    for workers in worker_counts:
        item = prefetch_paths(transformer, workers=workers)
        item["label"] = "transformer"
        measurements.append(item)
    all_item = prefetch_paths(all_files, workers=max(worker_counts) if worker_counts else 16)
    all_item["label"] = "all_fl2va_components"
    measurements.append(all_item)
    return {
        "model_root": str(model_root),
        "transformer_files": len(transformer),
        "all_files": len(all_files),
        "note": (
            "worker_counts run in order against the same files; 8/16-thread "
            "results may be warmer than the first 1-thread pass"
        ),
        "measurements": measurements,
    }


def _json_payload(line: str) -> dict[str, Any] | None:
    text = line.strip()
    if not text.startswith("{"):
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def parse_startup_log(text: str) -> dict[str, Any]:
    """Extract first-seen startup phases from a teed SGLang log."""

    phases: dict[str, dict[str, Any]] = {}
    inherited: bool | None = None
    cuda_initialized: bool | None = None
    child_pid: int | None = None

    for index, raw_line in enumerate(text.splitlines()):
        payload = _json_payload(raw_line)
        if payload is not None:
            phase_name = payload.get("phase")
            if isinstance(phase_name, str) and phase_name not in phases:
                seconds = payload.get("seconds")
                phases[phase_name] = {
                    "line": index + 1,
                    "seconds": float(seconds) if isinstance(seconds, (int, float)) else None,
                    "source": "json",
                    "detail": {
                        key: payload[key]
                        for key in payload
                        if key not in {"phase"}
                    },
                }
            if "serving_runtime_inherited" in payload:
                inherited = bool(payload["serving_runtime_inherited"])
            if "cuda_initialized" in payload:
                cuda_initialized = bool(payload["cuda_initialized"])
            if "pid" in payload and child_pid is None:
                try:
                    child_pid = int(payload["pid"])
                except (TypeError, ValueError):
                    child_pid = None

        for name, pattern in PHASE_PATTERNS:
            if name in phases:
                continue
            if pattern.search(raw_line):
                phases[name] = {
                    "line": index + 1,
                    "seconds": None,
                    "source": "regex",
                    "detail": raw_line.strip()[:300],
                }
                break

    return {
        "phases": phases,
        "serving_runtime_inherited": inherited,
        "cuda_initialized_at_fork": cuda_initialized,
        "child_pid": child_pid,
        "line_count": text.count("\n") + (1 if text and not text.endswith("\n") else 0),
    }


class TeeStream:
    """Duplicate writes to stdout/stderr and a startup log file."""

    def __init__(self, *streams: Any) -> None:
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            try:
                stream.flush()
            except Exception:
                pass
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            try:
                stream.flush()
            except Exception:
                pass

    def fileno(self) -> int:
        return self.streams[0].fileno()
