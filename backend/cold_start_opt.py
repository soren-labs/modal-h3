"""Cold-start helpers: page-cache prefetch, raw Volume IO, and startup log phases.

These helpers never call CUDA or torch.load. Prefetch only opens safetensors and
reads them into the OS page cache so a later SGLang loader can hit local memory.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

PREFETCH_FLAG_NAME = "h3_prefetch_weights"
PREFETCH_ENV = "H3_PREFETCH_WEIGHTS"
PREFETCH_WORKERS_ENV = "H3_PREFETCH_WORKERS"
ADALN_CACHE_FLAG_NAME = "h3_adaln_cache"
ADALN_CACHE_ENV = "H3_ADALN_CACHE"
DEFAULT_PREFETCH_WORKERS = 16
READ_CHUNK_BYTES = 8 * 1024 * 1024
SGLANG_STARTUP_LOG = Path("/tmp/h3-sglang-startup.log")
ADALN_SKIP_BYTES_THRESHOLD = 20 * 1024**3
ADALN_KEY_SUBSTRING = ".adaln_proj.linear."
SERVING_RUNTIME_MODULE = "sglang.multimodal_gen.runtime.launch_server"

FL2VA_COMPONENTS = ("text_encoder", "transformer", "video_vae", "audio_vae")

# JSON worker/fork phases are authoritative. Regex only covers non-JSON log
# lines so a dumped server_args blob cannot be mistaken for component loads.
PHASE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pipeline_modules", re.compile(r"Loading pipeline modules", re.I)),
    ("scheduler_bound", re.compile(r"Starting scheduler process|Scheduler loop started", re.I)),
    ("load_order", re.compile(r"Memory-aware component load order", re.I)),
    ("health_listen", re.compile(r"Uvicorn running|Application startup complete", re.I)),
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


def adaln_cache_enabled(flag_path: Path | None = None) -> bool:
    env_value = parse_bool_flag(os.environ.get(ADALN_CACHE_ENV))
    if env_value is not None:
        return env_value
    if flag_path is None:
        return False
    try:
        return flag_path.read_text(encoding="utf-8").strip() == "1"
    except FileNotFoundError:
        return False


def write_adaln_cache_flag(flag_path: Path, enabled: bool) -> None:
    flag_path.parent.mkdir(parents=True, exist_ok=True)
    flag_path.write_text("1" if enabled else "0", encoding="utf-8")


def adaln_cache_filename(num_inference_steps: int, mode: str = "t2va") -> str:
    return f"minimax-h3-fl2va-adaln-{mode}-{num_inference_steps}step.safetensors"


def minimax_h3_adaln_key_filter(name: str) -> bool:
    """Keep checkpoint keys that are not AdaLN projection weights."""

    return ADALN_KEY_SUBSTRING not in name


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


def _safetensors_header_nbytes(path: Path) -> dict[str, int]:
    """Read per-tensor byte sizes from a safetensors header without loading data."""

    with path.open("rb") as handle:
        header_len = int.from_bytes(handle.read(8), "little")
        header = json.loads(handle.read(header_len))
    sizes: dict[str, int] = {}
    for name, info in header.items():
        if name == "__metadata__" or not isinstance(info, dict):
            continue
        offsets = info.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2:
            continue
        sizes[name] = int(offsets[1]) - int(offsets[0])
    return sizes


def account_adaln_skip(model_root: Path) -> dict[str, Any]:
    """Count transformer bytes that `--minimax-h3-adaln-cache-path` would skip."""

    transformer = model_root / "FL2VA" / "transformer"
    index_path = transformer / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index.get("weight_map") or {}
    shards = sorted(path for path in transformer.glob("*.safetensors") if path.is_file())
    per_file: list[dict[str, Any]] = []
    skipped_bytes = 0
    kept_bytes = 0
    skipped_tensors = 0
    kept_tensors = 0
    fully_skipped_files = 0
    for shard in shards:
        sizes = _safetensors_header_nbytes(shard)
        skip = 0
        keep = 0
        skip_n = 0
        keep_n = 0
        for name, nbytes in sizes.items():
            if minimax_h3_adaln_key_filter(name):
                keep += nbytes
                keep_n += 1
            else:
                skip += nbytes
                skip_n += 1
        if sizes and keep == 0:
            fully_skipped_files += 1
        skipped_bytes += skip
        kept_bytes += keep
        skipped_tensors += skip_n
        kept_tensors += keep_n
        per_file.append(
            {
                "file": shard.name,
                "bytes": shard.stat().st_size,
                "skipped_bytes": skip,
                "kept_bytes": keep,
                "skipped_tensors": skip_n,
                "kept_tensors": keep_n,
                "fully_skipped": bool(sizes) and keep == 0,
            }
        )
    total = skipped_bytes + kept_bytes
    return {
        "index": str(index_path),
        "weight_map_keys": len(weight_map),
        "files": len(shards),
        "skipped_bytes": skipped_bytes,
        "kept_bytes": kept_bytes,
        "skipped_gib": skipped_bytes / (1024**3),
        "kept_gib": kept_bytes / (1024**3),
        "skipped_tensors": skipped_tensors,
        "kept_tensors": kept_tensors,
        "fully_skipped_files": fully_skipped_files,
        "skip_ratio": (skipped_bytes / total) if total else 0.0,
        "meets_build_threshold": skipped_bytes >= ADALN_SKIP_BYTES_THRESHOLD,
        "threshold_bytes": ADALN_SKIP_BYTES_THRESHOLD,
        "per_file": per_file,
    }


def inventory_compile_cache(root: Path) -> dict[str, Any]:
    """Count small JIT artifacts without reading model weights."""

    names = (
        "sglang",
        "sgl-diffusion",
        "inductor",
        "triton",
        "cuda",
        "flashinfer",
        "xdg",
    )
    directories: dict[str, dict[str, Any]] = {}
    total_files = 0
    total_bytes = 0
    for name in names:
        path = root / name
        files = 0
        nbytes = 0
        if path.is_dir():
            for item in path.rglob("*"):
                if item.is_file():
                    files += 1
                    nbytes += item.stat().st_size
        directories[name] = {
            "path": str(path),
            "exists": path.is_dir(),
            "files": files,
            "bytes": nbytes,
        }
        total_files += files
        total_bytes += nbytes
    adaln_files = sorted(
        str(path.name)
        for path in root.glob("minimax-h3-fl2va-adaln-*.safetensors")
        if path.is_file()
    )
    return {
        "root": str(root),
        "directories": directories,
        "total_files": total_files,
        "total_bytes": total_bytes,
        "adaln_cache_files": adaln_files,
        "likely_cold_jit": total_files == 0,
    }


def probe_runai_loader() -> dict[str, Any]:
    """Inspect the multimodal RunAI streamer without loading 61GiB."""

    result: dict[str, Any] = {}
    try:
        from sglang.multimodal_gen.runtime.loader import weight_utils

        result["importable"] = True
        result["has_runai_model_streamer"] = bool(
            getattr(weight_utils, "HAS_RUNAI_MODEL_STREAMER", False)
        )
        env_flag = getattr(
            getattr(weight_utils, "envs", None),
            "SGLANG_USE_RUNAI_MODEL_STREAMER",
            None,
        )
        result["sglang_use_runai_model_streamer"] = env_flag
        result["env_SGLANG_USE_RUNAI_MODEL_STREAMER"] = os.environ.get(
            "SGLANG_USE_RUNAI_MODEL_STREAMER"
        )
        source = inspect_optional_source(weight_utils.safetensors_weights_iterator)
        result["key_filter_disables_runai"] = (
            "key_filter is not None" in source
            and "use_runai_model_streamer = False" in source
        )
        result["clones_streamed_tensors"] = "clone().detach()" in source
        result["default_clone_streamed_tensors"] = (
            "clone_streamed_tensors: bool = True" in source
        )
        try:
            from runai_model_streamer import SafetensorsStreamer

            params = list(
                __import__("inspect").signature(SafetensorsStreamer.__init__).parameters
            )
            result["streamer_init_params"] = params
            result["streamer_has_concurrency_param"] = "concurrency" in params
        except Exception as exc:  # noqa: BLE001
            result["streamer_error"] = f"{type(exc).__name__}: {exc}"
        result["llm_load_format_does_not_apply"] = True
    except Exception as exc:  # noqa: BLE001
        result = {"importable": False, "error": f"{type(exc).__name__}: {exc}"}
    return result


def inspect_optional_source(obj: Any) -> str:
    try:
        import inspect

        return inspect.getsource(obj)
    except Exception:
        return ""


def _probe_reimport_child(writer: Any, label: str) -> None:
    already = SERVING_RUNTIME_MODULE in sys.modules
    started = time.perf_counter()
    import importlib

    importlib.import_module(SERVING_RUNTIME_MODULE)
    import_seconds = time.perf_counter() - started
    try:
        import torch

        cuda_initialized = bool(torch.cuda.is_initialized())
        cuda_available = bool(torch.cuda.is_available())
    except Exception:
        cuda_initialized = None
        cuda_available = None
    writer.send(
        {
            "label": label,
            "pid": os.getpid(),
            "already_in_sys_modules": already,
            "import_seconds": import_seconds,
            "cuda_initialized": cuda_initialized,
            "cuda_available": cuda_available,
        }
    )
    writer.close()


def measure_spawn_vs_forkserver(timeout: float = 300.0) -> dict[str, Any]:
    """Time spawn re-import vs forkserver preload. Must not initialize CUDA."""

    import multiprocessing

    parent_preloaded = SERVING_RUNTIME_MODULE in sys.modules
    results: dict[str, Any] = {"parent_preloaded": parent_preloaded}

    spawn_ctx = multiprocessing.get_context("spawn")
    reader, writer = spawn_ctx.Pipe(duplex=False)
    started = time.perf_counter()
    process = spawn_ctx.Process(
        target=_probe_reimport_child, args=(writer, "spawn"), daemon=True
    )
    process.start()
    writer.close()
    if not reader.poll(timeout):
        process.terminate()
        process.join(timeout=5)
        results["spawn"] = {"error": f"timed out after {timeout:.0f}s"}
    else:
        results["spawn"] = reader.recv()
        results["spawn"]["wall_seconds"] = time.perf_counter() - started
        process.join(timeout=10)
        results["spawn"]["exitcode"] = process.exitcode
    reader.close()

    try:
        multiprocessing.set_forkserver_preload(
            ["sglang", SERVING_RUNTIME_MODULE]
        )
    except Exception as exc:  # noqa: BLE001
        results["forkserver_preload_error"] = f"{type(exc).__name__}: {exc}"
    fork_ctx = multiprocessing.get_context("forkserver")
    reader, writer = fork_ctx.Pipe(duplex=False)
    started = time.perf_counter()
    process = fork_ctx.Process(
        target=_probe_reimport_child, args=(writer, "forkserver"), daemon=True
    )
    process.start()
    writer.close()
    if not reader.poll(timeout):
        process.terminate()
        process.join(timeout=5)
        results["forkserver"] = {"error": f"timed out after {timeout:.0f}s"}
    else:
        results["forkserver"] = reader.recv()
        results["forkserver"]["wall_seconds"] = time.perf_counter() - started
        process.join(timeout=10)
        results["forkserver"]["exitcode"] = process.exitcode
    reader.close()

    spawn_import = (results.get("spawn") or {}).get("import_seconds")
    fork_import = (results.get("forkserver") or {}).get("import_seconds")
    fork_cuda = (results.get("forkserver") or {}).get("cuda_initialized")
    results["forkserver_cuda_safe"] = fork_cuda is False
    results["forkserver_reuses_import"] = bool(
        isinstance(spawn_import, (int, float))
        and isinstance(fork_import, (int, float))
        and fork_import < max(1.0, 0.25 * spawn_import)
    )
    return results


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
            if (
                "serving_runtime_inherited" in payload
                and payload.get("phase") in {"fork_child_start", "cli_import_done", "parent_restore", None}
            ):
                inherited = bool(payload["serving_runtime_inherited"])
            if "cuda_initialized" in payload and payload.get("phase") in {
                "fork_child_start",
                "parent_restore",
            }:
                cuda_initialized = bool(payload["cuda_initialized"])
            if (
                child_pid is None
                and payload.get("phase") in {"fork_child_start", "spawn_child_start"}
                and "pid" in payload
            ):
                try:
                    child_pid = int(payload["pid"])
                except (TypeError, ValueError):
                    child_pid = None
            continue

        stripped = raw_line.strip()
        if stripped.startswith("server_args:") or '"model_path"' in stripped[:200]:
            continue

        for name, pattern in PHASE_PATTERNS:
            if name in phases:
                continue
            if pattern.search(raw_line):
                phases[name] = {
                    "line": index + 1,
                    "seconds": None,
                    "source": "regex",
                    "detail": stripped[:300],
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
