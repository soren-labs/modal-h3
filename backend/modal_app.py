import hashlib
import importlib
import json
import os
import resource
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

import modal

from backend.cold_start_opt import (
    ADALN_CACHE_FLAG_NAME,
    PREFETCH_FLAG_NAME,
    SGLANG_STARTUP_LOG,
    TeeStream,
    adaln_cache_enabled,
    adaln_cache_filename,
    explain_startup_gaps,
    inventory_compile_cache,
    parse_startup_log,
    prefetch_enabled,
    prefetch_model_shards,
    prefetch_workers,
)
from backend.startup_instrumentation import (
    ServerThread,
    cuda_is_initialized,
    emit_phase,
    install_inprocess_monolithic_launch,
)
from backend.constants import (
    APP_NAME,
    COMPILE_VOLUME_NAME,
    MEDIA_VOLUME_NAME,
    MODEL_VOLUME_NAME,
)
from backend.generation import (
    PRESETS,
    ModeName,
    Preset,
    PresetName,
    TaskName,
)

MODEL_MOUNT = Path("/models")
MEDIA_MOUNT = Path("/media")
MODEL_ROOT = MODEL_MOUNT / "MiniMax-H3"
LORA_ROOT = MODEL_MOUNT / "loras" / "minimax-h3-turbo"
COMPILE_CACHE_MOUNT = Path("/modal-volumes/h3-compile-cache")
PREFETCH_FLAG_PATH = COMPILE_CACHE_MOUNT / PREFETCH_FLAG_NAME
ADALN_CACHE_FLAG_PATH = COMPILE_CACHE_MOUNT / ADALN_CACHE_FLAG_NAME
ADALN_CACHE_T2VA_FAST = COMPILE_CACHE_MOUNT / adaln_cache_filename(21, "t2va")

MODEL_REPO = "MiniMaxAI/MiniMax-H3"
MODEL_REVISION = "42ed227ee7df40d41602854ae760620d6eb651fe"
LORA_REPO = "larryvrh/MiniMax-H3-Turbo-Lora"
LORA_REVISION = "43a74557ac3f6539db8e0f2a959d03feb7a81480"
LORA_FILE = "minimax_h3_turbo_v4_step600_ema.safetensors"
LORA_NICKNAME = "h3-turbo-v4"

# This exact dated image is used because Modal B300 requires a CUDA 13 image.
# The stable SGLang v0.5.17 images currently stop at CUDA 13.0.
SGLANG_IMAGE = (
    "lmsysorg/sglang:nightly-dev-cu13-20260817-d91c3682"
    "@sha256:fa8774dd128600a09fd6d46670b06fb69a55dac8a3881e50ccf0916a45eb39af"
)

SGLANG_PORT = 30010
SGLANG_BASE_URL = f"http://127.0.0.1:{SGLANG_PORT}"
SERVING_RUNTIME_MODULE = "sglang.multimodal_gen.runtime.launch_server"

GPU_TYPE = "B300"
GPU_COUNT = 1
WORKER_CPU_CORES = 32.0
WORKER_MEMORY_MIB = 256 * 1024
WORKER_EPHEMERAL_DISK_MIB = 512 * 1024
WORKER_STARTUP_TIMEOUT_SECONDS = 60 * 60
WORKER_TIMEOUT_SECONDS = 60 * 60

# Phase 0 callers should set this explicitly while measuring cold/warm starts.
KEEP_WARM_SECONDS = int(os.environ.get("H3_KEEP_WARM_SECONDS", "600"))
# GPU snapshots hang this account on NCCL restore. Default is a CPU memory
# snapshot: snap=True never touches CUDA, snap=False revives CUDA on the B300.
ENABLE_GPU_SNAPSHOT = os.environ.get("H3_ENABLE_GPU_SNAPSHOT", "0").lower() in {
    "1",
    "true",
    "yes",
}

model_volume = modal.Volume.from_name(MODEL_VOLUME_NAME, create_if_missing=True)
media_volume = modal.Volume.from_name(MEDIA_VOLUME_NAME, create_if_missing=True)
compile_volume = modal.Volume.from_name(
    COMPILE_VOLUME_NAME, create_if_missing=True
)

download_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ca-certificates", "git")
    .uv_pip_install("huggingface_hub[hf_xet]==0.35.3")
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }
    )
)

runtime_image = (
    modal.Image.from_registry(SGLANG_IMAGE)
    .entrypoint([])
    .apt_install("curl", "ffmpeg", "jq")
    # Keep the SGLang image's internally matched Transformers/Hub versions.
    .uv_pip_install("httpx==0.28.1")
    .env(
        {
            "TORCHINDUCTOR_COMPILE_THREADS": "1",
            # xformers import otherwise calls torch.cuda.get_device_capability
            # during CPU snapshots and poisons restore (0 GPUs).
            "XFORMERS_ENABLE_TRITON": "1",
            # Bake the deploy-time flag into the image so the remote worker
            # matches the decorator. Local os.environ is not visible remotely.
            "H3_ENABLE_GPU_SNAPSHOT": "1" if ENABLE_GPU_SNAPSHOT else "0",
        }
    )
)

app = modal.App(APP_NAME)


def _manifest_payload() -> dict[str, Any]:
    return {
        "schema": 1,
        "model_repo": MODEL_REPO,
        "model_revision": MODEL_REVISION,
        "model_variant": "fl2va",
        "lora_repo": LORA_REPO,
        "lora_revision": LORA_REVISION,
        "lora_file": LORA_FILE,
        "sglang_image": SGLANG_IMAGE,
    }


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _validate_model_tree(root: Path = MODEL_ROOT) -> dict[str, Any]:
    required = [
        root / "model_index.json",
        root / "FL2VA" / "model_index.json",
        root / "FL2VA" / "processor" / "preprocessor_config.json",
        root / "FL2VA" / "text_encoder" / "model.safetensors.index.json",
        root / "FL2VA" / "transformer" / "model.safetensors.index.json",
        root / "FL2VA" / "video_vae" / "source" / "model.safetensors",
        root / "FL2VA" / "audio_vae" / "model.safetensors",
        LORA_ROOT / LORA_FILE,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"Model Volume is incomplete; missing: {missing}")

    transformer_shards = sorted((root / "FL2VA" / "transformer").glob("*.safetensors"))
    text_encoder_shards = sorted(
        (root / "FL2VA" / "text_encoder").glob("*.safetensors")
    )
    if len(transformer_shards) < 13:
        raise RuntimeError(
            f"Expected at least 13 transformer shards, found {len(transformer_shards)}"
        )
    if len(text_encoder_shards) < 14:
        raise RuntimeError(
            f"Expected at least 14 text encoder shards, found {len(text_encoder_shards)}"
        )

    manifest = _read_json(root / ".modal-h3-manifest.json")
    expected_manifest = _manifest_payload()
    if manifest != expected_manifest:
        raise RuntimeError(
            "Model Volume manifest does not match the pinned deployment: "
            f"expected={expected_manifest}, actual={manifest}"
        )

    return {
        "model_root": str(root),
        "model_bytes": _directory_size(root),
        "lora_bytes": (LORA_ROOT / LORA_FILE).stat().st_size,
        "transformer_shards": len(transformer_shards),
        "text_encoder_shards": len(text_encoder_shards),
        "manifest": manifest,
    }


def _validate_worker_model_tree(mode: ModeName, root: Path = MODEL_ROOT) -> dict[str, Any]:
    """Fast startup validation that never walks or reads the large weight shards."""

    required = [
        root / "model_index.json",
        root / "FL2VA" / "model_index.json",
        root / "FL2VA" / "processor" / "preprocessor_config.json",
        root / "FL2VA" / "text_encoder" / "model.safetensors.index.json",
        root / "FL2VA" / "transformer" / "model.safetensors.index.json",
        root / "FL2VA" / "video_vae" / "source" / "model.safetensors",
        root / "FL2VA" / "audio_vae" / "model.safetensors",
    ]
    if mode == "turbo":
        required.append(LORA_ROOT / LORA_FILE)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"Model Volume is incomplete; missing: {missing}")
    return {
        "model_root": str(root),
        "mode": mode,
        "required_files": len(required),
    }


@app.function(
    image=download_image,
    volumes={str(MODEL_MOUNT): model_volume},
    cpu=8.0,
    memory=32 * 1024,
    timeout=8 * 60 * 60,
)
def prepare_models() -> dict[str, Any]:
    """Download only FL2VA and the pinned Turbo LoRA into the model Volume."""

    from huggingface_hub import snapshot_download

    expected_manifest = _manifest_payload()
    existing_manifest = _read_json(MODEL_ROOT / ".modal-h3-manifest.json")
    if existing_manifest == expected_manifest:
        return {"status": "already_prepared", **_validate_model_tree()}
    if MODEL_ROOT.exists() or LORA_ROOT.exists():
        raise RuntimeError(
            "A different or incomplete model snapshot already exists. "
            "Move it aside explicitly before rerunning; this function will not overwrite it."
        )

    staging_id = uuid.uuid4().hex
    staging_root = MODEL_MOUNT / ".staging" / staging_id
    staging_model = staging_root / "MiniMax-H3"
    staging_lora = staging_root / "loras" / "minimax-h3-turbo"
    staging_model.parent.mkdir(parents=True, exist_ok=True)
    staging_lora.parent.mkdir(parents=True, exist_ok=True)

    try:
        snapshot_download(
            repo_id=MODEL_REPO,
            revision=MODEL_REVISION,
            local_dir=staging_model,
            allow_patterns=["model_index.json", "FL2VA/**"],
            max_workers=32,
        )
        snapshot_download(
            repo_id=LORA_REPO,
            revision=LORA_REVISION,
            local_dir=staging_lora,
            allow_patterns=[LORA_FILE],
            max_workers=8,
        )

        MODEL_ROOT.parent.mkdir(parents=True, exist_ok=True)
        LORA_ROOT.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging_model), str(MODEL_ROOT))
        shutil.move(str(staging_lora), str(LORA_ROOT))
        (MODEL_ROOT / ".modal-h3-manifest.json").write_text(
            json.dumps(expected_manifest, indent=2, sort_keys=True)
        )
        result = _validate_model_tree()
        model_volume.commit()
        return {"status": "prepared", **result}
    except BaseException:
        if MODEL_ROOT.exists() and not (MODEL_ROOT / ".modal-h3-manifest.json").exists():
            shutil.move(str(MODEL_ROOT), str(staging_root / "failed-MiniMax-H3"))
        if LORA_ROOT.exists() and not (MODEL_ROOT / ".modal-h3-manifest.json").exists():
            shutil.move(str(LORA_ROOT), str(staging_root / "failed-lora"))
        model_volume.commit()
        raise


@app.function(
    image=download_image,
    volumes={str(MODEL_MOUNT): model_volume.with_mount_options(read_only=True)},
    cpu=2.0,
    memory=8 * 1024,
    timeout=30 * 60,
)
def verify_models() -> dict[str, Any]:
    return _validate_model_tree()


@app.function(
    image=runtime_image,
    cpu=4.0,
    memory=16 * 1024,
    timeout=30 * 60,
)
def verify_runtime() -> dict[str, Any]:
    """Pull/build the serving image and verify it before requesting a GPU."""

    import importlib
    import platform

    import sglang
    import torch

    ffmpeg_version = subprocess.run(
        ["ffmpeg", "-version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()[0]
    multimodal_root = Path(sglang.__file__).parent / "multimodal_gen"
    direct_import_error = None
    try:
        importlib.import_module(
            "sglang.multimodal_gen.runtime.entrypoints.cli.serve"
        )
    except BaseException as exc:
        direct_import_error = f"{type(exc).__name__}: {exc}"

    isolated_import = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sglang.multimodal_gen.runtime.entrypoints.cli.serve; "
                "print('ok')"
            ),
        ],
        capture_output=True,
        text=True,
    )
    return {
        "python": platform.python_version(),
        "sglang": str(getattr(sglang, "__version__", "unknown")),
        "torch": str(torch.__version__),
        "torch_cuda": str(torch.version.cuda),
        "ffmpeg": ffmpeg_version,
        "image": SGLANG_IMAGE,
        "multimodal_root": str(multimodal_root),
        "multimodal_root_exists": multimodal_root.is_dir(),
        "multimodal_init_exists": (multimodal_root / "__init__.py").is_file(),
        "direct_import_error": direct_import_error,
        "isolated_import_returncode": isolated_import.returncode,
        "isolated_import_stdout": isolated_import.stdout.strip(),
        "isolated_import_stderr": isolated_import.stderr.strip(),
    }



@app.function(
    image=runtime_image,
    gpu=f"{GPU_TYPE}:{GPU_COUNT}",
    volumes={
        str(MODEL_MOUNT): model_volume.with_mount_options(read_only=True),
        str(COMPILE_CACHE_MOUNT): compile_volume,
    },
    cpu=WORKER_CPU_CORES,
    memory=WORKER_MEMORY_MIB,
    timeout=60 * 60,
)
def build_adaln_cache(
    num_inference_steps: int = 21,
    mode: str = "t2va",
) -> dict[str, Any]:
    """Build a CUDA AdaLN cache onto the compile-cache Volume. Does not snapshot weights."""

    output = COMPILE_CACHE_MOUNT / adaln_cache_filename(num_inference_steps, mode)
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    command = [
        sys.executable,
        "-m",
        "sglang.multimodal_gen.tools.build_minimax_h3_adaln_cache",
        "--transformer-path",
        str(MODEL_ROOT / "FL2VA" / "transformer"),
        "--output",
        str(output),
        "--model-variant",
        "fl2va",
        "--mode",
        mode,
        "--num-inference-steps",
        str(num_inference_steps),
        "--flow-shift",
        "12.0",
        "--audio-flow-shift",
        "3.0",
    ]
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "AdaLN cache build failed:\n"
            f"stdout:\n{completed.stdout[-4000:]}\n"
            f"stderr:\n{completed.stderr[-4000:]}"
        )
    compile_volume.commit()
    return {
        "output": str(output),
        "bytes": output.stat().st_size if output.is_file() else 0,
        "seconds": time.perf_counter() - started,
        "num_inference_steps": num_inference_steps,
        "mode": mode,
        "returncode": completed.returncode,
        "stdout_tail": completed.stdout[-2000:],
    }


def _compile_cache_snapshot() -> dict[str, Any]:
    return inventory_compile_cache(COMPILE_CACHE_MOUNT)


def _restore_server_argument_values(base_values: list[str]) -> tuple[list[str], dict[str, Any]]:
    """Append restore-time flags so snapshot-time argv stays weight-free."""

    values = list(base_values)
    cache_wanted = adaln_cache_enabled(ADALN_CACHE_FLAG_PATH)
    cache_exists = ADALN_CACHE_T2VA_FAST.is_file()
    enabled = cache_wanted and cache_exists
    if enabled:
        values.extend(["--minimax-h3-adaln-cache-path", str(ADALN_CACHE_T2VA_FAST)])
    info = {
        "adaln_cache_wanted": cache_wanted,
        "adaln_cache_exists": cache_exists,
        "adaln_cache_enabled": enabled,
        "adaln_cache_path": str(ADALN_CACHE_T2VA_FAST),
    }
    return values, info


def _http_json(
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    body = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        f"{SGLANG_BASE_URL}{path}",
        data=body,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise RuntimeError(f"SGLang {method} {path} failed: {exc.code} {detail}") from exc
    return json.loads(raw) if raw else {}


def _server_is_healthy() -> bool:
    try:
        with urllib.request.urlopen(f"{SGLANG_BASE_URL}/health", timeout=5) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError, TimeoutError):
        return False


def _collect_startup_phases(
    log_path: Path, seen: dict[str, dict[str, Any]], origin: float
) -> dict[str, Any]:
    if not log_path.is_file():
        return parse_startup_log("")
    parsed = parse_startup_log(log_path.read_text(errors="replace"))
    elapsed = time.monotonic() - origin
    for name, info in parsed.get("phases", {}).items():
        if name not in seen:
            record = dict(info)
            if record.get("seconds") is None:
                record["seconds"] = elapsed
            seen[name] = record
    parsed["phases"] = seen
    return parsed


def _wait_for_server_process(
    proc: Any,
    timeout: float,
    log_path: Path | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    deadline = started + timeout
    seen: dict[str, dict[str, Any]] = {}
    parsed: dict[str, Any] = {"phases": seen}
    while time.monotonic() < deadline:
        proc.join(timeout=0)
        if getattr(proc, "exitcode", None) is not None:
            error = getattr(proc, "error", None)
            extra = f": {error}" if error else ""
            raise RuntimeError(
                f"SGLang exited with code {proc.exitcode} before becoming healthy{extra}"
            )
        if log_path is not None:
            parsed = _collect_startup_phases(log_path, seen, started)
        if _server_is_healthy():
            emit_phase("health_ready", seconds=time.monotonic() - started)
            if log_path is not None:
                parsed = _collect_startup_phases(log_path, seen, started)
            parsed["health_ready_seconds"] = time.monotonic() - started
            parsed["phases"] = seen
            parsed["startup_gaps"] = explain_startup_gaps(parsed)
            return parsed
        time.sleep(0.5)
    if log_path is not None:
        parsed = _collect_startup_phases(log_path, seen, started)
        parsed["startup_gaps"] = explain_startup_gaps(parsed)
    raise TimeoutError(
        f"SGLang did not become healthy within {timeout:.0f}s; "
        f"phases={sorted(seen)}"
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _optional_sha256(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    return _sha256(path)


def _modal_container_id() -> str | None:
    return os.environ.get("MODAL_TASK_ID") or os.environ.get("MODAL_CONTAINER_ID") or None


def _gpu_device_name() -> str | None:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        return None
    return None


def _gpu_uuid() -> str | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:
        return None
    lines = result.stdout.strip().splitlines()
    if not lines:
        return None
    uuid_text = lines[0].strip()
    return uuid_text or None


def _peak_gpu_memory_gib() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated(0) / 1024**3, 3)
    except Exception:
        return None
    return None


_DENOISE_TIMING_KEYS = ("denoise_seconds", "denoise_time", "denoise_s", "denoise")
_DECODE_TIMING_KEYS = ("decode_seconds", "decode_time", "decode_s", "decode")
_SGLANG_TIMING_BAGS = ("stats", "timings", "metrics")


def _numeric_seconds(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _timing_bags(status: dict[str, Any]) -> list[dict[str, Any]]:
    bags = [status]
    for nest in _SGLANG_TIMING_BAGS:
        inner = status.get(nest)
        if not isinstance(inner, dict):
            continue
        bags.append(inner)
        for nested_nest in _SGLANG_TIMING_BAGS:
            deeper = inner.get(nested_nest)
            if isinstance(deeper, dict):
                bags.append(deeper)
    return bags


def _extract_timing(status: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for bag in _timing_bags(status):
        for key in keys:
            if key not in bag:
                continue
            seconds = _numeric_seconds(bag[key])
            if seconds is not None:
                return seconds
    return None


def _sglang_timings(status: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(status, dict):
        return {
            "denoise_seconds": None,
            "decode_seconds": None,
            "source": "sglang_status_missing",
        }
    denoise = _extract_timing(status, _DENOISE_TIMING_KEYS)
    decode = _extract_timing(status, _DECODE_TIMING_KEYS)
    if denoise is None and decode is None:
        return {
            "denoise_seconds": None,
            "decode_seconds": None,
            "source": "sglang_status_missing",
        }
    return {
        "denoise_seconds": denoise,
        "decode_seconds": decode,
        "source": "sglang_status",
    }


def _plan7_benchmark_fields(
    *,
    container: str | None,
    gpu_name: str | None,
    gpu_uuid: str | None,
    peak_gpu_memory_gib: float | None,
    first_frame_path: Path | None,
    last_frame_path: Path | None,
    sglang_status: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "container": container,
        "gpu": {"name": gpu_name, "uuid": gpu_uuid},
        "peak_gpu_memory_gib": peak_gpu_memory_gib,
        "input_hashes": {
            "first_frame": _optional_sha256(first_frame_path),
            "last_frame": _optional_sha256(last_frame_path),
        },
        "sglang_timings": _sglang_timings(sglang_status),
    }


def _ffprobe(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def _server_command(mode: ModeName) -> list[str]:
    command = [
        "sglang",
        "serve",
        "--model-path",
        str(MODEL_ROOT),
        "--model-variant",
        "fl2va",
        "--served-model-name",
        "minimax-h3-fl2va",
        "--num-gpus",
        "1",
        "--tp-size",
        "1",
        "--ulysses-degree",
        "1",
        "--performance-mode",
        "speed",
        "--direct-gpu-weight-loading",
        "--warmup-mode",
        "off",
        "--host",
        "127.0.0.1",
        "--port",
        str(SGLANG_PORT),
    ]
    if mode == "turbo":
        command.extend(
            [
                "--lora-path",
                str(LORA_ROOT),
                "--lora-weight-name",
                LORA_FILE,
                "--lora-nickname",
                LORA_NICKNAME,
                "--lora-scale",
                "1.0",
                "--lora-merge-mode",
                "dynamic",
            ]
        )
    return command


def _server_argument_values(mode: ModeName) -> list[str]:
    """Values after `sglang serve`, suitable for prepare_server_args()."""

    return _server_command(mode)[2:]


def _prepare_server_args_from_values(argument_values: list[str]) -> Any:
    """Build SGLang ServerArgs without depending on sys.argv from the parent.

    prepare_server_args() inspects sys.argv to decide which arguments were
    explicitly provided; in a fork child sys.argv points at the Modal entrypoint,
    so programmatic values would be dropped. Parse manually and mark the parsed
    names explicitly instead.
    """

    from sglang.multimodal_gen.runtime.server_args import ServerArgs
    from sglang.multimodal_gen.utils import FlexibleArgumentParser

    parser = FlexibleArgumentParser()
    ServerArgs.add_cli_args(parser)
    raw_args, unknown_args = parser.parse_known_args(argument_values)
    explicit = {
        arg.split("=", 1)[0].replace("-", "_").lstrip("_")
        for arg in argument_values
        if arg.startswith("--")
    }
    setattr(raw_args, "_sglang_explicit_arg_names", explicit)
    return ServerArgs.from_cli_args(raw_args, unknown_args)


def _configure_snapshot_distributed_env() -> None:
    """Reset torch.distributed rendezvous after GPU-snapshot restore.

    Snapshot restore can keep MASTER_ADDR/PORT and NCCL communicator IDs from
    the snapshot-build host. Reusing them makes NCCL init_process_group hang
    in-process (0% GPU). Bind a fresh localhost TCP store and disable NCCL
    features that CRIU cannot restore. Keep the NCCL backend: a gloo process
    group crashes later when SGLang applies ProcessGroupNCCL.Options.
    """

    for key in (
        "MASTER_ADDR",
        "MASTER_PORT",
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "GROUP_RANK",
        "ROLE_RANK",
        "ROLE_WORLD_SIZE",
        "TORCHELASTIC_RUN_ID",
        "TORCHELASTIC_RESTART_COUNT",
        "NCCL_COMM_ID",
        "NCCL_COMM_ID_LIST",
    ):
        os.environ.pop(key, None)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = "1"
    os.environ["RANK"] = "0"
    os.environ["LOCAL_RANK"] = "0"
    os.environ.setdefault("NCCL_CUMEM_ENABLE", "0")
    os.environ.setdefault("NCCL_SHM_DISABLE", "1")
    os.environ.setdefault("NCCL_P2P_DISABLE", "1")
    os.environ.setdefault("NCCL_IB_DISABLE", "1")


def _configure_compile_cache_env() -> None:
    """Redirect JIT caches only after Modal has mounted the cache Volume."""

    values = {
        "SGLANG_CACHE_DIR": COMPILE_CACHE_MOUNT / "sglang",
        "SGLANG_DIFFUSION_CACHE_ROOT": COMPILE_CACHE_MOUNT / "sgl-diffusion",
        "TORCHINDUCTOR_CACHE_DIR": COMPILE_CACHE_MOUNT / "inductor",
        "TRITON_CACHE_DIR": COMPILE_CACHE_MOUNT / "triton",
        "CUDA_CACHE_PATH": COMPILE_CACHE_MOUNT / "cuda",
        "FLASHINFER_WORKSPACE_BASE": COMPILE_CACHE_MOUNT / "flashinfer",
        "XDG_CACHE_HOME": COMPILE_CACHE_MOUNT / "xdg",
    }
    for key, path in values.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    # Recommended by Modal for GPU snapshots involving TorchInductor.
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"


def _import_serving_runtime() -> float:
    """Import the exact server path so fork children inherit it after restore."""

    started = time.perf_counter()
    importlib.import_module(SERVING_RUNTIME_MODULE)
    return time.perf_counter() - started


def _timed_import(module_name: str) -> float:
    started = time.perf_counter()
    importlib.import_module(module_name)
    return time.perf_counter() - started


_CUDA_ABSENT_VALUES = frozenset({"", "none", "void", "null", "-1"})


def _clear_cpu_snapshot_cuda_env() -> dict[str, Any]:
    """Drop snapshot-inherited CUDA hides such as CUDA_VISIBLE_DEVICES=none."""

    before = {
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "NVIDIA_VISIBLE_DEVICES": os.environ.get("NVIDIA_VISIBLE_DEVICES"),
    }
    for key in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        val = os.environ.get(key)
        if val is not None and str(val).strip().lower() in _CUDA_ABSENT_VALUES:
            os.environ.pop(key, None)
    return {
        "before": before,
        "after": {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "NVIDIA_VISIBLE_DEVICES": os.environ.get("NVIDIA_VISIBLE_DEVICES"),
        },
    }


def _revive_cuda_after_cpu_snapshot() -> dict[str, Any]:
    """Make CUDA visible after a CPU memory snapshot restore.

    Modal CPU snapshots hide the GPU. Any torch.cuda query during snap=True
    initializes CUDA with zero devices, and restore then raises
    "No CUDA GPUs are available". Clear the inherited env, then import torch
    for the first time and require a live GPU before starting SGLang.
    """

    env_report = _clear_cpu_snapshot_cuda_env()
    import torch  # first import: snap=True must not have loaded torch

    _ = torch.cuda
    state = _cuda_runtime_state(allocate=True)
    state["cpu_snapshot_env"] = env_report
    if not state.get("cuda_available") or int(state.get("device_count") or 0) < 1:
        raise RuntimeError(
            "CPU snapshot restore did not see a GPU after CUDA revive: "
            f"{json.dumps(state, default=str)}"
        )
    return state


def _preload_snapshot_runtime(*, gpu_touching: bool) -> dict[str, float]:
    """Import restore-path modules. GPU-touching imports are opt-in.

    launch_server alone leaves uvicorn/FastAPI and sglang.srt out of a GPU
    snapshot. Restore then pays ~12s before dispatch and ~17s inside dist
    init, much of it first-time imports. CPU snapshots must not import
    torch/sglang here: that poisons CUDA for restore.
    """

    timings: dict[str, float] = {
        "uvicorn": _timed_import("uvicorn"),
    }
    if not gpu_touching:
        timings["total"] = timings["uvicorn"]
        return timings
    timings["launch_server"] = _import_serving_runtime()
    timings["http_server"] = _timed_import(
        "sglang.multimodal_gen.runtime.entrypoints.http_server"
    )
    timings["trace_wrapper"] = _timed_import(
        "sglang.multimodal_gen.runtime.utils.trace_wrapper"
    )
    timings["srt_parallel_state"] = _timed_import(
        "sglang.srt.distributed.parallel_state"
    )
    timings["srt_runtime_context"] = _timed_import("sglang.srt.runtime_context")
    timings["srt_server_args"] = _timed_import("sglang.srt.server_args")
    for optional in (
        "sglang.srt.distributed.device_communicators.pynccl",
        "sglang.srt.distributed.device_communicators.custom_all_reduce",
        "sglang.multimodal_gen.runtime.distributed.parallel_state",
    ):
        try:
            timings[optional.rsplit(".", 1)[-1]] = _timed_import(optional)
        except Exception as exc:  # noqa: BLE001
            timings[optional.rsplit(".", 1)[-1]] = -1.0
            timings[f"{optional.rsplit('.', 1)[-1]}_error"] = (
                f"{type(exc).__name__}: {exc}"
            )
    timings["total"] = sum(
        value for value in timings.values() if isinstance(value, float) and value > 0
    )
    return timings


def _emit_job(
    job_id: str | None,
    phase: str,
    *,
    detail: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
    persist_volume: bool = False,
) -> None:
    if not job_id:
        return
    try:
        from backend.jobs.lifecycle import JobPhase
        from backend.jobs.store import production_store

        production_store().append(
            job_id,
            JobPhase(phase),
            detail=detail,
            extra=extra,
            persist_volume=persist_volume,
        )
    except Exception as exc:  # noqa: BLE001
        print(
            json.dumps(
                {
                    "phase": "job_emit_error",
                    "job_id": job_id,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            ),
            flush=True,
        )


def _run_sglang_server_process(argument_values: list[str], log_path: str) -> None:
    """Run SGLang HTTP + GPU worker in this restored address space.

    GPU snapshots import torch with a real B300, so this process can use CUDA
    in-thread. Forking would copy that CUDA context; spawn would re-import
    SGLang for ~58s. Keep everything here.
    """

    child_started = time.perf_counter()
    log_file = open(log_path, "a", buffering=1)  # noqa: SIM115
    sys.stdout = TeeStream(sys.__stdout__, log_file)
    sys.stderr = TeeStream(sys.__stderr__, log_file)
    install_inprocess_monolithic_launch(child_started)
    install_seconds = time.perf_counter() - child_started

    print(
        json.dumps(
            {
                "phase": "fork_child_start",
                "ts": time.time(),
                "seconds": install_seconds,
                "pid": os.getpid(),
                "ppid": os.getppid(),
                "serving_runtime_inherited": SERVING_RUNTIME_MODULE in sys.modules,
                "cuda_initialized": cuda_is_initialized(),
                "start_method": "inprocess_thread",
            }
        ),
        flush=True,
    )
    from sglang.multimodal_gen.runtime import launch_server

    server_args = _prepare_server_args_from_values(argument_values)
    print(
        json.dumps(
            {
                "phase": "cli_import_done",
                "ts": time.time(),
                "seconds": time.perf_counter() - child_started,
                "serving_runtime_inherited": SERVING_RUNTIME_MODULE in sys.modules,
            }
        ),
        flush=True,
    )
    print(
        json.dumps(
            {
                "phase": "dispatch_launch",
                "ts": time.time(),
                "seconds": time.perf_counter() - child_started,
            }
        ),
        flush=True,
    )
    launch_server.dispatch_launch(server_args)


@app.cls(
    image=runtime_image,
    gpu=f"{GPU_TYPE}:{GPU_COUNT}",
    volumes={
        str(MODEL_MOUNT): model_volume.with_mount_options(read_only=True),
        str(MEDIA_MOUNT): media_volume,
        str(COMPILE_CACHE_MOUNT): compile_volume,
    },
    cpu=WORKER_CPU_CORES,
    memory=WORKER_MEMORY_MIB,
    ephemeral_disk=WORKER_EPHEMERAL_DISK_MIB,
    min_containers=0,
    max_containers=1,
    scaledown_window=KEEP_WARM_SECONDS,
    startup_timeout=WORKER_STARTUP_TIMEOUT_SECONDS,
    timeout=WORKER_TIMEOUT_SECONDS,
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": ENABLE_GPU_SNAPSHOT},
)
class H3Worker:
    mode: str = modal.parameter(default="base")

    @modal.enter(snap=True)
    def snapshot_small_runtime(self) -> None:
        """Snapshot imports/metadata only; model weights remain exclusively on Volume."""

        if self.mode not in ("base", "turbo"):
            raise ValueError("mode must be base or turbo")
        self.snapshot_build_started_at = time.time()
        build_started = time.monotonic()
        _configure_compile_cache_env()
        _configure_snapshot_distributed_env()

        import importlib.metadata

        self.server_argument_values = _server_argument_values(self.mode)
        distribution_versions: dict[str, str] = {}
        for name in ("torch", "transformers", "diffusers", "sglang"):
            try:
                distribution_versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                distribution_versions[name] = "not-installed"

        if ENABLE_GPU_SNAPSHOT:
            # GPU snapshot: import the serving runtime with a real B300 so
            # restore can reuse CUDA in-process. Do not read safetensors.
            import sglang

            preload_timings = _preload_snapshot_runtime(gpu_touching=True)
            prepare_started = time.perf_counter()
            warmed_values, _adaln_info = _restore_server_argument_values(
                self.server_argument_values
            )
            _prepare_server_args_from_values(warmed_values)
            preload_timings["prepare_server_args"] = (
                time.perf_counter() - prepare_started
            )
            cuda_snapshot = _cuda_runtime_state(allocate=True)
            sglang_version = str(getattr(sglang, "__version__", "unknown"))
        else:
            # CPU snapshot has no GPU. Do not import torch/sglang or call
            # ServerArgs: that initializes CUDA with zero devices and restore
            # raises "No CUDA GPUs are available".
            os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
            preload_timings = _preload_snapshot_runtime(gpu_touching=False)
            cuda_snapshot = {
                "deferred_until_restore": True,
                "reason": "cpu_memory_snapshot_no_gpu",
            }
            sglang_version = "deferred"

        serving_runtime_import_seconds = float(
            preload_timings.get("launch_server", 0.0)
        )
        self.snapshot_runtime = {
            "sglang": sglang_version,
            "python": sys.version.split()[0],
            "serving_runtime_module": SERVING_RUNTIME_MODULE,
            "serving_runtime_import_seconds": serving_runtime_import_seconds,
            "preload_timings": preload_timings,
            "max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "distributions": distribution_versions,
            "enable_gpu_snapshot": ENABLE_GPU_SNAPSHOT,
            "snapshot_kind": "gpu" if ENABLE_GPU_SNAPSHOT else "cpu_memory",
            "cuda": cuda_snapshot,
            "weights_loaded": False,
        }
        compile_volume.commit()
        self.snapshot_build_seconds = time.monotonic() - build_started
        kind = self.snapshot_runtime["snapshot_kind"]
        print(
            f"{kind} runtime snapshot ready: mode={self.mode} "
            f"build_seconds={self.snapshot_build_seconds:.3f} "
            f"cuda_available={cuda_snapshot.get('cuda_available')}",
            flush=True,
        )

    @modal.enter(snap=False)
    def load_weights_from_volume(self) -> None:
        load_started = time.monotonic()
        self.container_started_at = time.time()
        _configure_snapshot_distributed_env()
        cuda_revive: dict[str, Any] | None = None
        if not ENABLE_GPU_SNAPSHOT:
            cuda_revive = _revive_cuda_after_cpu_snapshot()
            restore_preload = _preload_snapshot_runtime(gpu_touching=True)
            snapshot_runtime = getattr(self, "snapshot_runtime", None)
            if isinstance(snapshot_runtime, dict):
                snapshot_runtime = dict(snapshot_runtime)
                snapshot_runtime["cuda"] = cuda_revive
                snapshot_runtime["restore_preload"] = restore_preload
                self.snapshot_runtime = snapshot_runtime
        create_started = float(
            getattr(self, "snapshot_build_started_at", self.container_started_at)
        )
        build_seconds = float(getattr(self, "snapshot_build_seconds", 0.0) or 0.0)
        self.restored_from_snapshot = (self.container_started_at - create_started) > (
            build_seconds + 8.0
        )
        # Bootstrap verifies the immutable, pinned Volume before deployment. Do
        # not spend cold-start metadata round trips rewalking it here.
        self.model_validation = {
            "status": "preverified_at_bootstrap",
            "model_root": str(MODEL_ROOT),
            "mode": self.mode,
        }
        self.fork_restore = {
            "serving_runtime_preloaded": SERVING_RUNTIME_MODULE in sys.modules,
            "prefetch_enabled": prefetch_enabled(PREFETCH_FLAG_PATH),
            "prefetch_workers": prefetch_workers(),
            "restored_from_snapshot": self.restored_from_snapshot,
            "enable_gpu_snapshot": ENABLE_GPU_SNAPSHOT,
            "cuda_available_after_revive": (
                None
                if cuda_revive is None
                else bool(cuda_revive.get("cuda_available"))
            ),
        }
        argument_values, adaln_info = _restore_server_argument_values(
            self.server_argument_values
        )
        self.fork_restore.update(adaln_info)
        command = _server_command(self.mode)
        print("Starting SGLang from Volume weights:", " ".join(command), flush=True)
        print(
            json.dumps(
                {
                    "phase": "parent_restore",
                    "ts": time.time(),
                    "cuda_initialized": cuda_is_initialized(),
                    **self.fork_restore,
                }
            ),
            flush=True,
        )

        prefetch_result: dict[str, Any] = {}
        prefetch_thread: threading.Thread | None = None
        if self.fork_restore["prefetch_enabled"]:
            def _run_prefetch() -> None:
                prefetch_result.update(
                    prefetch_model_shards(
                        MODEL_ROOT, workers=int(self.fork_restore["prefetch_workers"])
                    )
                )

            prefetch_thread = threading.Thread(
                target=_run_prefetch,
                name="h3-weight-prefetch",
                daemon=True,
            )
            prefetch_thread.start()
            print(
                f"Weight prefetch started with {self.fork_restore['prefetch_workers']} threads",
                flush=True,
            )

        if SGLANG_STARTUP_LOG.exists():
            SGLANG_STARTUP_LOG.unlink()
        self.proc = ServerThread(
            target=_run_sglang_server_process,
            args=(argument_values, str(SGLANG_STARTUP_LOG)),
            name="sglang-fl2va-server",
        )
        self.proc.start()
        emit_phase("parent_wait_start", seconds=0.0)
        self.startup_phases = _wait_for_server_process(
            self.proc,
            WORKER_STARTUP_TIMEOUT_SECONDS - 60,
            log_path=SGLANG_STARTUP_LOG,
        )
        if prefetch_thread is not None:
            prefetch_thread.join(timeout=30)
            self.prefetch_stats = prefetch_result
        else:
            self.prefetch_stats = {"enabled": False}
        self.volume_load_seconds = time.monotonic() - load_started
        compile_volume.commit()
        print(
            f"Volume-backed worker ready: mode={self.mode} "
            f"load_seconds={self.volume_load_seconds:.3f} "
            f"prefetch={self.fork_restore['prefetch_enabled']} "
            f"restored_from_snapshot={self.restored_from_snapshot}",
            flush=True,
        )

    @modal.method()
    def readiness(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "healthy": _server_is_healthy(),
            "container_started_at": self.container_started_at,
            "snapshot_build_started_at": self.snapshot_build_started_at,
            "snapshot_build_seconds": self.snapshot_build_seconds,
            "volume_load_seconds": self.volume_load_seconds,
            "restored_from_snapshot": getattr(self, "restored_from_snapshot", False),
            "model_validation": self.model_validation,
            "snapshot_runtime": self.snapshot_runtime,
            "fork_restore": getattr(self, "fork_restore", {}),
            "startup_phases": getattr(self, "startup_phases", {}),
            "prefetch_stats": getattr(self, "prefetch_stats", {}),
            "compile_cache_mount": str(COMPILE_CACHE_MOUNT),
        }

    @modal.method()
    def generate(
        self,
        preset_name: PresetName = "base_reference",
        task: TaskName = "t2va",
        prompt: str = (
            "At night, three cats march through a quiet apartment while playing "
            "tiny brass instruments, cinematic lighting, synchronized room ambience."
        ),
        seed: int = 1101,
        first_frame: str | None = None,
        last_frame: str | None = None,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        if preset_name not in PRESETS:
            raise ValueError(f"Unknown preset {preset_name!r}; choose {sorted(PRESETS)}")
        if task not in ("t2va", "fl2va"):
            raise ValueError("task must be t2va or fl2va")
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        if task == "t2va" and (first_frame or last_frame):
            raise ValueError("t2va does not accept keyframes")
        if task == "fl2va" and not (first_frame or last_frame):
            raise ValueError("fl2va requires a first frame, last frame, or both")

        preset = PRESETS[preset_name]
        if preset.mode != self.mode:
            raise ValueError(
                f"preset {preset_name!r} requires mode={preset.mode!r}; "
                f"this worker is mode={self.mode!r}"
            )

        media_volume.reload()
        _emit_job(
            job_id,
            "worker_restore",
            extra={"volume_load_seconds": getattr(self, "volume_load_seconds", None)},
            detail={"mode": self.mode},
        )
        _emit_job(job_id, "worker_ready")

        conditions: list[dict[str, Any]] = []
        if first_frame:
            path = MEDIA_MOUNT / first_frame.lstrip("/")
            if not path.is_file():
                raise FileNotFoundError(path)
            conditions.append(
                {
                    "type": "image",
                    "uri": path.as_uri(),
                    "role": "keyframe",
                    "frame_index": 0,
                }
            )
        if last_frame:
            path = MEDIA_MOUNT / last_frame.lstrip("/")
            if not path.is_file():
                raise FileNotFoundError(path)
            conditions.append(
                {
                    "type": "image",
                    "uri": path.as_uri(),
                    "role": "keyframe",
                    "frame_index": -1,
                }
            )

        payload = {
            "model": "minimax-h3-fl2va",
            "prompt": prompt,
            "seconds": preset.duration_seconds,
            "task": task,
            "conditions": conditions,
            "target": {
                "short_edge": preset.short_edge,
                "aspect_ratio": preset.aspect_ratio,
                "duration_seconds": preset.duration_seconds,
            },
            "num_outputs_per_prompt": 1,
            "num_inference_steps": preset.num_inference_steps,
            "flow_shift": preset.flow_shift,
            "audio_flow_shift": preset.audio_flow_shift,
            "quality": "lossless",
            "seed": seed,
        }

        run_id = f"{int(time.time())}-{uuid.uuid4().hex[:10]}"
        output_dir = MEDIA_MOUNT / "outputs" / run_id
        output_dir.mkdir(parents=True, exist_ok=False)
        compile_before = _compile_cache_snapshot()
        request_started = time.monotonic()
        try:
            _emit_job(job_id, "generating", detail={"preset": preset_name, "task": task})
            submitted = _http_json("POST", "/v1/videos", payload, timeout=60)
            video_id = submitted["id"]
            while True:
                status = _http_json("GET", f"/v1/videos/{video_id}", timeout=30)
                state = status.get("status")
                if state == "completed":
                    break
                if state == "failed":
                    raise RuntimeError(f"SGLang video job failed: {status}")
                time.sleep(2)

            _emit_job(job_id, "fetching_output", detail={"sglang_video_id": video_id})
            output_path = output_dir / "video.mp4"
            with urllib.request.urlopen(
                f"{SGLANG_BASE_URL}/v1/videos/{video_id}/content", timeout=10 * 60
            ) as response, output_path.open("wb") as handle:
                shutil.copyfileobj(response, handle, length=8 * 1024 * 1024)
        except Exception as exc:
            _emit_job(
                job_id,
                "failed",
                extra={"error": f"{type(exc).__name__}: {exc}"},
                persist_volume=True,
            )
            raise

        record = {
            "schema": 1,
            "run_id": run_id,
            "video_id": video_id,
            "preset": asdict(preset),
            "task": task,
            "seed": seed,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "conditions": conditions,
            "request_seconds": time.monotonic() - request_started,
            "worker_mode": self.mode,
            "container_started_at": self.container_started_at,
            "snapshot_build_seconds": self.snapshot_build_seconds,
            "volume_load_seconds": self.volume_load_seconds,
            "fork_restore": getattr(self, "fork_restore", {}),
            "compile_cache_before": compile_before,
            "compile_cache_after": _compile_cache_snapshot(),
            "output": {
                "path": str(output_path.relative_to(MEDIA_MOUNT)),
                "bytes": output_path.stat().st_size,
                "sha256": _sha256(output_path),
                "ffprobe": _ffprobe(output_path),
            },
            "versions": _manifest_payload(),
        }
        record.update(
            _plan7_benchmark_fields(
                container=_modal_container_id(),
                gpu_name=_gpu_device_name(),
                gpu_uuid=_gpu_uuid(),
                peak_gpu_memory_gib=_peak_gpu_memory_gib(),
                first_frame_path=(
                    MEDIA_MOUNT / first_frame.lstrip("/") if first_frame else None
                ),
                last_frame_path=(
                    MEDIA_MOUNT / last_frame.lstrip("/") if last_frame else None
                ),
                sglang_status=status,
            )
        )
        (output_dir / "benchmark.json").write_text(
            json.dumps(record, indent=2, sort_keys=True)
        )
        media_volume.commit()
        compile_volume.commit()
        relative_output = str(output_path.relative_to(MEDIA_MOUNT))
        _emit_job(
            job_id,
            "succeeded",
            extra={"output_path": relative_output},
            persist_volume=True,
        )
        return record

    @modal.exit()
    def stop(self) -> None:
        proc = getattr(self, "proc", None)
        if proc is None or not proc.is_alive():
            return
        # In-process threads share this PID; container teardown is enough.
        proc.join(timeout=5)


def _cuda_runtime_state(*, allocate: bool) -> dict[str, Any]:
    """Describe CUDA in this interpreter without touching model weights."""

    import torch

    from backend.startup_instrumentation import cuda_is_in_bad_fork

    state: dict[str, Any] = {
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_initialized": bool(torch.cuda.is_initialized()),
        "device_count": int(torch.cuda.device_count()),
        "bad_fork": cuda_is_in_bad_fork(),
        "module_count": len(sys.modules),
        "launch_server_loaded": SERVING_RUNTIME_MODULE in sys.modules,
        "rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "pid": os.getpid(),
    }
    if state["device_count"] > 0:
        try:
            state["device_name"] = torch.cuda.get_device_name(0)
            state["gpu_allocated_mib"] = torch.cuda.memory_allocated(0) / (1024 * 1024)
        except Exception as exc:
            state["device_query_error"] = f"{type(exc).__name__}: {exc}"
    if allocate:
        try:
            tensor = torch.zeros(8, device="cuda")
            torch.cuda.synchronize()
            state["in_process_alloc_ok"] = True
            state["gpu_allocated_mib"] = torch.cuda.memory_allocated(0) / (1024 * 1024)
            del tensor
        except Exception as exc:
            state["in_process_alloc_ok"] = False
            state["in_process_alloc_error"] = f"{type(exc).__name__}: {exc}"
    return state


@app.local_entrypoint()
def main(
    action: str = "status",
    mode: str = "base",
    preset: str = "base_reference",
    task: str = "t2va",
    prompt: str = (
        "At night, three cats march through a quiet apartment while playing "
        "tiny brass instruments, cinematic lighting, synchronized room ambience."
    ),
    seed: int = 1101,
    first_frame: str | None = None,
    last_frame: str | None = None,
) -> None:
    if action == "prepare":
        print(json.dumps(prepare_models.remote(), indent=2, sort_keys=True))
    elif action == "verify-models":
        print(json.dumps(verify_models.remote(), indent=2, sort_keys=True))
    elif action == "verify-runtime":
        print(json.dumps(verify_runtime.remote(), indent=2, sort_keys=True))
    elif action == "build-adaln-cache":
        print(json.dumps(build_adaln_cache.remote(), indent=2, sort_keys=True))
    elif action == "readiness":
        print(
            json.dumps(
                H3Worker(mode=mode).readiness.remote(), indent=2, sort_keys=True
            )
        )
    elif action == "generate":
        result = H3Worker(mode=mode).generate.remote(
            preset_name=preset,
            task=task,
            prompt=prompt,
            seed=seed,
            first_frame=first_frame,
            last_frame=last_frame,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
    elif action == "status":
        print(
            json.dumps(
                {
                    "app": APP_NAME,
                    "model_volume": MODEL_VOLUME_NAME,
                    "media_volume": MEDIA_VOLUME_NAME,
                    "compile_volume": COMPILE_VOLUME_NAME,
                    "gpu": f"{GPU_TYPE}:{GPU_COUNT}",
                    "cpu": WORKER_CPU_CORES,
                    "memory_mib": WORKER_MEMORY_MIB,
                    "ephemeral_disk_mib": WORKER_EPHEMERAL_DISK_MIB,
                    "keep_warm_seconds": KEEP_WARM_SECONDS,
                    "presets": {name: asdict(value) for name, value in PRESETS.items()},
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        raise ValueError(
            "action must be status, prepare, verify-models, verify-runtime, "
            "build-adaln-cache, readiness, or generate"
        )
