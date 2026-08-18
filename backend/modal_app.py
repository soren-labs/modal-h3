import hashlib
import importlib
import inspect
import multiprocessing
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import modal

from backend.cold_start_opt import (
    ADALN_CACHE_FLAG_NAME,
    PREFETCH_FLAG_NAME,
    SGLANG_STARTUP_LOG,
    TeeStream,
    account_adaln_skip,
    adaln_cache_enabled,
    adaln_cache_filename,
    inventory_compile_cache,
    measure_raw_io,
    measure_spawn_vs_forkserver,
    parse_startup_log,
    prefetch_enabled,
    prefetch_model_shards,
    prefetch_workers,
    probe_runai_loader,
    write_adaln_cache_flag,
    write_prefetch_flag,
)
from backend.startup_instrumentation import install_spawn_worker_wrapper
from backend.constants import (
    APP_NAME,
    COMPILE_VOLUME_NAME,
    MEDIA_VOLUME_NAME,
    MODEL_VOLUME_NAME,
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
)

app = modal.App(APP_NAME)


PresetName = Literal["base_reference", "base_fast", "turbo"]
TaskName = Literal["t2va", "fl2va"]
ModeName = Literal["base", "turbo"]


@dataclass(frozen=True)
class Preset:
    name: PresetName
    mode: Literal["base", "turbo"]
    num_inference_steps: int
    duration_seconds: float = 5.0
    short_edge: int = 768
    aspect_ratio: str = "16:9"
    flow_shift: float = 12.0
    audio_flow_shift: float = 3.0


PRESETS: dict[PresetName, Preset] = {
    "base_reference": Preset(
        name="base_reference",
        mode="base",
        num_inference_steps=50,
    ),
    "base_fast": Preset(
        name="base_fast",
        mode="base",
        num_inference_steps=21,
    ),
    "turbo": Preset(
        name="turbo",
        mode="turbo",
        num_inference_steps=9,
    ),
}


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


def _probe_fork_import(writer: Any) -> None:
    import torch

    writer.send(
        {
            "pid": os.getpid(),
            "serving_runtime_inherited": SERVING_RUNTIME_MODULE in sys.modules,
            "cuda_initialized": torch.cuda.is_initialized(),
        }
    )
    writer.close()


@app.function(
    image=runtime_image,
    volumes={str(MODEL_MOUNT): model_volume.with_mount_options(read_only=True)},
    cpu=8.0,
    memory=32 * 1024,
    timeout=30 * 60,
)
def profile_startup_cpu() -> str:
    """Measure CPU-safe import/config costs without launching SGLang or CUDA."""

    top_import_started = time.perf_counter()
    import sglang
    top_import_seconds = time.perf_counter() - top_import_started
    serving_import_seconds = _import_serving_runtime()

    import torch

    argument_values = _server_argument_values("base")
    if not torch.cuda.is_available():
        argument_values = [
            value for value in argument_values if value != "--direct-gpu-weight-loading"
        ]
    config_started = time.perf_counter()
    server_args = _prepare_server_args_from_values(argument_values)
    config_seconds = time.perf_counter() - config_started

    reader, writer = multiprocessing.get_context("fork").Pipe(duplex=False)
    fork_started = time.perf_counter()
    process = multiprocessing.get_context("fork").Process(
        target=_probe_fork_import, args=(writer,)
    )
    process.start()
    writer.close()
    fork_result = reader.recv()
    reader.close()
    process.join(timeout=10)

    spawn_forkserver = measure_spawn_vs_forkserver(timeout=300.0)

    result = {
        "sglang": str(getattr(sglang, "__version__", "unknown")),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "top_import_seconds": top_import_seconds,
        "serving_runtime_import_seconds": serving_import_seconds,
        "server_args_config_seconds": config_seconds,
        "fork_probe_seconds": time.perf_counter() - fork_started,
        "fork_result": fork_result,
        "spawn_vs_forkserver": spawn_forkserver,
        "max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "server_args": {
            "model_path": server_args.model_path,
            "model_variant": server_args.model_variant,
            "served_model_name": server_args.served_model_name,
            "warmup_mode": server_args.warmup_mode,
            "direct_gpu_weight_loading": server_args.direct_gpu_weight_loading,
            "host": server_args.host,
            "port": server_args.port,
            "platform": "cpu",
        },
    }
    return json.dumps(result)


@app.function(
    image=download_image,
    volumes={str(MODEL_MOUNT): model_volume.with_mount_options(read_only=True)},
    cpu=8.0,
    memory=32 * 1024,
    timeout=30 * 60,
)
def profile_weight_io_cpu() -> dict[str, Any]:
    """Concurrent safetensors reads against the model Volume. No CUDA, no torch.load."""

    return measure_raw_io(MODEL_ROOT, worker_counts=(1, 8, 16))


@app.function(
    image=runtime_image,
    cpu=4.0,
    memory=16 * 1024,
    timeout=15 * 60,
)
def profile_direct_runtime_cpu() -> dict[str, Any]:
    """Inspect in-process H3 entrypoints without constructing a pipeline or using a GPU."""

    import torch

    result: dict[str, Any] = {
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_initialized_before": bool(torch.cuda.is_initialized()),
        "sglang_serve": {},
        "diffgenerator": {},
        "modular_pipeline": {},
    }

    try:
        from sglang.multimodal_gen.runtime import launch_server

        serve_source = inspect.getsource(launch_server)
        result["sglang_serve"] = {
            "importable": True,
            "module": getattr(launch_server, "__name__", "launch_server"),
            "spawns_process": "Process(" in serve_source or "mp.Process" in serve_source,
            "mentions_scheduler": "scheduler" in serve_source.lower(),
            "has_dispatch_launch": hasattr(launch_server, "dispatch_launch"),
        }
        if hasattr(launch_server, "dispatch_launch"):
            dispatch_source = inspect.getsource(launch_server.dispatch_launch)
            result["sglang_serve"]["dispatch_spawns_process"] = (
                "Process(" in dispatch_source or "mp.Process" in dispatch_source
            )
            result["sglang_serve"]["dispatch_mentions_scheduler"] = (
                "scheduler" in dispatch_source.lower()
            )
    except Exception as exc:  # noqa: BLE001
        result["sglang_serve"] = {
            "importable": False,
            "error": f"{type(exc).__name__}: {exc}",
        }

    try:
        from sglang.multimodal_gen.runtime.entrypoints.diffusion_generator import (
            DiffGenerator,
        )

        from_pretrained_src = inspect.getsource(DiffGenerator.from_pretrained)
        from_server_args_src = inspect.getsource(DiffGenerator.from_server_args)
        start_src = ""
        if hasattr(DiffGenerator, "_start_local_server_if_needed"):
            start_src = inspect.getsource(DiffGenerator._start_local_server_if_needed)
        result["diffgenerator"] = {
            "importable": True,
            "from_pretrained_kwargs": list(
                inspect.signature(DiffGenerator.from_pretrained).parameters
            ),
            "local_mode_default": inspect.signature(
                DiffGenerator.from_pretrained
            ).parameters.get("local_mode"),
            "starts_local_scheduler": (
                "_start_local_server_if_needed" in from_pretrained_src
                or "_start_local_server_if_needed" in from_server_args_src
            ),
            "local_server_spawns_process": (
                "Process(" in start_src or "mp.Process" in start_src
            ),
            "cuda_initialized_after_import": bool(torch.cuda.is_initialized()),
        }
        param = result["diffgenerator"]["local_mode_default"]
        if param is not None:
            result["diffgenerator"]["local_mode_default"] = param.default
    except Exception as exc:  # noqa: BLE001
        result["diffgenerator"] = {
            "importable": False,
            "error": f"{type(exc).__name__}: {exc}",
            "cuda_initialized_after_import": bool(torch.cuda.is_initialized()),
        }

    try:
        import diffusers

        modular_cls = getattr(diffusers, "ModularPipeline", None)
        h3_names = [
            name
            for name in dir(diffusers)
            if "MiniMax" in name or "H3" in name
        ]
        result["modular_pipeline"] = {
            "importable": modular_cls is not None,
            "diffusers_version": getattr(diffusers, "__version__", "unknown"),
            "has_modular_pipeline": modular_cls is not None,
            "minimax_h3_exports": h3_names,
            "spawns_sglang_scheduler": False,
            "cuda_initialized_after_import": bool(torch.cuda.is_initialized()),
        }
        if modular_cls is not None:
            from_pretrained = getattr(modular_cls, "from_pretrained", None)
            result["modular_pipeline"]["from_pretrained"] = from_pretrained is not None
            if from_pretrained is not None:
                result["modular_pipeline"]["from_pretrained_params"] = list(
                    inspect.signature(from_pretrained).parameters
                )
    except Exception as exc:  # noqa: BLE001
        result["modular_pipeline"] = {
            "importable": False,
            "error": f"{type(exc).__name__}: {exc}",
            "cuda_initialized_after_import": bool(torch.cuda.is_initialized()),
        }

    result["cuda_initialized_after"] = bool(torch.cuda.is_initialized())
    result["conclusion"] = {
        "sglang_serve_has_scheduler_tax": bool(
            result.get("sglang_serve", {}).get("mentions_scheduler")
            or result.get("sglang_serve", {}).get("dispatch_mentions_scheduler")
        ),
        "diffgenerator_skips_scheduler": not bool(
            result.get("diffgenerator", {}).get("starts_local_scheduler")
        ),
        "modular_pipeline_skips_sglang_scheduler": bool(
            result.get("modular_pipeline", {}).get("has_modular_pipeline")
        ),
    }
    return result


@app.function(
    image=runtime_image,
    volumes={
        str(MODEL_MOUNT): model_volume.with_mount_options(read_only=True),
        str(COMPILE_CACHE_MOUNT): compile_volume,
    },
    cpu=8.0,
    memory=16 * 1024,
    timeout=15 * 60,
)
def profile_next_cold_start_cpu() -> dict[str, Any]:
    """AdaLN skip accounting, RunAI loader flags, and compile-cache inventory."""

    adaln = account_adaln_skip(MODEL_ROOT)
    runai = probe_runai_loader()
    cache = inventory_compile_cache(COMPILE_CACHE_MOUNT)
    return {
        "adaln": adaln,
        "runai": runai,
        "compile_cache": cache,
        "should_build_adaln_cache": bool(adaln.get("meets_build_threshold")),
        "adaln_cache_path": str(ADALN_CACHE_T2VA_FAST),
        "adaln_cache_exists": ADALN_CACHE_T2VA_FAST.is_file(),
    }


@app.function(
    image=download_image,
    volumes={str(COMPILE_CACHE_MOUNT): compile_volume},
    cpu=0.125,
    memory=512,
    timeout=60,
)
def set_prefetch_flag(enabled: bool = False) -> dict[str, Any]:
    """Toggle page-cache prefetch for the next H3Worker cold start without splitting GPU pools."""

    write_prefetch_flag(PREFETCH_FLAG_PATH, enabled)
    compile_volume.commit()
    return {
        "path": str(PREFETCH_FLAG_PATH),
        "enabled": enabled,
        "value": PREFETCH_FLAG_PATH.read_text(encoding="utf-8").strip(),
    }


@app.function(
    image=download_image,
    volumes={str(COMPILE_CACHE_MOUNT): compile_volume},
    cpu=0.125,
    memory=512,
    timeout=60,
)
def set_adaln_cache_flag(enabled: bool = False) -> dict[str, Any]:
    """Toggle AdaLN cache for the next H3Worker cold start without splitting GPU pools."""

    write_adaln_cache_flag(ADALN_CACHE_FLAG_PATH, enabled)
    compile_volume.commit()
    return {
        "path": str(ADALN_CACHE_FLAG_PATH),
        "enabled": enabled,
        "value": ADALN_CACHE_FLAG_PATH.read_text(encoding="utf-8").strip(),
        "cache_path": str(ADALN_CACHE_T2VA_FAST),
        "cache_exists": ADALN_CACHE_T2VA_FAST.is_file(),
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


def _wait_for_server(proc: subprocess.Popen[Any], timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"SGLang exited with code {proc.returncode} before becoming healthy"
            )
        if _server_is_healthy():
            return
        time.sleep(0.5)
    raise TimeoutError(f"SGLang did not become healthy within {timeout:.0f}s")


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
    proc: multiprocessing.Process,
    timeout: float,
    log_path: Path | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    deadline = started + timeout
    seen: dict[str, dict[str, Any]] = {}
    parsed: dict[str, Any] = {"phases": seen}
    while time.monotonic() < deadline:
        proc.join(timeout=0)
        if proc.exitcode is not None:
            raise RuntimeError(
                f"SGLang exited with code {proc.exitcode} before becoming healthy"
            )
        if log_path is not None:
            parsed = _collect_startup_phases(log_path, seen, started)
        if _server_is_healthy():
            parsed["health_ready_seconds"] = time.monotonic() - started
            parsed["phases"] = seen
            return parsed
        time.sleep(0.5)
    if log_path is not None:
        parsed = _collect_startup_phases(log_path, seen, started)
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


def _run_sglang_server_process(argument_values: list[str], log_path: str) -> None:
    """Run SGLang in a process that inherited snapshot-time Python imports.

    The Modal parent forks this process so serving-runtime modules stay in
    memory. Inner SGLang GPU workers must then spawn: the server process may
    touch CUDA before it creates `sglang-diffusionWorker-*`, and forking after
    CUDA init raises 'Cannot re-initialize CUDA in forked subprocess'.
    """

    os.setsid()
    child_started = time.perf_counter()
    log_file = open(log_path, "a", buffering=1)  # noqa: SIM115
    sys.stdout = TeeStream(sys.__stdout__, log_file)
    sys.stderr = TeeStream(sys.__stderr__, log_file)
    multiprocessing.set_start_method("spawn", force=True)
    install_spawn_worker_wrapper()

    print(
        json.dumps(
            {
                "phase": "fork_child_start",
                "seconds": 0.0,
                "pid": os.getpid(),
                "ppid": os.getppid(),
                "serving_runtime_inherited": SERVING_RUNTIME_MODULE in sys.modules,
                "mp_start_method": multiprocessing.get_start_method(),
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

        # These imports consist of many small Python/shared-library files. Keeping
        # their CPU state in the snapshot avoids placing any safetensors weights in
        # it and, crucially, performs no torch.cuda operation before restoration.
        import importlib.metadata

        import sglang
        serving_runtime_import_seconds = _import_serving_runtime()
        self.server_argument_values = _server_argument_values(self.mode)

        distribution_versions: dict[str, str] = {}
        for name in ("torch", "transformers", "diffusers", "sglang"):
            try:
                distribution_versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                distribution_versions[name] = "not-installed"
        self.snapshot_runtime = {
            "sglang": str(getattr(sglang, "__version__", "unknown")),
            "python": sys.version.split()[0],
            "serving_runtime_module": SERVING_RUNTIME_MODULE,
            "serving_runtime_import_seconds": serving_runtime_import_seconds,
            "max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "distributions": distribution_versions,
        }
        compile_volume.commit()
        self.snapshot_build_seconds = time.monotonic() - build_started
        print(
            f"CPU runtime snapshot ready: mode={self.mode} "
            f"build_seconds={self.snapshot_build_seconds:.3f}",
            flush=True,
        )

    @modal.enter(snap=False)
    def load_weights_from_volume(self) -> None:
        load_started = time.monotonic()
        self.container_started_at = time.time()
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
        }
        argument_values, adaln_info = _restore_server_argument_values(
            self.server_argument_values
        )
        self.fork_restore.update(adaln_info)
        command = _server_command(self.mode)
        print("Starting SGLang from Volume weights:", " ".join(command), flush=True)
        print(
            json.dumps({"phase": "parent_restore", **self.fork_restore}),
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
        self.proc = multiprocessing.get_context("fork").Process(
            target=_run_sglang_server_process,
            args=(argument_values, str(SGLANG_STARTUP_LOG)),
            name="sglang-fl2va-server",
        )
        self.proc.start()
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
            f"prefetch={self.fork_restore['prefetch_enabled']}",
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

        output_path = output_dir / "video.mp4"
        with urllib.request.urlopen(
            f"{SGLANG_BASE_URL}/v1/videos/{video_id}/content", timeout=10 * 60
        ) as response, output_path.open("wb") as handle:
            shutil.copyfileobj(response, handle, length=8 * 1024 * 1024)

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
        (output_dir / "benchmark.json").write_text(
            json.dumps(record, indent=2, sort_keys=True)
        )
        media_volume.commit()
        compile_volume.commit()
        return record

    @modal.exit()
    def stop(self) -> None:
        if not hasattr(self, "proc"):
            return
        if self.proc.is_alive():
            os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            self.proc.join(timeout=25)
        if self.proc.is_alive():
            os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            self.proc.join(timeout=5)


@app.cls(
    image=runtime_image,
    volumes={str(COMPILE_CACHE_MOUNT): compile_volume},
    cpu=4.0,
    memory=16 * 1024,
    min_containers=0,
    max_containers=1,
    scaledown_window=10,
    timeout=30 * 60,
    enable_memory_snapshot=True,
)
class SnapshotProbe:
    """CPU-only probe for validating deep imports in a Modal memory snapshot."""

    @modal.enter(snap=True)
    def build_snapshot(self) -> None:
        started = time.monotonic()
        _configure_compile_cache_env()
        self.serving_runtime_import_seconds = _import_serving_runtime()
        self.snapshot_build_seconds = time.monotonic() - started
        compile_volume.commit()

    @modal.method()
    def readiness(self) -> dict[str, Any]:
        import torch

        return {
            "serving_runtime_module": SERVING_RUNTIME_MODULE,
            "serving_runtime_preloaded": SERVING_RUNTIME_MODULE in sys.modules,
            "serving_runtime_import_seconds": self.serving_runtime_import_seconds,
            "snapshot_build_seconds": self.snapshot_build_seconds,
            "cuda_initialized": torch.cuda.is_initialized(),
            "max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        }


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
    elif action == "profile-startup-cpu":
        print(json.dumps(profile_startup_cpu.remote(), indent=2, sort_keys=True))
    elif action == "profile-weight-io":
        print(json.dumps(profile_weight_io_cpu.remote(), indent=2, sort_keys=True))
    elif action == "profile-direct-runtime":
        print(json.dumps(profile_direct_runtime_cpu.remote(), indent=2, sort_keys=True))
    elif action == "profile-next-cold-start":
        print(json.dumps(profile_next_cold_start_cpu.remote(), indent=2, sort_keys=True))
    elif action == "set-prefetch-flag":
        enabled = os.environ.get("H3_PREFETCH_WEIGHTS", "0") in {"1", "true", "TRUE"}
        print(json.dumps(set_prefetch_flag.remote(enabled), indent=2, sort_keys=True))
    elif action == "set-adaln-cache-flag":
        enabled = os.environ.get("H3_ADALN_CACHE", "0") in {"1", "true", "TRUE"}
        print(json.dumps(set_adaln_cache_flag.remote(enabled), indent=2, sort_keys=True))
    elif action == "build-adaln-cache":
        print(json.dumps(build_adaln_cache.remote(), indent=2, sort_keys=True))
    elif action == "probe-snapshot":
        print(
            json.dumps(
                SnapshotProbe().readiness.remote(), indent=2, sort_keys=True
            )
        )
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
            "profile-startup-cpu, profile-weight-io, profile-direct-runtime, "
            "profile-next-cold-start, set-prefetch-flag, set-adaln-cache-flag, "
            "build-adaln-cache, probe-snapshot, readiness, or generate"
        )
