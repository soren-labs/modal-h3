"""Spawn-safe SGLang worker instrumentation.

The outer Modal process forks the SGLang server so snapshot imports survive.
Inner `sglang-diffusionWorker` processes are started with spawn, so monkeypatches
in the forked parent do not apply there. This module is the spawn target: the
child imports it by name, emits JSON phases, then runs the real scheduler.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

SGLANG_STARTUP_LOG = Path(os.environ.get("H3_STARTUP_LOG", "/tmp/h3-sglang-startup.log"))
SERVING_RUNTIME_MODULE = "sglang.multimodal_gen.runtime.launch_server"


def emit_phase(phase: str, **fields: Any) -> None:
    """Write one JSON phase line to stdout and the startup log file."""

    payload = {"phase": phase, **fields}
    line = json.dumps(payload, default=str)
    print(line, flush=True)
    try:
        SGLANG_STARTUP_LOG.parent.mkdir(parents=True, exist_ok=True)
        with SGLANG_STARTUP_LOG.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError:
        pass


def _ensure_backend_importable() -> None:
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    existing = os.environ.get("PYTHONPATH", "")
    parts = [item for item in existing.split(os.pathsep) if item]
    if root not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([root, *parts]) if parts else root


def _install_loader_patches(origin: float) -> None:
    """Patch SGLang loader internals inside the spawn worker only."""

    from sglang.multimodal_gen.runtime.loader.component_loaders.component_loader import (
        PipelineComponentLoader,
    )
    from sglang.multimodal_gen.runtime.loader import fsdp_load, weight_utils
    from sglang.multimodal_gen.runtime.managers import gpu_worker
    from sglang.multimodal_gen.runtime.pipelines_core import composed_pipeline_base

    original_load_component = PipelineComponentLoader.load_component
    original_iterator = weight_utils.safetensors_weights_iterator
    original_init = gpu_worker.GPUWorker.init_device_and_model
    original_dist = gpu_worker.maybe_init_distributed_environment_and_model_parallel
    original_build = gpu_worker.build_pipeline
    original_set_device = gpu_worker.current_platform.set_device

    def wrapped_set_device(*args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        emit_phase("cuda_init_start", seconds=started - origin)
        result = original_set_device(*args, **kwargs)
        emit_phase("cuda_init_done", seconds=time.perf_counter() - origin)
        return result

    def wrapped_dist(*args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        emit_phase(
            "dist_init_start",
            seconds=started - origin,
            tp_size=kwargs.get("tp_size", args[0] if args else None),
        )
        result = original_dist(*args, **kwargs)
        emit_phase("dist_init_done", seconds=time.perf_counter() - origin)
        return result

    def wrapped_build(*args: Any, **kwargs: Any) -> Any:
        emit_phase("pipeline_build_start", seconds=time.perf_counter() - origin)
        result = original_build(*args, **kwargs)
        emit_phase("pipeline_build_done", seconds=time.perf_counter() - origin)
        return result

    def wrapped_iterator(*args: Any, **kwargs: Any):
        use_runai = kwargs.get("use_runai_model_streamer")
        key_filter = kwargs.get("key_filter")
        if use_runai is None:
            use_runai = bool(
                getattr(weight_utils, "HAS_RUNAI_MODEL_STREAMER", False)
                and getattr(weight_utils.envs, "SGLANG_USE_RUNAI_MODEL_STREAMER", False)
            )
        if key_filter is not None:
            use_runai = False
        emit_phase(
            "weight_iterator_start",
            seconds=time.perf_counter() - origin,
            runai_requested=bool(use_runai),
            key_filter=key_filter is not None,
            files=len(args[0]) if args else None,
        )
        first = True
        count = 0
        nbytes = 0
        for name, tensor in original_iterator(*args, **kwargs):
            if first:
                emit_phase(
                    "first_tensor",
                    seconds=time.perf_counter() - origin,
                    name=str(name),
                    runai_used=bool(use_runai),
                )
                first = False
            count += 1
            try:
                nbytes += int(tensor.numel() * tensor.element_size())
            except Exception:
                pass
            yield name, tensor
        emit_phase(
            "weight_iterator_done",
            seconds=time.perf_counter() - origin,
            tensors=count,
            bytes=nbytes,
            runai_used=bool(use_runai),
        )

    def wrapped_load_component(
        component_name: str,
        component_model_path: str,
        transformers_or_diffusers: str,
        server_args: Any,
        component_architecture: str | None = None,
    ) -> Any:
        emit_phase(
            f"load_{component_name}_start",
            seconds=time.perf_counter() - origin,
            component=component_name,
            path=str(component_model_path),
            library=transformers_or_diffusers,
        )
        started = time.perf_counter()
        result = original_load_component(
            component_name=component_name,
            component_model_path=component_model_path,
            transformers_or_diffusers=transformers_or_diffusers,
            server_args=server_args,
            component_architecture=component_architecture,
        )
        emit_phase(
            f"load_{component_name}_done",
            seconds=time.perf_counter() - origin,
            component=component_name,
            duration_seconds=time.perf_counter() - started,
        )
        return result

    def wrapped_init(self: Any) -> None:
        emit_phase(
            "init_device_and_model_start",
            seconds=time.perf_counter() - origin,
            rank=getattr(self, "rank", None),
        )
        original_init(self)
        emit_phase(
            "init_device_and_model_done",
            seconds=time.perf_counter() - origin,
            rank=getattr(self, "rank", None),
        )

    gpu_worker.current_platform.set_device = wrapped_set_device
    gpu_worker.maybe_init_distributed_environment_and_model_parallel = wrapped_dist
    gpu_worker.build_pipeline = wrapped_build
    gpu_worker.GPUWorker.init_device_and_model = wrapped_init
    PipelineComponentLoader.load_component = staticmethod(wrapped_load_component)
    weight_utils.safetensors_weights_iterator = wrapped_iterator
    fsdp_load.safetensors_weights_iterator = wrapped_iterator
    if hasattr(composed_pipeline_base, "PipelineComponentLoader"):
        composed_pipeline_base.PipelineComponentLoader.load_component = staticmethod(
            wrapped_load_component
        )


def instrumented_run_scheduler_process(*args: Any, **kwargs: Any) -> None:
    """Spawn target: time re-import, patch loaders, then run SGLang's scheduler."""

    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    origin = time.perf_counter()
    emit_phase(
        "spawn_child_start",
        seconds=0.0,
        pid=os.getpid(),
        ppid=os.getppid(),
        serving_runtime_inherited=SERVING_RUNTIME_MODULE in sys.modules,
        cuda_initialized=False,
    )
    from sglang.multimodal_gen.runtime.managers.gpu_worker import run_scheduler_process

    import_seconds = time.perf_counter() - origin
    try:
        import torch

        cuda_initialized = bool(torch.cuda.is_initialized())
    except Exception:
        cuda_initialized = None
    emit_phase(
        "spawn_import_done",
        seconds=import_seconds,
        serving_runtime_inherited=SERVING_RUNTIME_MODULE in sys.modules,
        cuda_initialized=cuda_initialized,
    )
    _install_loader_patches(origin)
    emit_phase("worker_patches_installed", seconds=time.perf_counter() - origin)
    run_scheduler_process(*args, **kwargs)


def install_spawn_worker_wrapper() -> None:
    """Point launch_server's worker target at the instrumented, picklable function.

    Spawn pickles the target by module+name. A locally nested Process subclass
    is not picklable, so we only replace the function object that launch_server
    already looks up at call time.
    """

    _ensure_backend_importable()
    os.environ["H3_STARTUP_LOG"] = str(SGLANG_STARTUP_LOG)
    os.environ.setdefault("PYTHONUNBUFFERED", "1")

    from sglang.multimodal_gen.runtime import launch_server

    launch_server.run_scheduler_process = instrumented_run_scheduler_process
