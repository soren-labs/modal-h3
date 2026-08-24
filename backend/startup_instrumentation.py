"""In-process SGLang worker instrumentation for GPU-snapshot restore.

Restore keeps CUDA in this interpreter. The 1-GPU scheduler and HTTP server run
in threads of the restored process: emit JSON phases, patch loaders, then run
the real scheduler. Do not fork or spawn after a GPU snapshot.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

SGLANG_STARTUP_LOG = Path(os.environ.get("H3_STARTUP_LOG", "/tmp/h3-sglang-startup.log"))
SERVING_RUNTIME_MODULE = "sglang.multimodal_gen.runtime.launch_server"


def cuda_is_in_bad_fork() -> bool:
    try:
        import torch

        checker = getattr(torch.cuda, "_is_in_bad_fork", None)
        return bool(checker()) if callable(checker) else False
    except Exception:
        return False


def cuda_is_initialized() -> bool | None:
    try:
        import torch

        return bool(torch.cuda.is_initialized())
    except Exception:
        return None


def process_identity() -> dict[str, Any]:
    """Describe the interpreter that is about to run the inner worker."""

    main_mod = sys.modules.get("__main__")
    return {
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "module_count": len(sys.modules),
        "modal_app_loaded": "backend.modal_app" in sys.modules,
        "launch_server_loaded": SERVING_RUNTIME_MODULE in sys.modules,
        "main_file": getattr(main_mod, "__file__", None),
        "argv0": sys.argv[0] if sys.argv else None,
    }


def emit_phase(phase: str, **fields: Any) -> None:
    """Write one JSON phase line to stdout and the startup log file."""

    payload = {"phase": phase, "ts": time.time(), **fields}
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
    """Patch SGLang loader internals inside the in-process worker only."""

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
        import datetime
        import socket

        import torch.distributed as dist

        started = time.perf_counter()
        emit_phase(
            "dist_init_start",
            seconds=started - origin,
            tp_size=kwargs.get("tp_size", args[0] if args else None),
            master_addr=os.environ.get("MASTER_ADDR"),
            master_port=os.environ.get("MASTER_PORT"),
        )
        original_init = dist.init_process_group

        def init_process_group(*pg_args: Any, **pg_kwargs: Any) -> Any:
            pg_kwargs.pop("device_id", None)
            pg_kwargs.setdefault("timeout", datetime.timedelta(seconds=90))
            init_method = pg_kwargs.get("init_method")
            if init_method in (None, "env://"):
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
                sock.close()
                pg_kwargs["init_method"] = f"tcp://127.0.0.1:{port}"
            emit_phase(
                "dist_init_pg",
                seconds=time.perf_counter() - origin,
                backend=str(pg_kwargs.get("backend", pg_args[0] if pg_args else None)),
                init_method=str(pg_kwargs.get("init_method")),
                world_size=str(pg_kwargs.get("world_size")),
            )
            return original_init(*pg_args, **pg_kwargs)

        dist.init_process_group = init_process_group  # type: ignore[method-assign]
        try:
            result = original_dist(*args, **kwargs)
        finally:
            dist.init_process_group = original_init  # type: ignore[method-assign]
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
    """Thread target: time inherited imports, patch loaders, then run SGLang's scheduler."""

    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    origin = time.perf_counter()
    emit_phase(
        "spawn_child_start",
        seconds=0.0,
        serving_runtime_inherited=SERVING_RUNTIME_MODULE in sys.modules,
        cuda_initialized=cuda_is_initialized(),
        **process_identity(),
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


class ServerThread:
    """Run SGLang's blocking dispatch in a daemon thread of the restored process."""

    def __init__(
        self,
        *,
        target: Any,
        args: tuple[Any, ...] = (),
        name: str = "sglang-fl2va-server",
    ) -> None:
        self.error: BaseException | None = None
        self._target = target
        self._args = args
        self.name = name
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)

    def _run(self) -> None:
        try:
            self._target(*self._args)
        except BaseException as exc:  # noqa: BLE001
            self.error = exc
            emit_phase(
                "server_thread_error",
                error=f"{type(exc).__name__}: {exc}",
            )
            raise

    def start(self) -> None:
        self._thread.start()

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout)

    def is_alive(self) -> bool:
        return self._thread.is_alive()

    @property
    def exitcode(self) -> int | None:
        if self._thread.is_alive():
            return None
        return 1 if self.error else 0

    @property
    def pid(self) -> int:
        return os.getpid()


def install_inprocess_monolithic_launch(origin: float) -> None:
    """Run the 1-GPU scheduler in a thread of this CUDA-capable process.

    launch_server uses mp.Process then closes pipe ends in the parent. That is
    correct across processes, but threads share the fd table, so those closes
    would kill the ready handshake. Patch the monolithic launcher instead.
    uvicorn also installs signal handlers; disable them so HTTP can run off
    the Modal main thread.
    """

    import multiprocessing as mp

    import uvicorn
    from sglang.multimodal_gen.runtime import launch_server
    from sglang.multimodal_gen.runtime.entrypoints.http_server import create_app
    from sglang.multimodal_gen.runtime.server_args import set_global_server_args
    from sglang.multimodal_gen.runtime.utils.logging_utils import (
        configure_logger,
        logger,
    )
    from sglang.multimodal_gen.runtime.utils.trace_wrapper import init_diffusion_tracing

    _ensure_backend_importable()
    os.environ["H3_STARTUP_LOG"] = str(SGLANG_STARTUP_LOG)
    os.environ.setdefault("PYTHONUNBUFFERED", "1")

    def inprocess_launch(server_args: Any, launch_http_server: bool = True) -> list[Any]:
        configure_logger(server_args)
        logger.info("Starting in-process GPU-snapshot worker...")
        reader, writer = mp.Pipe(duplex=False)
        error: list[BaseException] = []

        def worker() -> None:
            try:
                instrumented_run_scheduler_process(
                    0,
                    0,
                    server_args.master_port,
                    server_args,
                    writer,
                    None,
                    None,
                    [],
                    [],
                )
            except BaseException as exc:  # noqa: BLE001
                error.append(exc)
                emit_phase(
                    "inprocess_worker_error",
                    seconds=time.perf_counter() - origin,
                    error=f"{type(exc).__name__}: {exc}",
                )
                try:
                    writer.close()
                except Exception:
                    pass
                raise

        thread = threading.Thread(
            target=worker,
            name="sglang-diffusionWorker-0",
            daemon=True,
        )
        emit_phase(
            "inner_process_start",
            seconds=time.perf_counter() - origin,
            name=thread.name,
            target_name="instrumented_run_scheduler_process",
            start_method="thread",
            cuda_initialized=cuda_is_initialized(),
            cuda_bad_fork=cuda_is_in_bad_fork(),
        )
        thread.start()
        try:
            data = reader.recv()
        except EOFError as exc:
            detail = f"{type(error[0]).__name__}: {error[0]}" if error else "eof"
            raise RuntimeError(
                f"in-process scheduler died before ready ({detail})"
            ) from exc
        if data.get("status") != "ready":
            raise RuntimeError(f"Initialization failed: {data}")
        emit_phase(
            "scheduler_ready",
            seconds=time.perf_counter() - origin,
            status=data.get("status"),
        )
        if not launch_http_server:
            return [thread]

        init_diffusion_tracing(server_args, "DiffHTTPServer")
        set_global_server_args(server_args)
        app = create_app(server_args)
        config = uvicorn.Config(
            app,
            use_colors=True,
            log_level=server_args.log_level,
            host=server_args.host,
            port=server_args.port,
            reload=False,
            ws_per_message_deflate=False,
        )
        server = uvicorn.Server(config)
        server.install_signal_handlers = False
        emit_phase("http_server_start", seconds=time.perf_counter() - origin)
        server.run()
        return [thread]

    launch_server.launch_server = inprocess_launch  # type: ignore[method-assign]
