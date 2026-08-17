import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import modal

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
        time.sleep(5)
    raise TimeoutError(f"SGLang did not become healthy within {timeout:.0f}s")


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

        # These imports consist of many small Python/shared-library files. Keeping
        # their CPU state in the snapshot avoids placing any safetensors weights in
        # it and, crucially, performs no torch.cuda operation before restoration.
        import importlib.metadata

        import sglang

        distribution_versions: dict[str, str] = {}
        for name in ("torch", "transformers", "diffusers", "sglang"):
            try:
                distribution_versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                distribution_versions[name] = "not-installed"
        self.snapshot_runtime = {
            "sglang": str(getattr(sglang, "__version__", "unknown")),
            "python": sys.version.split()[0],
            "distributions": distribution_versions,
        }
        self.snapshot_build_seconds = time.monotonic() - build_started
        print(
            f"Small-file CPU snapshot ready: mode={self.mode} "
            f"build_seconds={self.snapshot_build_seconds:.3f}",
            flush=True,
        )

    @modal.enter(snap=False)
    def load_weights_from_volume(self) -> None:
        load_started = time.monotonic()
        self.container_started_at = time.time()
        self.model_validation = _validate_worker_model_tree(self.mode)
        _configure_compile_cache_env()
        command = _server_command(self.mode)
        print("Starting SGLang from Volume weights:", " ".join(command), flush=True)
        self.proc = subprocess.Popen(command, start_new_session=True)
        _wait_for_server(self.proc, WORKER_STARTUP_TIMEOUT_SECONDS - 60)
        self.volume_load_seconds = time.monotonic() - load_started
        compile_volume.commit()
        print(
            f"Volume-backed worker ready: mode={self.mode} "
            f"load_seconds={self.volume_load_seconds:.3f}",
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
        return record

    @modal.exit()
    def stop(self) -> None:
        if not hasattr(self, "proc"):
            return
        if self.proc.poll() is not None:
            return
        os.killpg(self.proc.pid, signal.SIGTERM)
        try:
            self.proc.wait(timeout=25)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)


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
            "readiness, or generate"
        )
