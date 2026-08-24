# MiniMax H3 FL2VA on Modal

Deploy SGLang FL2VA on one B300. Callers use the CPU FastAPI app
`minimax-h3-api` (`POST /v1/videos`) or the Modal class `H3Worker`.

```python
import modal

H3Worker = modal.Cls.from_name("minimax-h3-fl2va", "H3Worker")
H3Worker(mode="base").readiness.remote()
H3Worker(mode="base").generate.remote(
    preset_name="base_fast",
    task="t2va",
    prompt="...",
    seed=1101,
)
```

## Resources

- GPU: `B300:1`
- CPU: 32 physical cores
- Memory: 256 GiB
- Ephemeral disk: 512 GiB
- Model Volume: `minimax-h3-models` (~120GB FL2VA weights stay here)
- Media Volume: `minimax-h3-media`
- Compile-cache Volume: `minimax-h3-compile-cache` (JIT + AdaLN cache)
- App: `minimax-h3-fl2va` (`H3Worker` only)
- Keep-warm: `H3_KEEP_WARM_SECONDS` (default 600)
- Memory snapshot: enabled. Default is a **CPU** snapshot
  (`H3_ENABLE_GPU_SNAPSHOT=0`): `snap=True` must not import torch/sglang.
  Restore clears `CUDA_VISIBLE_DEVICES=none` and initializes CUDA on the B300.
  GPU snapshots (`H3_ENABLE_GPU_SNAPSHOT=1`) still hang this account on NCCL.
  Weights stay on Volume.
- After restore, SGLang runs in-process threads. Do not fork or spawn.
  Do not redeploy `minimax-h3-fl2va` after a successful restore, or the
  snapshot is discarded.

Prefetch and AdaLN default on when their Volume flag files are missing.
`/health` does not run warmup.

## Deploy from zero into a new Modal account

Prerequisites: WSL/Linux, Git, `uv`, a Modal account with Volume quota for
~145GB of pinned model files, and B300 access. Tokens stay in Modal's local
profile; they are never accepted by the bootstrap script or written to source.

```bash
uv sync --project backend --locked
uv run --project backend modal token new
uv run --project backend modal profile activate YOUR_PROFILE

uv run --project backend python -m backend.bootstrap_modal
```

Gates in order:

1. Verify the active Modal profile and token.
2. Create the three named Volumes through the App definition.
3. Build and verify the pinned SGLang runtime without a GPU.
4. Download the pinned FL2VA tree and Turbo LoRA, then commit them.
5. Verify critical files, shard counts, revisions, and total size.
6. Deploy `minimax-h3-fl2va` with zero minimum containers.
7. Archive Git-controlled `backend/` source under
   `minimax-h3-models/deployments/<git-commit>`.
8. Build the t2va/21-step AdaLN cache on one B300 (skip with
   `--skip-adaln-cache`).

Measure a true snapshot restore after that:

```bash
uv run --project backend python -m backend.bootstrap_modal --with-readiness
```

Useful resume flags: `--skip-runtime-check`, `--skip-model-prepare`,
`--skip-source-archive`, `--skip-adaln-cache`. Model verification always
runs before deployment.

## Day-to-day commands

```bash
uv run --project backend python -m modal run -m backend.modal_app --action status
uv run --project backend python -m modal run -m backend.modal_app --action verify-runtime
uv run --project backend python -m modal run -m backend.modal_app --action prepare
uv run --project backend python -m modal run -m backend.modal_app --action verify-models
uv run --project backend python -m modal run -m backend.modal_app --action build-adaln-cache
```

`modal run` does not use Memory Snapshot. Deploy, then measure restore→healthy:

```bash
H3_KEEP_WARM_SECONDS=20 uv run --project backend python -m modal deploy -m backend.modal_app
PYTHONPATH=. uv run --project backend python -m backend.benchmark_cold_start \
  --mode base --measure-restore
```

Acceptance metric is `volume_load_seconds` (snapshot restore → `/health=200`).
Do not count B300 queue time, `client_wall_seconds`, or first-generate JIT.

Old-account GPU-snapshot baseline (2026-08-18): **97.53s**. This account's
reusable score is the latest `backend/benchmarks/*-cpu-snapshot-restore.json`
(`restored_from_snapshot=true`). Do not redeploy after that file is written.

## Generate

`modal run` allocates a B300 without a snapshot:

```bash
H3_KEEP_WARM_SECONDS=600 \
uv run --project backend python -m modal run -m backend.modal_app \
  --action generate \
  --mode base \
  --preset base_reference \
  --task t2va \
  --seed 1101
```

Prefer the deployed class after bootstrap so restore uses the GPU snapshot.
