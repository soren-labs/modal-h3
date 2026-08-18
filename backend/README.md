# MiniMax H3 FL2VA on Modal

Phase 0 deploys SGLang FL2VA on one B300. Base and Turbo are parameterized
worker variants with separate autoscaling pools and a small-runtime CPU snapshot. The Base
variant does not construct LoRA layers; Turbo uses the pinned Larry LoRA.

## Resources

- GPU: `B300:1`
- CPU: 32 physical cores
- Memory: 256 GiB
- Ephemeral disk: 512 GiB (Modal's minimum explicit disk request)
- Model Volume: `minimax-h3-models`
- Media Volume: `minimax-h3-media`
- Compile-cache Volume: `minimax-h3-compile-cache`
- Minimum containers: 0
- Maximum containers: 1
- Keep-warm: `H3_KEEP_WARM_SECONDS` (600 seconds during initial smoke tests)
- CPU memory snapshot for imports and runtime metadata: enabled
- GPU/full-model memory snapshot: disabled

The 120GB-class model remains on the model Volume and is loaded after snapshot
restore. The snapshot contains only imported Python runtime state and package
metadata; it never calls CUDA or reads safetensors. The compile-cache Volume
persists SGLang, CUDA, Triton, TorchInductor, FlashInfer, and XDG small-file
caches. SGLang's startup warmup is disabled, and its direct GPU weight loader
reads the large shards from the model Volume only after restore.

## Deploy from zero into a new Modal account

Prerequisites: WSL/Linux, Git, `uv`, a Modal account with enough Volume quota
for roughly 145GB of pinned model files, and B300 access if the optional
readiness probe will be run. Authentication is intentionally performed outside
the repository; tokens are never accepted by the bootstrap script or written
to source files.

From a fresh clone at the repository root:

```bash
uv sync --project backend --locked
uv run --project backend modal token new
# If the account has multiple profiles:
uv run --project backend modal profile activate YOUR_PROFILE

uv run --project backend python -m backend.bootstrap_modal
```

For a headless machine, set the token with Modal's CLI before bootstrap. Pass
token values through the shell/environment or a secret manager, never commit
them:

```bash
uv run --project backend modal token set \
  --token-id "$MODAL_TOKEN_ID" \
  --token-secret "$MODAL_TOKEN_SECRET" \
  --profile YOUR_PROFILE
uv run --project backend modal profile activate YOUR_PROFILE
```

The bootstrap is restartable and performs these gates in order:

1. Verify the active Modal profile and token.
2. Create `minimax-h3-models`, `minimax-h3-media`, and
   `minimax-h3-compile-cache` through the App definition.
3. Build and verify the pinned SGLang runtime without a GPU.
4. Download only the pinned FL2VA tree and Turbo LoRA, using 32 and 8 parallel
   workers respectively, then commit them to the model Volume.
5. Verify critical files, shard counts, revisions, and total size.
6. Deploy `minimax-h3-fl2va` with zero minimum containers.
7. Archive only Git-controlled `backend/` source files under
   `minimax-h3-models/deployments/<git-commit>`.

The default flow does not allocate a B300. To deploy and immediately test a
real cold start:

```bash
uv run --project backend python -m backend.bootstrap_modal --with-readiness
```

Useful resume flags are `--skip-runtime-check`, `--skip-model-prepare`, and
`--skip-source-archive`. Model verification always runs before deployment, so a
partial or incompatible model tree cannot silently produce a deployed App.

## Gate A commands

Run from the repository root with the authenticated WSL Modal profile:

```bash
uvx modal run -m backend.modal_app --action status
uvx modal run -m backend.modal_app --action verify-runtime
uvx modal run -m backend.modal_app --action prepare
uvx modal run -m backend.modal_app --action verify-models
```

The model server must use `/models/MiniMax-H3` together with
`--model-variant fl2va`. Do not point SGLang directly at the `FL2VA`
subdirectory.

## Deploy and benchmark cold start

Memory snapshots are disabled for ephemeral `modal run` Apps. Deploy first,
then invoke the deployed class through the local benchmark client:

```bash
uvx modal deploy -m backend.modal_app
uv run --project backend python -m backend.benchmark_cold_start --mode base
```

The first call creates the lightweight CPU snapshot. A valid optimized
cold-start measurement must confirm snapshot restoration and report both
`volume_load_seconds` and client wall time. Weight loading is deliberately part
of this measurement because weights are not stored in the snapshot. The
readiness payload now also includes `fork_restore`, `startup_phases`, and
`prefetch_stats`.

First-round Base result on B300 (2026-08-17):

- Lightweight CPU snapshot build: 67.65 seconds (one-time per snapshot image)
- Snapshot restore through healthy SGLang: 310.31 seconds
- First benchmark client wall time: 416.88 seconds (includes scheduling and snapshot creation)
- Previous no-optimization SGLang startup: 630.61 seconds

This is a 50.8% reduction in the comparable server startup measurement, but it
does not meet the 180-second target.

Third-round CPU probes (2026-08-18), no GPU:

- Concurrent Volume reads of all 29 FL2VA safetensors (144.02 GiB) at 16 threads:
  93.03 seconds, 1.44 GiB/s. Sequential 1-thread Transformer reads on the small
  CPU container were 265.88 seconds and are not a B300 estimate.
- `DiffGenerator` still starts a local scheduler process. HuggingFace
  `ModularPipeline` does not, but this pinned SGLang image's Diffusers 0.37.0
  has no MiniMax H3 exports, so Direct Diffusers is not runnable yet.

After deploy, page-cache prefetch is toggled on the compile-cache Volume so
Base/Turbo still share one GPU pool. Sequential A/B (prefetch off, stop the
container, prefetch on), readiness only:

```bash
H3_KEEP_WARM_SECONDS=20 uvx modal deploy -m backend.modal_app
PYTHONPATH=. uv run --project backend python -m backend.benchmark_cold_start \
  --mode base --ab-prefetch
```

CPU-only probes that do not allocate a B300:

```bash
uvx modal run -m backend.modal_app --action profile-weight-io
uvx modal run -m backend.modal_app --action profile-direct-runtime
```

Third-round B300 A/B (2026-08-18), readiness only:

- Snapshot restore + 16-thread page-cache prefetch: **174.94 seconds**
  restore→healthy (CLI/import 5.04 seconds, prefetch 144.02 GiB in 34.05 seconds
  at 3.94 GiB/s). Client wall 197.19 seconds includes scheduling.
- Same-container start after building the snapshot, prefetch off: 219.23 seconds.
- Serving runtime is inherited across the outer fork. Inner SGLang GPU workers
  must `spawn`; forcing them to `fork` crashes with CUDA re-initialization.

This meets the 180-second restore→healthy target. Stay on fork + prefetch. Do
not add a Direct Diffusers worker on this round. The failed deep GPU-runtime
snapshot experiment is not deployed.

Fourth-round CPU probes and one B300 (2026-08-18):

```bash
uvx modal run -m backend.modal_app --action profile-startup-cpu
uvx modal run -m backend.modal_app --action profile-next-cold-start
H3_KEEP_WARM_SECONDS=20 uvx modal deploy -m backend.modal_app
PYTHONPATH=. uv run --project backend python -m backend.benchmark_cold_start \
  --mode base --restore-and-jit
```

- AdaLN skip: 24.29 GiB of transformer projections. Cache built in 55.6s
  (388 MiB) onto the compile-cache Volume.
- spawn re-import on CPU: 22.62s. forkserver reuses the import in ~0s without
  initializing CUDA.
- B300 restore→healthy: 169.97s with prefetch, **157.95s** with prefetch +
  AdaLN cache. Transformer load 56.44s → 32.45s.
- First `base_fast` generate 181.14s, second 58.29s (JIT tax ~123s, not in
  the 180s metric). Both wrote valid 5s 1344×768 MP4 with AAC 32kHz stereo.
- Worker JSON phases now cover CUDA, dist, and each FL2VA component. Inner
  GPU worker inherited snapshot imports (~0s) because `launch_server`'s
  `mp.Process` still forked before CUDA init.
- AdaLN cache flag `h3_adaln_cache` is left on after the A/B.

## Non-snapshot smoke command

This is the first command that requests a B300:

```bash
H3_KEEP_WARM_SECONDS=600 \
uvx modal run -m backend.modal_app \
  --action generate \
  --mode base \
  --preset base_reference \
  --task t2va \
  --seed 1101
```

If the standard 5-second, 50-grid-point request OOMs or produces an invalid
MP4, stop. Do not silently enable FP8, lower steps, or add GPUs.
