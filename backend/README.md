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
of this measurement because weights are not stored in the snapshot.

First-round Base result on B300 (2026-08-17):

- Lightweight CPU snapshot build: 67.65 seconds (one-time per snapshot image)
- Snapshot restore through healthy SGLang: 310.31 seconds
- First benchmark client wall time: 416.88 seconds (includes scheduling and snapshot creation)
- Previous no-optimization SGLang startup: 630.61 seconds

This is a 50.8% reduction in the comparable server startup measurement, but it
does not meet the 180-second target. The remaining SGLang CLI/import and
scheduler startup alone take about 163 seconds before the model components are
loaded. A direct in-process/Diffusers A/B path is the next optimization gate;
the failed deep GPU-runtime snapshot experiment is not deployed.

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
