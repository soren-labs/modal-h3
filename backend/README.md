# MiniMax H3 FL2VA on Modal

Phase 0 deploys one SGLang FL2VA server on one B300. Base and Turbo share the
same container; Turbo uses the pinned Larry LoRA in dynamic mode.

## Resources

- GPU: `B300:1`
- CPU: 32 physical cores
- Memory: 256 GiB
- Ephemeral disk: 512 GiB (Modal's minimum explicit disk request)
- Model Volume: `minimax-h3-models`
- Media Volume: `minimax-h3-media`
- Minimum containers: 0
- Maximum containers: 1
- Keep-warm: `H3_KEEP_WARM_SECONDS` (600 seconds during initial smoke tests)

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

## Gate B command

This is the first command that requests a B300:

```bash
H3_KEEP_WARM_SECONDS=600 \
uvx modal run -m backend.modal_app \
  --action generate \
  --preset base_reference \
  --task t2va \
  --seed 1101
```

If the standard 5-second, 50-grid-point request OOMs or produces an invalid
MP4, stop. Do not silently enable FP8, lower steps, or add GPUs.
