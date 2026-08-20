"""L2/L3 probe: interpreter, CUDA visibility, and Volume mounts. No model load."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

result: dict[str, object] = {
    "python": sys.version.split()[0],
    "cwd": os.getcwd(),
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "model_root_exists": Path("/models/MiniMax-H3").is_dir(),
    "compile_cache_exists": Path("/modal-volumes/h3-compile-cache").is_dir(),
}

try:
    import torch

    result["torch"] = torch.__version__
    result["torch_cuda"] = torch.version.cuda
    result["cuda_available"] = bool(torch.cuda.is_available())
    result["cuda_initialized"] = bool(torch.cuda.is_initialized())
    result["device_count"] = int(torch.cuda.device_count())
    if result["device_count"]:
        result["device_name"] = torch.cuda.get_device_name(0)
except Exception as exc:  # noqa: BLE001
    result["torch_error"] = f"{type(exc).__name__}: {exc}"

print(json.dumps(result, indent=2, sort_keys=True))
