"""Time the serving-runtime import. Does not load FL2VA weights."""

from __future__ import annotations

import json
import time

started = time.perf_counter()
import sglang.multimodal_gen.runtime.launch_server  # noqa: F401

print(
    json.dumps(
        {
            "module": "sglang.multimodal_gen.runtime.launch_server",
            "import_seconds": round(time.perf_counter() - started, 3),
        }
    )
)
