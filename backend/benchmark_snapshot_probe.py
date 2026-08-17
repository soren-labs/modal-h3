"""Validate the CPU-only deep-import snapshot without allocating a GPU."""

from __future__ import annotations

import argparse
import json
import time

import modal

from backend.modal_app import APP_NAME


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--delay", type=float, default=12.0)
    args = parser.parse_args()

    probe_cls = modal.Cls.from_name(APP_NAME, "SnapshotProbe")
    probe = probe_cls()

    results = []
    for index in range(2):
        started = time.monotonic()
        result = probe.readiness.remote()
        result["call_index"] = index
        result["client_wall_seconds"] = time.monotonic() - started
        results.append(result)
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        if index == 0 and args.delay > 0:
            print(f"Waiting {args.delay:.1f}s for the snapshot container to stop...")
            time.sleep(args.delay)

    first, second = results
    saved = first["client_wall_seconds"] - second["client_wall_seconds"]
    print(
        json.dumps(
            {
                "first_call_seconds": first["client_wall_seconds"],
                "second_call_seconds": second["client_wall_seconds"],
                "client_seconds_saved": saved,
                "serving_runtime_preloaded": second[
                    "serving_runtime_preloaded"
                ],
                "cuda_initialized": second["cuda_initialized"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
