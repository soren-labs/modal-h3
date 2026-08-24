"""Pre-cover Modal memory-snapshot worker types after deploy.

Snapshots are created on-demand and are specific to the host worker type
(CPU flags, NVIDIA driver). GPU functions need about 2-3 snapshots per GPU
type. A production request that lands on an uncovered worker recaptures
(150–200s) instead of restoring (~66s).

This script repeatedly cold-starts H3Worker, draining between calls, until
consecutive restores succeed. Misses during this run create the missing
snapshots; they are deploy-time cost, not user-facing latency.

Do not redeploy while covering: a new Function version discards snapshots.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from backend.benchmark_cold_start import (
    _call_readiness,
    stop_h3_containers,
    wait_until_no_containers,
)


def classify_boot(result: dict[str, Any]) -> str:
    if not result.get("healthy"):
        return "failed"
    if result.get("restored_from_snapshot"):
        return "hit"
    return "miss"


def gpu_fingerprint(result: dict[str, Any]) -> str:
    cuda = (result.get("snapshot_runtime") or {}).get("cuda") or {}
    env = (cuda.get("cpu_snapshot_env") or {}).get("after") or {}
    return str(
        env.get("NVIDIA_VISIBLE_DEVICES")
        or cuda.get("device_name")
        or "unknown"
    )


def summarize_boot(result: dict[str, Any], *, attempt: int) -> dict[str, Any]:
    return {
        "attempt": attempt,
        "kind": classify_boot(result),
        "healthy": bool(result.get("healthy")),
        "restored_from_snapshot": bool(result.get("restored_from_snapshot")),
        "volume_load_seconds": result.get("volume_load_seconds"),
        "client_wall_seconds": result.get("client_wall_seconds"),
        "snapshot_build_seconds": result.get("snapshot_build_seconds"),
        "gpu": gpu_fingerprint(result),
        "snapshot_kind": (result.get("snapshot_runtime") or {}).get("snapshot_kind"),
    }


def cover_mode(
    mode: str,
    *,
    consecutive_hits: int,
    max_attempts: int,
) -> dict[str, Any]:
    """Cold-start `mode` until `consecutive_hits` restores in a row."""

    boots: list[dict[str, Any]] = []
    streak = 0
    stop_h3_containers()
    wait_until_no_containers()

    for attempt in range(1, max_attempts + 1):
        print(f"\n=== {mode} coverage {attempt}/{max_attempts} ===", flush=True)
        result = _call_readiness(mode)
        boot = summarize_boot(result, attempt=attempt)
        boots.append(boot)
        print(json.dumps(boot, indent=2, sort_keys=True), flush=True)
        stop_h3_containers()
        wait_until_no_containers()

        if boot["kind"] == "hit":
            streak += 1
        else:
            streak = 0
        if streak >= consecutive_hits:
            break

    hits = sum(1 for boot in boots if boot["kind"] == "hit")
    misses = sum(1 for boot in boots if boot["kind"] == "miss")
    covered = streak >= consecutive_hits
    return {
        "mode": mode,
        "covered": covered,
        "consecutive_hits_required": consecutive_hits,
        "attempts": len(boots),
        "hits": hits,
        "misses": misses,
        "unique_gpus": sorted({boot["gpu"] for boot in boots}),
        "hit_volume_load_seconds": [
            boot["volume_load_seconds"]
            for boot in boots
            if boot["kind"] == "hit"
        ],
        "miss_volume_load_seconds": [
            boot["volume_load_seconds"]
            for boot in boots
            if boot["kind"] == "miss"
        ],
        "boots": boots,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        action="append",
        choices=("base", "turbo"),
        dest="modes",
        help="Repeat to cover multiple parameterized pools. Default: base then turbo.",
    )
    parser.add_argument(
        "--consecutive-hits",
        type=int,
        default=3,
        help="Stop a mode after this many restores in a row. Modal needs 2-3 GPU snapshots.",
    )
    parser.add_argument("--max-attempts", type=int, default=8)
    parser.add_argument(
        "--output",
        default="backend/benchmarks/snapshot-coverage.json",
    )
    args = parser.parse_args()
    modes = args.modes or ["base", "turbo"]

    started = time.time()
    reports = [
        cover_mode(
            mode,
            consecutive_hits=args.consecutive_hits,
            max_attempts=args.max_attempts,
        )
        for mode in modes
    ]
    payload = {
        "schema": 1,
        "seconds": round(time.time() - started, 3),
        "modes": reports,
        "all_covered": all(report["covered"] for report in reports),
        "keep": "Do not modal deploy after this run; that discards coverage.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    print(f"wrote {output}", flush=True)
    if not payload["all_covered"]:
        raise SystemExit(
            "snapshot coverage incomplete; rerun or raise --max-attempts"
        )


if __name__ == "__main__":
    main()
