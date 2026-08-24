"""Measure deployed H3Worker restore→healthy using Modal memory snapshots."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import modal

from backend.constants import APP_NAME


def _modal(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "modal", *arguments],
        check=False,
        text=True,
        capture_output=True,
    )


def _app_id() -> str | None:
    listed = _modal("app", "list", "--json")
    if listed.returncode != 0:
        return None
    try:
        rows = json.loads(listed.stdout)
    except json.JSONDecodeError:
        return None
    deployed = None
    for row in rows:
        name = (
            row.get("description")
            or row.get("Name")
            or row.get("name")
            or row.get("app_name")
        )
        if name != APP_NAME:
            continue
        app_id = row.get("App ID") or row.get("app_id") or row.get("id")
        if row.get("state") == "deployed":
            return app_id
        if deployed is None:
            deployed = app_id
    return deployed


def stop_h3_containers() -> list[str]:
    """Terminate running H3Worker containers so the next call is a true cold start."""

    app_id = _app_id()
    args = ["container", "list", "--json"]
    if app_id:
        args.extend(["--app-id", app_id])
    listed = _modal(*args)
    stopped: list[str] = []
    if listed.returncode != 0:
        print(listed.stderr or listed.stdout, flush=True)
        return stopped
    try:
        rows = json.loads(listed.stdout)
    except json.JSONDecodeError:
        return stopped
    for row in rows:
        container_id = row.get("Container ID") or row.get("container_id") or row.get("id")
        if not container_id:
            continue
        result = _modal("container", "stop", str(container_id), "--yes")
        if result.returncode == 0:
            stopped.append(str(container_id))
            print(f"Stopped container {container_id}", flush=True)
        else:
            print(result.stderr or result.stdout, flush=True)
    return stopped


def _list_h3_containers() -> list[dict]:
    app_id = _app_id()
    args = ["container", "list", "--json"]
    if app_id:
        args.extend(["--app-id", app_id])
    listed = _modal(*args)
    if listed.returncode != 0 or not listed.stdout.strip():
        return []
    try:
        rows = json.loads(listed.stdout)
    except json.JSONDecodeError:
        return []
    return rows if isinstance(rows, list) else []


def wait_until_no_containers(timeout: float = 180.0) -> None:
    """Block until this app has no running or pending H3Worker containers."""

    deadline = time.time() + timeout
    while time.time() < deadline:
        rows = _list_h3_containers()
        if not rows:
            return
        stop_h3_containers()
        time.sleep(2)
    raise TimeoutError("containers did not drain")


def _call_readiness(mode: str) -> dict:
    worker_cls = modal.Cls.from_name(APP_NAME, "H3Worker")
    worker = worker_cls(mode=mode)
    started = time.monotonic()
    result = worker.readiness.remote()
    result["client_wall_seconds"] = time.monotonic() - started
    return result


def _phase_seconds(result: dict, name: str):
    return ((result.get("startup_phases") or {}).get("phases") or {}).get(name, {}).get(
        "seconds"
    )


def _run_measure_restore(mode: str) -> dict:
    stop_h3_containers()
    wait_until_no_containers()

    results = []
    for label in ("create", "restore", "confirm"):
        print(f"\n=== {label} ===", flush=True)
        result = _call_readiness(mode)
        result["ab_label"] = label
        results.append(result)
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        stop_h3_containers()
        wait_until_no_containers()

    create, restore, confirm = results
    if not restore.get("healthy"):
        raise SystemExit("restore did not reach /health=200")
    if not restore.get("restored_from_snapshot"):
        raise SystemExit(
            "restore call did not restore from a memory snapshot "
            "(likely CPU snapshot create fallback). Not a valid score."
        )
    confirm_restored = bool(
        confirm.get("restored_from_snapshot") and confirm.get("healthy")
    )
    if not confirm_restored:
        print(
            "confirm was not a snapshot restore (Modal often recaptures on a "
            "new worker type). restore score is still valid.",
            flush=True,
        )

    summary = {
        "create_volume_load_seconds": create.get("volume_load_seconds"),
        "create_client_wall_seconds": create.get("client_wall_seconds"),
        "create_restored_from_snapshot": create.get("restored_from_snapshot"),
        "restore_volume_load_seconds": restore.get("volume_load_seconds"),
        "restore_client_wall_seconds": restore.get("client_wall_seconds"),
        "restore_restored_from_snapshot": restore.get("restored_from_snapshot"),
        "restore_snapshot_kind": (
            (restore.get("snapshot_runtime") or {}).get("snapshot_kind")
        ),
        "restore_spawn_import_seconds": _phase_seconds(restore, "spawn_import_done"),
        "restore_cli_import_seconds": _phase_seconds(restore, "cli_import_done"),
        "restore_inner_start_method": (
            ((restore.get("startup_phases") or {}).get("phases") or {})
            .get("inner_process_start", {})
            .get("start_method")
        ),
        "restore_cuda_available": (
            (restore.get("snapshot_runtime") or {}).get("cuda") or {}
        ).get("cuda_available"),
        "confirm_volume_load_seconds": confirm.get("volume_load_seconds"),
        "confirm_client_wall_seconds": confirm.get("client_wall_seconds"),
        "confirm_restored_from_snapshot": confirm.get("restored_from_snapshot"),
        "target_seconds": 90,
        "restore_meets_target": bool(
            restore.get("volume_load_seconds") is not None
            and float(restore["volume_load_seconds"]) <= 90
        ),
        "same_order_as_restore": bool(
            confirm.get("volume_load_seconds") is not None
            and restore.get("volume_load_seconds") is not None
            and abs(
                float(confirm["volume_load_seconds"])
                - float(restore["volume_load_seconds"])
            )
            < 40
        ),
    }
    return {"summary": summary, "results": results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("base", "turbo"), default="base")
    parser.add_argument(
        "--measure-restore",
        action="store_true",
        help="Create a memory snapshot, drain, measure restore, then confirm reuse.",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Write create/restore/confirm JSON to this path.",
    )
    args = parser.parse_args()

    if args.measure_restore:
        payload = _run_measure_restore(args.mode)
        print(json.dumps(payload["summary"], indent=2, sort_keys=True))
        if args.output:
            Path(args.output).write_text(
                json.dumps(payload, indent=2, default=str, sort_keys=True)
            )
            print(f"wrote {args.output}", flush=True)
        return

    result = _call_readiness(args.mode)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
