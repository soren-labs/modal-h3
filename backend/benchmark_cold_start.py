"""Measure deployed H3Worker restore→healthy using Modal memory snapshots."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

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


def wait_until_no_containers(timeout: float = 90.0) -> None:
    """Block until Modal reports no running containers for this app."""

    deadline = time.time() + timeout
    while time.time() < deadline:
        listed = _modal("container", "list", "--json")
        rows = (
            json.loads(listed.stdout)
            if listed.returncode == 0 and listed.stdout.strip()
            else []
        )
        if not rows:
            return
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
    for label in ("create", "restore"):
        print(f"\n=== {label} ===", flush=True)
        result = _call_readiness(mode)
        result["ab_label"] = label
        results.append(result)
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        stop_h3_containers()
        wait_until_no_containers()

    create, restore = results
    summary = {
        "create_volume_load_seconds": create.get("volume_load_seconds"),
        "create_client_wall_seconds": create.get("client_wall_seconds"),
        "restore_volume_load_seconds": restore.get("volume_load_seconds"),
        "restore_client_wall_seconds": restore.get("client_wall_seconds"),
        "restore_spawn_import_seconds": _phase_seconds(restore, "spawn_import_done"),
        "restore_cli_import_seconds": _phase_seconds(restore, "cli_import_done"),
        "restore_inner_start_method": (
            ((restore.get("startup_phases") or {}).get("phases") or {})
            .get("inner_process_start", {})
            .get("start_method")
        ),
        "restore_cuda_available": ((restore.get("snapshot_runtime") or {}).get("cuda") or {}).get(
            "cuda_available"
        ),
        "target_seconds": 90,
        "restore_meets_target": bool(
            restore.get("volume_load_seconds") is not None
            and float(restore["volume_load_seconds"]) <= 90
        ),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("base", "turbo"), default="base")
    parser.add_argument(
        "--measure-restore",
        action="store_true",
        help="Create a GPU snapshot, drain, then measure a true restore→healthy.",
    )
    args = parser.parse_args()

    if args.measure_restore:
        summary = _run_measure_restore(args.mode)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return

    result = _call_readiness(args.mode)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
