"""Probe the deployed H3 worker so Modal memory snapshots are actually used."""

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


def _set_prefetch_flag(enabled: bool) -> dict:
    setter = modal.Function.from_name(APP_NAME, "set_prefetch_flag")
    return setter.remote(enabled)


def _call_readiness(mode: str) -> dict:
    worker_cls = modal.Cls.from_name(APP_NAME, "H3Worker")
    worker = worker_cls(mode=mode)
    started = time.monotonic()
    result = worker.readiness.remote()
    result["client_wall_seconds"] = time.monotonic() - started
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("base", "turbo"), default="base")
    parser.add_argument(
        "--prefetch",
        choices=("0", "1"),
        default=None,
        help="Set the Volume prefetch flag before this readiness call.",
    )
    parser.add_argument(
        "--ab-prefetch",
        action="store_true",
        help="Two sequential cold starts: prefetch off, then prefetch on.",
    )
    parser.add_argument(
        "--scaledown-wait",
        type=float,
        default=8.0,
        help="Extra seconds to wait after stopping containers.",
    )
    args = parser.parse_args()

    if args.ab_prefetch:
        calls = []
        for enabled, label in ((False, "prefetch_off"), (True, "prefetch_on")):
            print(f"\n=== {label} ===", flush=True)
            print(json.dumps(_set_prefetch_flag(enabled), indent=2), flush=True)
            result = _call_readiness(args.mode)
            result["ab_label"] = label
            result["prefetch_requested"] = enabled
            calls.append(result)
            print(json.dumps(result, indent=2, sort_keys=True), flush=True)
            stop_h3_containers()
            if args.scaledown_wait > 0:
                time.sleep(args.scaledown_wait)
        off, on = calls
        print(
            json.dumps(
                {
                    "prefetch_off_volume_load_seconds": off.get("volume_load_seconds"),
                    "prefetch_on_volume_load_seconds": on.get("volume_load_seconds"),
                    "prefetch_off_client_wall_seconds": off.get("client_wall_seconds"),
                    "prefetch_on_client_wall_seconds": on.get("client_wall_seconds"),
                    "prefetch_off_cli_import_seconds": (
                        (off.get("startup_phases") or {}).get("phases") or {}
                    ).get("cli_import_done", {}).get("seconds"),
                    "prefetch_on_cli_import_seconds": (
                        (on.get("startup_phases") or {}).get("phases") or {}
                    ).get("cli_import_done", {}).get("seconds"),
                    "fork_inherited_off": (off.get("fork_restore") or {}).get(
                        "serving_runtime_preloaded"
                    ),
                    "fork_inherited_on": (on.get("fork_restore") or {}).get(
                        "serving_runtime_preloaded"
                    ),
                    "decision_threshold_seconds": 180,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    if args.prefetch is not None:
        print(
            json.dumps(
                _set_prefetch_flag(args.prefetch == "1"),
                indent=2,
            ),
            flush=True,
        )
    result = _call_readiness(args.mode)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
