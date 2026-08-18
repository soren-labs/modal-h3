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


def _set_adaln_cache_flag(enabled: bool) -> dict:
    setter = modal.Function.from_name(APP_NAME, "set_adaln_cache_flag")
    return setter.remote(enabled)


def _profile_next_cold_start_cpu() -> dict:
    probe = modal.Function.from_name(APP_NAME, "profile_next_cold_start_cpu")
    return probe.remote()


def _build_adaln_cache() -> dict:
    builder = modal.Function.from_name(APP_NAME, "build_adaln_cache")
    return builder.remote()


def _call_readiness(mode: str) -> dict:
    worker_cls = modal.Cls.from_name(APP_NAME, "H3Worker")
    worker = worker_cls(mode=mode)
    started = time.monotonic()
    result = worker.readiness.remote()
    result["client_wall_seconds"] = time.monotonic() - started
    return result


def _call_generate(mode: str, preset: str = "base_fast", seed: int = 1101) -> dict:
    worker_cls = modal.Cls.from_name(APP_NAME, "H3Worker")
    worker = worker_cls(mode=mode)
    started = time.monotonic()
    result = worker.generate.remote(
        preset_name=preset,
        task="t2va",
        seed=seed,
    )
    result["client_wall_seconds"] = time.monotonic() - started
    return result


def _phase_seconds(result: dict, name: str):
    return ((result.get("startup_phases") or {}).get("phases") or {}).get(name, {}).get(
        "seconds"
    )


def _run_restore_and_jit(mode: str, scaledown_wait: float) -> dict:
    print("=== CPU probe: AdaLN / RunAI / compile-cache ===", flush=True)
    cpu_probe = _profile_next_cold_start_cpu()
    print(json.dumps(cpu_probe, indent=2, sort_keys=True), flush=True)

    should_ab_adaln = bool(cpu_probe.get("should_build_adaln_cache"))
    if should_ab_adaln and not cpu_probe.get("adaln_cache_exists"):
        print("=== build AdaLN cache on B300 ===", flush=True)
        built = _build_adaln_cache()
        print(json.dumps(built, indent=2, sort_keys=True), flush=True)
        stop_h3_containers()
        if scaledown_wait > 0:
            time.sleep(scaledown_wait)

    print(json.dumps(_set_prefetch_flag(True), indent=2), flush=True)
    print(json.dumps(_set_adaln_cache_flag(False), indent=2), flush=True)
    stop_h3_containers()
    if scaledown_wait > 0:
        time.sleep(scaledown_wait)

    print("=== restore+JIT: prefetch on, AdaLN cache off ===", flush=True)
    readiness = _call_readiness(mode)
    print(json.dumps(readiness, indent=2, sort_keys=True), flush=True)
    first = _call_generate(mode, preset="base_fast", seed=1101)
    print(json.dumps(first, indent=2, sort_keys=True), flush=True)
    second = _call_generate(mode, preset="base_fast", seed=1101)
    print(json.dumps(second, indent=2, sort_keys=True), flush=True)
    stop_h3_containers()
    if scaledown_wait > 0:
        time.sleep(scaledown_wait)

    adaln_on = None
    if should_ab_adaln:
        print("=== restore A/B: AdaLN cache on ===", flush=True)
        print(json.dumps(_set_adaln_cache_flag(True), indent=2), flush=True)
        adaln_on = _call_readiness(mode)
        print(json.dumps(adaln_on, indent=2, sort_keys=True), flush=True)
        verify = _call_generate(mode, preset="base_fast", seed=1101)
        print(json.dumps(verify, indent=2, sort_keys=True), flush=True)
        stop_h3_containers()

    summary = {
        "cpu_probe": {
            "skipped_gib": (cpu_probe.get("adaln") or {}).get("skipped_gib"),
            "kept_gib": (cpu_probe.get("adaln") or {}).get("kept_gib"),
            "should_build_adaln_cache": should_ab_adaln,
            "runai_has_streamer": (cpu_probe.get("runai") or {}).get(
                "has_runai_model_streamer"
            ),
            "key_filter_disables_runai": (cpu_probe.get("runai") or {}).get(
                "key_filter_disables_runai"
            ),
            "compile_cache_files": (cpu_probe.get("compile_cache") or {}).get(
                "total_files"
            ),
        },
        "prefetch_on_adaln_off": {
            "volume_load_seconds": readiness.get("volume_load_seconds"),
            "client_wall_seconds": readiness.get("client_wall_seconds"),
            "spawn_import_seconds": _phase_seconds(readiness, "spawn_import_done"),
            "cli_import_seconds": _phase_seconds(readiness, "cli_import_done"),
            "first_generate_seconds": first.get("request_seconds"),
            "second_generate_seconds": second.get("request_seconds"),
            "first_generate_client_wall": first.get("client_wall_seconds"),
            "second_generate_client_wall": second.get("client_wall_seconds"),
        },
        "decision_threshold_seconds": 180,
    }
    if adaln_on is not None:
        summary["prefetch_on_adaln_on"] = {
            "volume_load_seconds": adaln_on.get("volume_load_seconds"),
            "client_wall_seconds": adaln_on.get("client_wall_seconds"),
            "spawn_import_seconds": _phase_seconds(adaln_on, "spawn_import_done"),
            "cli_import_seconds": _phase_seconds(adaln_on, "cli_import_done"),
        }
    return summary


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
        "--restore-and-jit",
        action="store_true",
        help="Instrumented restore→healthy plus two base_fast generates. "
        "Builds/A-Bs AdaLN cache only if skip bytes meet the 20GiB threshold.",
    )
    parser.add_argument(
        "--scaledown-wait",
        type=float,
        default=8.0,
        help="Extra seconds to wait after stopping containers.",
    )
    args = parser.parse_args()

    if args.restore_and_jit:
        summary = _run_restore_and_jit(args.mode, args.scaledown_wait)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return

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
