#!/usr/bin/env python3
"""Persistent Modal debug Sandbox for short exec loops. Not a production App."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import modal

from backend.constants import APP_NAME, COMPILE_VOLUME_NAME, MODEL_VOLUME_NAME
from backend.modal_app import (
    COMPILE_CACHE_MOUNT,
    MODEL_MOUNT,
    compile_volume,
    model_volume,
    runtime_image,
)

DEBUG_APP_NAME = "h3-debug"
CPU_SANDBOX_NAME = "h3-cpu-dev"
GPU_SANDBOX_NAME = "h3-b300-dev"
REMOTE_ROOT = Path("/workspace")
DEFAULT_PUSH = (
    "backend/modal_app.py",
    "backend/cold_start_opt.py",
    "backend/startup_instrumentation.py",
    "backend/constants.py",
    "backend/__init__.py",
    "backend/probes/check_env.py",
    "backend/probes/check_import.py",
)


def _debug_app() -> modal.App:
    return modal.App.lookup(DEBUG_APP_NAME, create_if_missing=True)


def _sandbox_name(*, gpu: bool) -> str:
    return GPU_SANDBOX_NAME if gpu else CPU_SANDBOX_NAME


def _get(name: str) -> modal.Sandbox:
    return modal.Sandbox.from_name(DEBUG_APP_NAME, name)


def _get_running(*, gpu: bool | None = None) -> tuple[str, modal.Sandbox]:
    names: list[str]
    if gpu is True:
        names = [GPU_SANDBOX_NAME]
    elif gpu is False:
        names = [CPU_SANDBOX_NAME]
    else:
        names = [GPU_SANDBOX_NAME, CPU_SANDBOX_NAME]
    last_error: Exception | None = None
    for name in names:
        try:
            return name, _get(name)
        except modal.exception.NotFoundError as exc:
            last_error = exc
    raise SystemExit(
        "No running debug Sandbox. Start one with: "
        "python -m tools.modal_devbox start"
    ) from last_error


def _create(*, gpu: bool) -> modal.Sandbox:
    name = _sandbox_name(gpu=gpu)
    kwargs: dict[str, Any] = {
        "app": _debug_app(),
        "name": name,
        "image": runtime_image,
        "volumes": {
            str(MODEL_MOUNT): model_volume,
            str(COMPILE_CACHE_MOUNT): compile_volume,
        },
        "timeout": 6 * 60 * 60,
        "idle_timeout": 30 * 60,
        "workdir": str(REMOTE_ROOT),
    }
    if gpu:
        kwargs.update({"gpu": "B300", "cpu": 8.0, "memory": 64 * 1024})
    else:
        kwargs.update({"cpu": 2.0, "memory": 8 * 1024})
    sandbox = modal.Sandbox.create("sleep", "21600", **kwargs)
    _exec(sandbox, f"mkdir -p {REMOTE_ROOT}/backend/probes", timeout=30)
    return sandbox


def _exec(
    sandbox: modal.Sandbox, command: str, *, timeout: int
) -> dict[str, Any]:
    started = time.monotonic()
    process = sandbox.exec("bash", "-lc", command, timeout=timeout)
    returncode = process.wait()
    stdout = process.stdout.read() if process.stdout is not None else ""
    stderr = process.stderr.read() if process.stderr is not None else ""
    return {
        "command": command,
        "returncode": returncode,
        "seconds": round(time.monotonic() - started, 3),
        "stdout": stdout,
        "stderr": stderr,
    }


def cmd_start(args: argparse.Namespace) -> None:
    gpu = bool(args.gpu)
    name = _sandbox_name(gpu=gpu)
    try:
        sandbox = _get(name)
        created = False
    except modal.exception.NotFoundError:
        sandbox = _create(gpu=gpu)
        created = True
    print(
        json.dumps(
            {
                "app": DEBUG_APP_NAME,
                "sandbox": name,
                "object_id": sandbox.object_id,
                "created": created,
                "gpu": gpu,
                "model_volume": MODEL_VOLUME_NAME,
                "compile_volume": COMPILE_VOLUME_NAME,
            },
            indent=2,
        )
    )


def cmd_status(_args: argparse.Namespace) -> None:
    rows = []
    for name in (CPU_SANDBOX_NAME, GPU_SANDBOX_NAME):
        item: dict[str, Any] = {"sandbox": name, "running": False}
        try:
            sandbox = _get(name)
            item.update(
                {
                    "running": True,
                    "object_id": sandbox.object_id,
                    "returncode": sandbox.returncode,
                }
            )
        except modal.exception.NotFoundError:
            pass
        rows.append(item)
    print(json.dumps({"app": DEBUG_APP_NAME, "sandboxes": rows}, indent=2))


def cmd_push(args: argparse.Namespace) -> None:
    _, sandbox = _get_running()
    rels = args.paths or list(DEFAULT_PUSH)
    copied = []
    for rel in rels:
        local = (REPO_ROOT / rel).resolve()
        if not local.is_file():
            raise SystemExit(f"not a file: {rel}")
        if REPO_ROOT not in local.parents and local != REPO_ROOT:
            raise SystemExit(f"refusing to push path outside repo: {rel}")
        remote = REMOTE_ROOT / Path(rel)
        sandbox.filesystem.copy_from_local(str(local), str(remote))
        copied.append({"local": str(local), "remote": str(remote)})
    print(json.dumps({"copied": copied}, indent=2))


def cmd_exec(args: argparse.Namespace) -> None:
    _, sandbox = _get_running()
    result = _exec(sandbox, args.command, timeout=args.timeout)
    sys.stdout.write(result["stdout"] or "")
    if result["stderr"]:
        sys.stderr.write(result["stderr"])
    print(
        json.dumps(
            {
                "returncode": result["returncode"],
                "seconds": result["seconds"],
                "command": result["command"],
            }
        ),
        file=sys.stderr,
    )
    raise SystemExit(int(result["returncode"] or 0))


def cmd_stop(_args: argparse.Namespace) -> None:
    stopped = []
    for name in (CPU_SANDBOX_NAME, GPU_SANDBOX_NAME):
        try:
            sandbox = _get(name)
        except modal.exception.NotFoundError:
            continue
        sandbox.terminate()
        stopped.append({"sandbox": name, "object_id": sandbox.object_id})
    print(json.dumps({"stopped": stopped}, indent=2))


def _modal(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "modal", *arguments],
        text=True,
        capture_output=True,
        check=False,
    )


def _running_h3_container() -> str | None:
    listed = _modal("container", "list", "--json")
    if listed.returncode != 0 or not listed.stdout.strip():
        return None
    rows = json.loads(listed.stdout)
    for row in rows:
        name = row.get("App Name") or row.get("app_name") or ""
        if name in {APP_NAME, DEBUG_APP_NAME}:
            cid = row.get("Container ID") or row.get("container_id")
            if cid:
                return str(cid)
    if rows:
        cid = rows[0].get("Container ID") or rows[0].get("container_id")
        return str(cid) if cid else None
    return None


def cmd_container_exec(args: argparse.Namespace) -> None:
    cid = args.container_id or _running_h3_container()
    if not cid:
        raise SystemExit("No running container. Pass --container-id.")
    result = _modal(
        "container",
        "exec",
        "--no-pty",
        cid,
        "--",
        "bash",
        "-lc",
        args.command,
    )
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    print(json.dumps({"container_id": cid, "returncode": result.returncode}))
    raise SystemExit(result.returncode)


def cmd_container_logs(args: argparse.Namespace) -> None:
    cid = args.container_id or _running_h3_container()
    if not cid:
        raise SystemExit("No running container. Pass --container-id.")
    cli = ["container", "logs", cid, "--tail", str(args.tail)]
    if args.since:
        cli.extend(["--since", args.since])
    if args.source:
        cli.extend(["--source", args.source])
    result = _modal(*cli)
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    raise SystemExit(result.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Reuse a named Modal Sandbox for short debug execs. "
            "Do not use this for GPU-snapshot cold-start acceptance."
        )
    )
    sub = parser.add_subparsers(dest="action", required=True)

    start = sub.add_parser("start", help="Create or reuse the debug Sandbox.")
    start.add_argument(
        "--gpu",
        action="store_true",
        help="B300 Sandbox for CUDA/SGLang probes. CPU is the default.",
    )
    start.set_defaults(func=cmd_start)

    status = sub.add_parser("status", help="Show running debug Sandboxes.")
    status.set_defaults(func=cmd_status)

    push = sub.add_parser("push", help="Copy repo files into /workspace.")
    push.add_argument("paths", nargs="*")
    push.set_defaults(func=cmd_push)

    execute = sub.add_parser("exec", help="Run one command with its own timeout.")
    execute.add_argument("command")
    execute.add_argument("--timeout", type=int, default=20)
    execute.set_defaults(func=cmd_exec)

    stop = sub.add_parser("stop", help="Terminate debug Sandboxes.")
    stop.set_defaults(func=cmd_stop)

    cexec = sub.add_parser(
        "container-exec",
        help="Exec into a running Function/Sandbox container (not a new one).",
    )
    cexec.add_argument("command")
    cexec.add_argument("--container-id")
    cexec.set_defaults(func=cmd_container_exec)

    clogs = sub.add_parser(
        "container-logs",
        help="Fetch recent logs from a running container. Do not wait minutes.",
    )
    clogs.add_argument("--container-id")
    clogs.add_argument("--tail", type=int, default=100)
    clogs.add_argument("--since")
    clogs.add_argument("--source", choices=("stdout", "stderr", "system"))
    clogs.set_defaults(func=cmd_container_logs)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
