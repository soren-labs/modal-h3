"""Provision MiniMax H3 FL2VA into a new, authenticated Modal account."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from backend.constants import APP_NAME, MODEL_VOLUME_NAME


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _run(
    command: list[str], *, capture: bool = False, print_output: bool = True
) -> str:
    printable = " ".join(command)
    print(f"\n==> {printable}", flush=True)
    result = subprocess.run(
        command,
        cwd=REPOSITORY_ROOT,
        check=True,
        text=True,
        capture_output=capture,
    )
    if capture:
        output = result.stdout.strip()
        if output and print_output:
            print(output, flush=True)
        return output
    return ""


def _modal(
    *arguments: str, capture: bool = False, print_output: bool = True
) -> str:
    return _run(
        [sys.executable, "-m", "modal", *arguments],
        capture=capture,
        print_output=print_output,
    )


def _archive_backend_source() -> str:
    """Store only Git-controlled backend files, never local credentials or venvs."""

    try:
        revision = _run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            capture=True,
            print_output=False,
        )
        tracked = _run(
            ["git", "ls-files", "backend"], capture=True, print_output=False
        ).splitlines()
        dirty = _run(
            ["git", "status", "--porcelain", "--", "backend"],
            capture=True,
            print_output=False,
        )
        if dirty:
            revision += f"-dirty-{int(time.time())}"
    except (FileNotFoundError, subprocess.CalledProcessError):
        revision = f"bootstrap-{int(time.time())}"
        tracked = [
            str(path.relative_to(REPOSITORY_ROOT))
            for path in sorted((REPOSITORY_ROOT / "backend").iterdir())
            if path.is_file() and path.name != ".env"
        ]

    if not tracked:
        raise RuntimeError("No backend source files found to archive")
    destination = f"deployments/{revision}"
    for relative_name in tracked:
        relative_path = Path(relative_name)
        remote_name = destination + "/" + str(
            relative_path.relative_to("backend")
        )
        _modal(
            "volume",
            "put",
            "--force",
            MODEL_VOLUME_NAME,
            str(relative_path),
            remote_name,
        )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create Volumes, download pinned FL2VA weights, validate the runtime, "
            "and deploy the H3 App into the active Modal account."
        )
    )
    parser.add_argument(
        "--skip-runtime-check",
        action="store_true",
        help="Skip the CPU-only SGLang image/import verification.",
    )
    parser.add_argument(
        "--skip-model-prepare",
        action="store_true",
        help="Do not download models; verification must still pass.",
    )
    parser.add_argument(
        "--skip-source-archive",
        action="store_true",
        help="Do not archive Git-controlled backend files in the model Volume.",
    )
    parser.add_argument(
        "--skip-adaln-cache",
        action="store_true",
        help="Skip the B300 AdaLN cache build after deploy.",
    )
    parser.add_argument(
        "--with-readiness",
        action="store_true",
        help="After deployment, allocate a B300 and measure restore→healthy.",
    )
    parser.add_argument(
        "--cover-snapshots",
        action="store_true",
        help="After deploy, cold-start until consecutive snapshot restores (covers worker types).",
    )
    parser.add_argument(
        "--mode", choices=("base", "turbo"), default="base"
    )
    args = parser.parse_args()

    # Authentication remains entirely in Modal's local profile configuration.
    # No token value is accepted by this script or written into the repository.
    try:
        profile = _modal("profile", "current", capture=True)
        # Check the token without echoing its identifier into bootstrap logs.
        _modal("token", "info", capture=True, print_output=False)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            "Modal authentication failed. Run `uv run --project backend modal "
            "token new` (or `modal token set`) and activate the intended profile."
        ) from exc
    print(f"\nActive Modal profile: {profile}", flush=True)

    # Importing/running the App definition creates all three named Volumes with
    # create_if_missing=True and checks that the source is valid for this account.
    _modal("run", "-m", "backend.modal_app", "--action", "status")

    if not args.skip_runtime_check:
        _modal("run", "-m", "backend.modal_app", "--action", "verify-runtime")
    if not args.skip_model_prepare:
        _modal("run", "-m", "backend.modal_app", "--action", "prepare")

    # Always verify: --skip-model-prepare is safe only when the new account was
    # populated out of band with the exact pinned tree.
    _modal("run", "-m", "backend.modal_app", "--action", "verify-models")
    _modal("deploy", "-m", "backend.modal_app")

    source_destination = None
    if not args.skip_source_archive:
        source_destination = _archive_backend_source()

    if not args.skip_adaln_cache:
        _modal("run", "-m", "backend.modal_app", "--action", "build-adaln-cache")

    if args.with_readiness:
        _run(
            [
                sys.executable,
                "-m",
                "backend.benchmark_cold_start",
                "--mode",
                args.mode,
                "--measure-restore",
            ]
        )
    if args.cover_snapshots:
        _run(
            [
                sys.executable,
                "-m",
                "backend.warmup_snapshot_coverage",
                "--mode",
                args.mode,
            ]
        )

    print("\nBootstrap complete.", flush=True)
    print(f"App: {APP_NAME}", flush=True)
    print(f"Profile: {profile}", flush=True)
    if source_destination:
        print(
            f"Source archive: {MODEL_VOLUME_NAME}/{source_destination}",
            flush=True,
        )
    if args.skip_adaln_cache and not args.with_readiness:
        print(
            "No GPU was allocated. Drop --skip-adaln-cache to build the AdaLN "
            "cache, or add --with-readiness to measure restore→healthy.",
            flush=True,
        )
    elif not args.with_readiness:
        print(
            "AdaLN cache was built. Add --with-readiness to measure restore→healthy.",
            flush=True,
        )


if __name__ == "__main__":
    main()
