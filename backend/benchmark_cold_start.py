"""Probe the deployed H3 worker so Modal memory snapshots are actually used."""

from __future__ import annotations

import argparse
import json
import time

import modal

from backend.modal_app import APP_NAME


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("base", "turbo"), default="base")
    args = parser.parse_args()

    worker_cls = modal.Cls.from_name(APP_NAME, "H3Worker")
    worker = worker_cls(mode=args.mode)
    started = time.monotonic()
    result = worker.readiness.remote()
    result["client_wall_seconds"] = time.monotonic() - started
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
