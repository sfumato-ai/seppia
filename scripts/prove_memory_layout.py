#!/usr/bin/env python3
"""Check the production byte arithmetic with symbolic 64-bit inputs using CBMC."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import gate_contract as gc  # noqa: E402

ROOT = gc.ROOT
HARNESS = "tests/formal/memory_cost.cpp"
EXPECTED_CLAIMS = 40


def verify(command: list[str], properties: list[str]) -> int:
    flags = [item for name in properties for item in ("--property", name)]
    result = subprocess.run(
        [*command, *flags, "--stop-on-fail", "--slice-formula"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    proved = re.findall(r"^\[([^]]+)\] .*: SUCCESS$", result.stdout, re.MULTILINE)
    if result.returncode or set(proved) != set(properties) or "VERIFICATION SUCCESSFUL" not in result.stdout:
        raise RuntimeError(f"Unverified properties {properties}\n{result.stdout}\n{result.stderr}")
    for line in result.stdout.splitlines():
        if line.startswith("[main.assertion."):
            print(line, flush=True)
    return len(properties)


def _resolve_cbmc(explicit: str) -> str | None:
    if Path(explicit).is_file():
        return explicit
    return shutil.which(explicit)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cbmc", default="cbmc", help="CBMC executable (tested with 6.11.0)")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--expected-claims",
        type=int,
        default=EXPECTED_CLAIMS,
        help=f"Expected number of CBMC main.assertion.* claims (default: {EXPECTED_CLAIMS})",
    )
    parser.add_argument(
        "--ledger-dir",
        default=None,
        help=f"Optional directory to emit M5 ledger JSONL receipt (default: ${gc.LEDGER_ENV_VAR})",
    )
    parser.add_argument(
        "--allow-missing-cbmc",
        action="store_true",
        help="Allow skipping when cbmc is not installed (ignored when CI=1; fails closed in CI)",
    )
    args = parser.parse_args(argv)

    cbmc_path = _resolve_cbmc(args.cbmc)
    if not cbmc_path:
        in_ci = os.environ.get("CI", "").strip().lower() in ("1", "true", "yes")
        if args.allow_missing_cbmc and not in_ci:
            print("SKIPPED prove_memory_layout: cbmc not installed (local non-CI run)", flush=True)
            return 0
        print(
            f"prove_memory_layout FAILED: '{args.cbmc}' not found in PATH"
            + (" (CI=1 requires fail-closed CBMC proof)" if in_ci else ""),
            file=sys.stderr,
        )
        return 1

    command = [
        cbmc_path,
        HARNESS,
        "--cpp11",
        "--64",
        "-I",
        "include",
        "--unsigned-overflow-check",
        "--unwinding-assertions",
        "--verbosity",
        "6",
    ]
    listing_proc = subprocess.run(
        [*command, "--show-properties"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if listing_proc.returncode != 0:
        print(
            f"prove_memory_layout FAILED: cbmc --show-properties exited {listing_proc.returncode}\n"
            f"{listing_proc.stderr or listing_proc.stdout}",
            file=sys.stderr,
        )
        return 1

    properties = re.findall(r"^Property (\S+):$", listing_proc.stdout, re.MULTILINE)
    claims = [name for name in properties if name.startswith("main.assertion.")]
    checks = [name for name in properties if name not in claims]
    if len(claims) != args.expected_claims or not checks or len(properties) != len(set(properties)):
        print(
            f"prove_memory_layout FAILED: expected {args.expected_claims} claims and >=1 safety checks, "
            f"found {len(claims)} claims and {len(checks)} checks",
            file=sys.stderr,
        )
        return 1

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            results = [pool.submit(verify, command, group) for group in [checks, *([c] for c in claims)]]
            total = sum(result.result() for result in results)
    except RuntimeError as exc:
        print(f"prove_memory_layout FAILED: {exc}", file=sys.stderr)
        return 1

    print(f"Verified {total} properties ({len(claims)} contracts, {len(checks)} safety checks)")

    ledger_dir_raw = args.ledger_dir or os.environ.get(gc.LEDGER_ENV_VAR, "").strip()
    if ledger_dir_raw:
        gc.write_ledger_record(
            Path(ledger_dir_raw),
            "prove_memory_layout",
            {
                "axis": "M5",
                "item": "cbmc_memory_layout",
                "cell": "memory_cost_claims",
                "mode": "positive",
                "oracle_kind": "state_conservation",
                "assertions_passed": len(claims),
                "safety_checks": len(checks),
            },
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
