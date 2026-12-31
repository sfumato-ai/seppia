#!/usr/bin/env python3
"""Run NVIDIA compute-sanitizer (memcheck/synccheck/racecheck/initcheck) across CTest L0 GPU tests."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import gate_contract as gc  # noqa: E402

VALID_TOOLS = gc.VALID_SANITIZER_TOOLS
DEFAULT_PR_TOOLS = gc.SANITIZER_KERNEL_TOOLS
LIFECYCLE_TOOLS = gc.SANITIZER_LIFECYCLE_TOOLS
FULL_TOOLS = gc.VALID_SANITIZER_TOOLS
SUMMARY_RE = gc.SANITIZER_SUMMARY_RE
ZERO_ERRORS_RE = gc.SANITIZER_ZERO_ERRORS_RE
KERNEL_LABEL = gc.SANITIZER_KERNEL_LABEL
LIFECYCLE_LABEL = gc.SANITIZER_LIFECYCLE_LABEL
INITCHECK_SUPPRESSIONS = SCRIPTS_DIR / "initcheck.supp.xml"
INITCHECK_SHARED_EXCLUDES = (
    "kns=cutlass,kns=nvjet,kns=ampere_,kns=sm80_,kns=sm90_,kns=cublas"
)
INITCHECK_PRINT_LIMIT = "20"
INITCHECK_ADDRESS_SPACES: tuple[str, ...] = ("global", "shared")


@dataclass(frozen=True)
class DiscoveredTest:
    name: str
    command: tuple[str, ...]
    tier: str = "kernel"
    skip_return_code: int = 77
    working_directory: str | None = None


@dataclass
class RunResult:
    name: str
    binary: str
    tool: str
    status: str
    returncode: int
    seconds: float
    summary: str
    output: str = ""
    sanitizer_fast_env: bool = False


def find_sanitizer() -> str | None:
    found = shutil.which("compute-sanitizer")
    if found:
        return found
    cuda_bin = Path("/usr/local/cuda/bin/compute-sanitizer")
    return str(cuda_bin) if cuda_bin.is_file() else None


def resolve_build_dir(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    for cand in ("build/sm89", "build/sm86", "build/dev", "build"):
        p = Path(cand)
        if p.is_dir():
            return p
    return Path("build")


def parse_tools(spec: str | None, full: bool) -> list[str] | None:
    if spec is None:
        return list(FULL_TOOLS) if full else None
    tools = [t.strip() for t in spec.split(",") if t.strip()]
    if not tools:
        raise ValueError("--tools must specify at least one compute-sanitizer tool")
    bad = [t for t in tools if t not in VALID_TOOLS]
    if bad:
        raise ValueError(f"unsupported sanitizer tool(s): {bad}; choose from {VALID_TOOLS}")
    return tools


def tools_for_test(test: DiscoveredTest, explicit_tools: list[str] | None, full: bool) -> list[str]:
    if explicit_tools is not None:
        return list(explicit_tools)
    if full:
        return list(FULL_TOOLS)
    if test.tier == "lifecycle":
        return list(LIFECYCLE_TOOLS)
    return list(DEFAULT_PR_TOOLS)


def parse_ctest_json(payload: dict) -> list[DiscoveredTest]:
    tests: list[DiscoveredTest] = []
    for entry in payload.get("tests", []):
        name = str(entry.get("name", ""))
        if not name:
            continue
        raw_cmd = entry.get("command") or []
        cmd = tuple(str(x) for x in raw_cmd)
        props = {p.get("name"): p.get("value") for p in entry.get("properties", []) if isinstance(p, dict)}
        labels = set(props.get("LABELS") or [])
        if LIFECYCLE_LABEL in labels and KERNEL_LABEL not in labels:
            tier = "lifecycle"
        else:
            tier = "kernel"
        skip_rc_raw = props.get("SKIP_RETURN_CODE", 77)
        try:
            skip_rc = int(skip_rc_raw)
        except (TypeError, ValueError):
            skip_rc = 77
        workdir = props.get("WORKING_DIRECTORY")
        tests.append(
            DiscoveredTest(
                name=name,
                command=cmd,
                tier=tier,
                skip_return_code=skip_rc,
                working_directory=str(workdir) if workdir else None,
            )
        )
    return tests


def discover_l0_tests(build_dir: Path, label: str = "l0") -> list[DiscoveredTest]:
    return parse_ctest_json({"tests": gc.discover_ctest_json(build_dir, label=label)})


def filter_tests(tests: list[DiscoveredTest], pattern: str | None) -> list[DiscoveredTest]:
    if not pattern:
        return list(tests)
    rx = re.compile(pattern)
    out: list[DiscoveredTest] = []
    for t in tests:
        bin_name = Path(t.command[0]).name if t.command else ""
        if rx.search(t.name) or (bin_name and rx.search(bin_name)):
            out.append(t)
    return out


def expand_tool_passes(tools: list[str]) -> list[tuple[str, str]]:
    passes: list[tuple[str, str]] = []
    for tool in tools:
        if tool == "initcheck":
            for space in INITCHECK_ADDRESS_SPACES:
                passes.append((tool, space))
        else:
            passes.append((tool, ""))
    return passes


def build_sanitizer_cmd(
    sanitizer: str,
    test: DiscoveredTest,
    tool: str,
    full: bool,
    initcheck_space: str = "global",
) -> list[str]:
    cmd = [
        sanitizer,
        "--tool",
        tool,
        "--target-processes",
        "all",
        "--error-exitcode",
        "1",
    ]
    if tool == "memcheck":
        cmd += ["--leak-check", "full" if full else "no"]
    elif tool == "initcheck":
        cmd += [
            "--initcheck-address-space",
            initcheck_space,
            "--print-limit",
            INITCHECK_PRINT_LIMIT,
        ]
        if initcheck_space == "shared":
            cmd += ["--kernel-name-exclude", INITCHECK_SHARED_EXCLUDES]
        elif INITCHECK_SUPPRESSIONS.is_file():
            cmd += ["--suppressions", str(INITCHECK_SUPPRESSIONS)]
    cmd.extend(test.command)
    return cmd


def run_one(
    sanitizer: str,
    test: DiscoveredTest,
    tool: str,
    full: bool,
    timeout_s: int,
    initcheck_space: str = "global",
) -> RunResult:
    cmd = build_sanitizer_cmd(sanitizer, test, tool, full, initcheck_space=initcheck_space)
    bin_name = Path(test.command[0]).name if test.command else test.name
    tool_label = f"{tool}:{initcheck_space}" if tool == "initcheck" else tool
    fast_env = (not full) and (tool in ("racecheck", "initcheck"))
    run_env = os.environ.copy()
    run_env["SEPPIA_UNDER_SANITIZER"] = "1"
    if fast_env:
        run_env["SEPPIA_SANITIZER_FAST"] = "1"
    else:
        run_env.pop("SEPPIA_SANITIZER_FAST", None)
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=test.working_directory,
            env=run_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        dt = time.monotonic() - t0
        out = proc.stdout or ""
        status, summary = gc.verify_sanitizer_output(proc.returncode, out, test.skip_return_code)
        return RunResult(
            test.name,
            bin_name,
            tool_label,
            status,
            proc.returncode,
            dt,
            summary,
            "" if status == "PASS" else out,
            sanitizer_fast_env=fast_env,
        )
    except subprocess.TimeoutExpired as exc:
        dt = time.monotonic() - t0
        if isinstance(exc.stdout, bytes):
            out = exc.stdout.decode("utf-8", errors="replace")
        elif isinstance(exc.stdout, str):
            out = exc.stdout
        else:
            out = ""
        return RunResult(
            test.name,
            bin_name,
            tool_label,
            "TIMEOUT",
            124,
            dt,
            f"timed out after {timeout_s}s",
            out,
            sanitizer_fast_env=fast_env,
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run compute-sanitizer sweeps across CTest L0 GPU tests")
    ap.add_argument("build_pos", nargs="?", default=None, help="Optional positional CMake build directory")
    ap.add_argument("--build", "--build-dir", dest="build_dir", help="CMake build directory (default: auto)")
    ap.add_argument(
        "--tools",
        default=None,
        help="Comma-separated compute-sanitizer tools (default: tiered sanitizer_kernel=4 tools, sanitizer_lifecycle=memcheck,initcheck)",
    )
    ap.add_argument(
        "--full",
        action="store_true",
        help="Full sweep: all 4 tools on every test with memcheck --leak-check full",
    )
    ap.add_argument("--filter", dest="pattern", help="Regex filter over CTest names or binary names")
    ap.add_argument("--label", default="l0", help="CTest label to discover (default: l0)")
    ap.add_argument("--timeout", type=int, default=180, help="Per-invocation timeout in seconds (default: 180)")
    ap.add_argument("--allow-missing", action="store_true", help="Skip tests whose binaries are not built yet")
    ap.add_argument("--list", action="store_true", help="List discovered/filtered tests and exit")
    ap.add_argument("--json", dest="json_out", help="Write structured results JSON to path")
    args = ap.parse_args(argv)

    try:
        explicit_tools = parse_tools(args.tools, args.full)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    build_dir = resolve_build_dir(args.build_dir or args.build_pos)

    try:
        discovered = discover_l0_tests(build_dir, label=args.label)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    tests = filter_tests(discovered, args.pattern)
    if not tests:
        msg = f"--filter '{args.pattern}' matched 0 tests" if args.pattern else f"0 tests discovered for label '{args.label}'"
        print(f"error: {msg}", file=sys.stderr)
        return 2

    if args.list:
        for t in tests:
            target = Path(t.command[0]).name if t.command else "<unbuilt>"
            t_tools = ",".join(tools_for_test(t, explicit_tools, args.full))
            print(f"{t.name} ({target}) [{t.tier}: {t_tools}]")
        return 0

    sanitizer = find_sanitizer()
    if not sanitizer:
        print("error: compute-sanitizer not found in PATH or /usr/local/cuda/bin", file=sys.stderr)
        return 1

    ready: list[DiscoveredTest] = []
    missing: list[str] = []
    for t in tests:
        if t.command and Path(t.command[0]).is_file():
            ready.append(t)
        else:
            missing.append(t.name)

    if missing and not args.allow_missing:
        print(f"error: {len(missing)} test binary(ies) not built in {build_dir}:", file=sys.stderr)
        for m in missing[:10]:
            print(f"  {m}", file=sys.stderr)
        return 1
    if not ready:
        print(f"error: 0 built test binaries found in {build_dir}", file=sys.stderr)
        return 1

    start = time.monotonic()
    results: list[RunResult] = []
    passed = skipped = failed = 0

    for t in ready:
        run_tools = tools_for_test(t, explicit_tools, args.full)
        label = f"{t.name} [{t.tier}]"
        for tool, initcheck_space in expand_tool_passes(run_tools):
            res = run_one(sanitizer, t, tool, args.full, args.timeout, initcheck_space=initcheck_space)
            results.append(res)
            env_tag = " [fast-env]" if res.sanitizer_fast_env else ""
            if res.status == "PASS":
                passed += 1
                print(f"PASS  {label:<44s} {res.tool:<16s} {res.seconds:6.2f}s{env_tag}  {res.summary}", flush=True)
            elif res.status == "SKIP":
                skipped += 1
                print(
                    f"SKIP  {label:<44s} {res.tool:<16s} {res.seconds:6.2f}s{env_tag}  {res.summary}",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                failed += 1
                print(
                    f"{res.status:<5s} {label:<44s} {res.tool:<16s} {res.seconds:6.2f}s{env_tag}  rc={res.returncode}  {res.summary}",
                    file=sys.stderr,
                    flush=True,
                )
                lines = res.output.splitlines()
                tail = lines[-45:] if len(lines) > 45 else lines
                for ln in tail:
                    print(f"  | {ln}", file=sys.stderr)

    total_s = time.monotonic() - start
    print(f"\ncompute-sanitizer summary: {passed} passed, {skipped} skipped, {failed} failed in {total_s:.2f}s")

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(
                {
                    "build_dir": str(build_dir),
                    "tools": explicit_tools or list(DEFAULT_PR_TOOLS),
                    "full": args.full,
                    "passed": passed,
                    "skipped": skipped,
                    "failed": failed,
                    "total_seconds": round(total_s, 2),
                    "results": [asdict(r) for r in results],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    if not gc.evaluate_sanitizer_totals(passed, skipped, failed):
        print(
            f"error: fail-closed sanitizer gate failed (passed={passed}, skipped={skipped}, failed={failed})",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
