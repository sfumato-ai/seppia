#!/usr/bin/env python3
"""Static performance & correctness linter for seppia (src/ & include/).

Ported 1:1 from tela Round 16 (PR #6) and extended for LLM decode invariants:
fails (exit 1) on ANY unannotated violation with zero baseline file and zero
file-level exemptions. Route routine cold-path syncs/pins through semantic
core helpers (`cuda::sync_download`, `cuda::sync_setup`, `cuda::sync_diagnostic`,
`cuda::drain_teardown`, `cuda::try_pin`); reserve `// perf-lint-ok: <reason>`
strictly for irreducible raw barriers (VMM teardown, bench timing fences).
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
SCAN_ROOTS = (ROOT / "src", ROOT / "include")

HOT_DIRS = ("src/nn/", "src/models/", "src/model/", "src/kernels/", "src/draft/", "src/tier/", "src/edit/", "src/engine/cuda/")
PIN_DIRS = ("src/nn/", "src/models/", "src/model/", "src/draft/", "src/tier/", "src/engine/cuda/")
GETENV_ALLOWED_PREFIXES = ("src/cli/", "src/engine/host/options.cpp", "src/core/host/os.")
LT_ALLOWED_FILES = {"src/kernels/blas/blas.cpp"}

ALLOW_RE = re.compile(r"//\s*(?:perf-lint-ok:\s*(.+)|perf-lint:\s*allow\s*\(([^)]+)\))")
STRING_RE = re.compile(r'"(?:\\.|[^"\\])*"')

DEVICE_SYNC_RE = re.compile(r"\bcudaDeviceSynchronize\s*\(")
HOT_SYNC_ALLOC_RE = re.compile(
    r"\b(cudaStreamSynchronize|cudaMalloc|cudaFree|cudaMallocAsync|cudaFreeAsync|cudaMallocManaged)\s*\("
)
LT_HEURISTIC_RE = re.compile(r"\bcublasLtMatmulAlgoGetHeuristic\s*\(")
HOT_GETENV_RE = re.compile(r"\b(?:std::)?getenv\s*\(")
STATIC_DEV_MAILBOX_RE = re.compile(
    r"(?:\bstatic\s+__device__\s+(?!const\b|constexpr\b|__constant__\b)"
    r"|\b__device__\s+static\s+(?!const\b|constexpr\b|__constant__\b)"
    r"|\b__device__\s+(?!const\b|constexpr\b|__constant__\b|inline\b|__forceinline__\b|__host__\b)(?:alignas\s*\([^)]*\)\s*)?[^(;]*\[)"
)
UNBOUNDED_PIN_RE = re.compile(
    r"(?:\b(?:PinnedHost|MappedHost)(?:\s+\w+)?\s*[({](?!\s*[)}])"
    r"|\bmake_unique\s*<\s*(?:[\w:]+::)?(?:PinnedHost|MappedHost)\s*>\s*[({](?!\s*[)}])"
    r"|\bcuda(?:HostRegister|HostAlloc|MallocHost)\s*\()"
)


class Finding(NamedTuple):
    file: str
    line: int
    rule: str
    message: str


def is_allowed(lines: list[str], idx: int) -> bool:
    for j in (idx, idx - 1):
        if 0 <= j < len(lines) and (m := ALLOW_RE.search(lines[j])) and any(g and g.strip() for g in m.groups()):
            return True
    return False


def has_nearby(lines: list[str], idx: int, tokens: tuple[str, ...], window: int) -> bool:
    return any(any(t in lines[j] for t in tokens) for j in range(max(0, idx - window), min(len(lines), idx + window + 1)))


def scan_file(path: Path) -> list[Finding]:
    rel = path.relative_to(ROOT).as_posix()
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[Finding] = []
    in_block = False
    is_hot = rel.startswith(HOT_DIRS)
    is_pin = rel.startswith(PIN_DIRS)
    is_getenv_forbidden = not rel.startswith(GETENV_ALLOWED_PREFIXES)
    is_kernel = rel.startswith("src/kernels/")

    for idx, raw in enumerate(lines):
        s = raw.strip()
        if in_block:
            in_block = "*/" not in s
            continue
        if s.startswith("/*"):
            in_block = "*/" not in s
            continue
        if not s or s.startswith("//"):
            continue
        code = STRING_RE.sub('""', raw.split("//", 1)[0])
        if not code.strip():
            continue
        if is_allowed(lines, idx):
            continue

        ln = idx + 1
        if DEVICE_SYNC_RE.search(code):
            out.append(Finding(rel, ln, "device-sync", "cudaDeviceSynchronize() stalls all GPU streams"))
        if is_hot:
            if m := HOT_SYNC_ALLOC_RE.search(code):
                out.append(Finding(rel, ln, "hot-path-sync-alloc", f"{m.group(1)}() in hot-path file (use core/cuda helpers)"))
            if rel not in LT_ALLOWED_FILES and LT_HEURISTIC_RE.search(code):
                out.append(Finding(rel, ln, "uncached-lt-heuristic", "cublasLtMatmulAlgoGetHeuristic() outside src/kernels/blas/blas.cpp"))
        if is_getenv_forbidden and HOT_GETENV_RE.search(code):
            out.append(Finding(rel, ln, "hot-getenv", "getenv() outside src/cli/, src/engine/host/options.cpp, or src/core/host/os.*"))
        if is_kernel and STATIC_DEV_MAILBOX_RE.search(code):
            out.append(Finding(rel, ln, "static-device-mailbox", "mutable __device__ global mailbox (use caller Arena workspace)"))
        if is_pin and UNBOUNDED_PIN_RE.search(code):
            if not has_nearby(lines, idx, ("ram_available_bytes", "ram_total_bytes", "budget", "try_pin"), 25):
                out.append(Finding(rel, ln, "unbounded-pin", "Pinned/mapped host alloc without host-RAM budget check or cuda::try_pin()"))
    return out


def scan_tree() -> list[Finding]:
    return [
        f
        for root in SCAN_ROOTS if root.is_dir()
        for path in sorted(root.rglob("*"))
        if path.suffix in {".cpp", ".cu", ".h", ".cuh"} and path.is_file()
        for f in scan_file(path)
    ]


def print_findings(findings: list[Finding], header: str) -> None:
    print(f"{header}: {len(findings)} violation(s)")
    for rule, count in sorted(Counter(f.rule for f in findings).items()):
        print(f"  - {rule}: {count}")
    if findings:
        print("By file:")
        for fname, count in sorted(Counter(f.file for f in findings).items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"  - {fname}: {count}")
    for f in findings:
        print(f"{f.file}:{f.line}: [{f.rule}] {f.message}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static performance & correctness linter for seppia")
    parser.add_argument("--report", action="store_true", help="Print full breakdown by rule & file and exit 0")
    parser.add_argument("--strict", action="store_true", help="Fail (exit 1) on any violation (default)")
    args = parser.parse_args(argv)
    findings = scan_tree()
    if args.report and not args.strict:
        print_findings(findings, "perf-lint report")
        return 0
    if findings:
        print_findings(findings, "perf-lint FAILED")
        print("\nUse core/cuda semantic helpers or justify irreducible raw barriers with `// perf-lint-ok: <reason>`.")
        return 1
    print("perf-lint OK (0 violations)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
