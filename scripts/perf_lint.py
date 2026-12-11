#!/usr/bin/env python3
"""Static performance & correctness linter for seppia (src/ & include/).

Ported 1:1 from tela and extended for LLM decode and layer-boundary invariants:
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

HOT_DIRS = (
    "src/nn/",
    "src/lora/",
    "src/models/",
    "src/kernels/",
    "src/tier/",
    "src/edit/",
    "src/engine/live.cpp",
    "src/engine/session.",
    "src/engine/validate.",
)
PIN_DIRS = (
    "src/nn/",
    "src/lora/",
    "src/models/",
    "src/tier/",
    "src/edit/",
    "src/engine/live.cpp",
    "src/engine/session.",
    "src/engine/validate.",
)
KERNEL_NN_DIRS = ("src/kernels/", "src/nn/")
TEXT_DIRS = ("src/text/",)
COMMON_MODELS_DIR = "src/models/common/"
REGISTRY_FILE = "src/models/common/registry.cpp"
GETENV_ALLOWED_PREFIXES = ("src/cli/", "src/engine/options.cpp", "src/core/os.", "src/core/os/")
LT_ALLOWED_FILES = {"src/kernels/blas/blas.cpp"}

ALLOW_RE = re.compile(r"//\s*(?:perf-lint-ok:\s*(.+)|perf-lint:\s*allow\s*\(([^)]+)\))")
INLINE_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/")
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

LAYER_INCLUDE_LEAK_RE = {
    "kernels": re.compile(r'#\s*include\s*["<](?:lora/|nn/|models/|engine/|serve/|cli/|text/)'),
    "lora": re.compile(r'#\s*include\s*["<](?:nn/|models/|engine/|serve/|cli/|text/)'),
    "nn": re.compile(r'#\s*include\s*["<](?:models/|engine/|serve/|cli/|text/)'),
    "text": re.compile(r'#\s*include\s*["<](?:kernels/|lora/|nn/|models/|engine/|serve/|cli/)'),
    "common": re.compile(r'#\s*include\s*["<](?:models/(?!common/)|engine/|serve/|cli/)'),
}
MODEL_PRED_LEAK_RE = re.compile(
    r"\b(?:is|has)_(?:inkling\w*|qwen\w*|dspark\w*|llama\w*|gemma\w*|deepseek\w*|minimax\w*)\s*(?:\(|=)",
    re.IGNORECASE,
)
MODEL_NAME_LEAK_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    r"inkling\w*|qwen\w*|dspark\w*|llama\w*|gemma(?:[0-9_]\w*|$)|deepseek\w*|minimax\w*|"
    r"unused_200054|content_model_end_sampling|content_invoke_tool\w*"
    r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)
TEXT_MODEL_NAME_LEAK_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    r"inkling\w*|qwen4\w*|dspark\w*|llama\w*|gemma(?:[0-9_]\w*|$)|deepseek\w*|minimax\w*|"
    r"unused_200054|content_model_end_sampling|content_invoke_tool\w*|"
    r"message_model|message_user|message_system|message_tool|end_message|"
    r"im_start|im_end|image_pad"
    r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)


class Finding(NamedTuple):
    file: str
    line: int
    rule: str
    message: str


def strip_line_comment(raw: str) -> str:
    in_str = False
    esc = False
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "/" and i + 1 < n and raw[i + 1] == "/":
            return raw[:i]
        i += 1
    return raw


def is_allowed(lines: list[str], idx: int) -> bool:
    for j in (idx, idx - 1):
        if 0 <= j < len(lines) and (m := ALLOW_RE.search(lines[j])) and any(g and g.strip() for g in m.groups()):
            return True
    return False


def has_nearby(lines: list[str], idx: int, tokens: tuple[str, ...], window: int) -> bool:
    return any(any(t in lines[j] for t in tokens) for j in range(max(0, idx - window), min(len(lines), idx + window + 1)))


def layer_of(rel: str) -> str | None:
    if rel.startswith("src/kernels/"):
        return "kernels"
    if rel.startswith("src/lora/"):
        return "lora"
    if rel.startswith("src/nn/"):
        return "nn"
    if rel.startswith("src/text/"):
        return "text"
    if rel.startswith(COMMON_MODELS_DIR) and rel != REGISTRY_FILE:
        return "common"
    return None


def scan_file(path: Path) -> list[Finding]:
    rel = path.relative_to(ROOT).as_posix()
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[Finding] = []
    in_block = False
    is_hot = rel.startswith(HOT_DIRS)
    is_pin = rel.startswith(PIN_DIRS)
    is_getenv_forbidden = not rel.startswith(GETENV_ALLOWED_PREFIXES)
    is_kernel = rel.startswith("src/kernels/") or "/kernels/" in rel
    is_kernel_nn = rel.startswith(KERNEL_NN_DIRS)
    is_text = rel.startswith(TEXT_DIRS)
    layer = layer_of(rel)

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
        no_comment = INLINE_BLOCK_COMMENT_RE.sub("", strip_line_comment(raw))
        code = STRING_RE.sub('""', no_comment)
        if not code.strip():
            continue
        if is_allowed(lines, idx):
            continue

        ln = idx + 1
        if layer is not None:
            if m := LAYER_INCLUDE_LEAK_RE[layer].search(no_comment):
                out.append(
                    Finding(rel, ln, "layer-include-leak", f"forbidden upper-layer include '{m.group(0).strip()}' in {layer}")
                )
        if is_kernel_nn or is_text:
            if m := MODEL_PRED_LEAK_RE.search(no_comment):
                out.append(
                    Finding(rel, ln, "model-leak-identifier", f"model-specific predicate '{m.group(0).strip()}' in {layer}")
                )
            else:
                name_re = TEXT_MODEL_NAME_LEAK_RE if is_text else MODEL_NAME_LEAK_RE
                if m := name_re.search(no_comment):
                    out.append(
                        Finding(rel, ln, "model-leak-identifier", f"model-specific identifier/key '{m.group(1)}' in {layer}")
                    )
        if DEVICE_SYNC_RE.search(code):
            out.append(Finding(rel, ln, "device-sync", "cudaDeviceSynchronize() stalls all GPU streams"))
        if is_hot:
            if m := HOT_SYNC_ALLOC_RE.search(code):
                out.append(Finding(rel, ln, "hot-path-sync-alloc", f"{m.group(1)}() in hot-path file (use core/ semantic helpers)"))
            if rel not in LT_ALLOWED_FILES and LT_HEURISTIC_RE.search(code):
                out.append(Finding(rel, ln, "uncached-lt-heuristic", "cublasLtMatmulAlgoGetHeuristic() outside src/kernels/blas/blas.cpp"))
        if is_getenv_forbidden and HOT_GETENV_RE.search(code):
            out.append(Finding(rel, ln, "hot-getenv", "getenv() outside src/cli/, src/engine/options.cpp, or src/core/os/"))
        if is_kernel and STATIC_DEV_MAILBOX_RE.search(code):
            out.append(Finding(rel, ln, "static-device-mailbox", "mutable __device__ global mailbox (use caller Arena workspace)"))
        if is_pin and UNBOUNDED_PIN_RE.search(code):
            if not has_nearby(lines, idx, ("ram_available_bytes", "ram_total_bytes", "budget", "try_pin"), 25):
                out.append(Finding(rel, ln, "unbounded-pin", "Pinned/mapped host alloc without host-RAM budget check or cuda::try_pin()"))
    return out


def scan_tree() -> tuple[list[Finding], dict[str, int]]:
    counts = {
        "kernel_files": 0,
        "nn_files": 0,
        "text_files": 0,
        "common_files": 0,
        "hot_files": 0,
        "pin_files": 0,
    }
    findings: list[Finding] = []
    for root in SCAN_ROOTS:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if path.suffix not in {".cpp", ".cu", ".h", ".cuh"} or not path.is_file():
                continue
            rel = path.relative_to(ROOT).as_posix()
            if rel.startswith("src/kernels/"):
                counts["kernel_files"] += 1
            if rel.startswith("src/nn/"):
                counts["nn_files"] += 1
            if rel.startswith("src/text/"):
                counts["text_files"] += 1
            if rel.startswith(COMMON_MODELS_DIR):
                counts["common_files"] += 1
            if rel.startswith(HOT_DIRS):
                counts["hot_files"] += 1
            if rel.startswith(PIN_DIRS):
                counts["pin_files"] += 1
            findings.extend(scan_file(path))
    return findings, counts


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
    findings, counts = scan_tree()
    missing = [k for k, v in counts.items() if v == 0]
    if missing:
        print(f"perf-lint SELF-CHECK FAILED: empty category counts: {missing} (counts={counts})", file=sys.stderr)
        return 1
    if args.report and not args.strict:
        print_findings(findings, "perf-lint report")
        return 0
    if findings:
        print_findings(findings, "perf-lint FAILED")
        print("\nUse core/ semantic helpers or justify irreducible raw barriers with `// perf-lint-ok: <reason>`.")
        return 1
    print(f"perf-lint OK (0 violations; {counts})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
