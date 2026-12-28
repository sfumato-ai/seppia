#!/usr/bin/env python3
"""C++20/CUDA compile-once schemata mutation auditor, --verify-purge prover, and Python gate sabotage linter."""

from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import datetime as dt_mod
import hashlib
import io
import json
import os
import random
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_cuda_sanitizers  # noqa: E402
import check_serve_identity  # noqa: E402
import check_spills  # noqa: E402
import check_test_matrix  # noqa: E402
import gate_contract  # noqa: E402
import release_gate_gpu  # noqa: E402

ROOT = gate_contract.ROOT
CPP_SOURCE_EXTS = frozenset({".cpp", ".cc", ".c"})
CUDA_SOURCE_EXTS = frozenset({".cu"})
HEADER_EXTS = frozenset({".h", ".hpp", ".cuh"})
ALL_CODE_EXTS = CPP_SOURCE_EXTS | CUDA_SOURCE_EXTS | HEADER_EXTS
CUDA_EXTS = frozenset({".cu", ".cuh"})

TIER_THRESHOLDS: tuple[tuple[str, float, tuple[str, ...]], ...] = (
    ("critical", 85.0, ("src/engine/", "src/serve/", "src/core/", "src/cuda/", "src/mem/", "src/tier/")),
    (
        "core_math",
        80.0,
        (
            "src/weights/",
            "src/lora/",
            "src/edit/",
            "src/text/",
            "src/nn/",
            "src/models/common/",
        ),
    ),
    ("general", 75.0, ("src/models/", "src/kernels/", "src/image/", "src/cli/")),
)

HIGH_RISK_OP_PREFIXES = ("GUARD_DEL_", "GUARD_INVERT_", "SYNC_DROP_", "PROTO_AUTH_SKIP")
STOPWORD_REASONS = frozenset({"equivalent", "ok", "safe", "benign", "ignore", "wip", "todo", "n/a", "none"})

MUTANT_OK_RE = re.compile(
    r"//\s*mutant-(?:equiv-)?ok(?:\((?P<ops>[A-Z0-9_,*]+)\))?\s*:\s*(?P<reason>[^\[\n]+?)"
    r"(?:\s*\[expires:(?P<expires>\d{4}-\d{2}-\d{2})\])?\s*$"
)
MUTANT_OK_COUNT_RE = re.compile(r"//\s*mutant-(?:equiv-)?ok\b")

PROTECTED_IFDEF_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sm120a", re.compile(r"^\s*#\s*(?:if|ifdef|ifndef|elif)\b[^\n]*\bSEPPIA_HAS_SM120A?(?:_ENABLED)?\b")),
    ("avx512", re.compile(r"^\s*#\s*(?:if|ifdef|ifndef|elif)\b[^\n]*\b__AVX512(?:F|BW|VL|VNNI)?__\b")),
    ("win32", re.compile(r"^\s*#\s*(?:if|ifdef|elif)\b[^\n]*\b(?:_WIN32|SEPPIA_SIMULATE_WSL2)\b")),
)

CPP_SCHEMATA_PROLOGUE = """#ifndef SEPPIA_MUTANT_SCHEMATA_H
#define SEPPIA_MUTANT_SCHEMATA_H
#include <cstdlib>
namespace seppia_mut_detail {
inline int active_id() noexcept {
    static const int id = []() noexcept {
        const char* s = std::getenv("SEPPIA_MUTANT_ID");
        return (s && *s) ? std::atoi(s) : 0;
    }();
    return id;
}
}  // namespace seppia_mut_detail
#define SEPPIA_MUT(id, orig, mut) (::seppia_mut_detail::active_id() == (id) ? (mut) : (orig))
#endif
"""

CUDA_SCHEMATA_PROLOGUE = """#ifndef SEPPIA_MUTANT_CUDA_SCHEMATA_H
#define SEPPIA_MUTANT_CUDA_SCHEMATA_H
#include <cstdlib>
#if defined(__CUDACC__)
#include <cuda_runtime_api.h>
namespace seppia_mut_detail {
inline int active_host_id() noexcept {
    static const int id = []() noexcept {
        const char* s = std::getenv("SEPPIA_MUTANT_ID");
        return (s && *s) ? std::atoi(s) : 0;
    }();
    return id;
}
static __constant__ int g_seppia_mutant_id = 0;
inline void sync_device_mutant_id() noexcept {
    static const bool synced = []() noexcept {
        const int id = active_host_id();
        if (id != 0) {
            (void)cudaMemcpyToSymbol(g_seppia_mutant_id, &id, sizeof(id));
        }
        return true;
    }();
    (void)synced;
}
__host__ __device__ __forceinline__ int active_id() noexcept {
#if defined(__CUDA_ARCH__)
    return g_seppia_mutant_id;
#else
    return active_host_id();
#endif
}
}  // namespace seppia_mut_detail
#define SEPPIA_MUT_CUDA_SYNC() ::seppia_mut_detail::sync_device_mutant_id()
#else
namespace seppia_mut_detail {
inline int active_host_id() noexcept {
    static const int id = []() noexcept {
        const char* s = std::getenv("SEPPIA_MUTANT_ID");
        return (s && *s) ? std::atoi(s) : 0;
    }();
    return id;
}
inline int active_id() noexcept { return active_host_id(); }
}  // namespace seppia_mut_detail
#define SEPPIA_MUT_CUDA_SYNC() ((void)0)
#endif
#define SEPPIA_MUT(id, orig, mut) (::seppia_mut_detail::active_id() == (id) ? (mut) : (orig))
#endif
"""


@dataclass(frozen=True)
class MutantSite:
    mutant_id: int
    stable_key: str
    file: str
    line: int
    col: int
    span: tuple[int, int]
    op_id: str
    family: str
    tier: str
    orig: str
    mut: str
    schemata_eligible: bool
    is_stmt_delete: bool = False
    is_cuda: bool = False
    suppression: str | None = None


@dataclass(frozen=True)
class TestTarget:
    name: str
    cmake_target: str
    command: tuple[str, ...]
    labels: tuple[str, ...]
    resource_lock: str | None = None
    skip_return_code: int = 77
    environment: tuple[str, ...] = ()
    timeout: float = 30.0


@dataclass(frozen=True)
class MutantOutcome:
    mutant_id: int
    stable_key: str
    file: str
    line: int
    op_id: str
    tier: str
    status: str  # killed | survived | timeout | compile_error | uncovered | suppressed | deferred_header_fanout | skipped_no_gpu
    killed_by: str | None = None
    exit_code: int | None = None
    elapsed_s: float = 0.0
    tested_by: tuple[str, ...] = ()
    detail: str = ""


# ---------------------------------------------------------------------------
# Family F — Fast (<2s) Python gate anti-tautology sabotage probes (--lint)
# ---------------------------------------------------------------------------


def _make_stub(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    if os.name != "nt":
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def sabotage_gate_contract() -> list[str]:
    failures: list[str] = []
    skip_log = (
        "1/2 Test #1: a ...................***Skipped   0.01 sec\n"
        "2/2 Test #2: b ...................   Passed    0.01 sec\n"
        "100% tests passed, 0 tests failed out of 2\n"
    )
    ok, _ = gate_contract.verify_ctest_zero_skip_log(skip_log, expected=2, repeat=1, label="cpu")
    if ok:
        failures.append("gate_contract.verify_ctest_zero_skip_log stayed green on ***Skipped log")

    status, _ = gate_contract.verify_sanitizer_output(0, "test completed without sanitizer banner\n")
    if status == "PASS":
        failures.append("gate_contract.verify_sanitizer_output stayed green without 0-error summary")

    if gate_contract.evaluate_sanitizer_totals(passed=3, skipped=1, failed=0):
        failures.append("gate_contract.evaluate_sanitizer_totals stayed green with skipped=1")
    return failures


def sabotage_release_gate_gpu() -> list[str]:
    failures: list[str] = []
    off_errs = release_gate_gpu.evaluate_case_floors(
        "Z1_zero_flag_smoke",
        {
            "decode_graph": "OFF(disabled)",
            "spec_graph": "N/A",
            "require_l2_hints": True,
            "l2_hints": "OFF(disabled)",
            "perf_warns": [],
        },
        {},
    )
    if not any("decode_graph" in e for e in off_errs):
        failures.append("release_gate_gpu.evaluate_case_floors stayed green on decode_graph=OFF")
    if not any("l2_hints" in e for e in off_errs):
        failures.append("release_gate_gpu.evaluate_case_floors stayed green on l2_hints=OFF")

    warn_errs = release_gate_gpu.evaluate_case_floors(
        "A1_qwen4",
        {
            "decode_graph": "ON(replays=32)",
            "perf_warns": ["[seppia:perf:warn] pageable_h2d: fallback"],
        },
        {},
    )
    if not warn_errs:
        failures.append("release_gate_gpu.evaluate_case_floors stayed green on unexpected perf_warns")
    return failures


def sabotage_check_serve_identity() -> list[str]:
    failures: list[str] = []
    batch_errs: list[str] = []
    ok, _ = check_serve_identity._check_batch_equal(
        "C=4[0]",
        {"text": "hello world", "finish_reason": "stop"},
        {"text": "hello mars", "finish_reason": "stop"},
        strict_batch_exact=True,
        max_logprob_gap=0.15,
        fetch_solo_logprobs=None,
        failures=batch_errs,
    )
    if ok or not batch_errs:
        failures.append("check_serve_identity._check_batch_equal stayed green on divergent batch output")

    perf_errs: list[str] = []
    perf_ok = check_serve_identity._check_strict_perf(
        {
            "perf_gates": {
                "decode_graph": "OFF(disabled)",
                "spec_graph": "N/A",
                "l2_hints": "ON(partial=1)",
            }
        },
        expect_mega_graph=False,
        expect_l2_persist=False,
        failures=perf_errs,
    )
    if perf_ok or not perf_errs:
        failures.append("check_serve_identity._check_strict_perf stayed green on decode_graph=OFF / partial l2_hints")
    return failures


def sabotage_check_cuda_sanitizers() -> list[str]:
    failures: list[str] = []
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        bin_ok = _make_stub(root / "test_ok", "#!/bin/sh\nexit 0\n")
        bin_skip = _make_stub(root / "test_skip", "#!/bin/sh\nexit 77\n")

        def fake_run_skip(cmd, **kwargs):
            if cmd[0] == "ctest":
                payload = {
                    "tests": [
                        {
                            "name": "ok_one",
                            "command": [str(bin_ok)],
                            "properties": [{"name": "LABELS", "value": ["l0", "sanitizer_kernel"]}],
                        },
                        {
                            "name": "skip_one",
                            "command": [str(bin_skip)],
                            "properties": [{"name": "LABELS", "value": ["l0", "sanitizer_kernel"]}],
                        },
                    ]
                }
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
            if cmd[-1] == str(bin_skip):
                return subprocess.CompletedProcess(cmd, 77, stdout="SKIP\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="========= ERROR SUMMARY: 0 errors\n", stderr="")

        def fake_run_no_banner(cmd, **kwargs):
            if cmd[0] == "ctest":
                payload = {
                    "tests": [
                        {
                            "name": "ok_one",
                            "command": [str(bin_ok)],
                            "properties": [{"name": "LABELS", "value": ["l0", "sanitizer_kernel"]}],
                        },
                    ]
                }
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="PASS without sanitizer banner\n", stderr="")

        buf = io.StringIO()
        with mock.patch.object(check_cuda_sanitizers, "find_sanitizer", return_value="/fake/compute-sanitizer"):
            with mock.patch.object(check_cuda_sanitizers.subprocess, "run", side_effect=fake_run_skip):
                with redirect_stdout(buf), redirect_stderr(buf):
                    rc_skip = check_cuda_sanitizers.main(["--build", str(root), "--tools", "memcheck"])
            if rc_skip == 0:
                failures.append("check_cuda_sanitizers stayed green when a test exited with skip rc=77")

            with mock.patch.object(check_cuda_sanitizers.subprocess, "run", side_effect=fake_run_no_banner):
                with redirect_stdout(buf), redirect_stderr(buf):
                    rc_banner = check_cuda_sanitizers.main(["--build", str(root), "--tools", "memcheck"])
            if rc_banner == 0:
                failures.append("check_cuda_sanitizers stayed green when 0-error summary banner was missing")
    return failures


def sabotage_check_spills() -> list[str]:
    failures: list[str] = []
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        fake_obj = root / "hot_gemm.cu.o"
        fake_obj.write_bytes(b"\x7fELF" + b"\x00" * 64)

        def fake_run(cmd, **kwargs):
            if "--dump-resource-usage" in cmd:
                out = (
                    "arch = sm_89\n"
                    "Function _Z12hot_gemv_krnv:\n"
                    " REG:64 STACK:32 SHARED:0 LOCAL:16 CONSTANT[0]:320\n"
                )
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
            if "--dump-sass" in cmd:
                out = (
                    "code for sm_89\n"
                    "Function : _Z12hot_gemv_krnv\n"
                    "/*0010*/ STL [R1], R2;\n"
                    "/*0020*/ LDL R3, [R1];\n"
                )
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        buf = io.StringIO()
        with mock.patch.object(check_spills, "find_tool", return_value="/fake/cuobjdump"), mock.patch.object(
            check_spills, "demangle_batch", return_value={"_Z12hot_gemv_krnv": "hot_gemv_krn()"}
        ), mock.patch.object(check_spills.subprocess, "run", side_effect=fake_run):
            with redirect_stdout(buf), redirect_stderr(buf):
                rc_spill = check_spills.main([str(fake_obj), "--strict-hot"])
            if rc_spill == 0:
                failures.append("check_spills --strict-hot stayed green on hot kernel with STL/LDL spill")

            with redirect_stdout(buf), redirect_stderr(buf):
                rc_arch = check_spills.main([str(fake_obj), "--strict-hot", "--arch", "sm_999"])
            if rc_arch == 0:
                failures.append("check_spills --strict-hot --arch sm_999 stayed green on 0 matched kernels")
    return failures


def sabotage_check_test_matrix() -> list[str]:
    failures: list[str] = []
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "src").mkdir()
        (root / "src" / "bad.cpp").write_text(
            'void f(const char* dyn) { perf::state().note(dyn, "reason"); }\n',
            encoding="utf-8",
        )
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            rc_nonlit = check_test_matrix.main(["--repo", str(root), "--static", "--strict", "--axes", "M4_static"])
        if rc_nonlit == 0:
            failures.append("check_test_matrix --static stayed green on non-literal perf::state().note(dyn, ...)")

        ledger = root / "ledger"
        ledger.mkdir()
        (ledger / "t1.10.jsonl").write_text(
            json.dumps(
                {
                    "axis": "M5",
                    "item": "kv",
                    "cell": "c1",
                    "mode": "positive",
                    "oracle_kind": "state_conservation",
                    "assertions_passed": 0,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        with redirect_stdout(buf), redirect_stderr(buf):
            rc_zero = check_test_matrix.main(
                ["--verify-ledger", "--strict", "--axes", "M5", "--ledger-dir", str(ledger)]
            )
        if rc_zero == 0:
            failures.append("check_test_matrix --verify-ledger stayed green on assertions_passed=0")

        (root / "src" / "serve").mkdir(parents=True, exist_ok=True)
        (root / "src" / "serve" / "http.cpp").write_text(
            'bool f(std::string_view p) { return p == "/health"; }\n', encoding="utf-8"
        )
        with redirect_stdout(buf), redirect_stderr(buf):
            rc_m3 = check_test_matrix.main(["--repo", str(root), "--static", "--strict", "--axes", "M3"])
        if rc_m3 == 0:
            failures.append("check_test_matrix --static M3 stayed green on raw route check in http.cpp")
    return failures


SABOTAGE_PROBES = (
    ("gate_contract", sabotage_gate_contract),
    ("release_gate_gpu", sabotage_release_gate_gpu),
    ("check_serve_identity", sabotage_check_serve_identity),
    ("check_cuda_sanitizers", sabotage_check_cuda_sanitizers),
    ("check_spills", sabotage_check_spills),
    ("check_test_matrix", sabotage_check_test_matrix),
)


def run_lint_sabotage() -> tuple[bool, list[str], float]:
    t0 = time.monotonic()
    failures: list[str] = []
    for name, fn in SABOTAGE_PROBES:
        probe_errs = fn()
        for err in probe_errs:
            failures.append(f"[{name}] {err}")
    dt = time.monotonic() - t0
    return not failures, failures, dt


# ---------------------------------------------------------------------------
# C++20/CUDA Comment/String/Raw-String/Template-Aware Masker & Scanner
# ---------------------------------------------------------------------------


def classify_tier(rel_path: str) -> str:
    norm = rel_path.replace("\\", "/")
    for tier, _thresh, prefixes in TIER_THRESHOLDS:
        if any(norm.startswith(p) for p in prefixes):
            return tier
    return "general"


def tier_threshold(tier: str) -> float:
    for name, thresh, _ in TIER_THRESHOLDS:
        if name == tier:
            return thresh
    return 75.0


def build_masked_source(text: str) -> str:
    """Return same-length string with comments, strings, raw-strings, chars, and non-code calls blanked."""
    out = list(text)
    n = len(text)
    i = 0

    def _blank(s: int, e: int) -> None:
        for k in range(s, e):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        ch = text[i]
        # Line comment
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            j = text.find("\n", i)
            if j == -1:
                j = n
            _blank(i, j)
            i = j
            continue
        # Block comment
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            j = text.find("*/", i + 2)
            j = n if j == -1 else j + 2
            _blank(i, j)
            i = j
            continue
        # Raw string literal R"delim(...)delim"
        if ch == "R" and i + 1 < n and text[i + 1] == '"' and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            paren = text.find("(", i + 2)
            if paren != -1 and paren - (i + 2) <= 16:
                delim = text[i + 2 : paren]
                if not any(c.isspace() or c in '()\\' for c in delim):
                    end_tok = ")" + delim + '"'
                    j = text.find(end_tok, paren + 1)
                    j = n if j == -1 else j + len(end_tok)
                    _blank(i, j)
                    i = j
                    continue
        # String literal
        if ch == '"':
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == '"':
                    j += 1
                    break
                j += 1
            _blank(i, j)
            i = j
            continue
        # Char literal (avoid digit separators like 1'000)
        if ch == "'" and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == "'":
                    j += 1
                    break
                j += 1
            _blank(i, j)
            i = j
            continue
        i += 1

    masked = "".join(out)

    # Blank preprocessor directives (#include, #pragma, #define, #if, etc.)
    def _blank_match(m: re.Match[str]) -> str:
        return "".join("\n" if c == "\n" else " " for c in m.group(0))

    masked = re.sub(r"^[ \t]*#(?:[^\n\\]|\\\n)*", _blank_match, masked, flags=re.MULTILINE)

    # Blank balanced call/declaration exclusions: static_assert, alignas, noexcept, log/spdlog/fprintf/perf::Range
    excl_re = re.compile(
        r"\b(?:static_assert|alignas|noexcept|fprintf|std::fprintf|printf|std::printf|snprintf|std::snprintf"
        r"|SEPPIA_LOG\w*|log::\w+|spdlog::\w+|perf::Range)\s*\("
    )
    out2 = list(masked)
    for m in excl_re.finditer(masked):
        start = m.start()
        idx = m.end()
        depth = 1
        while idx < len(masked) and depth > 0:
            if masked[idx] == "(":
                depth += 1
            elif masked[idx] == ")":
                depth -= 1
            idx += 1
        for k in range(start, idx):
            if out2[k] != "\n":
                out2[k] = " "
    return "".join(out2)


def _find_balanced_paren(text: str, open_idx: int) -> int:
    """Return index of matching ')' for '(' at open_idx, or -1."""
    depth = 0
    for i in range(open_idx, len(text)):
        c = text[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _is_template_angle(masked: str, lt_idx: int) -> bool:
    """Heuristic check whether '<' at lt_idx opens a C++ template argument list."""
    # Check preceding token: template, static_cast, reinterpret_cast, const_cast, dynamic_cast, std::foo, Identifier
    prefix = masked[max(0, lt_idx - 48) : lt_idx].rstrip()
    if re.search(r"\b(?:template|static_cast|reinterpret_cast|const_cast|dynamic_cast|bit_cast)\s*$", prefix):
        return True
    # Check `foo<T>` where closing `>` is followed by `(`, `{`, `::`, ` `, identifier, `,`, `>`, `*`, `&`
    # and interior contains no `;` or `&&` or `||`
    if re.search(r"(?:\b[A-Za-z_]\w*)\s*$", prefix):
        # Keywords that precede relational `<` (not templates)
        tok_m = re.search(r"([A-Za-z_]\w*)\s*$", prefix)
        if tok_m and tok_m.group(1) in {
            "return", "if", "while", "for", "case", "throw", "co_return", "else", "sizeof",
        }:
            return False
        # Scan forward up to 160 chars for balanced '>'
        depth = 1
        j = lt_idx + 1
        end = min(len(masked), lt_idx + 160)
        while j < end and depth > 0:
            c = masked[j]
            if c in ";{}":
                return False
            if c == "<":
                if j + 1 < end and masked[j + 1] == "<":
                    return False
                depth += 1
            elif c == ">":
                depth -= 1
                if depth == 0:
                    inner = masked[lt_idx + 1 : j]
                    if "&&" in inner or "||" in inner or "==" in inner or "!=" in inner:
                        return False
                    after = masked[j + 1 : min(len(masked), j + 16)].lstrip()
                    # Typical template usage: `Type<T> var`, `fn<T>(`, `Type<T>::`, `Type<T>{`, `Type<T>,`, `Type<T>>`
                    if after and (
                        after.startswith(("(", "{", "::", ",", ">", "*", "&", ")"))
                        or re.match(r"^[A-Za-z_]\w*", after)
                    ):
                        # Distinguish `if (a < b && ...)` already caught above; also reject `a < b)` unless `cast` or `sizeof`
                        if after.startswith(")") and not re.search(r"\b(?:const|unsigned|signed|int|uint\d+_t|size_t|float|double|bool|void|char|::)\b", inner):
                            return False
                        return True
                    return False
            j += 1
    return False


def _is_constexpr_context(masked: str, line_start: int) -> bool:
    line_end = masked.find("\n", line_start)
    line = masked[line_start : len(masked) if line_end == -1 else line_end]
    if re.search(r"\bconstexpr\b|\bconsteval\b|\benum\b", line):
        return True
    # Also detect being inside a constexpr/consteval function body
    prefix = masked[max(0, line_start - 1500) : line_start]
    last_fn = None
    for m in re.finditer(r"\b(constexpr|consteval)\b[^{;]*\{", prefix):
        last_fn = m
    if last_fn is not None:
        tail = prefix[last_fn.end() :]
        if tail.count("{") >= tail.count("}"):
            return True
    return False


def parse_suppressions(raw_text: str) -> dict[int, tuple[tuple[str, ...] | None, str, str | None]]:
    """Map 1-based target line number -> (ops_filter_or_None, reason, expires_or_None)."""
    lines = raw_text.splitlines()
    out: dict[int, tuple[tuple[str, ...] | None, str, str | None]] = {}
    for idx, line in enumerate(lines, 1):
        m = MUTANT_OK_RE.search(line)
        if not m:
            continue
        raw_ops = m.group("ops")
        ops = tuple(t.strip() for t in raw_ops.split(",") if t.strip()) if raw_ops else None
        reason = m.group("reason").strip()
        expires = m.group("expires")
        code_before = line[: m.start()].strip()
        if code_before:
            out[idx] = (ops, reason, expires)
        else:
            # Standalone comment applies to next non-blank line
            target = idx + 1
            while target <= len(lines) and not lines[target - 1].strip():
                target += 1
            out[target] = (ops, reason, expires)
    return out


def _suppression_matches(
    sup: tuple[tuple[str, ...] | None, str, str | None] | None, op_id: str
) -> str | None:
    if sup is None:
        return None
    ops, reason, _expires = sup
    if ops is None or "*" in ops or op_id in ops or any(op_id.startswith(p) for p in ops):
        return reason
    return None


def _line_offsets(text: str) -> list[int]:
    offs = [0]
    pos = 0
    while True:
        nl = text.find("\n", pos)
        if nl == -1:
            break
        offs.append(nl + 1)
        pos = nl + 1
    return offs


def _offset_to_line_col(offs: list[int], idx: int) -> tuple[int, int]:
    lo, hi = 0, len(offs) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if offs[mid] <= idx:
            lo = mid
        else:
            hi = mid - 1
    return lo + 1, idx - offs[lo] + 1


# Regex patterns for LLM-engine mutation operators
_IF_COND_RE = re.compile(r"\bif\s*\(")
_GUARD_RET_KEYWORDS_RE = re.compile(
    r"\b(?:cache_parkable|is_zdr|fatal_device_error|cancel|empty|nullptr|auth|supports_|"
    r"chunk_cap|active|closing|closed|shutting_down|draining|ok|valid|error|err)\b|==\s*0\b|<=\s*0\b|>=\s*"
)
_RAII_DEV_RE = re.compile(r"\bcuda::(?:Nothrow)?DeviceGuard\s+[A-Za-z_]\w*\s*\([^;]+\)\s*;")
_FENCE_CALL_RE = re.compile(
    r"(?:^|[;{}]\s*)((?:[A-Za-z_]\w*(?:\.|->))?(?:fence_park_reads|cuda::drain_teardown|"
    r"cuda::sync_(?:download|stage|setup))\s*\([^;]*\)\s*;)",
    re.MULTILINE,
)
_ZDR_CALL_RE = re.compile(r"\bis_zdr\s*\(\s*\)")
_PARKABLE_RE = re.compile(r"\bcache_parkable\b")
_IDX_IDENT_RE = re.compile(
    r"\b(?:k_slots|k_solo_page_chunk|k_seal_sink_tokens|k_seal_ring|page_tokens|"
    r"prefill_chunk_tokens|chunk_cap_bytes|split_k|ksplit|head_dim|kv_heads|top_k|max_active_slots)\b"
)
_MIN_MAX_RE = re.compile(r"\bstd::(min|max)\s*\(")
_CEIL_DIV_RE = re.compile(r"\b(?:math::)?ceil_div\s*\(")
_ALIGN_UP_RE = re.compile(r"\b(?:math::)?align_up\s*\(")
_SYNC_THREADS_RE = re.compile(r"\b(?:__syncthreads\s*\(\s*\)|__syncwarp\s*\([^)]*\))\s*;")
_SYNC_FENCE_RE = re.compile(r"\b__threadfence(?:_block|_system)?\s*\(\s*\)\s*;")
_SYNC_PDL_RE = re.compile(r"\b(?:(?:seppia::)?kernels::)?pdl_wait(?:_fenced)?\s*\([^)]*\)\s*;")
_SYNC_STREAM_WAIT_RE = re.compile(r"(?:CUDA_CHECK\s*\(\s*)?cudaStreamWaitEvent\s*\([^;]+\)\s*\)?\s*;")
_MEM_ORDER_RE = re.compile(r"\bstd::memory_order_(?:seq_cst|acq_rel|release|acquire)\b")
_PROTO_FINISH_MAP: dict[str, str] = {
    '"stop"': '"length"',
    '"length"': '"stop"',
    '"tool_calls"': '"stop"',
    '"end_turn"': '"max_tokens"',
    '"max_tokens"': '"end_turn"',
    '"tool_use"': '"end_turn"',
}
_PROTO_FILES_RE = re.compile(r"(?:^|/)src/serve/(?:openai|anthropic|completions|responses|protocol)\.cpp$")
_AUTH_FILES_RE = re.compile(r"(?:^|/)src/serve/(?:auth\.h|http\.cpp|admin\.cpp|routes\.h)$")
_MINMAX_FILES_RE = re.compile(
    r"(?:^|/)src/(?:engine|gpu|tier|core/admission|models/common)/"
)
_ZDR_FILES_RE = re.compile(r"(?:^|/)src/(?:core/(?:log|perf)\.cpp|serve/)")


def _blank_comments_keep_strings(text: str) -> str:
    """Return same-length text with only // and /* */ comments blanked (string literals preserved)."""
    out = list(text)
    n = len(text)
    i = 0

    def _blank(s: int, e: int) -> None:
        for k in range(s, e):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        ch = text[i]
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            j = text.find("\n", i)
            j = n if j == -1 else j
            _blank(i, j)
            i = j
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            j = text.find("*/", i + 2)
            j = n if j == -1 else j + 2
            _blank(i, j)
            i = j
            continue
        if ch == "R" and i + 1 < n and text[i + 1] == '"' and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            paren = text.find("(", i + 2)
            if paren != -1 and paren - (i + 2) <= 16:
                delim = text[i + 2 : paren]
                if not any(c.isspace() or c in '()\\' for c in delim):
                    end_tok = ")" + delim + '"'
                    j = text.find(end_tok, paren + 1)
                    i = n if j == -1 else j + len(end_tok)
                    continue
        if ch in ('"', "'") and (ch == '"' or i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == ch:
                    j += 1
                    break
                j += 1
            i = j
            continue
        i += 1
    return "".join(out)


def _split_top_args(expr: str) -> list[str]:
    args: list[str] = []
    dp = db = dk = 0
    start = 0
    for i, c in enumerate(expr):
        if c == "(":
            dp += 1
        elif c == ")":
            dp -= 1
        elif c == "{":
            db += 1
        elif c == "}":
            db -= 1
        elif c == "[":
            dk += 1
        elif c == "]":
            dk -= 1
        elif c == "," and dp == 0 and db == 0 and dk == 0:
            args.append(expr[start:i].strip())
            start = i + 1
    args.append(expr[start:].strip())
    return args


def scan_mutants(
    rel_path: str,
    raw_text: str,
    *,
    line_filter: set[int] | None = None,
    op_filters: tuple[str, ...] = (),
    start_id: int = 1,
) -> list[MutantSite]:
    """Scan one C++20/CUDA file and return deterministic MutantSite records."""
    norm = rel_path.replace("\\", "/")
    ext = Path(norm).suffix.lower()
    if ext not in ALL_CODE_EXTS:
        return []
    is_cuda = ext in CUDA_EXTS
    tier = classify_tier(norm)
    masked = build_masked_source(raw_text)
    offs = _line_offsets(raw_text)
    suppressions = parse_suppressions(raw_text)

    raw_candidates: list[tuple[int, int, str, str, str, str, bool, bool]] = []
    # tuple: (start, end, op_id, family, orig, mut, schemata_eligible, is_stmt_delete)

    def _want_op(op_id: str) -> bool:
        if not op_filters:
            return True
        return any(op_id == f or op_id.startswith(f) for f in op_filters)

    def _in_lines(start: int, end: int) -> bool:
        if line_filter is None:
            return True
        ln1, _ = _offset_to_line_col(offs, start)
        ln2, _ = _offset_to_line_col(offs, max(start, end - 1))
        return any(ln in line_filter for ln in range(ln1, ln2 + 1))

    def _add(
        start: int,
        end: int,
        op_id: str,
        family: str,
        mut: str,
        schemata_eligible: bool,
        is_stmt_delete: bool = False,
    ) -> None:
        if not _want_op(op_id) or not _in_lines(start, end):
            return
        orig = raw_text[start:end]
        if orig == mut or not orig.strip():
            return
        ln, _ = _offset_to_line_col(offs, start)
        if _is_constexpr_context(masked, offs[ln - 1]):
            schemata_eligible = False
        raw_candidates.append((start, end, op_id, family, orig, mut, schemata_eligible, is_stmt_delete))

    # Family A: Condition-level relational & logical mutations inside `if (...)` / `while (...)`
    cond_kw_re = re.compile(r"\b(?:if|while)\s*\(")
    for m in cond_kw_re.finditer(masked):
        open_p = m.end() - 1
        close_p = _find_balanced_paren(masked, open_p)
        if close_p == -1:
            continue
        cond_start = open_p + 1
        cond_end = close_p
        cond_masked = masked[cond_start:cond_end]
        cond_raw = raw_text[cond_start:cond_end]
        # Skip `if constexpr` or init-statement `if (auto x = ...; cond)`
        if re.match(r"^\s*constexpr\b", raw_text[m.start() + 2 : open_p]):
            continue
        if ";" in cond_masked:
            semi = cond_masked.rfind(";")
            cond_start += semi + 1
            cond_masked = masked[cond_start:cond_end]
            cond_raw = raw_text[cond_start:cond_end]
        if not cond_raw.strip():
            continue

        # Relational operators inside condition (mutate whole condition for clean schemata expression)
        rel_ops: tuple[tuple[str, str, str], ...] = (
            ("<=", "<", "REL_LE_LT"),
            (">=", ">", "REL_GE_GT"),
            ("==", "!=", "REL_EQ_NE"),
            ("!=", "==", "REL_NE_EQ"),
            ("&&", "||", "LOG_AND_OR"),
            ("||", "&&", "LOG_OR_AND"),
        )
        for src_op, dst_op, op_id in rel_ops:
            pos = 0
            while True:
                idx = cond_masked.find(src_op, pos)
                if idx == -1:
                    break
                abs_idx = cond_start + idx
                # Skip `operator==` or `->`
                mut_cond = cond_raw[:idx] + dst_op + cond_raw[idx + len(src_op) :]
                _add(cond_start, cond_end, op_id, "REL", mut_cond, True)
                pos = idx + len(src_op)
                break  # 1 representative site per op per condition keeps schemata tight

        # Single `<` and `>` (skip `<=`, `>=`, `<<`, `>>`, `->`, template angles)
        for ch_op, dst_op, op_id in (("<", "<=", "REL_LT_LE"), (">", ">=", "REL_GT_GE")):
            for idx, ch in enumerate(cond_masked):
                if ch != ch_op:
                    continue
                prev_c = cond_masked[idx - 1] if idx > 0 else " "
                next_c = cond_masked[idx + 1] if idx + 1 < len(cond_masked) else " "
                if prev_c in ("<", ">", "=", "-") or next_c in ("<", ">", "="):
                    continue
                abs_idx = cond_start + idx
                if ch_op == "<" and _is_template_angle(masked, abs_idx):
                    continue
                if ch_op == ">":
                    # Check if matching `<` earlier in condition looks like a template
                    lt_prev = cond_masked.rfind("<", 0, idx)
                    if lt_prev != -1 and _is_template_angle(masked, cond_start + lt_prev):
                        continue
                mut_cond = cond_raw[:idx] + dst_op + cond_raw[idx + 1 :]
                _add(cond_start, cond_end, op_id, "REL", mut_cond, True)
                break

        # Family B: Early-return & throw guards
        after_cond = masked[close_p + 1 : min(len(masked), close_p + 120)].lstrip()
        if after_cond.startswith("return") and _GUARD_RET_KEYWORDS_RE.search(cond_raw):
            _add(cond_start, cond_end, "GUARD_DEL_EARLY_RET", "GUARD", "false", True)
        elif after_cond.startswith("throw"):
            _add(cond_start, cond_end, "GUARD_DEL_THROW", "GUARD", "false", True)
        elif _AUTH_FILES_RE.search(norm) and re.search(
            r"\b(?:auth|key|origin|host|admin|starts_with_icase|parse_authority|401|403)\b", cond_raw
        ):
            _add(cond_start, cond_end, "PROTO_AUTH_SKIP", "PROTO", "false", True)

    # Family B: RAII DeviceGuard, fence calls, is_zdr(), cache_parkable
    for m in _RAII_DEV_RE.finditer(masked):
        _add(m.start(), m.end(), "GUARD_DEL_RAII_DEV", "GUARD", "/* mutant: drop DeviceGuard */", False)
    for m in _FENCE_CALL_RE.finditer(masked):
        _add(m.start(1), m.end(1), "GUARD_DEL_FENCE_CALL", "GUARD", "((void)0);", True, True)
    if _ZDR_FILES_RE.search(norm):
        for m in _ZDR_CALL_RE.finditer(masked):
            _add(m.start(), m.end(), "GUARD_INVERT_ZDR", "GUARD", "false", True)
    if norm.startswith("src/engine/"):
        for m in _PARKABLE_RE.finditer(masked):
            # Only rvalue/condition (not `.cache_parkable =`)
            after = masked[m.end() : min(len(masked), m.end() + 8)].lstrip()
            if after.startswith("=") and not after.startswith("=="):
                continue
            _add(m.start(), m.end(), "GUARD_INVERT_PARKABLE", "GUARD", "true", True)

    # Family C: Index/chunk/scale off-by-one, min/max swap, ceil_div, align_up
    if _MINMAX_FILES_RE.search(norm):
        for m in _MIN_MAX_RE.finditer(masked):
            close_p = _find_balanced_paren(masked, m.end() - 1)
            if close_p == -1:
                continue
            swap = "max" if m.group(1) == "min" else "min"
            mut_expr = "std::" + swap + raw_text[m.end() - 1 : close_p + 1]
            _add(m.start(), close_p + 1, "IDX_MIN_MAX_SWAP", "IDX", mut_expr, True)

    for m in _CEIL_DIV_RE.finditer(masked):
        close_p = _find_balanced_paren(masked, m.end() - 1)
        if close_p == -1:
            continue
        inner = raw_text[m.end() : close_p]
        args = _split_top_args(inner)
        if len(args) == 2 and args[0] and args[1]:
            _add(m.start(), close_p + 1, "IDX_BOUND_ZERO_ONE", "IDX", f"(({args[0]}) / ({args[1]}))", True)

    for m in _ALIGN_UP_RE.finditer(masked):
        close_p = _find_balanced_paren(masked, m.end() - 1)
        if close_p == -1:
            continue
        inner = raw_text[m.end() : close_p]
        args = _split_top_args(inner)
        if len(args) == 2 and args[0]:
            _add(m.start(), close_p + 1, "IDX_ALIGN_DROP", "IDX", f"({args[0]})", True)

    for m in _IDX_IDENT_RE.finditer(masked):
        tail = masked[m.end() : min(len(masked), m.end() + 12)]
        pm = re.match(r"^\s*([+-])\s*1\b", tail)
        if pm:
            op_ch = pm.group(1)
            span_end = m.end() + pm.end()
            alt_op = "-" if op_ch == "+" else "+"
            mut_expr = raw_text[m.start() : m.end()] + f" {alt_op} 1"
            _add(m.start(), span_end, "IDX_OFF_BY_ONE", "IDX", mut_expr, True)

    # Family D: CUDA & memory-order sync mutators
    if is_cuda:
        for m in _SYNC_THREADS_RE.finditer(masked):
            _add(m.start(), m.end(), "SYNC_DROP_SYNCTHREADS", "SYNC", "((void)0);", False, True)
        for m in _SYNC_FENCE_RE.finditer(masked):
            _add(m.start(), m.end(), "SYNC_DROP_THREADFENCE", "SYNC", "((void)0);", False, True)
        for m in _SYNC_PDL_RE.finditer(masked):
            _add(m.start(), m.end(), "SYNC_DROP_PDL_WAIT", "SYNC", "((void)0);", False, True)
    for m in _SYNC_STREAM_WAIT_RE.finditer(masked):
        _add(m.start(), m.end(), "SYNC_DROP_STREAM_WAIT", "SYNC", "((void)0);", True, True)
    for m in _MEM_ORDER_RE.finditer(masked):
        _add(m.start(), m.end(), "SYNC_RELAX_MEM_ORDER", "SYNC", "std::memory_order_relaxed", False)

    # Family E: Protocol finish_reason string swaps (comment-masked with strings preserved)
    if _PROTO_FILES_RE.search(norm):
        code_with_strings = _blank_comments_keep_strings(raw_text)
        for lit, repl in _PROTO_FINISH_MAP.items():
            pos = 0
            while True:
                idx = code_with_strings.find(lit, pos)
                if idx == -1:
                    break
                _add(idx, idx + len(lit), "PROTO_SWAP_FINISH", "PROTO", repl, True)
                pos = idx + len(lit)

    # Deduplicate by (start, end, op_id, mut) and assign deterministic IDs
    raw_candidates.sort(key=lambda x: (x[0], x[1], x[2], x[5]))
    seen: set[tuple[int, int, str, str]] = set()
    sites: list[MutantSite] = []
    cur_id = start_id
    for start, end, op_id, family, orig, mut, schemata_ok, is_stmt_del in raw_candidates:
        key_t = (start, end, op_id, mut)
        if key_t in seen:
            continue
        seen.add(key_t)
        ln, col = _offset_to_line_col(offs, start)
        sup_reason = _suppression_matches(suppressions.get(ln), op_id)
        stable_raw = f"{norm}:{ln}:{col}:{op_id}:{orig}->{mut}"
        stable_key = hashlib.sha256(stable_raw.encode("utf-8")).hexdigest()[:16]
        sites.append(
            MutantSite(
                mutant_id=cur_id,
                stable_key=stable_key,
                file=norm,
                line=ln,
                col=col,
                span=(start, end),
                op_id=op_id,
                family=family,
                tier=tier,
                orig=orig,
                mut=mut,
                schemata_eligible=schemata_ok,
                is_stmt_delete=is_stmt_del,
                is_cuda=is_cuda,
                suppression=sup_reason,
            )
        )
        cur_id += 1
    return sites


# ---------------------------------------------------------------------------
# Compile-Once Schemata Partitioning & Codegen (Both .cpp and .cu/.cuh)
# ---------------------------------------------------------------------------


def partition_schemata_batches(sites: list[MutantSite]) -> tuple[list[list[MutantSite]], list[MutantSite]]:
    """Split mutants into non-overlapping schemata batches + single-TU fallback list."""
    schemata_sites = [s for s in sites if s.schemata_eligible and s.suppression is None]
    single_sites = [s for s in sites if not s.schemata_eligible and s.suppression is None]
    schemata_sites.sort(key=lambda s: (s.span[0], s.span[1], s.mutant_id))

    batches: list[list[MutantSite]] = []
    for site in schemata_sites:
        placed = False
        for batch in batches:
            if batch[-1].span[1] <= site.span[0]:
                batch.append(site)
                placed = True
                break
        if not placed:
            batches.append([site])
    return batches, single_sites


_CUDA_LAUNCH_RE = re.compile(
    r"(?P<indent>^[ \t]*)(?P<stmt>(?:[A-Za-z_][\w:<>]*)\s*<<<|\b(?:pdl_launch|launch_pdl|cudaLaunchKernelEx)\s*\()",
    re.MULTILINE,
)


def inject_cuda_sync_hooks(src_text: str) -> str:
    """Insert SEPPIA_MUT_CUDA_SYNC(); before CUDA kernel launches in a .cu TU."""
    def _repl(m: re.Match[str]) -> str:
        return f"{m.group('indent')}SEPPIA_MUT_CUDA_SYNC(); {m.group('stmt')}"

    return _CUDA_LAUNCH_RE.sub(_repl, src_text)


def generate_schemata_source(raw_text: str, batch: list[MutantSite], *, is_cuda: bool) -> str:
    """Apply a disjoint schemata batch to raw_text, prepending the C++ or CUDA schemata header."""
    pieces: list[str] = []
    cursor = 0
    for site in sorted(batch, key=lambda s: s.span[0]):
        s, e = site.span
        pieces.append(raw_text[cursor:s])
        if site.is_stmt_delete:
            pieces.append(f"if (::seppia_mut_detail::active_id() != {site.mutant_id}) {{ {site.orig} }}")
        else:
            pieces.append(f"SEPPIA_MUT({site.mutant_id}, ({site.orig}), ({site.mut}))")
        cursor = e
    pieces.append(raw_text[cursor:])
    body = "".join(pieces)
    prologue = CUDA_SCHEMATA_PROLOGUE if is_cuda else CPP_SCHEMATA_PROLOGUE
    if is_cuda:
        body = inject_cuda_sync_hooks(body)
    if body.startswith("#pragma once"):
        nl = body.find("\n")
        if nl != -1:
            return body[: nl + 1] + prologue + body[nl + 1 :]
    return prologue + body


def apply_single_mutant(raw_text: str, site: MutantSite) -> str:
    s, e = site.span
    return raw_text[:s] + site.mut + raw_text[e:]


# ---------------------------------------------------------------------------
# Suppression Anti-Abuse Linter (--mode lint-suppressions)
# ---------------------------------------------------------------------------


def lint_suppressions(
    repo_root: Path,
    *,
    today: dt_mod.date | None = None,
) -> tuple[bool, list[str], int]:
    """Validate every // mutant-ok suppression across src/ and include/."""
    today = today or dt_mod.datetime.now(dt_mod.timezone.utc).date()
    errors: list[str] = []
    total_sup = 0
    module_stats: dict[str, list[int]] = {}  # module -> [suppressed, candidates]

    for sub in ("src", "include"):
        base = repo_root / sub
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in ALL_CODE_EXTS:
                continue
            raw = path.read_text(encoding="utf-8", errors="replace")
            if not MUTANT_OK_COUNT_RE.search(raw):
                continue
            rel = path.relative_to(repo_root).as_posix()
            parts = Path(rel).parts
            mod_key = "/".join(parts[:2]) if len(parts) >= 2 else rel
            sups = parse_suppressions(raw)
            sites = scan_mutants(rel, raw)
            sites_by_line: dict[int, list[MutantSite]] = {}
            for s in sites:
                sites_by_line.setdefault(s.line, []).append(s)

            file_sup = 0
            for target_line, (ops, reason, expires) in sorted(sups.items()):
                total_sup += 1
                file_sup += 1
                if len(reason.strip()) < 12 or reason.strip().lower() in STOPWORD_REASONS:
                    errors.append(f"{rel}:{target_line}: mutant-ok reason too short or stopword ({reason!r})")
                if expires:
                    try:
                        exp_d = dt_mod.date.fromisoformat(expires)
                        if exp_d < today:
                            errors.append(f"{rel}:{target_line}: mutant-ok expired on {expires}")
                    except ValueError:
                        errors.append(f"{rel}:{target_line}: malformed mutant-ok expires date {expires!r}")

                line_sites = sites_by_line.get(target_line, [])
                matched = [s for s in line_sites if _suppression_matches((ops, reason, expires), s.op_id) is not None]
                if not matched:
                    errors.append(f"{rel}:{target_line}: orphaned/stale mutant-ok suppresses 0 mutants")
                for s in matched:
                    if any(s.op_id.startswith(pfx) for pfx in HIGH_RISK_OP_PREFIXES):
                        explicit_ok = ops is not None and "*" not in ops and s.op_id in ops
                        has_issue = bool(re.search(r"#\d+", reason))
                        if not explicit_ok or not has_issue:
                            errors.append(
                                f"{rel}:{target_line}: high-risk operator {s.op_id} requires explicit "
                                f"mutant-ok({s.op_id}) and #issue reference"
                            )

            max_file_sup = min(10, max(2, int(0.05 * len(sites))))
            if file_sup > max_file_sup:
                errors.append(
                    f"{rel}: mutant-ok density cap exceeded ({file_sup} > {max_file_sup} for {len(sites)} candidates)"
                )
            st = module_stats.setdefault(mod_key, [0, 0])
            st[0] += file_sup
            st[1] += len(sites)

    for mod_key, (m_sup, m_cand) in sorted(module_stats.items()):
        if m_cand > 0 and m_sup > max(2, int(0.03 * m_cand)):
            errors.append(f"{mod_key}: module mutant-ok density > 3% ({m_sup}/{m_cand})")

    return not errors, errors, total_sup


def count_equiv_ok_in_tree(repo_root: Path) -> int:
    total = 0
    for sub in ("src", "include"):
        base = repo_root / sub
        if not base.is_dir():
            continue
        for p in base.rglob("*"):
            if p.is_file() and p.suffix.lower() in ALL_CODE_EXTS:
                total += len(MUTANT_OK_COUNT_RE.findall(p.read_text(encoding="utf-8", errors="replace")))
    return total


def count_equiv_ok_at_git_ref(repo_root: Path, git_ref: str) -> int:
    proc = subprocess.run(
        ["git", "grep", "-E", r"//[[:space:]]*mutant-(equiv-)?ok\b", git_ref, "--", "src/", "include/"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode not in (0, 1):
        raise RuntimeError(f"git grep failed for {git_ref}: {proc.stderr.strip()}")
    return len([ln for ln in proc.stdout.splitlines() if ln.strip()])


# ---------------------------------------------------------------------------
# Rule 4: Protected #ifdef Test-Block Mechanical Deletion Guard
# ---------------------------------------------------------------------------


def scan_deleted_protected_ifdefs(
    repo_root: Path,
    before_ref: str,
    *,
    silicon_proofs: set[str] | None = None,
) -> list[str]:
    """Enforce conservation of protected #ifdef/#ifndef blocks across tests/ diffs."""
    proofs = {p.strip().lower() for p in (silicon_proofs or set()) if p.strip()}

    diff = subprocess.run(
        ["git", "diff", "-U0", before_ref, "--", "tests/"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if diff.returncode != 0:
        raise RuntimeError(f"git diff {before_ref} -- tests/ failed: {diff.stderr.strip()}")

    removed_by_key: dict[tuple[str, str], list[str]] = {}
    added_by_key: dict[tuple[str, str], int] = {}
    cur_file = ""
    cur_old_line = 0
    for line in diff.stdout.splitlines():
        if line.startswith("--- a/"):
            cur_file = line[6:].strip()
            continue
        if line.startswith("@@ "):
            m = re.match(r"^@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@", line)
            if m:
                cur_old_line = int(m.group(1))
            continue
        if line.startswith("-") and not line.startswith("---"):
            code = line[1:]
            norm_dir = " ".join(code.split())
            for tag, pat in PROTECTED_IFDEF_RULES:
                if tag in proofs:
                    continue
                if pat.search(code):
                    removed_by_key.setdefault((tag, norm_dir), []).append(
                        f"{cur_file}:{cur_old_line}: dropped protected #{tag} block ({code.strip()})"
                    )
            cur_old_line += 1
        elif line.startswith("+") and not line.startswith("+++"):
            code = line[1:]
            norm_dir = " ".join(code.split())
            for tag, pat in PROTECTED_IFDEF_RULES:
                if tag in proofs:
                    continue
                if pat.search(code):
                    added_by_key[(tag, norm_dir)] = added_by_key.get((tag, norm_dir), 0) + 1

    violations: list[str] = []
    for key, entries in sorted(removed_by_key.items()):
        relocated = added_by_key.get(key, 0)
        if len(entries) > relocated:
            violations.extend(entries[relocated:])
    return violations


# ---------------------------------------------------------------------------
# CMake File API + Ninja DAG + CTest Join (Exact Source -> CTest Mapping)
# ---------------------------------------------------------------------------


def _norm_repo_rel(raw_path: str, repo_root: Path) -> str | None:
    p = raw_path.replace("\\", "/")
    rr = str(repo_root.resolve()).replace("\\", "/").rstrip("/")
    rraw = str(repo_root).replace("\\", "/").rstrip("/")
    for pfx in (rr, rraw):
        if p.startswith(pfx + "/"):
            return p[len(pfx) + 1 :]
    if not p.startswith("/") and not re.match(r"^[A-Za-z]:/", p):
        return p[2:] if p.startswith("./") else p
    return None


def discover_ctest_targets(build_dir: Path, *, include_l1: bool = False) -> dict[str, TestTarget]:
    """Query ctest --show-only=json-v1 and return {ctest_name: TestTarget}."""
    cmd = ["ctest", "--test-dir", str(build_dir), *gate_contract.ctest_cfg_flags(build_dir), "--show-only=json-v1"]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"ctest --show-only=json-v1 failed in {build_dir}: {proc.stderr.strip()}")
    doc = json.loads(proc.stdout)
    out: dict[str, TestTarget] = {}
    for item in doc.get("tests") or []:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        name = str(item["name"])
        raw_cmd = [str(x) for x in (item.get("command") or [])]
        if not raw_cmd:
            # Before first build, CTest --show-only=json-v1 omits command for unbuilt executables.
            raw_cmd = [str(build_dir / f"test_{name}")]
        labels: list[str] = []
        res_lock: str | None = None
        skip_rc = 77
        env_list: list[str] = []
        timeout = 30.0
        for prop in item.get("properties") or []:
            if not isinstance(prop, dict):
                continue
            pname = prop.get("name")
            pval = prop.get("value")
            if pname == "LABELS" and isinstance(pval, list):
                labels = [str(x) for x in pval]
            elif pname == "RESOURCE_LOCK" and isinstance(pval, list) and pval:
                res_lock = str(pval[0])
            elif pname == "SKIP_RETURN_CODE" and isinstance(pval, int):
                skip_rc = pval
            elif pname == "ENVIRONMENT" and isinstance(pval, list):
                env_list = [str(x) for x in pval]
            elif pname == "TIMEOUT" and isinstance(pval, (int, float)):
                timeout = float(pval)
        if not include_l1 and "l1" in labels:
            continue
        exe_name = Path(raw_cmd[0]).stem
        out[name] = TestTarget(
            name=name,
            cmake_target=exe_name,
            command=tuple(raw_cmd),
            labels=tuple(sorted(set(labels))),
            resource_lock=res_lock,
            skip_return_code=skip_rc,
            environment=tuple(env_list),
            timeout=timeout,
        )
    return out


def ensure_cmake_file_api(build_dir: Path, *, allow_reconfigure: bool = True) -> Path | None:
    reply_dir = build_dir / ".cmake" / "api" / "v1" / "reply"
    indices = sorted(reply_dir.glob("index-*.json")) if reply_dir.is_dir() else []
    if not indices and allow_reconfigure:
        qdir = build_dir / ".cmake" / "api" / "v1" / "query"
        qdir.mkdir(parents=True, exist_ok=True)
        (qdir / "codemodel-v2").write_text("", encoding="utf-8")
        proc = subprocess.run(
            ["cmake", str(build_dir)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode == 0 and reply_dir.is_dir():
            indices = sorted(reply_dir.glob("index-*.json"))
    return indices[-1] if indices else None


def parse_cmake_file_api_dag(
    repo_root: Path,
    build_dir: Path,
    ctest_targets: dict[str, TestTarget],
    *,
    allow_reconfigure: bool = True,
) -> tuple[dict[str, list[TestTarget]], dict[str, list[str]]]:
    """Return (src_rel -> [TestTarget], target_name -> [src_rel]) via CMake File API."""
    idx_path = ensure_cmake_file_api(build_dir, allow_reconfigure=allow_reconfigure)
    if idx_path is None:
        return {}, {}
    reply_dir = idx_path.parent
    idx_doc = json.loads(idx_path.read_text(encoding="utf-8"))
    cm_ref = None
    for obj in idx_doc.get("objects") or []:
        if isinstance(obj, dict) and obj.get("kind") == "codemodel":
            cm_ref = obj.get("jsonFile")
            break
    if not cm_ref:
        return {}, {}
    cm_doc = json.loads((reply_dir / cm_ref).read_text(encoding="utf-8"))
    configs = cm_doc.get("configurations") or []
    if not configs:
        return {}, {}

    targets_by_id: dict[str, dict] = {}
    rev_deps: dict[str, set[str]] = {}
    target_sources: dict[str, list[str]] = {}
    exe_to_tests: dict[str, list[TestTarget]] = {}
    for tt in ctest_targets.values():
        exe_to_tests.setdefault(tt.cmake_target, []).append(tt)
        exe_to_tests.setdefault(Path(tt.command[0]).name, []).append(tt)

    for tref in configs[0].get("targets") or []:
        tfile = reply_dir / tref["jsonFile"]
        if not tfile.is_file():
            continue
        tdoc = json.loads(tfile.read_text(encoding="utf-8"))
        tid = str(tdoc["id"])
        tname = str(tdoc["name"])
        targets_by_id[tid] = tdoc
        srcs: list[str] = []
        for s in tdoc.get("sources") or []:
            rel = _norm_repo_rel(str(s.get("path", "")), repo_root)
            if rel:
                srcs.append(rel)
        target_sources[tname] = sorted(set(srcs))
        for dep in tdoc.get("dependencies") or []:
            dep_id = str(dep.get("id", ""))
            if dep_id:
                rev_deps.setdefault(dep_id, set()).add(tid)

    # Transitive closure: target_id -> reachable test targets
    def _reachable_tests(start_tid: str) -> list[TestTarget]:
        seen: set[str] = {start_tid}
        stack = [start_tid]
        tests: dict[str, TestTarget] = {}
        while stack:
            cur = stack.pop()
            tdoc = targets_by_id.get(cur)
            if tdoc:
                tname = str(tdoc.get("name", ""))
                for tt in exe_to_tests.get(tname, ()):
                    tests[tt.name] = tt
                for art in tdoc.get("artifacts") or []:
                    aname = Path(str(art.get("path", ""))).name
                    for tt in exe_to_tests.get(aname, ()):
                        tests[tt.name] = tt
            for nxt in rev_deps.get(cur, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return sorted(tests.values(), key=lambda x: x.name)

    src_to_tests: dict[str, list[TestTarget]] = {}
    for tid, tdoc in targets_by_id.items():
        rtests = _reachable_tests(tid)
        if not rtests:
            continue
        for s in tdoc.get("sources") or []:
            rel = _norm_repo_rel(str(s.get("path", "")), repo_root)
            if not rel:
                continue
            cur = {t.name: t for t in src_to_tests.get(rel, ())}
            for t in rtests:
                cur[t.name] = t
            src_to_tests[rel] = sorted(cur.values(), key=lambda x: x.name)

    return src_to_tests, target_sources


def parse_ninja_header_deps(repo_root: Path, build_dir: Path) -> dict[str, set[str]]:
    """Query `ninja -C <build> -t deps` to map header_rel -> {tu_rel}."""
    if not (build_dir / "build.ninja").is_file() or not shutil.which("ninja"):
        return {}
    proc = subprocess.run(
        ["ninja", "-C", str(build_dir), "-t", "deps"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        return {}
    hdr_to_tus: dict[str, set[str]] = {}
    cur_tu: str | None = None
    for line in proc.stdout.splitlines():
        if not line.startswith(" "):
            # e.g. CMakeFiles/seppia_engine_host.dir/src/engine/loop.cpp.o: #deps ...
            m = re.match(r"^CMakeFiles/[^/]+\.dir/(.+?)\.(?:o|obj):", line)
            cur_tu = m.group(1) if m else None
            continue
        if cur_tu is None:
            continue
        dep = line.strip()
        rel = _norm_repo_rel(dep, repo_root)
        if rel and Path(rel).suffix.lower() in HEADER_EXTS:
            hdr_to_tus.setdefault(rel, set()).add(cur_tu)
    return hdr_to_tus


def build_source_test_map(
    repo_root: Path,
    build_dir: Path,
    *,
    include_l1: bool = False,
    allow_reconfigure: bool = True,
) -> tuple[dict[str, list[TestTarget]], dict[str, set[str]], dict[str, TestTarget], dict[str, list[str]]]:
    ctests = discover_ctest_targets(build_dir, include_l1=include_l1)
    src_to_tests, target_sources = parse_cmake_file_api_dag(
        repo_root, build_dir, ctests, allow_reconfigure=allow_reconfigure
    )
    hdr_to_tus = parse_ninja_header_deps(repo_root, build_dir)
    # Expand headers to union of including TUs' tests
    for hdr, tus in hdr_to_tus.items():
        merged: dict[str, TestTarget] = {t.name: t for t in src_to_tests.get(hdr, ())}
        for tu in tus:
            for t in src_to_tests.get(tu, ()):
                merged[t.name] = t
        if merged:
            src_to_tests[hdr] = sorted(merged.values(), key=lambda x: x.name)
    return src_to_tests, hdr_to_tus, ctests, target_sources


# ---------------------------------------------------------------------------
# Git Diff Hunk Scoping
# ---------------------------------------------------------------------------


def parse_git_diff_lines(repo_root: Path, diff_range: str) -> dict[str, set[int]]:
    """Return {repo_rel_path: {changed 1-based line numbers}} for src/ and include/."""
    cmd = ["git", "diff", "-U0"]
    if diff_range != "WORKTREE":
        cmd.append(diff_range)
    cmd += ["--", "src/", "include/"]
    proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"git diff failed ({diff_range}): {proc.stderr.strip()}")
    out: dict[str, set[int]] = {}
    cur_file: str | None = None
    for line in proc.stdout.splitlines():
        if line.startswith("+++ b/"):
            rel = line[6:].strip()
            cur_file = rel if Path(rel).suffix.lower() in ALL_CODE_EXTS else None
            continue
        if cur_file and line.startswith("@@ "):
            m = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", line)
            if m:
                start = int(m.group(1))
                count = int(m.group(2)) if m.group(2) is not None else 1
                if count > 0:
                    out.setdefault(cur_file, set()).update(range(start, start + count))
    return out


# ---------------------------------------------------------------------------
# Isolated Scratch Worktree (ALWAYS under NVMe /mnt/stash4t/tmp, NEVER /tmp)
# ---------------------------------------------------------------------------


def default_scratch_root() -> Path:
    nvme = os.environ.get("NVME_TMP", "").strip()
    if nvme:
        return Path(nvme) / "seppia-mutate"
    stash = Path("/mnt/stash4t/tmp")
    if stash.is_dir():
        return stash / "seppia-mutate"
    return Path(tempfile.gettempdir()) / "seppia-mutate"


class ScratchWorktree:
    """Isolated detached git worktree that NEVER mutates the live working tree."""

    def __init__(
        self,
        repo_root: Path,
        *,
        git_ref: str = "HEAD",
        sync_worktree: bool = False,
        scratch_base: Path | None = None,
        keep_on_exit: bool = False,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.git_ref = git_ref
        self.sync_worktree = sync_worktree
        self.keep_on_exit = keep_on_exit
        base = scratch_base or default_scratch_root()
        base.mkdir(parents=True, exist_ok=True)
        self.path = Path(tempfile.mkdtemp(prefix="wt-", dir=str(base)))
        self._created = False

    def __enter__(self) -> ScratchWorktree:
        proc = subprocess.run(
            ["git", "worktree", "add", "--detach", str(self.path), self.git_ref],
            cwd=self.repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            shutil.rmtree(self.path, ignore_errors=True)
            raise RuntimeError(f"git worktree add failed: {proc.stderr.strip()}")
        self._created = True
        atexit.register(self.cleanup)
        if self.sync_worktree:
            self._overlay_dirty_files()
        return self

    def _overlay_dirty_files(self) -> None:
        st = subprocess.run(
            ["git", "status", "--porcelain", "-z", "-uall"],
            cwd=self.repo_root,
            capture_output=True,
        )
        if st.returncode != 0:
            return
        entries = st.stdout.split(b"\0")
        i = 0
        while i < len(entries):
            raw = entries[i]
            i += 1
            if len(raw) < 4:
                continue
            code = raw[:2].decode("utf-8", errors="replace")
            rel = raw[3:].decode("utf-8", errors="replace")
            if code[0] == "R" or code[1] == "R":
                i += 1  # skip orig path
            src_p = self.repo_root / rel
            dst_p = self.path / rel
            if "D" in code and not src_p.exists():
                if dst_p.exists():
                    dst_p.unlink()
            elif src_p.is_file():
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_p, dst_p)

    def cleanup(self) -> None:
        if self.keep_on_exit or not self._created:
            return
        self._created = False
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(self.path)],
            cwd=self.repo_root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        shutil.rmtree(self.path, ignore_errors=True)

    def __exit__(self, exc_type, exc, tb) -> None:
        self.cleanup()


# ---------------------------------------------------------------------------
# Test Runner & Mutant Executor
# ---------------------------------------------------------------------------


def _run_test_process(
    test: TestTarget,
    *,
    mutant_id: int,
    timeout_s: float,
    hide_gpu: bool = False,
    build_dir: Path | None = None,
) -> tuple[int, float, str]:
    env = os.environ.copy()
    for item in test.environment:
        if "=" in item:
            k, v = item.split("=", 1)
            env[k] = v
    if mutant_id > 0:
        env["SEPPIA_MUTANT_ID"] = str(mutant_id)
    else:
        env.pop("SEPPIA_MUTANT_ID", None)
    if hide_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            list(test.command),
            cwd=str(build_dir) if build_dir else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        return proc.returncode, time.monotonic() - t0, proc.stdout[-400:]
    except subprocess.TimeoutExpired:
        return -9, time.monotonic() - t0, f"timeout after {timeout_s:.1f}s"


def evaluate_mutant_against_tests(
    site: MutantSite,
    tests: list[TestTarget],
    baselines: dict[str, float],
    *,
    timeout_mult: float = 5.0,
    min_timeout: float = 5.0,
    max_timeout: float = 30.0,
    hide_gpu: bool = False,
    build_dir: Path | None = None,
    runner=_run_test_process,
) -> MutantOutcome:
    """Execute tests fastest-first for a single mutant; stop on first kill."""
    if not tests:
        return MutantOutcome(
            mutant_id=site.mutant_id,
            stable_key=site.stable_key,
            file=site.file,
            line=site.line,
            op_id=site.op_id,
            tier=site.tier,
            status="uncovered",
            detail="no mapped CTest targets",
        )
    ordered = sorted(tests, key=lambda t: baselines.get(t.name, 1.0))
    tested: list[str] = []
    all_skipped = True
    total_t = 0.0
    for tt in ordered:
        t_base = baselines.get(tt.name, 1.0)
        t_lim = max(min_timeout, min(max_timeout, timeout_mult * max(t_base, 0.2)))
        rc, dt, out = runner(
            tt,
            mutant_id=site.mutant_id,
            timeout_s=t_lim,
            hide_gpu=hide_gpu,
            build_dir=build_dir,
        )
        total_t += dt
        tested.append(tt.name)
        if rc == -9:
            return MutantOutcome(
                mutant_id=site.mutant_id,
                stable_key=site.stable_key,
                file=site.file,
                line=site.line,
                op_id=site.op_id,
                tier=site.tier,
                status="timeout",
                killed_by=tt.name,
                exit_code=rc,
                elapsed_s=total_t,
                tested_by=tuple(tested),
                detail=out,
            )
        if rc == tt.skip_return_code:
            continue
        all_skipped = False
        if rc != 0:
            return MutantOutcome(
                mutant_id=site.mutant_id,
                stable_key=site.stable_key,
                file=site.file,
                line=site.line,
                op_id=site.op_id,
                tier=site.tier,
                status="killed",
                killed_by=tt.name,
                exit_code=rc,
                elapsed_s=total_t,
                tested_by=tuple(tested),
            )
    if all_skipped:
        return MutantOutcome(
            mutant_id=site.mutant_id,
            stable_key=site.stable_key,
            file=site.file,
            line=site.line,
            op_id=site.op_id,
            tier=site.tier,
            status="uncovered",
            elapsed_s=total_t,
            tested_by=tuple(tested),
            detail="all mapped tests returned SKIP_RETURN_CODE",
        )
    return MutantOutcome(
        mutant_id=site.mutant_id,
        stable_key=site.stable_key,
        file=site.file,
        line=site.line,
        op_id=site.op_id,
        tier=site.tier,
        status="survived",
        elapsed_s=total_t,
        tested_by=tuple(tested),
    )


def _configure_and_build_scratch(
    scratch_root: Path,
    preset: str,
    build_subdir: str,
    targets: list[str],
    jobs: int,
) -> tuple[bool, Path, str]:
    bdir = scratch_root / build_subdir
    env = os.environ.copy()
    env["CCACHE_BASEDIR"] = str(scratch_root.parent)
    if not (bdir / "build.ninja").is_file():
        cfg_cmd = ["cmake", "--preset", preset, "-G", "Ninja", "-B", str(bdir)]
        res = subprocess.run(
            cfg_cmd,
            cwd=scratch_root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if res.returncode != 0:
            return False, bdir, res.stdout[-1200:]
    if not targets:
        return True, bdir, ""
    bld_cmd = ["cmake", "--build", str(bdir), f"-j{max(1, jobs)}", "--target", *sorted(set(targets))]
    res = subprocess.run(
        bld_cmd,
        cwd=scratch_root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return res.returncode == 0, bdir, res.stdout[-1200:]


def execute_schemata_on_scratch(
    scratch_root: Path,
    preset: str,
    build_subdir: str,
    sites_by_file: dict[str, list[MutantSite]],
    file_to_tests: dict[str, list[TestTarget]] | None = None,
    *,
    explicit_test_names: list[str] | None = None,
    jobs: int = 4,
    build_jobs: int = 8,
    timeout_mult: float = 5.0,
    min_timeout: float = 5.0,
    max_timeout: float = 30.0,
    cpu_only: bool = False,
    hdr_to_tus: dict[str, set[str]] | None = None,
) -> list[MutantOutcome]:
    """Compile once per schemata batch in scratch worktree and run affected tests in parallel."""
    outcomes: list[MutantOutcome] = []
    if explicit_test_names is not None:
        ok_cfg, bdir, err_cfg = _configure_and_build_scratch(scratch_root, preset, build_subdir, [], build_jobs)
        if not ok_cfg:
            raise RuntimeError(f"scratch configure failed:\n{err_cfg}")
        discovered = discover_ctest_targets(bdir, include_l1=False)
        selected = [discovered[n] for n in explicit_test_names if n in discovered]
        file_to_tests = {rel: list(selected) for rel in sites_by_file}
    assert file_to_tests is not None

    # Collect all needed test targets for baseline timing
    all_tests: dict[str, TestTarget] = {}
    for rel, sites in sites_by_file.items():
        if not sites:
            continue
        for tt in file_to_tests.get(rel, ()):
            if cpu_only and "l0" in tt.labels:
                continue
            all_tests[tt.name] = tt

    if not all_tests:
        for rel, sites in sites_by_file.items():
            for s in sites:
                outcomes.append(
                    MutantOutcome(
                        mutant_id=s.mutant_id,
                        stable_key=s.stable_key,
                        file=s.file,
                        line=s.line,
                        op_id=s.op_id,
                        tier=s.tier,
                        status="skipped_no_gpu" if (cpu_only and s.is_cuda) else "uncovered",
                        detail="no mapped executable tests",
                    )
                )
        return outcomes

    # Initial clean configure + build of test targets to remap executable paths into scratch build
    ok_init, bdir, err_init = _configure_and_build_scratch(
        scratch_root, preset, build_subdir, [t.cmake_target for t in all_tests.values()], build_jobs
    )
    if not ok_init:
        raise RuntimeError(f"scratch baseline build failed:\n{err_init}")

    scratch_ctests = discover_ctest_targets(bdir, include_l1=False)
    baselines: dict[str, float] = {}
    for tname in sorted(all_tests):
        tt = scratch_ctests.get(tname)
        if tt is None:
            continue
        rc, dt, out = _run_test_process(tt, mutant_id=0, timeout_s=max_timeout, hide_gpu=cpu_only, build_dir=bdir)
        if rc != 0:
            raise RuntimeError(f"baseline test '{tname}' failed in scratch build (rc={rc}):\n{out}")
        baselines[tname] = dt

    for rel, sites in sorted(sites_by_file.items()):
        fp = scratch_root / rel
        if not fp.is_file():
            continue
        orig_text = fp.read_text(encoding="utf-8")
        mapped_tests = [
            scratch_ctests[t.name]
            for t in file_to_tests.get(rel, ())
            if t.name in scratch_ctests and not (cpu_only and "l0" in t.labels)
        ]
        if not mapped_tests:
            for s in sites:
                outcomes.append(
                    MutantOutcome(
                        mutant_id=s.mutant_id,
                        stable_key=s.stable_key,
                        file=s.file,
                        line=s.line,
                        op_id=s.op_id,
                        tier=s.tier,
                        status="skipped_no_gpu" if (cpu_only and s.is_cuda) else "uncovered",
                    )
                )
            continue

        batches, single_sites = partition_schemata_batches(sites)
        is_cuda = Path(rel).suffix.lower() in CUDA_EXTS
        # For .cuh headers, also hook SEPPIA_MUT_CUDA_SYNC() into including .cu TUs
        hooked_tus: dict[Path, str] = {}
        if Path(rel).suffix.lower() == ".cuh" and hdr_to_tus:
            for tu_rel in hdr_to_tus.get(rel, ()):
                tu_p = scratch_root / tu_rel
                if tu_p.is_file() and tu_p.suffix.lower() == ".cu":
                    hooked_tus[tu_p] = tu_p.read_text(encoding="utf-8")

        target_exes = sorted({t.cmake_target for t in mapped_tests})
        for batch in batches:
            try:
                fp.write_text(generate_schemata_source(orig_text, batch, is_cuda=is_cuda), encoding="utf-8")
                for tu_p, tu_orig in hooked_tus.items():
                    tu_p.write_text(CUDA_SCHEMATA_PROLOGUE + inject_cuda_sync_hooks(tu_orig), encoding="utf-8")
                ok_b, _bd, b_err = _configure_and_build_scratch(
                    scratch_root, preset, build_subdir, target_exes, build_jobs
                )
                if not ok_b:
                    # Fallback to single-TU for this batch if schemata failed to compile
                    single_sites.extend(batch)
                    continue

                # Run GPU tests serialized (1 worker); CPU tests parallel (jobs workers)
                has_gpu = any(t.resource_lock == "gpu" or "l0" in t.labels for t in mapped_tests)
                workers = 1 if has_gpu else max(1, jobs)
                if workers == 1:
                    for site in batch:
                        outcomes.append(
                            evaluate_mutant_against_tests(
                                site,
                                mapped_tests,
                                baselines,
                                timeout_mult=timeout_mult,
                                min_timeout=min_timeout,
                                max_timeout=max_timeout,
                                hide_gpu=cpu_only,
                                build_dir=bdir,
                            )
                        )
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                        futs = [
                            ex.submit(
                                evaluate_mutant_against_tests,
                                site,
                                mapped_tests,
                                baselines,
                                timeout_mult=timeout_mult,
                                min_timeout=min_timeout,
                                max_timeout=max_timeout,
                                hide_gpu=cpu_only,
                                build_dir=bdir,
                            )
                            for site in batch
                        ]
                        for fut in futs:
                            outcomes.append(fut.result())
            finally:
                fp.write_text(orig_text, encoding="utf-8")
                for tu_p, tu_orig in hooked_tus.items():
                    tu_p.write_text(tu_orig, encoding="utf-8")

        for site in single_sites:
            try:
                fp.write_text(apply_single_mutant(orig_text, site), encoding="utf-8")
                ok_b, _bd, b_err = _configure_and_build_scratch(
                    scratch_root, preset, build_subdir, target_exes, build_jobs
                )
                if not ok_b:
                    outcomes.append(
                        MutantOutcome(
                            mutant_id=site.mutant_id,
                            stable_key=site.stable_key,
                            file=site.file,
                            line=site.line,
                            op_id=site.op_id,
                            tier=site.tier,
                            status="compile_error",
                            detail=b_err[-240:],
                        )
                    )
                    continue
                outcomes.append(
                    evaluate_mutant_against_tests(
                        site,
                        mapped_tests,
                        baselines,
                        timeout_mult=timeout_mult,
                        min_timeout=min_timeout,
                        max_timeout=max_timeout,
                        hide_gpu=cpu_only,
                        build_dir=bdir,
                    )
                )
            finally:
                fp.write_text(orig_text, encoding="utf-8")

    return outcomes


# ---------------------------------------------------------------------------
# Tiered Score Aggregation & Receipt Hashing
# ---------------------------------------------------------------------------


def evaluate_tier_scores(outcomes: list[MutantOutcome]) -> tuple[bool, dict[str, dict], list[str], int]:
    """Compute per-tier mutation scores and return (ok, summary, errors, exit_code)."""
    generated = len(outcomes)
    compile_errs = sum(1 for o in outcomes if o.status == "compile_error")
    if generated > 0 and (compile_errs / generated) > 0.15:
        return (
            False,
            {"compile_errors": compile_errs, "generated": generated},
            [f"excessive_compile_errors: {compile_errs}/{generated} (>15%)"],
            2,
        )

    by_tier: dict[str, list[MutantOutcome]] = {}
    for o in outcomes:
        by_tier.setdefault(o.tier, []).append(o)

    tier_summary: dict[str, dict] = {}
    errors: list[str] = []
    for tier_name, thresh, _ in TIER_THRESHOLDS:
        t_outs = by_tier.get(tier_name, [])
        if not t_outs:
            continue
        killed = sum(1 for o in t_outs if o.status == "killed")
        timeout = sum(1 for o in t_outs if o.status == "timeout")
        survived = sum(1 for o in t_outs if o.status in ("survived", "uncovered"))
        effective = killed + timeout + survived
        score = (100.0 * (killed + timeout) / effective) if effective > 0 else 100.0
        small_rule = effective > 0 and effective < 5
        tier_ok = True
        if effective >= 5:
            tier_ok = score >= thresh
        elif small_rule:
            max_surv = 0 if tier_name == "critical" else 1
            tier_ok = survived <= max_surv
        tier_summary[tier_name] = {
            "threshold_pct": thresh,
            "killed": killed,
            "timeout": timeout,
            "survived": survived,
            "effective": effective,
            "score_pct": round(score, 2),
            "small_sample_rule": small_rule,
            "ok": tier_ok,
        }
        if not tier_ok:
            errors.append(
                f"tier '{tier_name}' score {score:.2f}% < {thresh:.1f}% "
                f"(killed={killed}, timeout={timeout}, survived={survived})"
            )

    return not errors, tier_summary, errors, (0 if not errors else 1)


def compute_receipt_sha256(doc: dict) -> str:
    payload = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_purge_receipt(
    *,
    killed_old_keys: set[str],
    killed_new_keys: set[str],
    covered_branches_old: int,
    covered_branches_new: int,
    equiv_ok_before: int,
    equiv_ok_after: int,
    protected_ifdef_dropped: list[str],
    old_targets: list[str],
    new_targets: list[str],
    src_files: list[str],
    git_head: str = "",
    branch_source: str = "killed_sites_proxy",
) -> dict:
    uncovered = sorted(killed_old_keys - killed_new_keys)
    new_only = sorted(killed_new_keys - killed_old_keys)
    killed_new_on_old = len(killed_old_keys & killed_new_keys)
    non_vacuous = len(killed_old_keys) > 0
    branch_ok = covered_branches_new >= covered_branches_old
    equiv_ok = equiv_ok_after <= equiv_ok_before
    ifdef_ok = len(protected_ifdef_dropped) == 0
    conservation_pct = (100.0 * killed_new_on_old / len(killed_old_keys)) if killed_old_keys else 0.0
    passed = non_vacuous and not uncovered and branch_ok and equiv_ok and ifdef_ok

    doc: dict = {
        "schema_version": 1,
        "mode": "verify-purge",
        "status": "PASS" if passed else "FAIL",
        "git_head": git_head,
        "fanout_limit": 0,
        "cuda_schemata_enabled": True,
        "killed_by_old": len(killed_old_keys),
        "killed_by_new": len(killed_new_keys),
        "uncovered_by_new": uncovered,
        "branch_source": branch_source,
        "killed_sites_old": covered_branches_old,
        "killed_sites_new": covered_branches_new,
        "covered_branches_old": covered_branches_old,
        "covered_branches_new": covered_branches_new,
        "equiv_ok_before": equiv_ok_before,
        "equiv_ok_after": equiv_ok_after,
        "protected_ifdef_dropped": list(protected_ifdef_dropped),
        "verify_purge": {
            "old_targets": sorted(old_targets),
            "new_targets": sorted(new_targets),
            "src_files": sorted(src_files),
            "killed_by_old": len(killed_old_keys),
            "killed_by_new_on_old": killed_new_on_old,
            "new_only_kills": len(new_only),
            "escaped_keys": uncovered,
            "conservation_pct": round(conservation_pct, 2),
            "non_vacuous": non_vacuous,
            "branch_source": branch_source,
            "killed_sites_non_decreasing": branch_ok,
            "equiv_ok_non_increasing": equiv_ok,
            "protected_ifdef_ok": ifdef_ok,
        },
    }
    doc["receipt_sha256"] = compute_receipt_sha256(doc)
    return doc


def validate_purge_receipt(path: Path) -> tuple[bool, list[str]]:
    """Validate a mutation_audit --verify-purge conservation receipt JSON."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, [f"cannot read purge receipt '{path}': {exc}"]
    if not isinstance(doc, dict):
        return False, [f"purge receipt '{path}' is not a JSON object"]
    errs: list[str] = []
    if doc.get("status") != "PASS":
        errs.append(f"purge receipt status is {doc.get('status')!r} (expected 'PASS')")
    killed_old = doc.get("killed_by_old")
    killed_new = doc.get("killed_by_new")
    if not isinstance(killed_old, int) or killed_old <= 0:
        errs.append(f"purge receipt requires killed_by_old > 0 (got {killed_old!r})")
    if not isinstance(killed_new, int) or (isinstance(killed_old, int) and killed_new < killed_old):
        errs.append(f"purge receipt requires killed_by_new >= killed_by_old (got {killed_new!r} < {killed_old!r})")
    uncovered = doc.get("uncovered_by_new")
    if not isinstance(uncovered, list) or len(uncovered) > 0:
        errs.append(f"purge receipt has uncovered mutants: {uncovered!r}")
    cov_old = doc.get("covered_branches_old")
    cov_new = doc.get("covered_branches_new")
    if not isinstance(cov_old, int) or not isinstance(cov_new, int) or cov_new < cov_old:
        errs.append(f"purge receipt branch conservation failed: {cov_old!r} -> {cov_new!r}")
    eq_before = doc.get("equiv_ok_before", 0)
    eq_after = doc.get("equiv_ok_after", 0)
    if not isinstance(eq_before, int) or not isinstance(eq_after, int) or eq_after > eq_before:
        errs.append(f"purge receipt equiv_ok count increased: {eq_before!r} -> {eq_after!r}")
    prot_dropped = doc.get("protected_ifdef_dropped", [])
    if not isinstance(prot_dropped, list) or len(prot_dropped) > 0:
        errs.append(f"purge receipt dropped protected #ifdef test blocks: {prot_dropped!r}")
    if "receipt_sha256" in doc:
        expected_hash = compute_receipt_sha256(doc)
        if doc.get("receipt_sha256") != expected_hash:
            errs.append("purge receipt_sha256 mismatch (tampered or corrupt receipt)")
    return not errs, errs


# ---------------------------------------------------------------------------
# High-Level Mode Entrypoints (diff, verify-purge)
# ---------------------------------------------------------------------------


def _infer_preset(build_dir: Path) -> str:
    name = build_dir.name
    if name in ("sm89", "sm86", "sm120", "dev", "cpu-tests", "cpu-asan", "cpu-tsan"):
        return name
    cache = build_dir / "CMakeCache.txt"
    if cache.is_file():
        txt = cache.read_text(encoding="utf-8", errors="replace")
        if "SEPPIA_ENABLE_CUDA:BOOL=OFF" in txt:
            return "cpu-tests"
    return "cpu-tests"


def _git_head(repo_root: Path) -> str:
    p = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else ""


def run_diff_mode(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo).resolve()
    build_dir = Path(args.build) if Path(args.build).is_absolute() else (repo_root / args.build)
    preset = args.preset or _infer_preset(build_dir)
    op_filters = tuple(t.strip() for t in (args.operators or "").split(",") if t.strip())
    changed_lines = parse_git_diff_lines(repo_root, args.diff)
    if not changed_lines:
        print(f"mutation_audit --mode diff: 0 changed C++/CUDA lines in {args.diff}; PASS")
        return 0

    src_to_tests, hdr_to_tus, _ctests, _tsrc = build_source_test_map(
        repo_root, build_dir, include_l1=args.include_l1, allow_reconfigure=not args.no_cmake_reconfigure
    )

    sites_by_file: dict[str, list[MutantSite]] = {}
    deferred_outcomes: list[MutantOutcome] = []
    next_id = 1
    for rel, lines in sorted(changed_lines.items()):
        fp = repo_root / rel
        if not fp.is_file():
            continue
        sites = scan_mutants(rel, fp.read_text(encoding="utf-8", errors="replace"), line_filter=lines, op_filters=op_filters, start_id=next_id)
        if not sites:
            continue
        next_id += len(sites)
        if Path(rel).suffix.lower() in HEADER_EXTS and args.max_header_fanout > 0:
            fanout = len(hdr_to_tus.get(rel, set()))
            if fanout > args.max_header_fanout:
                for s in sites:
                    deferred_outcomes.append(
                        MutantOutcome(
                            mutant_id=s.mutant_id,
                            stable_key=s.stable_key,
                            file=s.file,
                            line=s.line,
                            op_id=s.op_id,
                            tier=s.tier,
                            status="deferred_header_fanout",
                            detail=f"header fanout {fanout} > {args.max_header_fanout}",
                        )
                    )
                continue
        sites_by_file[rel] = sites

    total_sites = sum(len(v) for v in sites_by_file.values())
    if args.dry_run:
        report = {
            "schema_version": 1,
            "mode": "diff",
            "dry_run": True,
            "diff": args.diff,
            "mutants": [asdict(s) for v in sites_by_file.values() for s in v],
            "deferred": [asdict(o) for o in deferred_outcomes],
        }
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"mutation_audit --mode diff --dry-run: {total_sites} mutant(s), {len(deferred_outcomes)} deferred")
        return 0

    if total_sites == 0:
        print(f"mutation_audit --mode diff: 0 executable mutants ({len(deferred_outcomes)} deferred); PASS")
        return 0

    scratch_base = Path(args.scratch_dir) if args.scratch_dir else None
    with ScratchWorktree(
        repo_root,
        git_ref="HEAD",
        sync_worktree=(args.diff == "WORKTREE"),
        scratch_base=scratch_base,
        keep_on_exit=args.keep_scratch,
    ) as wt:
        outcomes = execute_schemata_on_scratch(
            wt.path,
            preset,
            f"build/{preset}",
            sites_by_file,
            src_to_tests,
            jobs=args.jobs,
            build_jobs=args.build_jobs,
            timeout_mult=args.timeout_mult,
            min_timeout=args.min_timeout,
            max_timeout=args.max_timeout,
            cpu_only=args.cpu_only,
            hdr_to_tus=hdr_to_tus,
        )

    all_outcomes = [*outcomes, *deferred_outcomes]
    ok, tier_summary, errs, rc = evaluate_tier_scores(all_outcomes)
    report = {
        "schema_version": 1,
        "mode": "diff",
        "diff": args.diff,
        "status": "PASS" if ok else "FAIL",
        "tiers": tier_summary,
        "outcomes": [asdict(o) for o in all_outcomes],
    }
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if ok:
        print(f"mutation_audit --mode diff PASS ({len(outcomes)} evaluated, tiers={tier_summary})")
        return 0
    print("mutation_audit --mode diff FAILED:", file=sys.stderr)
    for e in errs:
        print(f"  - {e}", file=sys.stderr)
    return rc if args.strict else 0


def run_verify_purge_mode(args: argparse.Namespace) -> int:
    """Enforce all 5 fail-closed Wave T5 purge conservation rules."""
    repo_root = Path(args.repo).resolve()
    op_filters = tuple(t.strip() for t in (args.operators or "").split(",") if t.strip())
    silicon_proofs = {t.strip() for t in (args.silicon_proof or "").split(",") if t.strip()}

    # Rule 1: Disable fanout > 8 skip unconditionally in verify-purge
    # Rule 4: Mechanically block deleting protected #ifdef blocks when --before-ref is given
    protected_dropped: list[str] = []
    equiv_before = count_equiv_ok_in_tree(repo_root)
    equiv_after = equiv_before
    if args.before_ref:
        protected_dropped = scan_deleted_protected_ifdefs(
            repo_root, args.before_ref, silicon_proofs=silicon_proofs
        )
        equiv_before = count_equiv_ok_at_git_ref(repo_root, args.before_ref)
        equiv_after = count_equiv_ok_in_tree(repo_root)

    if protected_dropped:
        receipt = build_purge_receipt(
            killed_old_keys=set(),
            killed_new_keys=set(),
            covered_branches_old=0,
            covered_branches_new=0,
            equiv_ok_before=equiv_before,
            equiv_ok_after=equiv_after,
            protected_ifdef_dropped=protected_dropped,
            old_targets=args.old or [],
            new_targets=args.new or [],
            src_files=args.src or [],
            git_head=_git_head(repo_root),
        )
        if args.receipt_out:
            Path(args.receipt_out).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print("mutation_audit --verify-purge FAILED (Rule 4: protected #ifdef test block deleted):", file=sys.stderr)
        for v in protected_dropped:
            print(f"  - {v}", file=sys.stderr)
        return 1

    if equiv_after > equiv_before:
        print(
            f"mutation_audit --verify-purge FAILED (Rule 3: equiv_ok increased {equiv_before} -> {equiv_after})",
            file=sys.stderr,
        )
        return 1

    build_dir = Path(args.build) if Path(args.build).is_absolute() else (repo_root / args.build)
    preset = args.preset or _infer_preset(build_dir)
    src_to_tests, hdr_to_tus, ctests, _tsrc = build_source_test_map(
        repo_root, build_dir, include_l1=args.include_l1, allow_reconfigure=not args.no_cmake_reconfigure
    )

    old_names = list(args.old or [])
    new_names = list(args.new or [])
    if not old_names or not new_names:
        print("mutation_audit --verify-purge requires --old <targets...> and --new <targets...>", file=sys.stderr)
        return 2

    src_files = list(args.src or [])
    if not src_files:
        # Derive all src/ files transitively tested by any old target (fanout unlimited: Rule 1!)
        old_set = set(old_names)
        src_files = sorted(
            rel
            for rel, tlist in src_to_tests.items()
            if rel.startswith(("src/", "include/")) and any(t.name in old_set for t in tlist)
        )
    if not src_files:
        print("mutation_audit --verify-purge FAILED: 0 target src/ files resolved for --old", file=sys.stderr)
        return 1

    sites_by_file: dict[str, list[MutantSite]] = {}
    next_id = 1
    rng = random.Random(args.seed)
    for rel in src_files:
        fp = repo_root / rel
        if not fp.is_file():
            continue
        sites = scan_mutants(rel, fp.read_text(encoding="utf-8", errors="replace"), op_filters=op_filters, start_id=next_id)
        if args.sample > 0 and len(sites) > args.sample:
            sites = sorted(rng.sample(sites, args.sample), key=lambda s: s.span[0])
        if sites:
            sites_by_file[rel] = sites
            next_id += len(sites)

    if args.dry_run:
        total = sum(len(v) for v in sites_by_file.values())
        print(f"mutation_audit --verify-purge --dry-run: {len(sites_by_file)} file(s), {total} mutant(s)")
        return 0

    old_ref = args.before_ref or "HEAD"
    scratch_base = Path(args.scratch_dir) if args.scratch_dir else None

    # Evaluate OLD tests (at before_ref when provided, so deleted tests still build & run)
    with ScratchWorktree(
        repo_root,
        git_ref=old_ref,
        sync_worktree=(args.before_ref is None),
        scratch_base=scratch_base,
        keep_on_exit=args.keep_scratch,
    ) as wt_old:
        old_outcomes = execute_schemata_on_scratch(
            wt_old.path,
            preset,
            f"build/{preset}",
            sites_by_file,
            explicit_test_names=old_names,
            jobs=args.jobs,
            build_jobs=args.build_jobs,
            timeout_mult=args.timeout_mult,
            min_timeout=args.min_timeout,
            max_timeout=args.max_timeout,
            cpu_only=args.cpu_only,
            hdr_to_tus=hdr_to_tus,
        )

    killed_old_keys = {o.stable_key for o in old_outcomes if o.status in ("killed", "timeout")}

    # Evaluate NEW tests (in current working tree)
    with ScratchWorktree(
        repo_root,
        git_ref="HEAD",
        sync_worktree=True,
        scratch_base=scratch_base,
        keep_on_exit=args.keep_scratch,
    ) as wt_new:
        new_outcomes = execute_schemata_on_scratch(
            wt_new.path,
            preset,
            f"build/{preset}",
            sites_by_file,
            explicit_test_names=new_names,
            jobs=args.jobs,
            build_jobs=args.build_jobs,
            timeout_mult=args.timeout_mult,
            min_timeout=args.min_timeout,
            max_timeout=args.max_timeout,
            cpu_only=args.cpu_only,
            hdr_to_tus=hdr_to_tus,
        )

    killed_new_keys = {o.stable_key for o in new_outcomes if o.status in ("killed", "timeout")}
    # Branch proxy when non-gcov build: unique (file, line) covered by kills (or gcov counts when provided)
    cov_old = len({(o.file, o.line) for o in old_outcomes if o.status in ("killed", "timeout")})
    cov_new = len({(o.file, o.line) for o in new_outcomes if o.status in ("killed", "timeout")})

    receipt = build_purge_receipt(
        killed_old_keys=killed_old_keys,
        killed_new_keys=killed_new_keys,
        covered_branches_old=cov_old,
        covered_branches_new=cov_new,
        equiv_ok_before=equiv_before,
        equiv_ok_after=equiv_after,
        protected_ifdef_dropped=protected_dropped,
        old_targets=old_names,
        new_targets=new_names,
        src_files=sorted(sites_by_file.keys()),
        git_head=_git_head(repo_root),
    )

    if args.receipt_out:
        out_p = Path(args.receipt_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if receipt["status"] == "PASS":
        print(
            f"mutation_audit --verify-purge PASS: killed_old={len(killed_old_keys)}, "
            f"killed_new={len(killed_new_keys)}, conservation=100.0%"
        )
        return 0
    print(
        f"mutation_audit --verify-purge FAILED: killed_old={len(killed_old_keys)}, "
        f"killed_new={len(killed_new_keys)}, uncovered={receipt['uncovered_by_new']}",
        file=sys.stderr,
    )
    return 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="C++20/CUDA schemata mutation auditor & gate sabotage linter")
    ap.add_argument(
        "--mode",
        choices=("gate-sabotage", "diff", "verify-purge", "lint-suppressions"),
        default=None,
    )
    ap.add_argument("--lint", action="store_true", help="Alias for --mode gate-sabotage (<2s)")
    ap.add_argument("--verify-purge", action="store_true", help="Alias for --mode verify-purge")
    ap.add_argument("--validate-purge-receipt", default=None, help="Validate a --verify-purge JSON receipt")
    ap.add_argument("--repo", default=str(ROOT), help="Repository root directory")
    ap.add_argument("--build", default="build/cpu-tests", help="CMake build directory (BEFORE build for verify-purge)")
    ap.add_argument("--build-after", default=None, help="Optional AFTER CMake build directory for --verify-purge")
    ap.add_argument("--preset", default=None, help="CMake preset name for isolated scratch worktree")
    ap.add_argument("--scratch-dir", default=None, help="Scratch worktree parent dir (default: /mnt/stash4t/tmp/seppia-mutate)")
    ap.add_argument("--keep-scratch", action="store_true", help="Keep scratch worktree after exit")
    ap.add_argument("--diff", default="origin/main..HEAD", help="Git diff range or WORKTREE for --mode diff")
    ap.add_argument("--before-ref", default=None, help="Git ref of BEFORE tree for --verify-purge")
    ap.add_argument("--old", nargs="*", default=[], help="Legacy CTest target names for --verify-purge")
    ap.add_argument("--new", nargs="*", default=[], help="Replacement CTest target names for --verify-purge")
    ap.add_argument("--src", nargs="*", default=[], help="Explicit src/ files for --verify-purge")
    ap.add_argument("--silicon-proof", default="", help="Comma-separated silicon/OS proof tags (sm120a,avx512,win32)")
    ap.add_argument("--max-header-fanout", type=int, default=8, help="Header fanout cap in diff mode (0=unlimited)")
    ap.add_argument("--operators", default="", help="Comma-separated operator IDs or family prefixes")
    ap.add_argument("--sample", type=int, default=0, help="Optional per-file deterministic mutant cap")
    ap.add_argument("--seed", type=int, default=0x5E991A01, help="Deterministic RNG seed")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4), help="Parallel CPU test workers")
    ap.add_argument("--build-jobs", type=int, default=8, help="Parallel Ninja build jobs in scratch worktree")
    ap.add_argument("--timeout-mult", type=float, default=5.0, help="Per-mutant timeout multiplier over baseline")
    ap.add_argument("--min-timeout", type=float, default=5.0, help="Minimum per-mutant timeout seconds")
    ap.add_argument("--max-timeout", type=float, default=30.0, help="Maximum per-mutant timeout seconds")
    ap.add_argument("--cpu-only", action="store_true", help="Run only -L cpu tests")
    ap.add_argument("--include-l1", action="store_true", help="Include -L l1 targets in mapping")
    ap.add_argument("--no-cmake-reconfigure", action="store_true", help="Do not invoke cmake File API reconfigure")
    ap.add_argument("--dry-run", action="store_true", help="List mutants without building or executing")
    ap.add_argument("--receipt-out", default=None, help="Output path for --verify-purge JSON receipt")
    ap.add_argument("--json-out", default=None, help="Output path for structured JSON report")
    ap.add_argument("--strict", action="store_true", help="Fail closed on threshold/lint violations")
    args = ap.parse_args(argv)

    if args.validate_purge_receipt:
        ok, errs = validate_purge_receipt(Path(args.validate_purge_receipt))
        if ok:
            print(f"mutation_audit purge receipt OK: {args.validate_purge_receipt}")
            return 0
        print(f"mutation_audit purge receipt FAILED ({len(errs)} error(s)):", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1

    mode = args.mode
    if args.verify_purge:
        mode = "verify-purge"
    elif args.lint or mode is None:
        mode = "gate-sabotage"

    if mode == "gate-sabotage":
        ok, errs, dt = run_lint_sabotage()
        if ok:
            print(
                f"mutation_audit --lint OK ({len(SABOTAGE_PROBES)}/{len(SABOTAGE_PROBES)} "
                f"gates caught sabotage in {dt:.2f}s)"
            )
            return 0
        print(f"mutation_audit --lint FAILED ({len(errs)} gate(s) stayed green on sabotage):", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1

    if mode == "lint-suppressions":
        ok, errs, count = lint_suppressions(Path(args.repo).resolve())
        if ok:
            print(f"mutation_audit --mode lint-suppressions OK ({count} suppression(s) checked)")
            return 0
        print(f"mutation_audit --mode lint-suppressions FAILED ({len(errs)} violation(s)):", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1 if args.strict else 0

    if mode == "diff":
        return run_diff_mode(args)

    if mode == "verify-purge":
        return run_verify_purge_mode(args)

    print(f"mutation_audit: unsupported mode {mode!r}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
