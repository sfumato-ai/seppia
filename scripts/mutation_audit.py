#!/usr/bin/env python3
"""Python gate sabotage auditor (--lint, <2s) and purge receipt validator for seppia."""

from __future__ import annotations

import argparse
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stderr, redirect_stdout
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
    return not errs, errs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Python gate sabotage audit and purge receipt validator")
    ap.add_argument("--lint", action="store_true", help="Run fast (<2s) Python gate sabotage audit")
    ap.add_argument("--validate-purge-receipt", default=None, help="Validate a --verify-purge JSON receipt")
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

    ok, errs, dt = run_lint_sabotage()
    if ok:
        print(f"mutation_audit --lint OK ({len(SABOTAGE_PROBES)}/{len(SABOTAGE_PROBES)} gates caught sabotage in {dt:.2f}s)")
        return 0
    print(f"mutation_audit --lint FAILED ({len(errs)} gate(s) stayed green on sabotage):", file=sys.stderr)
    for e in errs:
        print(f"  - {e}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
