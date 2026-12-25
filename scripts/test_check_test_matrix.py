#!/usr/bin/env python3
"""Unit self-tests for scripts/check_test_matrix.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import check_test_matrix as mod  # noqa: E402


def _make_minimal_valid_repo(root: Path) -> None:
    (root / "cmake").mkdir(parents=True, exist_ok=True)
    (root / "cmake" / "SeppiaTargets.cmake").write_text(
        "function(seppia_add_test label name)\n"
        "  cmake_parse_arguments(ARG \"MT;SANITIZER_KERNEL;SANITIZER_LIFECYCLE;RUN_SERIAL\" \"TIMEOUT;PROCESSORS\" \"COMMAND;ENVIRONMENT;DEPENDS\" ${ARGN})\n"
        "endfunction()\n",
        encoding="utf-8",
    )
    (root / "CMakeLists.txt").write_text(
        "set(SEPPIA_RUNTIME_FAMILIES alpha)\n"
        "set(_msvc_flags /W4 /we4062)\n"
        "set(_cxx_flags -Wall -Werror=switch)\n"
        "\"-Xcompiler=/utf-8,/we4062\"\n"
        "seppia_add_test(cpu nn_ctx tests/cpu/nn/ctx.cpp seppia_core_host MT)\n"
        "seppia_add_test(cpu nn_ctx_exactness_invariants tests/cpu/nn/ctx_exactness_invariants.cpp seppia_core_host MT)\n"
        "seppia_add_test(l0 core_cuda_memory tests/cpu/core/cuda_memory.cpp seppia_core_cuda SANITIZER_LIFECYCLE)\n"
        "seppia_add_test(l0 tier_auto_pin_note tests/cpu/tier/auto_pin_note.cpp seppia_tier_cuda SANITIZER_LIFECYCLE)\n",
        encoding="utf-8",
    )
    (root / "src" / "models" / "common").mkdir(parents=True, exist_ok=True)
    (root / "src" / "models" / "common" / "model.h").write_text(
        "enum class ArchFamily : uint8_t { unknown = 0, alpha };\n",
        encoding="utf-8",
    )
    (root / "src" / "models" / "alpha").mkdir(parents=True, exist_ok=True)
    (root / "src" / "models" / "alpha" / "probe.cpp").write_text(
        'void f() { perf::state().note("alpha_fallback", "reason"); }\n',
        encoding="utf-8",
    )
    (root / "tests" / "common").mkdir(parents=True, exist_ok=True)
    (root / "tests" / "common" / "l0_harness.h").write_text(
        "uninit( zeroed( guarded( require_gpu( run_gpu(\n",
        encoding="utf-8",
    )
    (root / "tests" / "regressions").mkdir(parents=True, exist_ok=True)
    (root / "tests" / "regressions" / "seeds.txt").write_text(
        "# format: <runner> <seed_hex> <ticks_or_case> <issue_or_bug_id>\n"
        "vopr 0xdeadbeef 256 issue-604\n",
        encoding="utf-8",
    )
    (root / "scripts").mkdir(parents=True, exist_ok=True)
    (root / "scripts" / "gate_contract.py").write_text("# contract\n", encoding="utf-8")
    (root / "scripts" / "premerge_gate.py").write_text("import gate_contract\n", encoding="utf-8")
    (root / "scripts" / "check_cuda_sanitizers.py").write_text("import gate_contract\n", encoding="utf-8")


class CheckTestMatrixTest(unittest.TestCase):
    def test_static_passes_on_valid_fixture_and_fails_on_non_literal_perf_notes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_minimal_valid_repo(root)
            self.assertEqual(mod.main(["--repo", str(root), "--static", "--strict"]), 0)

            bad_calls = [
                'perf::state().note(dyn_tag, "reason");',
                'perf::state().note_engine(dyn_tag, "reason");',
                'EnginePerf::note_engine(dyn_tag, "reason");',
                'record_worker_note(dyn_tag, "reason");',
                'sc.record_note(dyn_tag, "reason");',
                'perf::state().note(cond ? "a" : "b", "reason");',
            ]
            for idx, snippet in enumerate(bad_calls):
                probe = root / "src" / "models" / "alpha" / "probe.cpp"
                probe.write_text(f"void f(const char* dyn_tag, bool cond) {{ {snippet} }}\n", encoding="utf-8")
                rc = mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M4_static"])
                self.assertNotEqual(rc, 0, f"expected non-zero exit for non-literal API case {idx}: {snippet}")

    def test_static_m8_fails_on_raw_add_test_missing_we4062_or_legacy_header(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_minimal_valid_repo(root)
            cm = root / "CMakeLists.txt"
            orig = cm.read_text(encoding="utf-8")

            cm.write_text(orig + "\nadd_test(NAME rogue COMMAND rogue)\n", encoding="utf-8")
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M8"]), 0)

            cm.write_text(orig.replace("/we4062", ""), encoding="utf-8")
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M8"]), 0)

            cm.write_text(orig, encoding="utf-8")
            (root / "tests" / "l0").mkdir(parents=True, exist_ok=True)
            (root / "tests" / "l0" / "l0_common.h").write_text("// legacy\n", encoding="utf-8")
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M8"]), 0)

    def test_verify_ledger_catches_missing_cell_missing_binary_untyped_and_zero_assertions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ledger = root / "ledger"
            ledger.mkdir()
            bins_file = root / "bins.json"
            bins_file.write_text(json.dumps(["test_a", "test_b"]), encoding="utf-8")
            surface_file = root / "surface.json"
            surface_file.write_text(
                json.dumps(
                    {
                        "cells": [
                            {"axis": "M5", "item": "kv_pool", "cell": "conservation"},
                            {"axis": "M5", "item": "kv_pool", "cell": "oom_reject"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            receipt_file = root / "receipt.json"

            # Valid full ledger
            (ledger / "test_a.101.jsonl").write_text(
                json.dumps(
                    {
                        "axis": "M5",
                        "item": "kv_pool",
                        "cell": "conservation",
                        "mode": "positive",
                        "oracle_kind": "state_conservation",
                        "assertions_passed": 3,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (ledger / "test_b.102.jsonl").write_text(
                json.dumps(
                    {
                        "axis": "M5",
                        "item": "kv_pool",
                        "cell": "oom_reject",
                        "mode": "negative",
                        "rejection_kind": "exception",
                        "assertions_passed": 1,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            rc_ok = mod.main(
                [
                    "--verify-ledger",
                    "--strict",
                    "--axes",
                    "M5",
                    "--ledger-dir",
                    str(ledger),
                    "--expected-binaries",
                    str(bins_file),
                    "--surface",
                    str(surface_file),
                    "--receipt-out",
                    str(receipt_file),
                ]
            )
            self.assertEqual(rc_ok, 0)
            ok_r, errs_r = mod.validate_matrix_receipt(receipt_file)
            self.assertTrue(ok_r, errs_r)

            # 1. Missing binary file -> FAIL
            (ledger / "test_b.102.jsonl").unlink()
            self.assertNotEqual(
                mod.main(
                    [
                        "--verify-ledger",
                        "--strict",
                        "--axes",
                        "M5",
                        "--ledger-dir",
                        str(ledger),
                        "--expected-binaries",
                        str(bins_file),
                    ]
                ),
                0,
            )

            # 2. Missing cell (test_b exists but covers wrong cell) -> FAIL
            (ledger / "test_b.102.jsonl").write_text(
                json.dumps(
                    {
                        "axis": "M5",
                        "item": "kv_pool",
                        "cell": "other_cell",
                        "mode": "negative",
                        "rejection_kind": "exception",
                        "assertions_passed": 1,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertNotEqual(
                mod.main(
                    [
                        "--verify-ledger",
                        "--strict",
                        "--axes",
                        "M5",
                        "--ledger-dir",
                        str(ledger),
                        "--expected-binaries",
                        str(bins_file),
                        "--surface",
                        str(surface_file),
                    ]
                ),
                0,
            )

            # 3. 0-assertion ledger entry -> FAIL
            (ledger / "test_b.102.jsonl").write_text(
                json.dumps(
                    {
                        "axis": "M5",
                        "item": "kv_pool",
                        "cell": "oom_reject",
                        "mode": "negative",
                        "rejection_kind": "exception",
                        "assertions_passed": 0,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertNotEqual(
                mod.main(["--verify-ledger", "--strict", "--axes", "M5", "--ledger-dir", str(ledger)]),
                0,
            )

            # 4. Untyped negative entry (missing rejection_kind) -> FAIL
            (ledger / "test_b.102.jsonl").write_text(
                json.dumps(
                    {
                        "axis": "M5",
                        "item": "kv_pool",
                        "cell": "oom_reject",
                        "mode": "negative",
                        "assertions_passed": 2,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertNotEqual(
                mod.main(["--verify-ledger", "--strict", "--axes", "M5", "--ledger-dir", str(ledger)]),
                0,
            )

            # 5. Untyped positive entry (missing oracle_kind) -> FAIL
            (ledger / "test_b.102.jsonl").write_text(
                json.dumps(
                    {
                        "axis": "M5",
                        "item": "kv_pool",
                        "cell": "oom_reject",
                        "mode": "positive",
                        "assertions_passed": 2,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertNotEqual(
                mod.main(["--verify-ledger", "--strict", "--axes", "M5", "--ledger-dir", str(ledger)]),
                0,
            )


if __name__ == "__main__":
    unittest.main()
