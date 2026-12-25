#!/usr/bin/env python3
"""Unit self-tests for scripts/gate_contract.py and scripts/prove_memory_layout.py."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import gate_contract as gc  # noqa: E402
import prove_memory_layout as pml  # noqa: E402


class GateContractTest(unittest.TestCase):
    def test_verify_ctest_zero_skip_log_pass_and_fail_modes(self) -> None:
        ok_log = (
            "    Start 1: core_admission\n"
            "1/2 Test #1: core_admission ...................   Passed    0.05 sec\n"
            "    Start 2: core_parse_math\n"
            "2/2 Test #2: core_parse_math ..................   Passed    0.03 sec\n"
            "100% tests passed, 0 tests failed out of 2\n"
        )
        ok, _ = gc.verify_ctest_zero_skip_log(ok_log, expected=2, repeat=1, label="cpu")
        self.assertTrue(ok)

        skip_log = (
            "1/2 Test #1: core_admission ...................***Skipped   0.01 sec\n"
            "2/2 Test #2: core_parse_math ..................   Passed    0.03 sec\n"
            "100% tests passed, 0 tests failed out of 2\n"
        )
        ok_skip, msg_skip = gc.verify_ctest_zero_skip_log(skip_log, expected=2, repeat=1, label="cpu")
        self.assertFalse(ok_skip)
        self.assertIn("skipped=True", msg_skip)

        not_run_log = (
            "1/2 Test #1: core_admission ...................   Passed    0.01 sec\n"
            "2/2 Test #2: core_parse_math ..................***Not Run   0.00 sec\n"
            "100% tests passed, 0 tests failed out of 2\n"
        )
        self.assertFalse(gc.verify_ctest_zero_skip_log(not_run_log, expected=2, repeat=1, label="cpu")[0])

        short_repeat = ok_log
        self.assertFalse(gc.verify_ctest_zero_skip_log(short_repeat, expected=2, repeat=3, label="mt")[0])

        self.assertFalse(gc.verify_ctest_zero_skip_log(ok_log, expected=0, repeat=1, label="cpu")[0])

    def test_verify_sanitizer_output_requires_zero_error_summary(self) -> None:
        st, summary = gc.verify_sanitizer_output(0, "========= ERROR SUMMARY: 0 errors\n")
        self.assertEqual(st, "PASS")
        self.assertIn("0 errors", summary)

        st_race, _ = gc.verify_sanitizer_output(0, "========= RACECHECK SUMMARY: 0 hazards displayed\n")
        self.assertEqual(st_race, "PASS")

        st_missing, msg_missing = gc.verify_sanitizer_output(0, "test passed\n")
        self.assertEqual(st_missing, "FAIL")
        self.assertIn("missing", msg_missing)

        st_nonzero, _ = gc.verify_sanitizer_output(0, "========= ERROR SUMMARY: 2 errors\n")
        self.assertEqual(st_nonzero, "FAIL")

        st_skip, _ = gc.verify_sanitizer_output(77, "SKIP: no GPU\n", skip_return_code=77)
        self.assertEqual(st_skip, "SKIP")

    def test_evaluate_sanitizer_totals_fail_closed_on_any_skip_or_zero_pass(self) -> None:
        self.assertTrue(gc.evaluate_sanitizer_totals(passed=4, skipped=0, failed=0))
        self.assertFalse(gc.evaluate_sanitizer_totals(passed=4, skipped=1, failed=0))
        self.assertFalse(gc.evaluate_sanitizer_totals(passed=0, skipped=0, failed=0))
        self.assertFalse(gc.evaluate_sanitizer_totals(passed=4, skipped=0, failed=1))

    def test_parse_runtime_families_dynamic(self) -> None:
        fams = gc.parse_runtime_families()
        self.assertGreaterEqual(len(fams), 6)
        self.assertIn("inkling2", fams)
        self.assertIn("qwen4", fams)

        with tempfile.TemporaryDirectory() as td:
            cm = Path(td) / "CMakeLists.txt"
            cm.write_text("# set(SEPPIA_RUNTIME_FAMILIES fake)\nset(SEPPIA_RUNTIME_FAMILIES alpha beta)\n", encoding="utf-8")
            self.assertEqual(gc.parse_runtime_families(cm), ("alpha", "beta"))

            cm_empty = Path(td) / "CMakeLists_empty.txt"
            cm_empty.write_text("set(SEPPIA_RUNTIME_FAMILIES)\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                gc.parse_runtime_families(cm_empty)

    def test_ctest_zero_skip_normalizes_relative_lsan_suppressions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            build_dir = root / "build"
            build_dir.mkdir()
            supp_rel = Path("scripts") / "lsan.supp"
            supp_abs = root / supp_rel
            supp_abs.parent.mkdir(parents=True, exist_ok=True)
            supp_abs.write_text("leak:test\n", encoding="utf-8")

            captured_env: dict[str, str] = {}

            class _FakeProc:
                def __init__(self, lines: list[str]) -> None:
                    self.stdout = iter(lines)

                def wait(self) -> int:
                    return 0

            def fake_run(cmd, **kwargs):
                return subprocess.CompletedProcess(cmd, 0, stdout="Total Tests: 1\n", stderr="")

            def fake_popen(cmd, **kwargs):
                captured_env.update(kwargs.get("env") or {})
                return _FakeProc([
                    "1/1 Test #1: core_parse_math ..................   Passed    0.01 sec\n",
                    "100% tests passed, 0 tests failed out of 1\n",
                ])

            with mock.patch.dict(
                os.environ,
                {"LSAN_OPTIONS": f"detect_leaks=1:suppressions={supp_rel.as_posix()}:print_suppressions=0"},
                clear=False,
            ), mock.patch.object(gc.subprocess, "run", side_effect=fake_run), mock.patch.object(
                gc.subprocess, "Popen", side_effect=fake_popen
            ):
                gc.ctest_zero_skip(build_dir, "cpu", hide_gpu=True, jobs=1, cwd=root)

            self.assertEqual(
                captured_env.get("LSAN_OPTIONS"),
                f"detect_leaks=1:suppressions={supp_abs.resolve()}:print_suppressions=0",
            )
            self.assertEqual(captured_env.get("CUDA_VISIBLE_DEVICES"), "")

    def test_prove_memory_layout_missing_cbmc_fails_closed_in_ci_and_emits_ledger(self) -> None:
        with mock.patch.object(pml.shutil, "which", return_value=None):
            with mock.patch.dict(os.environ, {"CI": "1"}, clear=False):
                self.assertNotEqual(pml.main(["--cbmc", "missing_cbmc_bin"]), 0)
            with mock.patch.dict(os.environ, {"CI": "1"}, clear=False):
                self.assertNotEqual(pml.main(["--cbmc", "missing_cbmc_bin", "--allow-missing-cbmc"]), 0)
            with mock.patch.dict(os.environ, {"CI": ""}, clear=False):
                self.assertEqual(pml.main(["--cbmc", "missing_cbmc_bin", "--allow-missing-cbmc"]), 0)

        with tempfile.TemporaryDirectory() as td:
            ledger_dir = Path(td) / "ledger"
            claims = [f"main.assertion.{i}" for i in range(1, pml.EXPECTED_CLAIMS + 1)]
            checks = ["add.overflow.1"]
            listing = "\n".join(f"Property {p}:" for p in [*claims, *checks]) + "\n"

            def fake_run(cmd, **kwargs):
                if "--show-properties" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout=listing, stderr="")
                props = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "--property"]
                out = "\n".join(f"[{p}] check: SUCCESS" for p in props) + "\nVERIFICATION SUCCESSFUL\n"
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

            with mock.patch.object(pml.shutil, "which", return_value="/usr/bin/cbmc"), mock.patch.object(
                pml.subprocess, "run", side_effect=fake_run
            ):
                rc = pml.main(["--cbmc", "cbmc", "--ledger-dir", str(ledger_dir)])
                self.assertEqual(rc, 0)

            files = list(ledger_dir.glob("*.jsonl"))
            self.assertEqual(len(files), 1)
            entry = json.loads(files[0].read_text(encoding="utf-8").strip())
            self.assertEqual(entry["axis"], "M5")
            self.assertEqual(entry["mode"], "positive")
            self.assertEqual(entry["oracle_kind"], "state_conservation")
            self.assertEqual(entry["assertions_passed"], pml.EXPECTED_CLAIMS)


if __name__ == "__main__":
    unittest.main()
