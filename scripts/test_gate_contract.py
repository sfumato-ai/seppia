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

    def test_verify_project_version_comments_tags_and_mismatches(self) -> None:
        repo_ver = gc.verify_project_version(gc.ROOT)
        self.assertRegex(repo_ver, r"^\d+\.\d+\.\d+$")
        self.assertEqual(gc.verify_project_version(gc.ROOT, expected_tag=f"v{repo_ver}"), repo_ver)
        self.assertEqual(
            gc.verify_project_version(gc.ROOT, expected_tag=f"refs/tags/v{repo_ver}"),
            repo_ver,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "include" / "seppia").mkdir(parents=True)
            (root / "CMakeLists.txt").write_text(
                "# project(seppia VERSION 9.9.9 LANGUAGES C CXX)\n"
                "cmake_minimum_required(VERSION 3.28)\n"
                "project(seppia # inline comment\n"
                "  VERSION 0.9.0 LANGUAGES C CXX)\n",
                encoding="utf-8",
            )
            (root / "include" / "seppia" / "version.h").write_text(
                "#pragma once\n"
                '// inline constexpr std::string_view k_version = "8.8.8";\n'
                '/* inline constexpr std::string_view k_version = "7.7.7"; */\n'
                'inline constexpr const char* k_url = "https://example.com//not-a-comment/*nope*/";\n'
                'inline constexpr std::string_view k_version = "0.9.0";\n',
                encoding="utf-8",
            )
            self.assertEqual(gc.verify_project_version(root), "0.9.0")
            self.assertEqual(gc.verify_project_version(root, expected_tag="v0.9.0"), "0.9.0")
            self.assertEqual(gc.verify_project_version(root, expected_tag="refs/tags/v0.9.0"), "0.9.0")

            for bad_tag in (
                "v0.9.0-rc1",
                "0.9.0",
                "v0.9",
                "v0.9.0.1",
                " v0.9.0",
                "v0.9.0 ",
                "v0.9.0\n",
                "v0.9.1",
                "refs/tags/0.9.0",
                "refs/tags/v0.9.0-rc1",
            ):
                with self.assertRaises(ValueError, msg=f"expected rejection for tag {bad_tag!r}"):
                    gc.verify_project_version(root, expected_tag=bad_tag)

            (root / "include" / "seppia" / "version.h").write_text(
                'inline constexpr std::string_view k_version = "0.8.9";\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                gc.verify_project_version(root)

            (root / "include" / "seppia" / "version.h").unlink()
            with self.assertRaises(ValueError):
                gc.verify_project_version(root)

        cli_ok = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "gate_contract.py"), "--check-version"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(cli_ok.returncode, 0, cli_ok.stderr)
        self.assertEqual(cli_ok.stdout.strip(), repo_ver)

        cli_tag_ok = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "gate_contract.py"),
                "--check-version",
                "--tag",
                f"refs/tags/v{repo_ver}",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(cli_tag_ok.returncode, 0, cli_tag_ok.stderr)
        self.assertEqual(cli_tag_ok.stdout.strip(), repo_ver)

        for bad_tag in ("v0.0.0", f"v{repo_ver}-rc1", repo_ver):
            cli_bad = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "gate_contract.py"), "--check-version", "--tag", bad_tag],
                capture_output=True,
                text=True,
            )
            self.assertEqual(cli_bad.returncode, 1)

    def test_ctest_zero_skip_scrubs_sanitizer_fast_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            build_dir = root / "build"
            build_dir.mkdir()
            captured_envs: list[dict[str, str]] = []

            class _FakeProc:
                def __init__(self, lines: list[str]) -> None:
                    self.stdout = iter(lines)

                def wait(self) -> int:
                    return 0

            def fake_run(cmd, **kwargs):
                return subprocess.CompletedProcess(cmd, 0, stdout="Total Tests: 1\n", stderr="")

            def fake_popen(cmd, **kwargs):
                captured_envs.append(dict(kwargs.get("env") or {}))
                return _FakeProc([
                    "1/1 Test #1: core_parse_math ..................   Passed    0.01 sec\n",
                    "100% tests passed, 0 tests failed out of 1\n",
                ])

            with mock.patch.dict(os.environ, {"SEPPIA_SANITIZER_FAST": "1"}, clear=False), mock.patch.object(
                gc.subprocess, "run", side_effect=fake_run
            ), mock.patch.object(gc.subprocess, "Popen", side_effect=fake_popen):
                gc.ctest_zero_skip(build_dir, "l0", jobs=1, cwd=root)
                gc.ctest_zero_skip(
                    build_dir, "l0", jobs=1, env_extra={"SEPPIA_SANITIZER_FAST": "1"}, cwd=root
                )

            self.assertEqual(len(captured_envs), 2)
            self.assertNotIn("SEPPIA_SANITIZER_FAST", captured_envs[0])
            self.assertEqual(captured_envs[1].get("SEPPIA_SANITIZER_FAST"), "1")

    def test_premerge_and_release_workflow_wire_version_parity(self) -> None:
        import premerge_gate as pg

        with mock.patch.object(
            pg.gate_contract, "verify_project_version", side_effect=ValueError("forced drift")
        ):
            with self.assertRaises(SystemExit) as ctx:
                pg.step_lint()
            self.assertEqual(ctx.exception.code, 1)

        with mock.patch.object(
            pg.gate_contract, "verify_project_version", return_value="0.9.0"
        ) as mock_ver, mock.patch.object(pg, "_detect_dead_wiring_base", return_value=None), mock.patch.object(
            pg, "_run"
        ), mock.patch.object(pg, "_run_parallel"):
            pg.step_lint()
            mock_ver.assert_called_once_with(pg.ROOT)

        wf_text = (gc.ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
        self.assertRegex(wf_text, r"(?m)^  preflight:\s*$")
        self.assertRegex(wf_text, r"(?m)^  build:\s*\n(?:    [^\n]+\n)*?    needs:\s*preflight\b")
        self.assertIn("scripts/gate_contract.py --check-version --tag", wf_text)
        self.assertIn("./stage/bin/seppia --version", wf_text)
        self.assertIn('d["version"] == sys.argv[1]', wf_text)
        self.assertIn(r".\stage\bin\seppia.exe --version", wf_text)
        self.assertIn("ConvertFrom-Json", wf_text)
        self.assertIn("needs.preflight.outputs.version", wf_text)


if __name__ == "__main__":
    unittest.main()
