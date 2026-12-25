#!/usr/bin/env python3
"""Unit self-tests for scripts/check_cuda_sanitizers.py."""

from __future__ import annotations

import json
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_cuda_sanitizers as mod  # noqa: E402


def _make_exec(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class CheckCudaSanitizersTest(unittest.TestCase):
    def test_parse_ctest_json_and_filter(self) -> None:
        payload = {
            "tests": [
                {
                    "name": "nn_primitives",
                    "command": ["/tmp/build/test_nn_primitives"],
                    "properties": [
                        {"name": "LABELS", "value": ["l0", "sanitizer_fast"]},
                        {"name": "SKIP_RETURN_CODE", "value": 77},
                        {"name": "WORKING_DIRECTORY", "value": "/tmp/build"},
                    ],
                },
                {
                    "name": "kernels_gdn",
                    "command": ["/tmp/build/test_kernels_gdn"],
                    "properties": [{"name": "LABELS", "value": ["l0"]}],
                },
                {
                    "name": "unbuilt_target",
                    "properties": [{"name": "LABELS", "value": ["l0"]}],
                },
            ]
        }
        tests = mod.parse_ctest_json(payload)
        self.assertEqual(len(tests), 3)
        self.assertTrue(tests[0].supports_fast)
        self.assertEqual(tests[0].skip_return_code, 77)
        self.assertFalse(tests[1].supports_fast)
        self.assertEqual(tests[2].command, ())

        filtered = mod.filter_tests(tests, "kernels_gdn")
        self.assertEqual([t.name for t in filtered], ["kernels_gdn"])

    def test_fast_flag_skip77_filter_full_and_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_fast = _make_exec(root / "test_fast_one", "#!/bin/sh\nexit 0\n")
            bin_skip = _make_exec(root / "test_skip_one", "#!/bin/sh\nexit 77\n")
            bin_fail = _make_exec(root / "test_fail_one", "#!/bin/sh\nexit 1\n")

            seen_cmds: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                if cmd[0] == "ctest":
                    payload = {
                        "tests": [
                            {
                                "name": "fast_one",
                                "command": [str(bin_fast)],
                                "properties": [
                                    {"name": "LABELS", "value": ["l0", "sanitizer_fast"]},
                                    {"name": "SKIP_RETURN_CODE", "value": 77},
                                ],
                            },
                            {
                                "name": "skip_one",
                                "command": [str(bin_skip)],
                                "properties": [
                                    {"name": "LABELS", "value": ["l0"]},
                                    {"name": "SKIP_RETURN_CODE", "value": 77},
                                ],
                            },
                            {
                                "name": "fail_one",
                                "command": [str(bin_fail)],
                                "properties": [{"name": "LABELS", "value": ["l0"]}],
                            },
                            {
                                "name": "unbuilt_one",
                                "properties": [{"name": "LABELS", "value": ["l0"]}],
                            },
                        ]
                    }
                    return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

                seen_cmds.append(list(cmd))
                target = cmd[-2] if cmd[-1] == "--fast" else cmd[-1]
                if target == str(bin_fast):
                    return subprocess.CompletedProcess(cmd, 0, stdout="========= ERROR SUMMARY: 0 errors\n", stderr="")
                if target == str(bin_skip):
                    return subprocess.CompletedProcess(cmd, 77, stdout="SKIP no sm_120\n", stderr="")
                return subprocess.CompletedProcess(cmd, 1, stdout="========= ERROR SUMMARY: 1 error\n", stderr="")

            with mock.patch.object(mod, "find_sanitizer", return_value="/fake/compute-sanitizer"), mock.patch.object(
                mod.subprocess, "run", side_effect=fake_run
            ):
                seen_cmds.clear()
                rc = mod.main(["--build", str(root), "--filter", "(fast_one|skip_one)"])
                self.assertEqual(rc, 0)
                self.assertEqual(len(seen_cmds), 6)
                for c in seen_cmds:
                    if str(bin_fast) in c:
                        self.assertEqual(c[-1], "--fast")
                    if str(bin_skip) in c:
                        self.assertNotIn("--fast", c)
                    if "memcheck" in c:
                        self.assertIn("--leak-check", c)
                        self.assertEqual(c[c.index("--leak-check") + 1], "no")

                seen_cmds.clear()
                rc_pos = mod.main([str(root), "--filter", "^fast_one$", "--tools", "racecheck"])
                self.assertEqual(rc_pos, 0)
                self.assertEqual(len(seen_cmds), 1)
                self.assertEqual(seen_cmds[0][-1], "--fast")

                seen_cmds.clear()
                rc_full = mod.main(["--build", str(root), "--full", "--filter", "^fast_one$"])
                self.assertEqual(rc_full, 0)
                self.assertEqual(len(seen_cmds), 4)
                for c in seen_cmds:
                    self.assertNotIn("--fast", c)
                mem_cmd = [c for c in seen_cmds if "memcheck" in c][0]
                self.assertEqual(mem_cmd[mem_cmd.index("--leak-check") + 1], "full")
                init_cmd = [c for c in seen_cmds if "initcheck" in c][0]
                self.assertIn("--initcheck-address-space", init_cmd)
                self.assertEqual(init_cmd[init_cmd.index("--initcheck-address-space") + 1], "all")

                rc_fail = mod.main(["--build", str(root), "--filter", "^fail_one$", "--tools", "memcheck"])
                self.assertEqual(rc_fail, 1)

                rc_missing = mod.main(["--build", str(root), "--filter", "(fast_one|unbuilt_one)", "--tools", "memcheck"])
                self.assertEqual(rc_missing, 1)
                rc_allow = mod.main(
                    ["--build", str(root), "--filter", "(fast_one|unbuilt_one)", "--tools", "memcheck", "--allow-missing"]
                )
                self.assertEqual(rc_allow, 0)

                rc_empty = mod.main(["--build", str(root), "--filter", "does_not_exist"])
                self.assertEqual(rc_empty, 2)

                # All-skipped (passed=0, skipped>0) must fail closed (rc=1).
                rc_all_skip = mod.main(["--build", str(root), "--filter", "^skip_one$", "--tools", "memcheck"])
                self.assertEqual(rc_all_skip, 1)

    def test_wrapper_target_processes_all_and_missing_summary_fails_closed(self) -> None:
        wrapper = mod.DiscoveredTest(
            name="allocation_parity",
            command=("/usr/bin/python3", "scripts/check_allocation_trace.py", "/build/test_allocation_trace"),
            supports_fast=False,
        )
        cmd = mod.build_sanitizer_cmd("/fake/compute-sanitizer", wrapper, "memcheck", True, False)
        self.assertIn("--target-processes", cmd)
        self.assertEqual(cmd[cmd.index("--target-processes") + 1], "all")

        direct = mod.DiscoveredTest(
            name="kernels_gdn",
            command=("/build/test_kernels_gdn",),
            supports_fast=True,
        )
        cmd_direct = mod.build_sanitizer_cmd("/fake/compute-sanitizer", direct, "memcheck", True, False)
        self.assertNotIn("--target-processes", cmd_direct)

        # Exit 0 without a verified 0-error compute-sanitizer summary must FAIL closed.
        with mock.patch.object(
            mod.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["cmd"], 0, stdout="plain test output\n", stderr=""),
        ):
            res = mod.run_one("/fake/compute-sanitizer", direct, "memcheck", True, False, 30)
        self.assertEqual(res.status, "FAIL")
        self.assertIn("missing", res.summary)

        # Exit 0 with non-zero error summary must FAIL closed.
        with mock.patch.object(
            mod.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["cmd"], 0, stdout="========= ERROR SUMMARY: 2 errors\n", stderr=""),
        ):
            res2 = mod.run_one("/fake/compute-sanitizer", direct, "memcheck", True, False, 30)
        self.assertEqual(res2.status, "FAIL")

    def test_wrapper_commands_enable_target_processes_all(self) -> None:
        direct = mod.DiscoveredTest(
            name="kernels_gdn",
            command=("/tmp/build/test_kernels_gdn",),
            supports_fast=False,
        )
        py_wrapper = mod.DiscoveredTest(
            name="allocation_parity",
            command=("python3", "scripts/check_allocation_trace.py", "/tmp/build/test_allocation_trace"),
            supports_fast=False,
        )
        sh_wrapper = mod.DiscoveredTest(
            name="shell_wrap",
            command=("/usr/bin/env", "bash", "run.sh"),
            supports_fast=False,
        )
        direct_cmd = mod.build_sanitizer_cmd("/fake/cs", direct, "memcheck", True, False)
        self.assertNotIn("--target-processes", direct_cmd)

        py_cmd = mod.build_sanitizer_cmd("/fake/cs", py_wrapper, "memcheck", True, False)
        self.assertIn("--target-processes", py_cmd)
        self.assertEqual(py_cmd[py_cmd.index("--target-processes") + 1], "all")

        sh_cmd = mod.build_sanitizer_cmd("/fake/cs", sh_wrapper, "racecheck", True, False)
        self.assertIn("--target-processes", sh_cmd)
        self.assertEqual(sh_cmd[sh_cmd.index("--target-processes") + 1], "all")


if __name__ == "__main__":
    unittest.main()
