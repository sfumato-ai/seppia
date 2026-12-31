#!/usr/bin/env python3
"""Unit self-tests for scripts/check_cuda_sanitizers.py."""

from __future__ import annotations

import io
import json
import os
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
    def test_parse_ctest_json_tiers_and_filter(self) -> None:
        payload = {
            "tests": [
                {
                    "name": "nn_layers",
                    "command": ["/tmp/build/test_nn_layers"],
                    "properties": [
                        {"name": "LABELS", "value": ["l0", "sanitizer_kernel"]},
                        {"name": "SKIP_RETURN_CODE", "value": 77},
                        {"name": "WORKING_DIRECTORY", "value": "/tmp/build"},
                    ],
                },
                {
                    "name": "vmm_ram_park",
                    "command": ["/tmp/build/test_vmm_ram_park"],
                    "properties": [{"name": "LABELS", "value": ["l0", "sanitizer_lifecycle"]}],
                },
                {
                    "name": "unbuilt_target",
                    "properties": [{"name": "LABELS", "value": ["l0"]}],
                },
            ]
        }
        tests = mod.parse_ctest_json(payload)
        self.assertEqual(len(tests), 3)
        self.assertEqual(tests[0].tier, "kernel")
        self.assertEqual(tests[0].skip_return_code, 77)
        self.assertEqual(tests[1].tier, "lifecycle")
        self.assertEqual(tests[2].tier, "kernel")
        self.assertEqual(tests[2].command, ())

        filtered = mod.filter_tests(tests, "vmm_ram_park")
        self.assertEqual([t.name for t in filtered], ["vmm_ram_park"])

    def test_tiered_tools_no_fast_truncation_and_zero_skip_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_kern = _make_exec(root / "test_kern_one", "#!/bin/sh\nexit 0\n")
            bin_life = _make_exec(root / "test_life_one", "#!/bin/sh\nexit 0\n")
            bin_skip = _make_exec(root / "test_skip_one", "#!/bin/sh\nexit 77\n")
            bin_fail = _make_exec(root / "test_fail_one", "#!/bin/sh\nexit 1\n")

            seen_cmds: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                if cmd[0] == "ctest":
                    payload = {
                        "tests": [
                            {
                                "name": "kern_one",
                                "command": [str(bin_kern)],
                                "properties": [
                                    {"name": "LABELS", "value": ["l0", "sanitizer_kernel"]},
                                    {"name": "SKIP_RETURN_CODE", "value": 77},
                                ],
                            },
                            {
                                "name": "life_one",
                                "command": [str(bin_life)],
                                "properties": [
                                    {"name": "LABELS", "value": ["l0", "sanitizer_lifecycle"]},
                                    {"name": "SKIP_RETURN_CODE", "value": 77},
                                ],
                            },
                            {
                                "name": "skip_one",
                                "command": [str(bin_skip)],
                                "properties": [
                                    {"name": "LABELS", "value": ["l0", "sanitizer_kernel"]},
                                    {"name": "SKIP_RETURN_CODE", "value": 77},
                                ],
                            },
                            {
                                "name": "fail_one",
                                "command": [str(bin_fail)],
                                "properties": [{"name": "LABELS", "value": ["l0", "sanitizer_kernel"]}],
                            },
                            {
                                "name": "unbuilt_one",
                                "properties": [{"name": "LABELS", "value": ["l0"]}],
                            },
                        ]
                    }
                    return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

                seen_cmds.append(list(cmd))
                target = cmd[-1]
                if target in (str(bin_kern), str(bin_life)):
                    return subprocess.CompletedProcess(cmd, 0, stdout="========= ERROR SUMMARY: 0 errors\n", stderr="")
                if target == str(bin_skip):
                    return subprocess.CompletedProcess(cmd, 77, stdout="SKIP no sm_120\n", stderr="")
                return subprocess.CompletedProcess(cmd, 1, stdout="========= ERROR SUMMARY: 1 error\n", stderr="")

            with mock.patch.object(mod, "find_sanitizer", return_value="/fake/compute-sanitizer"), mock.patch.object(
                mod.subprocess, "run", side_effect=fake_run
            ):
                seen_cmds.clear()
                rc = mod.main(["--build", str(root), "--filter", "(kern_one|life_one)"])
                self.assertEqual(rc, 0)
                # kernel gets 5 passes (memcheck, synccheck, racecheck, initcheck:global, initcheck:shared),
                # lifecycle gets 3 passes (memcheck, initcheck:global, initcheck:shared).
                self.assertEqual(len(seen_cmds), 8)
                for c in seen_cmds:
                    self.assertNotIn("--fast", c)
                    self.assertIn("--target-processes", c)
                    self.assertEqual(c[c.index("--target-processes") + 1], "all")
                    if "memcheck" in c:
                        self.assertIn("--leak-check", c)
                        self.assertEqual(c[c.index("--leak-check") + 1], "no")
                    if "initcheck" in c:
                        self.assertIn("--initcheck-address-space", c)
                        space = c[c.index("--initcheck-address-space") + 1]
                        self.assertIn(space, ("global", "shared"))
                        self.assertIn("--print-limit", c)
                        self.assertEqual(c[c.index("--print-limit") + 1], mod.INITCHECK_PRINT_LIMIT)
                        if space == "shared":
                            self.assertIn("--kernel-name-exclude", c)
                            self.assertEqual(
                                c[c.index("--kernel-name-exclude") + 1],
                                mod.INITCHECK_SHARED_EXCLUDES,
                            )
                            self.assertNotIn("--suppressions", c)
                        else:
                            self.assertNotIn("--kernel-name-exclude", c)
                            self.assertIn("--suppressions", c)
                            self.assertEqual(
                                c[c.index("--suppressions") + 1], str(mod.INITCHECK_SUPPRESSIONS)
                            )
                    else:
                        self.assertNotIn("--suppressions", c)
                        self.assertNotIn("--kernel-name-exclude", c)

                # Any skip even alongside a pass MUST fail closed (rc=1).
                rc_partial_skip = mod.main(["--build", str(root), "--filter", "(kern_one|skip_one)", "--tools", "memcheck"])
                self.assertEqual(rc_partial_skip, 1)

                # --full runs all 4 tools (5 passes) on lifecycle too, with --leak-check full
                seen_cmds.clear()
                rc_full = mod.main(["--build", str(root), "--full", "--filter", "^life_one$"])
                self.assertEqual(rc_full, 0)
                self.assertEqual(len(seen_cmds), 5)
                mem_cmd = [c for c in seen_cmds if "memcheck" in c][0]
                self.assertEqual(mem_cmd[mem_cmd.index("--leak-check") + 1], "full")

                rc_fail = mod.main(["--build", str(root), "--filter", "^fail_one$", "--tools", "memcheck"])
                self.assertEqual(rc_fail, 1)

                rc_missing = mod.main(["--build", str(root), "--filter", "(kern_one|unbuilt_one)", "--tools", "memcheck"])
                self.assertEqual(rc_missing, 1)
                rc_allow = mod.main(
                    ["--build", str(root), "--filter", "(kern_one|unbuilt_one)", "--tools", "memcheck", "--allow-missing"]
                )
                self.assertEqual(rc_allow, 0)

                rc_empty = mod.main(["--build", str(root), "--filter", "does_not_exist"])
                self.assertEqual(rc_empty, 2)

                rc_all_skip = mod.main(["--build", str(root), "--filter", "^skip_one$", "--tools", "memcheck"])
                self.assertEqual(rc_all_skip, 1)

    def test_always_target_processes_all_and_missing_summary_fails_closed(self) -> None:
        direct = mod.DiscoveredTest(
            name="kernels_gdn",
            command=("/build/test_kernels_gdn",),
            tier="kernel",
        )
        cmd_direct = mod.build_sanitizer_cmd("/fake/compute-sanitizer", direct, "memcheck", False)
        self.assertIn("--target-processes", cmd_direct)
        self.assertEqual(cmd_direct[cmd_direct.index("--target-processes") + 1], "all")
        self.assertNotIn("--suppressions", cmd_direct)

        cmd_init_g = mod.build_sanitizer_cmd(
            "/fake/compute-sanitizer", direct, "initcheck", False, initcheck_space="global"
        )
        self.assertTrue(mod.INITCHECK_SUPPRESSIONS.is_file())
        self.assertEqual(cmd_init_g[cmd_init_g.index("--initcheck-address-space") + 1], "global")
        self.assertEqual(cmd_init_g[cmd_init_g.index("--print-limit") + 1], mod.INITCHECK_PRINT_LIMIT)
        self.assertIn("--suppressions", cmd_init_g)
        self.assertEqual(
            cmd_init_g[cmd_init_g.index("--suppressions") + 1], str(mod.INITCHECK_SUPPRESSIONS)
        )
        self.assertNotIn("--kernel-name-exclude", cmd_init_g)

        cmd_init_s = mod.build_sanitizer_cmd(
            "/fake/compute-sanitizer", direct, "initcheck", False, initcheck_space="shared"
        )
        self.assertEqual(cmd_init_s[cmd_init_s.index("--initcheck-address-space") + 1], "shared")
        self.assertEqual(cmd_init_s[cmd_init_s.index("--print-limit") + 1], mod.INITCHECK_PRINT_LIMIT)
        self.assertIn("--kernel-name-exclude", cmd_init_s)
        self.assertEqual(
            cmd_init_s[cmd_init_s.index("--kernel-name-exclude") + 1],
            mod.INITCHECK_SHARED_EXCLUDES,
        )
        self.assertNotIn("--suppressions", cmd_init_s)

        supp_xml = mod.INITCHECK_SUPPRESSIONS.read_text(encoding="utf-8")
        self.assertIn("InitcheckApiError", supp_xml)
        self.assertIn("cuGraphLaunch", supp_xml)
        self.assertNotIn("seppia", supp_xml.lower())

        with mock.patch.object(
            mod.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["cmd"], 0, stdout="plain test output\n", stderr=""),
        ):
            res = mod.run_one("/fake/compute-sanitizer", direct, "memcheck", False, 30)
        self.assertEqual(res.status, "FAIL")
        self.assertIn("missing", res.summary)

        with mock.patch.object(
            mod.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["cmd"], 0, stdout="========= ERROR SUMMARY: 2 errors\n", stderr=""),
        ):
            res2 = mod.run_one("/fake/compute-sanitizer", direct, "memcheck", False, 30)
        self.assertEqual(res2.status, "FAIL")

    def test_scoped_sanitizer_fast_env_and_scrubbing(self) -> None:
        direct = mod.DiscoveredTest(
            name="kernels_attn_seal",
            command=("/build/test_kernels_attn_seal",),
            tier="kernel",
        )
        for full in (False, True):
            for tool in ("memcheck", "synccheck", "racecheck", "initcheck"):
                captured_env: dict[str, str] = {}

                def fake_run(cmd, **kwargs):
                    captured_env.clear()
                    captured_env.update(kwargs.get("env") or {})
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout="========= ERROR SUMMARY: 0 errors\n", stderr=""
                    )

                with mock.patch.dict(
                    os.environ, {"SEPPIA_SANITIZER_FAST": "1"}, clear=False
                ), mock.patch.object(mod.subprocess, "run", side_effect=fake_run):
                    res = mod.run_one("/fake/compute-sanitizer", direct, tool, full, 30)

                expect_fast = (not full) and (tool in ("racecheck", "initcheck"))
                self.assertEqual(res.sanitizer_fast_env, expect_fast, f"tool={tool}, full={full}")
                if expect_fast:
                    self.assertEqual(captured_env.get("SEPPIA_SANITIZER_FAST"), "1")
                else:
                    self.assertNotIn("SEPPIA_SANITIZER_FAST", captured_env)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_kern = _make_exec(root / "test_kernels_attn_seal", "#!/bin/sh\nexit 0\n")
            json_out = root / "san.json"

            def fake_main_run(cmd, **kwargs):
                if cmd[0] == "ctest":
                    payload = {
                        "tests": [
                            {
                                "name": "kernels_attn_seal",
                                "command": [str(bin_kern)],
                                "properties": [{"name": "LABELS", "value": ["l0", "sanitizer_kernel"]}],
                            }
                        ]
                    }
                    return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="========= ERROR SUMMARY: 0 errors\n", stderr=""
                )

            buf = io.StringIO()
            with mock.patch.dict(
                os.environ, {"SEPPIA_SANITIZER_FAST": "1"}, clear=False
            ), mock.patch.object(mod, "find_sanitizer", return_value="/fake/compute-sanitizer"), mock.patch.object(
                mod.subprocess, "run", side_effect=fake_main_run
            ), mock.patch.object(sys, "stdout", buf):
                rc = mod.main(["--build", str(root), "--json", str(json_out)])
            self.assertEqual(rc, 0)
            stdout_text = buf.getvalue()
            self.assertIn("[fast-env]", stdout_text)
            doc = json.loads(json_out.read_text(encoding="utf-8"))
            by_tool = {r["tool"]: r["sanitizer_fast_env"] for r in doc["results"]}
            self.assertEqual(
                by_tool,
                {
                    "memcheck": False,
                    "synccheck": False,
                    "racecheck": True,
                    "initcheck:global": True,
                    "initcheck:shared": True,
                },
            )


if __name__ == "__main__":
    unittest.main()
