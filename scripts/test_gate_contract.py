#!/usr/bin/env python3
"""Unit self-tests for scripts/gate_contract.py and scripts/prove_memory_layout.py."""

from __future__ import annotations

import ast
import io
import json
import os
import re
import shlex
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
        self.assertIn('got = d.get("version"); assert got == sys.argv[1]', wf_text)
        self.assertIn(r".\stage\bin\seppia.exe --version", wf_text)
        self.assertIn("ConvertFrom-Json", wf_text)
        self.assertIn("needs.preflight.outputs.version", wf_text)

    def test_workflow_inline_python_is_py310_compatible(self) -> None:
        def check_py310(snippet: str, label: str) -> None:
            tree = ast.parse(snippet, filename=label, feature_version=(3, 10))
            for node in ast.walk(tree):
                if isinstance(node, ast.JoinedStr):
                    raw = ast.get_source_segment(snippet, node) or ""
                    m_q = re.match(r"^[rRbBuUfF]*('''|\"\"\"|'|\")", raw)
                    quote = m_q.group(1) if m_q else ""
                    for val in node.values:
                        if isinstance(val, ast.FormattedValue):
                            expr = ast.get_source_segment(snippet, val) or ""
                            if "\\" in expr:
                                raise SyntaxError(f"{label}: backslash in f-string expr: {expr}")
                            if quote and quote in expr:
                                raise SyntaxError(f"{label}: outer quote {quote!r} in f-string expr: {expr}")

        for bad in (
            r'f"got {d.get(\"version\")!r}"',
            'f"got {d.get("version")!r}"',
            r"""f"{'\n'.join(xs)}" """,
        ):
            with self.assertRaises(SyntaxError, msg=f"expected rejection for {bad!r}"):
                check_py310(bad.strip(), "regression-sample")

        checked = 0
        for wf in sorted((gc.ROOT / ".github" / "workflows").glob("*.yml")):
            for lineno, line in enumerate(wf.read_text(encoding="utf-8").splitlines(), 1):
                for m in re.finditer(r"\bpython3?(?:\s+-[A-Za-z]+)*\s+-c\s+", line):
                    lex = shlex.shlex(line[m.end() :], posix=True)
                    lex.whitespace_split = True
                    check_py310(next(lex), f"{wf.name}:{lineno}")
                    checked += 1
        self.assertGreaterEqual(checked, 3)

    def test_cuda_compile_warms_release_sccache_matrix(self) -> None:
        rel_text = (gc.ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
        ci_text = (gc.ROOT / ".github" / "workflows" / "cuda-compile.yml").read_text(encoding="utf-8")
        cmake_text = (gc.ROOT / "CMakeLists.txt").read_text(encoding="utf-8")

        self.assertIn('tags:\n      - "v*"', rel_text)
        self.assertIn("branches:\n      - main", rel_text)
        self.assertIn("workflow_dispatch:", rel_text)
        for required_path in (
            '"web/**"',
            '"src/models/inkling2/shortlist.bin"',
            '"third_party/**"',
            '".github/actions/**"',
            '".github/workflows/release.yml"',
        ):
            self.assertIn(required_path, rel_text)

        self.assertRegex(rel_text, r"(?m)^permissions:\n  contents: read\s*$")
        self.assertRegex(
            rel_text,
            r"(?ms)^  release:\n(?:    [^\n]+\n)*?    permissions:\n      contents: write\s*$",
        )
        self.assertEqual(
            rel_text.count("!(github.event_name == 'push' && github.ref == 'refs/heads/main')"),
            4,
            "release.yml must gate Linux/Windows packaging, upload-artifact, and release job off push: main",
        )

        m_archs = re.search(r'-DCMAKE_CUDA_ARCHITECTURES="([^"]+)"', rel_text)
        self.assertIsNotNone(m_archs)
        release_archs = tuple(a.strip() for a in m_archs.group(1).split(";") if a.strip())
        self.assertEqual(release_archs, ("86-real", "89", "120"))

        self.assertIn("-DSEPPIA_STATIC_CRT=ON", rel_text)
        self.assertIn("-DSEPPIA_BUILD_TESTS=ON", rel_text)
        self.assertIn("-DSEPPIA_ENABLE_FAULT_INJECTION=OFF", rel_text)
        self.assertNotRegex(
            cmake_text,
            r"target_compile_definitions\s*\(\s*seppia_core\s+PUBLIC\b[^)]*SEPPIA_ENABLE_FAULT_INJECTION",
        )
        self.assertIn("prefix: cuda-linux-${{ matrix.cuda_tag }}", ci_text)
        self.assertIn("prefix: cuda-win-${{ matrix.cuda_tag }}", ci_text)
        for prefix in ("cuda-linux-cu134", "cuda-linux-cu128", "cuda-win-cu134", "cuda-win-cu128"):
            self.assertIn(f"cache_prefix: {prefix}", rel_text)

        linux_block, win_block = ci_text.split("\n  windows-cuda:\n", 1)
        fault_flag = "-DSEPPIA_ENABLE_FAULT_INJECTION=${{ matrix.run_tests == 'true' && 'ON' || 'OFF' }}"
        self.assertIn(fault_flag, linux_block)
        self.assertIn(fault_flag, win_block)
        self.assertIn("-DSEPPIA_BUILD_TESTS=ON", linux_block)
        self.assertNotIn("-DSEPPIA_BUILD_TESTS=${{", linux_block)

        def parse_matrix_entries(block: str) -> list[dict[str, str]]:
            entries: list[dict[str, str]] = []
            cur: dict[str, str] | None = None
            for line in block.splitlines():
                m_new = re.match(r"^\s+-\s+cuda_tag:\s*\"?([^\"]+)\"?\s*$", line)
                if m_new:
                    cur = {"cuda_tag": m_new.group(1).strip()}
                    entries.append(cur)
                elif cur is not None:
                    m_kv = re.match(r"^\s+([a-z_]+):\s*\"?([^\"]*)\"?\s*$", line)
                    if m_kv:
                        cur[m_kv.group(1)] = m_kv.group(2).strip()
                    elif re.match(r"^\s{4}[a-z_]+:", line):
                        cur = None
            return entries

        linux_entries = parse_matrix_entries(linux_block)
        win_entries = parse_matrix_entries(win_block)

        self.assertEqual(len(linux_entries), 6)
        for tag in ("cu128", "cu134"):
            for arch in ("86-real", "89-real", "120"):
                self.assertTrue(
                    any(
                        e.get("cuda_tag") == tag
                        and e.get("archs") == arch
                        and e.get("spill_flag") == "--strict-hot"
                        for e in linux_entries
                    ),
                    f"linux-cuda missing strict-spill entry for ({tag}, {arch})",
                )

        self.assertEqual(len(win_entries), 4)
        self.assertTrue(
            any(
                e.get("cuda_tag") == "cu128"
                and e.get("archs") == "89-real"
                and e.get("static_crt") == "ON"
                and e.get("run_dispatch_smoke") == "true"
                for e in win_entries
            ),
            "windows-cuda must keep cu128 sm_89 /MT dispatch smoke job",
        )
        for tag in ("cu128", "cu134"):
            self.assertTrue(
                any(
                    e.get("cuda_tag") == tag
                    and e.get("archs") == "120"
                    and e.get("static_crt") == "ON"
                    for e in win_entries
                ),
                f"windows-cuda must keep ({tag}, 120) /MT job",
            )
        self.assertTrue(
            any(
                e.get("cuda_tag") == "cu134"
                and e.get("archs") == "89-real"
                and e.get("static_crt") == "OFF"
                and e.get("run_sdk_check") == "true"
                and e.get("run_tests") == "true"
                for e in win_entries
            ),
            "windows-cuda must preserve cu134 sm_89 /MD SDK verification job",
        )

    def test_valid_release_tiers_shared_and_premerge_accepts_pr_tier(self) -> None:
        import premerge_gate as pg

        self.assertEqual(gc.VALID_RELEASE_TIERS, ("quick", "pr", "release"))
        seen: list[list[str]] = []
        with mock.patch.object(pg, "_run", side_effect=lambda cmd, env=None: seen.append(list(cmd))):
            rc = pg.main(["--step", "release-gpu", "--manifest", "m.json", "--tier", "pr", "--dry-run"])
        self.assertEqual(rc, 0)
        self.assertEqual(len(seen), 1)
        self.assertIn("--tier", seen[0])
        self.assertEqual(seen[0][seen[0].index("--tier") + 1], "pr")

    def test_unslop_signoff_and_local_hygiene(self) -> None:
        import premerge_gate as pg

        self.assertEqual(gc.parse_numstat_z("10\t2\tsrc/a.cpp\x00-\t-\tbin.dat\x005\t1\t\x00old.cpp\x00new.cpp\x00"), [("src/a.cpp", 12), ("bin.dat", 0), ("new.cpp", 6)])
        self.assertFalse(hasattr(gc, "check_pr_scope"))

        sha = "abcdef0123456789abcdef0123456789abcdef01"
        with mock.patch.object(gc, "_git_out", return_value=(0, sha + "\n", "")):
            for entries, expect in (
                ([("src/core/a.cpp", 20)], False),
                ([("docs/a.md", 250)], True),
                ([(f"src/core/f{i}.cpp", 1) for i in range(5)], True),
                ([("include/seppia/x.h", 1)], True),
                ([("CMakeLists.txt", 1)], True),
                ([(".github/workflows/ci.yml", 1)], True),
                ([("src/models/common/x.h", 1)], True),
            ):
                with mock.patch.object(gc, "diff_numstat", return_value=entries):
                    r = gc.check_unslop_trigger("main")
                    self.assertEqual((r["triggered"], r["head_sha"]), (expect, sha))

        for bodies, expect in (
            ([f"BIG_CHIEF_UNSLOP APPROVE\nAudit-SHA: {sha}"], True),
            ([f"BIG_CHIEF_UNSLOP: APPROVE (**Audit-SHA:** `{sha[:8]}`)"], True),
            ([f"BIG_CHIEF_UNSLOP re-audit\nPrevious round had REQUEST CHANGES.\n**Verdict:** **APPROVE**\nAudit-SHA: {sha}"], True),
            (["BIG_CHIEF_UNSLOP APPROVE Audit-SHA: deadbeef"], False),
            ([f"BIG_CHIEF_UNSLOP REQUEST CHANGES (APPROVE >= 9.0) Audit-SHA: {sha}"], False),
            ([f"BIG_CHIEF_UNSLOP: REJECTED (needs >= 9.0 to APPROVE) Audit-SHA: {sha}"], False),
            ([f"Waiting for BIG_CHIEF_UNSLOP to APPROVE. Audit-SHA: {sha}"], False),
            ([f"BIG_CHIEF_UNSLOP\nVerdict: REQUEST CHANGES\nVerdict: APPROVE\nAudit-SHA: {sha}"], False),
            (["BIG_CHIEF_UNSLOP", f"APPROVE Audit-SHA: {sha}"], False),
        ):
            ok, msg = gc.verify_unslop_signoff(bodies, sha)
            self.assertEqual(ok, expect, f"bodies={bodies!r} -> {msg}")
            if not expect:
                self.assertIn("gh pr review --comment", msg)
        self.assertFalse(gc.verify_unslop_signoff([f"BIG_CHIEF_UNSLOP APPROVE\nAudit-SHA: {sha}"], "not-a-sha")[0])

        with mock.patch.object(sys, "stdin", io.StringIO('"unterminated raw quote line\nnull\n')):
            self.assertEqual(gc.main(["--verify-unslop-signoff", "--sha", sha]), 1)
        with mock.patch.object(sys, "stdin", io.StringIO(f'"quoted" BIG_CHIEF_UNSLOP: APPROVE Audit-SHA: {sha[:8]}\n')):
            self.assertEqual(gc.main(["--verify-unslop-signoff", "--sha", sha]), 0)

        gov_text = (gc.ROOT / ".github" / "workflows" / "pr-governance.yml").read_text(encoding="utf-8")
        for needle in (
            "pr-governance:",
            "pull_request_review:",
            "types: [submitted, edited]",
            "github.event.pull_request.state == 'open'",
            "author_association",
            "--check-unslop-trigger",
            "--verify-unslop-signoff",
        ):
            self.assertIn(needle, gov_text)
        self.assertNotIn("--check-pr-scope", gov_text)
        self.assertNotIn("${{", gov_text.split("run: |", 1)[1])
        ci_text = (gc.ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertNotIn("pr-governance", ci_text)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            nvme_build = Path("/mnt/stash4t/fake/build/sm89") if os.name != "nt" else (root / "build")
            with mock.patch.dict(os.environ, {"CI": ""}, clear=False):
                if os.name != "nt":
                    with self.assertRaises(SystemExit):
                        pg.check_local_hygiene(Path("/tmp/seppia-bad-build"), root)
                    pg.check_local_hygiene(Path("/tmp/seppia-bad-build"), root, check_build_dir=False)
                pg.check_local_hygiene(nvme_build, root)
                (root / "trace.nsys-rep").write_bytes(b"x")
                with self.assertRaises(SystemExit):
                    pg.check_local_hygiene(nvme_build, root)
                with self.assertRaises(SystemExit):
                    pg.check_local_hygiene(Path("/tmp/seppia-bad-build"), root, check_build_dir=False)
            with mock.patch.dict(os.environ, {"CI": "1"}, clear=False):
                if os.name != "nt":
                    pg.check_local_hygiene(Path("/tmp/seppia-bad-build"), root)
                pg.check_local_hygiene(nvme_build, root)

    def test_pr_governance_restores_trusted_base_gate_contract(self) -> None:
        gov_text = (gc.ROOT / ".github" / "workflows" / "pr-governance.yml").read_text(encoding="utf-8")
        run_block = gov_text.split("run: |", 1)[1]

        fetch_pos = run_block.find('git cat-file -e "${BASE_SHA}^{commit}"')
        restore_cmd = 'git checkout "${BASE_SHA}" -- scripts/gate_contract.py'
        restore_pos = run_block.find(restore_cmd)
        trigger_pos = run_block.find("scripts/gate_contract.py --check-unslop-trigger")
        verify_pos = run_block.find("scripts/gate_contract.py --verify-unslop-signoff")

        self.assertGreaterEqual(fetch_pos, 0)
        self.assertGreater(restore_pos, fetch_pos)
        self.assertGreater(trigger_pos, restore_pos)
        self.assertGreater(verify_pos, trigger_pos)

        py_invocations = re.findall(r"\bpython3?\s+\S+", run_block)
        self.assertGreaterEqual(len(py_invocations), 3)
        for inv in py_invocations:
            self.assertRegex(inv, r"^python3?\s+-I$", f"pr-governance must run Python isolated (-I): {inv!r}")

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            git_env = {**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}

            def git(*args: str) -> str:
                p = subprocess.run(
                    ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false", *args],
                    cwd=repo,
                    env=git_env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                return p.stdout.strip()

            git("init")
            (repo / "scripts").mkdir()
            (repo / ".github" / "workflows").mkdir(parents=True)
            (repo / "scripts" / "gate_contract.py").write_text(
                (SCRIPTS_DIR / "gate_contract.py").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            (repo / ".github" / "workflows" / "ci.yml").write_text("name: CI\n", encoding="utf-8")
            git("add", ".")
            git("commit", "-m", "base")
            base_sha = git("rev-parse", "HEAD")

            (repo / "scripts" / "gate_contract.py").write_text(
                'import json; print(json.dumps({"triggered": False}))\n',
                encoding="utf-8",
            )
            (repo / "scripts" / "json.py").write_text(
                'raise RuntimeError("untrusted shadow import")\n',
                encoding="utf-8",
            )
            (repo / ".github" / "workflows" / "ci.yml").write_text("name: CI\n# edit\n", encoding="utf-8")
            git("add", ".")
            git("commit", "-m", "untrusted pr head")
            head_sha = git("rev-parse", "HEAD")

            git("checkout", base_sha, "--", "scripts/gate_contract.py")
            proc = subprocess.run(
                [sys.executable, "-I", "scripts/gate_contract.py", "--check-unslop-trigger", "--base", base_sha],
                cwd=repo,
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["triggered"])
            self.assertEqual(payload["head_sha"], head_sha)
            self.assertIn(".github/workflows/ci.yml", payload["reason"])
            self.assertGreater(payload["total_lines"], 10)


if __name__ == "__main__":
    unittest.main()
