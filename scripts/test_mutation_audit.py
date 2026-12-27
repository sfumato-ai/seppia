#!/usr/bin/env python3
"""Unit self-tests for scripts/mutation_audit.py."""

from __future__ import annotations

import datetime as dt_mod
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import mutation_audit as mod  # noqa: E402


class MutationAuditTest(unittest.TestCase):
    def test_lint_mode_passes_fast_on_real_gates(self) -> None:
        ok, errs, dt = mod.run_lint_sabotage()
        self.assertTrue(ok, errs)
        self.assertEqual(errs, [])
        self.assertLess(dt, 2.0, f"PR lint sabotage exceeded 2s budget: {dt:.2f}s")
        self.assertEqual(mod.main(["--lint"]), 0)

    def test_lint_mode_fails_if_any_gate_stays_green(self) -> None:
        with mock.patch.object(mod.gate_contract, "evaluate_sanitizer_totals", return_value=True):
            self.assertNotEqual(mod.main(["--lint"]), 0)

        with mock.patch.object(mod.release_gate_gpu, "evaluate_case_floors", return_value=[]):
            self.assertNotEqual(mod.main(["--lint"]), 0)

        with mock.patch.object(mod.check_serve_identity, "_check_batch_equal", return_value=(True, None)):
            self.assertNotEqual(mod.main(["--lint"]), 0)

        with mock.patch.object(mod.check_cuda_sanitizers, "main", return_value=0):
            self.assertNotEqual(mod.main(["--lint"]), 0)

        with mock.patch.object(mod.check_spills, "main", return_value=0):
            self.assertNotEqual(mod.main(["--lint"]), 0)

        with mock.patch.object(mod.check_test_matrix, "main", return_value=0):
            self.assertNotEqual(mod.main(["--lint"]), 0)

    def test_lexer_exclusions_ignore_comments_strings_templates_and_logging(self) -> None:
        src = (
            '// if (a < b) return;\n'
            '/* if (c <= d) throw std::runtime_error("x"); */\n'
            'const char* s = "if (x < y) return;";\n'
            'const char* r = R"sep(if (p >= q) return;)sep";\n'
            'static_assert(sizeof(int) <= 8);\n'
            'template <int N>\n'
            'void f(std::vector<int>& v) {\n'
            '    auto x = static_cast<size_t>(v.size());\n'
            '    spdlog::info("a < b {}", x < 1);\n'
            '    perf::Range rng("if (a < b)");\n'
            '    if (x < v.capacity()) return;\n'
            '}\n'
        )
        sites = mod.scan_mutants("src/engine/demo.cpp", src)
        self.assertTrue(sites)
        for s in sites:
            self.assertEqual(s.line, 11, f"unexpected mutant outside real code line: {s}")
        self.assertTrue(any(s.op_id == "REL_LT_LE" for s in sites))

    def test_operator_families_cpp_and_cuda(self) -> None:
        cpp_src = (
            "void step(Req* req, int n, int cap) {\n"
            "    cuda::DeviceGuard dg(0);\n"
            "    if (!req->cache_parkable) return;\n"
            "    if (n >= cap) throw std::runtime_error(\"cap\");\n"
            "    fence_park_reads(stream);\n"
            "    int a = std::min(n, cap);\n"
            "    int b = math::ceil_div(n, 16);\n"
            "    int c = math::align_up(n, 256);\n"
            "    int d = page_tokens - 1;\n"
            "    auto x = flag.load(std::memory_order_acquire);\n"
            "}\n"
        )
        cpp_sites = mod.scan_mutants("src/engine/live.cpp", cpp_src)
        cpp_ops = {s.op_id for s in cpp_sites}
        for exp in (
            "GUARD_DEL_RAII_DEV",
            "GUARD_DEL_EARLY_RET",
            "GUARD_INVERT_PARKABLE",
            "REL_GE_GT",
            "GUARD_DEL_THROW",
            "GUARD_DEL_FENCE_CALL",
            "IDX_MIN_MAX_SWAP",
            "IDX_BOUND_ZERO_ONE",
            "IDX_ALIGN_DROP",
            "IDX_OFF_BY_ONE",
            "SYNC_RELAX_MEM_ORDER",
        ):
            self.assertIn(exp, cpp_ops, f"missing operator {exp} in {cpp_ops}")

        proto_src = (
            '/* "stop" inside multiline\n'
            '   comment "length" */\n'
            'const char* fr(bool t) { return t ? "tool_calls" : "stop"; }\n'
        )
        proto_sites = mod.scan_mutants("src/serve/openai.cpp", proto_src)
        self.assertTrue(all(s.line == 3 for s in proto_sites), f"mutated comment literal: {proto_sites}")
        self.assertIn("PROTO_SWAP_FINISH", {s.op_id for s in proto_sites})

        cu_src = (
            "__global__ void krn(int n, int cap) {\n"
            "    pdl_wait();\n"
            "    __syncthreads();\n"
            "    __threadfence_system();\n"
            "    if (n < cap) {\n"
            "        int idx = k_slots - 1;\n"
            "    }\n"
            "}\n"
            "void launch(int n, int cap) {\n"
            "    krn<<<1, 32>>>(n, cap);\n"
            "}\n"
        )
        cu_sites = mod.scan_mutants("src/kernels/attn/demo.cu", cu_src)
        cu_ops = {s.op_id for s in cu_sites}
        for exp in ("SYNC_DROP_PDL_WAIT", "SYNC_DROP_SYNCTHREADS", "SYNC_DROP_THREADFENCE", "REL_LT_LE", "IDX_OFF_BY_ONE"):
            self.assertIn(exp, cu_ops)

    def test_schemata_partitioning_and_cpp_cuda_codegen(self) -> None:
        cpp_src = "bool f(int a, int b) {\n    if (a < b && b <= 10) return true;\n    return false;\n}\n"
        sites = mod.scan_mutants("src/engine/demo.cpp", cpp_src)
        batches, singles = mod.partition_schemata_batches(sites)
        self.assertGreaterEqual(len(batches), 2)  # overlapping condition mutations split into disjoint batches
        self.assertEqual(singles, [])
        gen_cpp = mod.generate_schemata_source(cpp_src, batches[0], is_cuda=False)
        self.assertIn("SEPPIA_MUTANT_SCHEMATA_H", gen_cpp)
        self.assertIn('std::getenv("SEPPIA_MUTANT_ID")', gen_cpp)
        self.assertIn("SEPPIA_MUT(", gen_cpp)

        cu_src = (
            "__global__ void k(int n, int m) {\n"
            "    if (n < m) return;\n"
            "}\n"
            "void run(int n, int m) {\n"
            "    k<<<1, 32>>>(n, m);\n"
            "}\n"
        )
        cu_sites = mod.scan_mutants("src/kernels/attn/k.cu", cu_src)
        cu_batches, _ = mod.partition_schemata_batches(cu_sites)
        self.assertTrue(cu_batches)
        gen_cu = mod.generate_schemata_source(cu_src, cu_batches[0], is_cuda=True)
        self.assertIn("__constant__ int g_seppia_mutant_id", gen_cu)
        self.assertIn("cudaMemcpyToSymbol(g_seppia_mutant_id", gen_cu)
        self.assertIn("SEPPIA_MUT_CUDA_SYNC(); k<<<1, 32>>>", gen_cu)
        self.assertIn("SEPPIA_MUT(", gen_cu)

    def test_cmake_file_api_dag_transitive_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bdir = root / "build"
            rdir = bdir / ".cmake" / "api" / "v1" / "reply"
            rdir.mkdir(parents=True)
            (rdir / "index-1.json").write_text(
                json.dumps({"objects": [{"kind": "codemodel", "jsonFile": "codemodel-v2.json"}]}),
                encoding="utf-8",
            )
            (rdir / "codemodel-v2.json").write_text(
                json.dumps(
                    {
                        "configurations": [
                            {
                                "targets": [
                                    {"jsonFile": "t_lib.json"},
                                    {"jsonFile": "t_exe.json"},
                                ]
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (rdir / "t_lib.json").write_text(
                json.dumps(
                    {
                        "id": "lib::@1",
                        "name": "seppia_engine_host",
                        "type": "STATIC_LIBRARY",
                        "sources": [{"path": "src/engine/loop.cpp"}],
                        "dependencies": [],
                    }
                ),
                encoding="utf-8",
            )
            (rdir / "t_exe.json").write_text(
                json.dumps(
                    {
                        "id": "exe::@2",
                        "name": "test_seppia_vopr",
                        "type": "EXECUTABLE",
                        "sources": [{"path": "tests/cpu/engine/seppia_vopr.cpp"}],
                        "dependencies": [{"id": "lib::@1"}],
                        "artifacts": [{"path": "test_seppia_vopr"}],
                    }
                ),
                encoding="utf-8",
            )
            ctests = {
                "seppia_vopr": mod.TestTarget(
                    name="seppia_vopr",
                    cmake_target="test_seppia_vopr",
                    command=(str(bdir / "test_seppia_vopr"),),
                    labels=("cpu", "mt"),
                )
            }
            src_to_tests, _tsrc = mod.parse_cmake_file_api_dag(root, bdir, ctests, allow_reconfigure=False)
            self.assertIn("src/engine/loop.cpp", src_to_tests)
            self.assertEqual([t.name for t in src_to_tests["src/engine/loop.cpp"]], ["seppia_vopr"])

    def test_mutant_ok_suppression_lint_rules(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "src" / "engine").mkdir(parents=True)
            f = root / "src" / "engine" / "ok.cpp"
            f.write_text(
                "void g(int n) {\n"
                "    if (n <= 0) return; // mutant-ok(REL_LE_LT): zero and negative execute zero loop iterations\n"
                "}\n",
                encoding="utf-8",
            )
            ok, errs, cnt = mod.lint_suppressions(root, today=dt_mod.date(2026, 12, 27))
            self.assertTrue(ok, errs)
            self.assertEqual(cnt, 1)

            # Stopword / short reason rejected
            f.write_text("void g(int n) {\n    if (n <= 0) return; // mutant-ok(REL_LE_LT): equivalent\n}\n", encoding="utf-8")
            ok, errs, _ = mod.lint_suppressions(root, today=dt_mod.date(2026, 12, 27))
            self.assertFalse(ok)

            # Expired date rejected
            f.write_text(
                "void g(int n) {\n"
                "    if (n <= 0) return; // mutant-ok(REL_LE_LT): boundary already covered [expires:2020-01-01]\n"
                "}\n",
                encoding="utf-8",
            )
            ok, errs, _ = mod.lint_suppressions(root, today=dt_mod.date(2026, 12, 27))
            self.assertFalse(ok)

            # High-risk operator without explicit op_id + #issue rejected
            f.write_text(
                "void g(int n) {\n"
                "    if (n <= 0) return; // mutant-ok: guard is redundant because caller validates\n"
                "}\n",
                encoding="utf-8",
            )
            ok, errs, _ = mod.lint_suppressions(root, today=dt_mod.date(2026, 12, 27))
            self.assertFalse(ok)

            # Orphaned suppression rejected
            f.write_text("int x = 1; // mutant-ok: nothing mutable on this declaration line\n", encoding="utf-8")
            ok, errs, _ = mod.lint_suppressions(root, today=dt_mod.date(2026, 12, 27))
            self.assertFalse(ok)

    def test_protected_ifdef_deletion_guard_rule4(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
            (repo / "tests" / "l0").mkdir(parents=True)
            p = repo / "tests" / "l0" / "probe.cpp"
            p.write_text(
                "#ifdef SEPPIA_HAS_SM120A\nvoid probe_120a() {}\n#endif\n"
                "#ifndef SEPPIA_HAS_SM120A\nvoid fail_closed_120a() {}\n#endif\n"
                "#ifdef __AVX512F__\nvoid probe_avx512() {}\n#endif\n"
                "#ifndef __AVX512F__\nvoid fallback_avx512() {}\n#endif\n"
                "#ifdef _WIN32\nvoid probe_win32() {}\n#endif\n"
                "#ifndef _WIN32\nvoid posix_only() {}\n#endif\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-qm", "base"], cwd=repo, check=True)
            p.unlink()

            viols = mod.scan_deleted_protected_ifdefs(repo, "HEAD")
            self.assertEqual(len(viols), 5, viols)
            self.assertEqual(sum("sm120a" in v for v in viols), 2)
            self.assertEqual(sum("avx512" in v for v in viols), 2)
            self.assertEqual(sum("win32" in v for v in viols), 1)

            # Passing matching silicon proofs unlocks only those guards
            viols_partial = mod.scan_deleted_protected_ifdefs(repo, "HEAD", silicon_proofs={"sm120a", "avx512"})
            self.assertEqual(len(viols_partial), 1)
            self.assertIn("win32", viols_partial[0])

            # Relocating #ifndef SEPPIA_HAS_SM120A to a surviving test conserves that directive
            (repo / "tests" / "l0" / "contract.cpp").write_text(
                "#ifndef SEPPIA_HAS_SM120A\nvoid fail_closed_120a() {}\n#endif\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "add", "tests/l0/contract.cpp"], cwd=repo, check=True)
            viols_reloc = mod.scan_deleted_protected_ifdefs(repo, "HEAD")
            self.assertEqual(len(viols_reloc), 4, viols_reloc)
            self.assertEqual(sum("sm120a" in v for v in viols_reloc), 1)

    def test_fail_fast_skip_not_killed_and_timeout(self) -> None:
        site = mod.MutantSite(1, "k1", "src/engine/a.cpp", 10, 5, (0, 5), "REL_LT_LE", "REL", "critical", "a < b", "a <= b", True)
        t_fast = mod.TestTarget("fast", "t_fast", ("/bin/true",), ("cpu",))
        t_slow = mod.TestTarget("slow", "t_slow", ("/bin/true",), ("cpu",))
        called: list[str] = []

        def fake_runner(tt, **kwargs):
            called.append(tt.name)
            return (1, 0.05, "FAIL") if tt.name == "fast" else (0, 2.0, "PASS")

        out = mod.evaluate_mutant_against_tests(
            site, [t_slow, t_fast], {"fast": 0.1, "slow": 2.0}, runner=fake_runner
        )
        self.assertEqual(out.status, "killed")
        self.assertEqual(out.killed_by, "fast")
        self.assertEqual(called, ["fast"])  # fail-fast skipped slow

        # SKIP_RETURN_CODE=77 never counts as killed -> uncovered
        out_skip = mod.evaluate_mutant_against_tests(
            site, [t_fast], {"fast": 0.1}, runner=lambda tt, **kw: (77, 0.01, "SKIP")
        )
        self.assertEqual(out_skip.status, "uncovered")

        # Timeout classified as timeout
        out_to = mod.evaluate_mutant_against_tests(
            site, [t_fast], {"fast": 0.1}, runner=lambda tt, **kw: (-9, 5.0, "timeout")
        )
        self.assertEqual(out_to.status, "timeout")

    def test_validate_purge_receipt_enforces_all_5_fail_closed_rules(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "purge.json"
            good = mod.build_purge_receipt(
                killed_old_keys={"k1", "k2", "k3"},
                killed_new_keys={"k1", "k2", "k3", "k4"},
                covered_branches_old=120,
                covered_branches_new=125,
                equiv_ok_before=2,
                equiv_ok_after=2,
                protected_ifdef_dropped=[],
                old_targets=["old_t"],
                new_targets=["new_t"],
                src_files=["src/engine/loop.cpp"],
                git_head="abc123",
            )
            self.assertEqual(good["status"], "PASS")
            self.assertEqual(good["fanout_limit"], 0)
            self.assertTrue(good["cuda_schemata_enabled"])
            p.write_text(json.dumps(good), encoding="utf-8")
            self.assertEqual(mod.main(["--validate-purge-receipt", str(p)]), 0)

            # Tamper detection on receipt_sha256
            tampered = dict(good)
            tampered["killed_by_new"] = 999
            p.write_text(json.dumps(tampered), encoding="utf-8")
            self.assertNotEqual(mod.main(["--validate-purge-receipt", str(p)]), 0)

            # Vacuous 0 old kills fails closed
            vacuous = mod.build_purge_receipt(
                killed_old_keys=set(),
                killed_new_keys={"k1"},
                covered_branches_old=0,
                covered_branches_new=1,
                equiv_ok_before=0,
                equiv_ok_after=0,
                protected_ifdef_dropped=[],
                old_targets=["old_t"],
                new_targets=["new_t"],
                src_files=["src/engine/loop.cpp"],
            )
            self.assertEqual(vacuous["status"], "FAIL")

            # Dropped mutant fails closed
            dropped = mod.build_purge_receipt(
                killed_old_keys={"k1", "k2"},
                killed_new_keys={"k1"},
                covered_branches_old=2,
                covered_branches_new=2,
                equiv_ok_before=0,
                equiv_ok_after=0,
                protected_ifdef_dropped=[],
                old_targets=["old_t"],
                new_targets=["new_t"],
                src_files=["src/engine/loop.cpp"],
            )
            self.assertEqual(dropped["status"], "FAIL")
            self.assertEqual(dropped["uncovered_by_new"], ["k2"])

            # Legacy minimal schema compatibility + all bad field rejections
            minimal_good = {
                "status": "PASS",
                "killed_by_old": 42,
                "killed_by_new": 45,
                "uncovered_by_new": [],
                "covered_branches_old": 1200,
                "covered_branches_new": 1250,
                "equiv_ok_before": 2,
                "equiv_ok_after": 2,
            }
            p.write_text(json.dumps(minimal_good), encoding="utf-8")
            self.assertEqual(mod.main(["--validate-purge-receipt", str(p)]), 0)

            for key, bad_val in (
                ("status", "FAIL"),
                ("killed_by_old", 0),
                ("killed_by_new", 41),
                ("uncovered_by_new", ["src/a.cpp:10"]),
                ("covered_branches_new", 1199),
                ("equiv_ok_after", 3),
                ("protected_ifdef_dropped", ["tests/l0/x.cpp:5: dropped protected #sm120a block"]),
            ):
                mut = dict(minimal_good)
                mut[key] = bad_val
                p.write_text(json.dumps(mut), encoding="utf-8")
                self.assertNotEqual(
                    mod.main(["--validate-purge-receipt", str(p)]),
                    0,
                    f"failed to reject {key}={bad_val!r}",
                )

    def test_scratch_worktree_never_mutates_live_tree(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "repo"
            scratch = base / "scratch"
            repo.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
            (repo / "src").mkdir()
            live_file = repo / "src" / "a.cpp"
            live_file.write_text("int f(int x) { return x < 5 ? 1 : 0; }\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)

            before_bytes = live_file.read_bytes()
            with mod.ScratchWorktree(repo, git_ref="HEAD", scratch_base=scratch) as wt:
                wt_file = wt.path / "src" / "a.cpp"
                wt_file.write_text("// mutated inside scratch\n", encoding="utf-8")
                wt_dir = wt.path
                self.assertEqual(live_file.read_bytes(), before_bytes)
            self.assertFalse(wt_dir.exists())
            self.assertEqual(live_file.read_bytes(), before_bytes)


if __name__ == "__main__":
    unittest.main()
