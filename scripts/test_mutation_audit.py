#!/usr/bin/env python3
"""Unit self-tests for scripts/mutation_audit.py."""

from __future__ import annotations

import json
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

    def test_validate_purge_receipt_enforces_non_vacuous_conservation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "purge.json"
            good = {
                "status": "PASS",
                "killed_by_old": 42,
                "killed_by_new": 45,
                "uncovered_by_new": [],
                "covered_branches_old": 1200,
                "covered_branches_new": 1250,
                "equiv_ok_before": 2,
                "equiv_ok_after": 2,
            }
            p.write_text(json.dumps(good), encoding="utf-8")
            self.assertEqual(mod.main(["--validate-purge-receipt", str(p)]), 0)

            for key, bad_val in (
                ("status", "FAIL"),
                ("killed_by_old", 0),
                ("killed_by_new", 41),
                ("uncovered_by_new", ["src/a.cpp:10"]),
                ("covered_branches_new", 1199),
                ("equiv_ok_after", 3),
            ):
                mut = dict(good)
                mut[key] = bad_val
                p.write_text(json.dumps(mut), encoding="utf-8")
                self.assertNotEqual(mod.main(["--validate-purge-receipt", str(p)]), 0, f"failed to reject {key}={bad_val!r}")


if __name__ == "__main__":
    unittest.main()
