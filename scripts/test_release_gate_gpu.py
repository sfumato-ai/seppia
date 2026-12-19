#!/usr/bin/env python3
"""Unit tests for scripts/release_gate_gpu.py (pure stdlib, zero GPU required)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import release_gate_gpu as gate  # noqa: E402


SAMPLE_STDERR = """
qwen4: moe-cache 218/256 slots x 40 layers (11.86 GiB VRAM), 13.60 GiB pinned host
dflash2: draft_ws=14.20 MiB, commit_ws=24.50 MiB, scratch=24.50 MiB, heap=268.4 MiB
[seppia:perf] decode_graph=ON(replays=64) spec_graph=ON(replays=18) mega_graph=ON(replays=18) wide_suffix=N/A batch_tree=N/A l2_hints=ON l2_persist=ON prefill_gemm_pin=ON sliding_l2_split=ON moe_mma=ON kv_format=int8 reuse=none reused=0 prefilled=2048 generated=64 accept=4.25/rnd prefill=0.144s decode=0.380s ttft=0.150s total=0.524s vram=19.20/23.52GiB
[seppia:perf] decode_graph=ON(replays=64) spec_graph=ON(replays=16) mega_graph=ON(replays=16) wide_suffix=N/A batch_tree=N/A l2_hints=ON l2_persist=ON prefill_gemm_pin=ON sliding_l2_split=ON moe_mma=ON kv_format=int8 reuse=extend reused=2032 prefilled=16 generated=64 accept=4.30/rnd prefill=0.008s decode=0.375s ttft=0.015s total=0.383s vram=19.21/23.52GiB
"""

SAMPLE_BASELINE = {
    "schema_version": 1,
    "tag": "v0.8.1",
    "git_sha": "4c2ad6a",
    "recorded_utc": "2026-12-19T18:00:00Z",
    "hardware": {"gpu_name": "RTX 4090", "cc": "sm_89", "vram_gib": 24.0},
    "ratchet_policy": dict(gate.DEFAULT_RATCHET_POLICY),
    "cases": {
        "A1_kv_8bit_reuse": {
            "model_id": "qwen4_iq4xs",
            "kv_format": "int8",
            "reuse_mode": "extend",
            "reused_pct": 99.2,
            "prefill_tok_s": 14200.0,
            "decode_tok_s": 168.5,
            "ttft_ms": 145.0,
            "accept_rate": 4.25,
            "decode_graph": "ON(replays=64)",
            "spec_graph": "ON(replays=16)",
            "perf_warns": [],
        },
        "B1_tight_20g_qwen4": {
            "model_id": "qwen4_iq4xs",
            "vram_budget_gb": 20,
            "moe_resident_slots": 218,
            "moe_total_experts": 256,
            "moe_slot_floor": 200,
            "dflash2_draft_ws_mib": 14.2,
            "decode_tok_s": 148.0,
            "decode_graph": "ON(replays=64)",
            "perf_warns": [],
        },
        "C1_batch3_kvgrow_identity": {
            "requested_slots": 3,
            "actual_slots": 3,
            "serve_identity_pass": True,
            "decode_graph": "ON(replays=64)",
            "perf_warns": [],
        },
        "D1_quant_lora_ctrlvec": {
            "lora_zero_delta_exact": True,
            "lora_active_ok": True,
            "ctrlvec_zero_delta_exact": True,
            "ctrlvec_active_ok": True,
            "perf_warns": [],
        },
        "E1_mem_leak_and_quality": {
            "vram_leak_mb": 0.0,
            "fd_leak": 0,
            "logit_kl_max": 0.0,
            "truetok_core_score": 0.872,
            "perf_warns": [],
        },
    },
}


class ReleaseGateGpuTests(unittest.TestCase):
    def test_perf_and_telemetry_parsers(self) -> None:
        perf = gate.parse_perf_lines(SAMPLE_STDERR)
        self.assertEqual(len(perf["records"]), 2)
        self.assertEqual(perf["perf_warns"], [])
        turn1, turn2 = perf["records"]
        self.assertEqual(turn1["reuse_mode"], "none")
        self.assertEqual(turn1["reused_pct"], 0.0)
        self.assertGreater(turn1["prefill_tok_s"], 14000.0)
        self.assertEqual(turn2["reuse_mode"], "extend")
        self.assertGreater(turn2["reused_pct"], 99.0)
        self.assertAlmostEqual(turn2["accept_rate"], 4.30, places=2)
        self.assertAlmostEqual(turn2["vram_used_gib"], 19.21, places=2)

        tel = gate.parse_engine_telemetry(SAMPLE_STDERR)
        self.assertEqual(tel["moe_resident_slots"], 218)
        self.assertEqual(tel["moe_total_experts"], 256)
        self.assertAlmostEqual(tel["dflash2_draft_ws_mib"], 14.20, places=2)

    def test_perf_parser_degraded_edges(self) -> None:
        bad_stderr = (
            "[seppia:perf] decode_graph=OFF(eager_fallback) spec_graph=ON(replays=4,partial=tree) "
            "kv_format=seal2 reuse=none reused=0 prefilled=2048 generated=32 accept=1.10/rnd "
            "prefill=0.200s decode=0.500s ttft=0.210s total=0.700s\n"
            "[seppia:perf:warn] decode_graph=OFF(eager_fallback); pageable_h2d(x3: pin cap)\n"
        )
        perf = gate.parse_perf_lines(bad_stderr)
        self.assertEqual(len(perf["perf_warns"]), 1)
        rec = perf["records"][0]
        rec["perf_warns"] = perf["perf_warns"]
        fails = gate.evaluate_case_floors("A3_kv_seal2_1m", rec)
        joined = "\n".join(fails)
        self.assertIn("non-zero perf warnings", joined)
        self.assertIn("decode_graph='OFF(eager_fallback)'", joined)
        self.assertIn("spec_graph", joined)
        self.assertIn("reuse_mode='none'", joined)
        self.assertIn("reused_pct", joined)

    def test_server_stats_parser(self) -> None:
        stats = {
            "batch": {"current": 0, "max": 3},
            "drafter": {"kind": "dflash2", "workspace_bytes": 16 * 1024 * 1024},
            "kv": {"format": "int8"},
            "spill": {"active": True, "mode": "hybrid"},
            "perf_gates": {
                "decode_graph": "ON(replays=120)",
                "spec_graph": "ON(replays=30)",
                "fallback_notes": [{"tag": "pageable_h2d", "count": 2}],
            },
        }
        parsed = gate.parse_server_stats(stats)
        self.assertTrue(parsed["available"])
        self.assertEqual(parsed["actual_slots"], 3)
        self.assertAlmostEqual(parsed["drafter_workspace_mib"], 16.0, places=2)
        self.assertEqual(parsed["perf_warns"], ["pageable_h2d(x2)"])
        self.assertFalse(gate.parse_server_stats(None)["available"])

    def test_ratchet_passes_when_within_bounds(self) -> None:
        current = json.loads(json.dumps(SAMPLE_BASELINE["cases"]))
        for cid, m in current.items():
            self.assertEqual(gate.evaluate_case_floors(cid, m), [])
        self.assertEqual(gate.compare_against_baseline(current, SAMPLE_BASELINE), [])

    def test_every_single_violation_fails_closed(self) -> None:
        def clone() -> dict[str, dict]:
            return json.loads(json.dumps(SAMPLE_BASELINE["cases"]))

        # 1. reused_pct < 95%
        c = clone()
        c["A1_kv_8bit_reuse"]["reused_pct"] = 94.1
        self.assertTrue(gate.evaluate_case_floors("A1_kv_8bit_reuse", c["A1_kv_8bit_reuse"]))

        # 2. prefill_tok_s < 0.95x baseline
        c = clone()
        c["A1_kv_8bit_reuse"]["prefill_tok_s"] = 14200.0 * 0.94
        self.assertTrue(any("prefill_tok_s" in f for f in gate.compare_against_baseline(c, SAMPLE_BASELINE)))

        # 3. decode_tok_s < 0.95x baseline
        c = clone()
        c["A1_kv_8bit_reuse"]["decode_tok_s"] = 168.5 * 0.94
        self.assertTrue(any("decode_tok_s" in f for f in gate.compare_against_baseline(c, SAMPLE_BASELINE)))

        # 4. accept_rate regression > 0.15
        c = clone()
        c["A1_kv_8bit_reuse"]["accept_rate"] = 4.05
        self.assertTrue(any("accept_rate" in f for f in gate.compare_against_baseline(c, SAMPLE_BASELINE)))

        # 5. moe_resident_slots < floor
        c = clone()
        c["B1_tight_20g_qwen4"]["moe_resident_slots"] = 199
        self.assertTrue(any("moe_resident_slots" in f for f in gate.evaluate_case_floors("B1_tight_20g_qwen4", c["B1_tight_20g_qwen4"])))

        # 6. dflash2_draft_ws_mib > 64.0
        c = clone()
        c["B1_tight_20g_qwen4"]["dflash2_draft_ws_mib"] = 1028.0
        self.assertTrue(any("dflash2_draft_ws_mib" in f for f in gate.evaluate_case_floors("B1_tight_20g_qwen4", c["B1_tight_20g_qwen4"])))

        # 7. actual_slots != 3
        c = clone()
        c["C1_batch3_kvgrow_identity"]["actual_slots"] = 1
        self.assertTrue(any("actual_slots" in f for f in gate.evaluate_case_floors("C1_batch3_kvgrow_identity", c["C1_batch3_kvgrow_identity"])))

        # 8. vram_leak_mb > 0
        c = clone()
        c["E1_mem_leak_and_quality"]["vram_leak_mb"] = 12.0
        self.assertTrue(any("vram_leak_mb" in f for f in gate.evaluate_case_floors("E1_mem_leak_and_quality", c["E1_mem_leak_and_quality"])))

        # 9. lora_zero_delta_exact == False & ctrlvec_zero_delta_exact == False
        c = clone()
        c["D1_quant_lora_ctrlvec"]["lora_zero_delta_exact"] = False
        self.assertTrue(any("lora_zero_delta_exact" in f for f in gate.evaluate_case_floors("D1_quant_lora_ctrlvec", c["D1_quant_lora_ctrlvec"])))
        c = clone()
        c["D1_quant_lora_ctrlvec"]["ctrlvec_zero_delta_exact"] = False
        self.assertTrue(any("ctrlvec_zero_delta_exact" in f for f in gate.evaluate_case_floors("D1_quant_lora_ctrlvec", c["D1_quant_lora_ctrlvec"])))

        # 10. logit_kl_max > 0.001 & truetok drop
        c = clone()
        c["E1_mem_leak_and_quality"]["logit_kl_max"] = 0.002
        self.assertTrue(any("logit_kl_max" in f for f in gate.evaluate_case_floors("E1_mem_leak_and_quality", c["E1_mem_leak_and_quality"])))
        c = clone()
        c["E1_mem_leak_and_quality"]["truetok_core_score"] = 0.870
        self.assertTrue(any("truetok_core_score" in f for f in gate.compare_against_baseline(c, SAMPLE_BASELINE)))

        # 11. Missing baseline case in current run
        c = clone()
        del c["C1_batch3_kvgrow_identity"]
        self.assertTrue(any("missing from current run" in f for f in gate.compare_against_baseline(c, SAMPLE_BASELINE)))

        # 12. Dry-run baseline JSON must be rejected fail-closed
        dry_base = dict(SAMPLE_BASELINE, dry_run=True)
        self.assertTrue(any("dry-run" in f for f in gate.compare_against_baseline(clone(), dry_base)))

    def test_merge_two_turn_pair_fails_closed_on_second_subcase(self) -> None:
        good = {
            "reuse_mode": "extend",
            "reused_pct": 99.1,
            "prefill_tok_s": 10000.0,
            "decode_tok_s": 120.0,
            "decode_graph": "ON(replays=64)",
            "spec_graph": "ON(replays=16)",
            "perf_warns": [],
        }
        bad_graph = dict(good, decode_graph="OFF(eager_fallback)")
        merged_g = gate._merge_two_turn_pair("m", "a+b", "a", good, "b", bad_graph)
        self.assertEqual(merged_g["decode_graph"], "OFF(eager_fallback)")
        self.assertTrue(any("decode_graph" in f for f in gate.evaluate_case_floors("A4_kv_seal4_seal42", merged_g)))

        bad_reuse = dict(good, reuse_mode="none", reused_pct=0.0)
        merged_r = gate._merge_two_turn_pair("m", "a+b", "a", good, "b", bad_reuse)
        self.assertEqual(merged_r["reuse_mode"], "none")
        self.assertEqual(merged_r["reused_pct"], 0.0)
        self.assertTrue(any("reuse_mode" in f for f in gate.evaluate_case_floors("A5_kv_k8v4_tq4", merged_r)))

    def test_release_fail_closed_vs_quick_allow_missing_and_dry_run(self) -> None:
        with tempfile.TemporaryDirectory(prefix="seppia_test_gate_") as tmp_s:
            tmp = Path(tmp_s)
            q4_file = tmp / "qwen4.gguf"
            df_dir = tmp / "dflash2"
            q4_file.write_bytes(b"stub")
            df_dir.mkdir()

            manifest_path = tmp / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "qwen4_iq4xs": str(q4_file),
                        "qwen4_dflash2": str(df_dir),
                        "mistral5_mxfp4": str(tmp / "nonexistent_mistral5"),
                    }
                ),
                encoding="utf-8",
            )

            # release tier MUST fail closed (exit 2) when checkpoints are missing
            rc_rel = gate.main(["--bin", str(tmp / "seppia"), "--manifest", str(manifest_path), "--tier", "release", "--dry-run"])
            self.assertEqual(rc_rel, 2)

            # --allow-missing is forbidden in release tier (exit 2)
            rc_forbid = gate.main(["--bin", str(tmp / "seppia"), "--manifest", str(manifest_path), "--tier", "release", "--allow-missing", "--dry-run"])
            self.assertEqual(rc_forbid, 2)

            # quick tier with --allow-missing + --dry-run succeeds and writes receipt JSON
            out_json = tmp / "receipt.json"
            rc_quick = gate.main(
                [
                    "--bin", str(tmp / "seppia"),
                    "--manifest", str(manifest_path),
                    "--tier", "quick",
                    "--allow-missing",
                    "--dry-run",
                    "--out", str(out_json),
                ]
            )
            self.assertEqual(rc_quick, 0)
            rec = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rec["schema_version"], 1)
            self.assertTrue(rec["dry_run"])
            self.assertTrue(rec["passed"])
            self.assertIn("A1_kv_8bit_reuse", rec["cases"])
            self.assertEqual(rec["cases"]["A1_kv_8bit_reuse"]["status"], "PLANNED")

    def test_synthetic_lora_and_ctrlvec_writers(self) -> None:
        with tempfile.TemporaryDirectory(prefix="seppia_test_synth_") as tmp_s:
            tmp = Path(tmp_s)
            lora_dir = gate.write_synthetic_lora_safetensors(
                tmp / "lora", in_features=64, out_features=64, rank=4, zero_delta=True
            )
            self.assertTrue((lora_dir / "adapter_config.json").is_file())
            self.assertTrue((lora_dir / "adapter_model.safetensors").is_file())

            cv = tmp / "cv.gguf"
            gate.write_synthetic_control_vector_gguf(cv, hidden=64, layers=4)
            raw = cv.read_bytes()
            self.assertEqual(raw[:4], b"GGUF")
            self.assertGreater(len(raw), 4 * 64 * 4)

    def test_env_var_expansion_in_manifest(self) -> None:
        with tempfile.TemporaryDirectory(prefix="seppia_test_env_") as tmp_s:
            tmp = Path(tmp_s)
            os.environ["SEPPIA_TEST_MODELS_DIR"] = str(tmp)
            try:
                mpath = tmp / "m.json"
                mpath.write_text(json.dumps({"qwen4_iq4xs": "$SEPPIA_TEST_MODELS_DIR/q4.gguf"}), encoding="utf-8")
                resolved = gate.load_and_resolve_manifest(mpath)
                self.assertEqual(resolved["qwen4_iq4xs"], tmp / "q4.gguf")
            finally:
                os.environ.pop("SEPPIA_TEST_MODELS_DIR", None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
