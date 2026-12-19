#!/usr/bin/env python3
"""Unit tests for scripts/release_gate_gpu.py (pure stdlib, zero GPU required)."""

from __future__ import annotations

import contextlib
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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

    def test_a2_qwen36_dflash2_slot_and_discovery(self) -> None:
        a2_spec = next(s for s in gate.CASE_SPECS if s["id"] == "A2_kv_fp8_reuse")
        self.assertEqual(a2_spec["optional_slots"], ("qwen36_dflash2",))

        with tempfile.TemporaryDirectory(prefix="seppia_test_a2_") as tmp_s:
            tmp = Path(tmp_s)
            q36_dir = tmp / "Qwen3.6-35B-A3B-FP8"
            q4_df = tmp / "Qwen4-DFlash2"
            q36_dir.mkdir()
            q4_df.mkdir()

            # Without qwen36_dflash2 (even when qwen4_dflash2 exists), MUST use --drafter none
            args_none = gate.build_a2_args({"qwen36_fp8_or_nvfp4": q36_dir, "qwen4_dflash2": q4_df})
            self.assertEqual(args_none[:2], ["--drafter", "none"])
            self.assertNotIn(str(q4_df), args_none)

            # Auto-discover sibling matching Qwen3.6*DFlash*
            sibling_df = tmp / "Qwen3.6-35B-A3B-DFlash2"
            sibling_df.mkdir()
            args_disc = gate.build_a2_args({"qwen36_fp8_or_nvfp4": q36_dir, "qwen4_dflash2": q4_df})
            self.assertEqual(args_disc[:4], ["--drafter", "dflash2", "--drafter-path", str(sibling_df)])

            # Explicit qwen36_dflash2 manifest slot takes priority over sibling discovery
            explicit_df = tmp / "custom_q36_drafter"
            explicit_df.mkdir()
            args_exp = gate.build_a2_args(
                {
                    "qwen36_fp8_or_nvfp4": q36_dir,
                    "qwen36_dflash2": explicit_df,
                    "qwen4_dflash2": q4_df,
                }
            )
            self.assertEqual(args_exp[:4], ["--drafter", "dflash2", "--drafter-path", str(explicit_df)])

    def test_b1_b2_tight_vram_allowed_warns_fail_closed(self) -> None:
        base_b1 = json.loads(json.dumps(SAMPLE_BASELINE["cases"]["B1_tight_20g_qwen4"]))
        allowed_warns = [
            "auto_embed_host(x1: embeddings placed on pinned host RAM by memory planner); "
            "spill_mode_gpu_fallback(x1: hybrid->gpu)",
            "auto_embed_host(x1)",
            "spill_mode_gpu_fallback(x1)",
        ]
        for cid in ("B1_tight_20g_qwen4", "B2_tight_12g_qwen4"):
            m = dict(base_b1, perf_warns=allowed_warns)
            self.assertEqual(gate.evaluate_case_floors(cid, m), [])

            mixed = dict(
                base_b1,
                perf_warns=[
                    "auto_embed_host(x1: pinned host); pageable_h2d(x3: pin cap)"
                ],
            )
            fails = gate.evaluate_case_floors(cid, mixed)
            self.assertTrue(any("pageable_h2d" in f for f in fails))

            gate_off = dict(base_b1, perf_warns=["decode_graph=OFF(eager_fallback)"])
            self.assertTrue(
                any("decode_graph=OFF" in f for f in gate.evaluate_case_floors(cid, gate_off))
            )

        # Non-tight cases MUST still fail closed on auto_embed_host
        a1 = json.loads(json.dumps(SAMPLE_BASELINE["cases"]["A1_kv_8bit_reuse"]))
        a1["perf_warns"] = ["auto_embed_host(x1)"]
        self.assertTrue(any("auto_embed_host" in f for f in gate.evaluate_case_floors("A1_kv_8bit_reuse", a1)))

    def test_b3_mistral5_vision_off_and_budgets(self) -> None:
        b3 = gate.build_b3_subcase_args()
        for key, expected_budget in (("mxfp4_24g", "24gb"), ("q4kxl_12g", "12gb")):
            argv = b3[key]
            self.assertIn("--vision", argv)
            self.assertEqual(argv[argv.index("--vision") + 1], "off")
            self.assertIn("--vram-budget", argv)
            self.assertEqual(argv[argv.index("--vram-budget") + 1], expected_budget)

    def test_c1_queries_stats_after_serve_identity(self) -> None:
        events: list[str] = []
        identity_ran = False

        @contextlib.contextmanager
        def fake_server(_bin: Path, _model: Path, _extra: list[str], _port: int):
            yield "http://127.0.0.1:19999", Path("/dev/null")

        def fake_run(cmd: list[str], **_kwargs):
            nonlocal identity_ran
            events.append("check_serve_identity")
            identity_ran = True
            return mock.Mock(returncode=0, stdout="", stderr="")

        def fake_http_json(url: str, _payload=None, timeout_s: float = 10.0):
            events.append(f"get:{url.rsplit('/', 1)[-1]}")
            return {
                "batch": {"current": 0, "max": 3},
                "perf_gates": {
                    "decode_graph": "ON(replays=64)" if identity_ran else "N/A",
                    "spec_graph": "ON(replays=16)" if identity_ran else "N/A",
                    "fallback_notes": [],
                },
            }

        c1_spec = next(s for s in gate.CASE_SPECS if s["id"] == "C1_batch3_kvgrow_identity")
        manifest = {"qwen4_iq4xs": Path("q4.gguf"), "qwen4_dflash2": Path("df")}
        with (
            mock.patch.object(gate, "managed_server", fake_server),
            mock.patch.object(gate.subprocess, "run", fake_run),
            mock.patch.object(gate, "_http_json", fake_http_json),
        ):
            res = gate._run_case(
                c1_spec,
                seppia_bin=Path("seppia"),
                manifest=manifest,
                port=19999,
                with_nsys=False,
                with_truetok=False,
            )

        self.assertEqual(events, ["check_serve_identity", "get:stats"])
        self.assertEqual(res["decode_graph"], "ON(replays=64)")
        self.assertEqual(res["spec_graph"], "ON(replays=16)")
        self.assertEqual(gate.evaluate_case_floors("C1_batch3_kvgrow_identity", res), [])

    def test_d1_detect_q_proj_target_sharded_nvfp4_and_fallback(self) -> None:
        def write_st(path: Path, header_obj: dict) -> None:
            hdr = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
            path.write_bytes(struct.pack("<Q", len(hdr)) + hdr)

        with tempfile.TemporaryDirectory(prefix="seppia_test_d1_detect_") as tmp_s:
            tmp = Path(tmp_s)

            # 1. Sharded qwen3_5_moe FP8 with vision tower + GDN layers 0..2 + full attn layer 3
            q35_dir = tmp / "qwen36_fp8"
            q35_dir.mkdir()
            write_st(
                q35_dir / "model-00001.safetensors",
                {
                    "model.visual.blocks.0.attn.q_proj.weight": {
                        "dtype": "BF16",
                        "shape": [1024, 1024],
                        "data_offsets": [0, 0],
                    },
                    "model.language_model.layers.3.self_attn.q_proj.weight": {
                        "dtype": "F8_E4M3",
                        "shape": [8192, 2048],
                        "data_offsets": [0, 0],
                    },
                    "model.language_model.layers.7.self_attn.q_proj.weight": {
                        "dtype": "F8_E4M3",
                        "shape": [8192, 2048],
                        "data_offsets": [0, 0],
                    },
                },
            )
            (q35_dir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "model.visual.blocks.0.attn.q_proj.weight": "model-00001.safetensors",
                            "model.language_model.layers.7.self_attn.q_proj.weight": "model-00001.safetensors",
                            "model.language_model.layers.3.self_attn.q_proj.weight": "model-00001.safetensors",
                        }
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                gate.detect_q_proj_target(q35_dir),
                ("model.language_model.layers.3.self_attn.q_proj", 2048, 8192),
            )

            # 2. Compressed-tensors NVFP4 (U8 packed 2 elems/byte)
            nvfp4_dir = tmp / "qwen36_nvfp4"
            nvfp4_dir.mkdir()
            write_st(
                nvfp4_dir / "model-00001.safetensors",
                {
                    "model.language_model.layers.3.self_attn.q_proj.weight_packed": {
                        "dtype": "U8",
                        "shape": [8192, 1024],
                        "data_offsets": [0, 0],
                    }
                },
            )
            (nvfp4_dir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "model.language_model.layers.3.self_attn.q_proj.weight_packed": "model-00001.safetensors",
                        }
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                gate.detect_q_proj_target(nvfp4_dir),
                ("model.language_model.layers.3.self_attn.q_proj", 2048, 8192),
            )

            # 3. Unsharded dense model.safetensors
            dense_dir = tmp / "dense_bf16"
            dense_dir.mkdir()
            write_st(
                dense_dir / "model.safetensors",
                {
                    "model.layers.0.self_attn.q_proj.weight": {
                        "dtype": "BF16",
                        "shape": [4096, 4096],
                        "data_offsets": [0, 0],
                    }
                },
            )
            self.assertEqual(
                gate.detect_q_proj_target(dense_dir),
                ("model.layers.0.self_attn.q_proj", 4096, 4096),
            )

            # 4. Fallback for non-safetensors / missing index
            gguf_stub = tmp / "model.gguf"
            gguf_stub.write_bytes(b"GGUF")
            self.assertEqual(
                gate.detect_q_proj_target(gguf_stub),
                ("model.layers.0.self_attn.q_proj", 2048, 2048),
            )

    def test_e1_vram_leak_strict_and_fd_leak_tolerance(self) -> None:
        base_e1 = json.loads(json.dumps(SAMPLE_BASELINE["cases"]["E1_mem_leak_and_quality"]))
        for ok_fd in (0, 1, 2):
            m = dict(base_e1, vram_leak_mb=0.0, fd_leak=ok_fd, orphans=0)
            self.assertEqual(gate.evaluate_case_floors("E1_mem_leak_and_quality", m), [])

        bad_fd = dict(base_e1, vram_leak_mb=0.0, fd_leak=3, orphans=0)
        self.assertTrue(
            any("fd_leak=3 > 2" in f for f in gate.evaluate_case_floors("E1_mem_leak_and_quality", bad_fd))
        )

        bad_vram = dict(base_e1, vram_leak_mb=0.1, fd_leak=0, orphans=0)
        self.assertTrue(
            any("vram_leak_mb" in f for f in gate.evaluate_case_floors("E1_mem_leak_and_quality", bad_vram))
        )

        bad_orphan = dict(base_e1, vram_leak_mb=0.0, fd_leak=0, orphans=1)
        self.assertTrue(
            any("orphans=1 > 0" in f for f in gate.evaluate_case_floors("E1_mem_leak_and_quality", bad_orphan))
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
