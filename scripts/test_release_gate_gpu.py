#!/usr/bin/env python3
"""Unit tests for scripts/release_gate_gpu.py (pure stdlib, zero GPU required)."""

from __future__ import annotations

import contextlib
import copy
import json
import math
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
            "kv_format": "int8",
            "prefill_tok_s": 14200.0,
            "pool_slots": 2,
            "server_batch_max": 2,
            "checkpoint_slots": 1,
            "verify_rows": 48,
            "neural_slots": 2,
            "suffix_slots": 2,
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
    def test_tight_server_repeats_continuation_but_measures_the_original_pair(self) -> None:
        log = "engine: batch pool slots=2 ckpt=1 verify_rows=48 neural=2 suffix=2\n" + SAMPLE_STDERR
        repeat = log.splitlines()[-1].replace("0.375s", "0.275s").replace("2032", "2048").replace(
            "prefilled=16", "prefilled=0"
        )
        startup = {
            "kv": {"format": "int8", "max_tokens": 65536, "reserved_pages": 4096,
                   "mapped_pages": 512},
            "batch": {"max": 2}, "prefill_chunk_tokens": 4096, "drafter": {"kind": "dflash2"},
            "moe_cache": {"live_slots": 241, "max_slots": 244},
            "spill": {"min_layer_live_slots": 241},
        }
        stats = [startup] + [
            dict(startup, last_request={
                "prompt_tokens": 2048, "reused_tokens": reused, "generated_tokens": 64,
                "reuse": "extend" if reused else "none", "decode_s": seconds, "spec_rounds": rounds,
            })
            for reused, seconds, rounds in ((0, 0.380, 18), (2032, 0.375, 16), (2048, 0.275, 12))
        ]

        def replay(answers, plan):
            with (
                tempfile.TemporaryDirectory() as d,
                mock.patch.object(gate, "managed_server") as server,
                mock.patch.object(gate, "_http_json", side_effect=stats if plan else stats[2:3]) as http,
                mock.patch.object(gate, "_chat_completion", side_effect=answers) as chat,
            ):
                path = Path(d) / "server.log"
                path.write_text(log + (repeat + "\n" if plan else ""), encoding="utf-8")
                server.return_value.__enter__.return_value = ("http://test", path)
                result = gate._run_reuse(path, path, [], 0, "int8", "fixture", tight_plan=plan)
                self.assertEqual(http.call_count, 4 if plan else 1)
                self.assertEqual(chat.call_count, 3 if plan else 2)
                if plan:
                    self.assertEqual(chat.call_args_list[1], chat.call_args_list[2])
                return result

        feasible = {"is_feasible": True}
        measured = replay(["cold", "warm", "warm"], feasible)
        ordinary = replay(["cold", "warm"], None)
        self.assertEqual(measured["spec_rounds"], 16)
        self.assertEqual(measured["moe_resident_slots"], 241)
        self.assertEqual(measured["repeat_reused_tokens"], 2048)
        self.assertNotIn("repeat_reused_tokens", ordinary)
        for key in ("prefill_tok_s", "decode_tok_s", "verify_rounds_s", "reused_pct"):
            self.assertEqual(measured[key], ordinary[key])
        for left, right in (("warm", "changed"), ("", "")):
            with self.assertRaisesRegex(ValueError, "greedy continuation"):
                replay(["cold", left, right], feasible)

    def test_tight_working_set_checks_the_live_prefix_and_every_turn(self) -> None:
        initial = {
            "kv": {"format": "int8", "max_tokens": 65536, "reserved_pages": 4096,
                   "mapped_pages": 512},
            "batch": {"max": 2},
            "prefill_chunk_tokens": 4096,
            "drafter": {"kind": "hybrid"},
            "moe_cache": {"live_slots": 126, "max_slots": 129},
            "spill": {"min_layer_live_slots": 126},
        }
        pool = {"pool_slots": 2, "checkpoint_slots": 1, "verify_rows": 48,
                "neural_slots": 2, "suffix_slots": 2, "moe_resident_slots": 64}
        samples = [initial]
        turns = []
        for tokens, reused, generated, seconds in (
            (3905, 0, 64, 0.345), (3912, 3888, 53, 0.196), (3912, 3904, 53, 0.190)
        ):
            mode = "checkpoint" if reused else "none"
            sample = copy.deepcopy(initial)
            sample["last_request"] = {
                "prompt_tokens": tokens, "reused_tokens": reused, "generated_tokens": generated,
                "reuse": mode, "decode_s": seconds, "spec_rounds": 14,
            }
            samples.append(sample)
            turns.append({
                "generated": generated, "decode_s": seconds, "kv_format": "int8",
                "accept_rate": 3.0, "prefilled": tokens - reused, "reused": reused, "reuse_mode": mode,
            })

        measured = gate._tight_working_set(pool, samples, turns)
        self.assertEqual(measured["moe_resident_slots"], 126)
        self.assertEqual(measured["repeat_reused_tokens"], 3904)
        for key in gate.POOL_FIELDS:
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, key):
                gate._tight_working_set({**pool, key: pool[key] - 1}, samples, turns)
        for i in range(len(samples)):
            for path, wrong in (
                ("kv.format", "fp8"), ("kv.max_tokens", 65535), ("kv.reserved_pages", 4095),
                ("kv.mapped_pages", 128), ("kv.mapped_pages", 4097), ("batch.max", 1),
                ("prefill_chunk_tokens", 3072), ("moe_cache.live_slots", 64),
                ("spill.min_layer_live_slots", 120), ("moe_cache.max_slots", 125),
            ):
                mutated = copy.deepcopy(samples)
                part, _, field = path.rpartition(".")
                row = mutated[i][part] if part else mutated[i]
                row[field] = wrong
                with self.subTest(turn=i, field=path, wrong=wrong), self.assertRaises(ValueError):
                    gate._tight_working_set(pool, mutated, turns)
        for i in range(1, 4):
            for field, wrong in (("spec_rounds", 0), ("decode_s", 0), ("generated_tokens", 0),
                                 ("prompt_tokens", 0), ("reused_tokens", 2048)):
                mutated = copy.deepcopy(samples)
                mutated[i]["last_request"][field] = wrong
                with self.subTest(turn=i, field=field), self.assertRaises(ValueError):
                    gate._tight_working_set(pool, mutated, turns)
        for incomplete in (samples[:3], samples + [samples[-1]]):
            with self.assertRaises(ValueError):
                gate._tight_working_set(pool, incomplete, turns)
        with self.assertRaises(ValueError):
            gate._tight_working_set(pool, samples, turns[:2])
        with self.assertRaises(ValueError):
            gate._tight_working_set(pool, samples, [turns[0], turns[2], turns[1]])

    def test_server_timeout_and_failed_start_keep_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            log = root / "failure.log"
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                with gate.managed_server(Path(sys.executable), root, [], 0, 0, log_path=log):
                    self.fail("unexpected readiness")
            self.assertTrue(log.is_file())
            with self.assertRaisesRegex(RuntimeError, "exited early"):
                with gate.managed_server(Path(sys.executable), root, [], 0, 5, log_path=log):
                    self.fail("unexpected readiness")
            self.assertIn(b"serve", log.read_bytes())

    if sys.platform.startswith("linux"):
        def test_instrumented_child_stops_even_if_its_parent_exits(self) -> None:
            import select

            supervisor = """
import subprocess, sys
child = subprocess.Popen(sys.argv[2:])
if sys.argv[1] == 'wait':
    sys.exit(child.wait())
"""
            child = """
import os, signal, sys
os.setpgid(0, 0)
signal.alarm(20)
with open(sys.argv[1], 'w') as pipe:
    print(os.getpid(), file=pipe)
signal.pause()
"""
            for mode in ("wait", "exit"):
                with self.subTest(mode=mode), tempfile.TemporaryDirectory() as raw:
                    root = Path(raw)
                    pipe = root / "ready"
                    os.mkfifo(pipe)
                    prefix = (sys.executable, "-c", supervisor, mode)
                    with open(pipe, "r+b", buffering=0) as ready, contextlib.ExitStack() as stack:
                        cmd = [sys.executable, "-c", child, str(pipe)]
                        with gate.logged_process(cmd, root / "session.log", prefix=prefix) as proc:
                            self.assertTrue(select.select([ready], [], [], 5)[0])
                            pid = int(ready.readline())
                            self.assertEqual(os.getsid(pid), proc.pid)
                            self.assertEqual(os.getpgid(pid), pid)
                            handle = os.pidfd_open(pid)
                            stack.callback(os.close, handle)
                            if mode == "exit":
                                self.assertEqual(proc.wait(timeout=5), 0)
                        self.assertTrue(select.select([handle], [], [], 5)[0], "orphaned child")

        def test_logged_process_reaps_setsid_and_sigterm_ignoring_children(self) -> None:
            import select

            supervisor = """
import subprocess, sys
child = subprocess.Popen(sys.argv[2:])
if sys.argv[1] == 'wait':
    sys.exit(child.wait())
"""
            setsid_child = """
import os, signal, sys
if os.getsid(0) != os.getpid():
    os.setsid()
if sys.argv[2] == 'ignore_term':
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
signal.alarm(20)
with open(sys.argv[1], 'w') as pipe:
    print(os.getpid(), file=pipe)
while True:
    signal.pause()
"""
            for prefix_mode, sig_mode in (
                (None, "handle_term"),
                ("wait", "handle_term"),
                ("exit", "handle_term"),
                ("wait", "ignore_term"),
            ):
                with self.subTest(prefix_mode=prefix_mode, sig_mode=sig_mode), tempfile.TemporaryDirectory() as raw:
                    root = Path(raw)
                    pipe = root / "ready"
                    os.mkfifo(pipe)
                    prefix = (
                        (sys.executable, "-c", supervisor, prefix_mode)
                        if prefix_mode is not None
                        else ()
                    )
                    with open(pipe, "r+b", buffering=0) as ready, contextlib.ExitStack() as stack:
                        cmd = [sys.executable, "-c", setsid_child, str(pipe), sig_mode]
                        with gate.logged_process(
                            cmd, root / "setsid.log", prefix=prefix, grace_timeout_s=0.3
                        ) as proc:
                            self.assertTrue(select.select([ready], [], [], 5)[0])
                            pid = int(ready.readline())
                            if prefix_mode is not None:
                                self.assertNotEqual(os.getsid(pid), proc.pid)
                            else:
                                self.assertEqual(os.getsid(proc.pid), proc.pid)
                            handle = os.pidfd_open(pid)
                            stack.callback(os.close, handle)
                            if prefix_mode == "exit":
                                self.assertEqual(proc.wait(timeout=5), 0)
                        self.assertTrue(
                            select.select([handle], [], [], 5)[0],
                            f"setsid child pid={pid} survived logged_process teardown",
                        )

    def test_e1_nsys_budget_error_includes_stdout_violations(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest = {
                "qwen4_iq4xs": root / "q4.gguf",
                "qwen4_dflash2": root / "dflash2",
            }
            for p in manifest.values():
                p.write_text("x", encoding="utf-8")

            def fake_run(cmd, **_kwargs):
                cmd_s = " ".join(str(x) for x in cmd)
                if "profile_mem.py" in cmd_s:
                    out_idx = cmd.index("--json") + 1
                    Path(cmd[out_idx]).write_text(
                        json.dumps({"runs": [{"vram_leak_mb": 0.0, "orphan_count": 0, "peak_fds": 10}]}),
                        encoding="utf-8",
                    )
                    return mock.Mock(returncode=0, stdout="", stderr="")
                if "profile_nsys.sh" in cmd_s:
                    out_idx = cmd.index("-o") + 1
                    Path(f"{cmd[out_idx]}.sqlite").write_bytes(b"sqlite")
                    self.assertIn("--concurrency", cmd)
                    self.assertIn("--requests", cmd)
                    return mock.Mock(returncode=0, stdout="", stderr="")
                if "check_nsys_budget.py" in cmd_s:
                    return mock.Mock(
                        returncode=1,
                        stdout="VIOLATIONS:\n  FAIL [pageable_h2d] pageable H2D memcpy=3 > max 0\n",
                        stderr="",
                    )
                raise AssertionError(f"unexpected subprocess command: {cmd}")

            e1_spec = next(c for c in gate.CASE_SPECS if c["id"] == "E1_mem_leak_and_quality")
            with (
                mock.patch.object(gate, "resolve_family_golden_path", return_value=None),
                mock.patch.object(gate.subprocess, "run", side_effect=fake_run),
            ):
                with self.assertRaisesRegex(RuntimeError, r"FAIL \[pageable_h2d\]"):
                    gate._run_case(
                        e1_spec,
                        seppia_bin=Path("/bin/true"),
                        manifest=manifest,
                        port=18999,
                        with_nsys=True,
                        with_truetok=False,
                    )

    def test_perf_and_telemetry_parsers(self) -> None:
        line = ("[seppia:perf] decode_graph=OFF(disabled by config) spec_graph=N/A "
                "moe_mma=OFF(bf16 dequant MMA) kv_format=fp8 reuse=none reused=0 prefilled=33 generated=21")
        eager, = gate.parse_perf_lines(line)["records"]
        self.assertEqual(eager["decode_graph"], "OFF(disabled by config)")
        self.assertEqual((eager["kv_format"], eager["generated"]), ("fp8", 21))
        damaged, = gate.parse_perf_lines(line.replace("config)", "config)extra"))["records"]
        self.assertNotEqual(damaged["decode_graph"], eager["decode_graph"])
        unclosed = line.replace("config) spec_graph=N/A", "config spec_graph=ON(replays=3)")
        broken, = gate.parse_perf_lines(unclosed)["records"]
        self.assertEqual(broken["spec_graph"], "ON(replays=3)")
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

    def test_locked_3090_regression_and_exact_floors(self) -> None:
        cid = "A1_kv_8bit_reuse"
        row = dict(SAMPLE_BASELINE["cases"][cid], model_id="cyber_q4_k_m", kv_format="seal3",
                   verify_rounds_s=119.0, fitted_ctx_tokens=501056, accept_rate=2.70)
        baseline = dict(SAMPLE_BASELINE, cases={cid: row})
        slower = dict(row, verify_rounds_s=80.0, fitted_ctx_tokens=411856, accept_rate=3.33)
        failures = gate.compare_against_baseline({cid: slower}, baseline)
        self.assertEqual(len(failures), 2)
        table = gate.format_baseline_comparison_table({cid: slower}, baseline)
        self.assertEqual(table.count("FAIL"), 2)
        for key in ("prefill_tok_s", "decode_tok_s", "verify_rounds_s", "fitted_ctx_tokens"):
            limit = row[key] if key == "fitted_ctx_tokens" else row[key] * 0.99
            below = limit - 1 if isinstance(limit, int) else math.nextafter(limit, 0)
            for value in (below, limit, limit + 1):
                with self.subTest(key=key, value=value):
                    result = gate.compare_against_baseline({cid: dict(row, **{key: value})}, baseline)
                    self.assertEqual(bool(result), value < limit, result)
            missing = row.copy()
            del missing[key]
            self.assertIn(key, str(gate.compare_against_baseline({cid: missing}, baseline)))

    def test_verify_rate_exempt_plain_baseline(self) -> None:
        cid = "A2_kv_fp8_reuse"
        base_s = 63 / 521.95
        cur_s = 63 / 526.06
        base_row = dict(
            SAMPLE_BASELINE["cases"]["A1_kv_8bit_reuse"],
            generated_tokens=64,
            decode_s=base_s,
            decode_tok_s=521.95,
            spec_rounds=19,
            verify_rounds_s=19 / base_s,
            accept_rate=2.26,
            decode_graph="ON(replays=8)",
            spec_graph="ON(replays=11)",
        )
        baseline = dict(SAMPLE_BASELINE, cases={cid: base_row})
        cur_ok = dict(
            base_row,
            generated_tokens=64,
            decode_s=cur_s,
            decode_tok_s=526.06,
            spec_rounds=16,
            verify_rounds_s=16 / cur_s,
            accept_rate=2.88,
            decode_graph="ON",
            spec_graph="ON(replays=15)",
        )
        self.assertEqual(gate.compare_against_baseline({cid: cur_ok}, baseline), [])
        self.assertEqual(gate.format_baseline_comparison_table({cid: cur_ok}, baseline).count("FAIL"), 0)

        slow_s = 63 / 520.0
        for label, b_mod, c_mod in (
            ("slower_decode", {}, {"decode_s": slow_s, "decode_tok_s": 520.0, "verify_rounds_s": 16 / slow_s}),
            ("no_accept_gain", {}, {"accept_rate": 2.26}),
            ("same_plain_replays", {}, {"decode_graph": "ON(replays=8)"}),
            ("clean_baseline", {"decode_graph": "ON"}, {}),
            ("low_plain_ratio", {"decode_graph": "ON(replays=2)", "spec_rounds": 20, "verify_rounds_s": 20 / base_s}, {}),
        ):
            with self.subTest(case=label):
                b = dict(baseline, cases={cid: dict(base_row, **b_mod)})
                c = {cid: dict(cur_ok, **c_mod)}
                failures = gate.compare_against_baseline(c, b)
                self.assertTrue(any("verify_rounds_s" in f for f in failures), failures)
                self.assertGreaterEqual(gate.format_baseline_comparison_table(c, b).count("FAIL"), 1)

    def test_ratchet_rejects_invalid_numbers_on_both_sides(self) -> None:
        cid = "A1_kv_8bit_reuse"
        row = dict(SAMPLE_BASELINE["cases"][cid], verify_rounds_s=100, fitted_ctx_tokens=512,
                   truetok_core_score=0.90)
        invalid = (True, False, None, "99", [], {}, float("inf"), float("-inf"), float("nan"),
                   -1, 10**400)
        for key in ("prefill_tok_s", "decode_tok_s", "verify_rounds_s", "fitted_ctx_tokens",
                    "accept_rate", "reused_pct", "truetok_core_score"):
            for value in invalid:
                with self.subTest(key=key, value=value):
                    bad = dict(row, **{key: value})
                    self.assertIn(key, str(gate.evaluate_case_floors(cid, bad)))
                    for old, new in ((bad, row), (row, bad)):
                        failures = gate.compare_against_baseline({cid: new}, dict(SAMPLE_BASELINE, cases={cid: old}))
                        self.assertIn(key, str(failures))
        for key in ("prefill_tok_s", "decode_tok_s", "verify_rounds_s", "fitted_ctx_tokens"):
            self.assertIn(key, str(gate.evaluate_case_floors(cid, dict(row, **{key: 0}))))
        self.assertTrue(gate.evaluate_case_floors(cid, dict(row, fitted_ctx_tokens=1.5)))

    def test_malformed_baseline_and_wrong_workload(self) -> None:
        cid = "A1_kv_8bit_reuse"
        row = dict(SAMPLE_BASELINE["cases"][cid], drafter_kind="dflash2", expert_backing="pinned_ram")
        baseline = dict(SAMPLE_BASELINE, cases={cid: row})
        for key, value in (("model_id", "other"), ("kv_format", "seal3"), ("drafter_kind", "none"),
                           ("expert_backing", "file_mmap")):
            for new in (dict(row, **{key: value}), {k: v for k, v in row.items() if k != key}):
                self.assertIn(key, str(gate.compare_against_baseline({cid: new}, baseline)))
        for key, value in (("schema_version", "1"), ("schema_version", True),
                           ("ratchet_policy", []), ("ratchet_policy", {"min_decode_ratio": 0}),
                           ("ratchet_policy", {"min_verify_ratio": float("nan")}),
                           ("cases", {}), ("cases", {cid: None}), ("cases", {cid: {}}),
                           ("cases", {cid: dict(row, status="ERROR")})):
            bad = dict(baseline, **{key: value})
            self.assertTrue(gate.compare_against_baseline({cid: row}, bad), bad)
        for status in ("PLANNED", "SKIPPED", "ERROR"):
            self.assertTrue(gate.compare_against_baseline({cid: dict(row, status=status)}, baseline))
        self.assertEqual(gate.compare_against_baseline({cid: dict(row, verify_rounds_s=120.0)},
                                                       baseline), [])

    def test_paired_request_telemetry_and_stale_stats(self) -> None:
        turn = gate.parse_perf_lines(SAMPLE_STDERR)["records"][-1]
        stats = {"kv": {"format": "int8", "max_tokens": 8192}, "drafter": {"kind": "dflash2"},
                 "last_request": {"generated_tokens": 64, "decode_s": 0.3752, "spec_rounds": 15}}
        metrics = gate._decode_measurements(stats, turn, "int8")
        self.assertEqual(metrics["decode_tok_s"], round(63 / 0.3752, 2))
        self.assertEqual(metrics["verify_rounds_s"], 15 / 0.3752)
        self.assertEqual(metrics["fitted_ctx_tokens"], 8192)
        self.assertEqual(metrics["spec_rounds"], 15)
        self.assertEqual(metrics["decode_s"], 0.3752)
        self.assertEqual(gate.evaluate_case_floors("paired", metrics), [])
        for key, val in (("decode_s", 0), ("decode_s", 0.38), ("decode_s", float("nan")),
                         ("spec_rounds", -1), ("spec_rounds", True), ("spec_rounds", 0),
                         ("generated_tokens", 63), ("generated_tokens", 1)):
            with self.subTest(key=key, val=val), self.assertRaises(ValueError):
                bad = dict(stats, last_request=dict(stats["last_request"], **{key: val}))
                gate._decode_measurements(bad, turn)
        with self.assertRaises(ValueError):
            gate._decode_measurements(stats, turn, "seal3")
        with self.assertRaises(ValueError):
            gate._decode_measurements(stats, dict(turn, kv_format="seal3"))
        with self.assertRaises(KeyError):
            gate._decode_measurements({"kv": stats["kv"]}, turn)
        for key in ("spec_rounds", "decode_s", "verify_rounds_s"):
            bad = dict(metrics, **{key: metrics[key] * 2})
            self.assertIn("verify_rounds_s", str(gate.evaluate_case_floors("paired", bad)))
        for key in ("generated_tokens", "decode_tok_s"):
            bad = dict(metrics, **{key: metrics[key] * 2})
            self.assertIn("decode_tok_s", str(gate.evaluate_case_floors("paired", bad)))
        ar = dict(stats, last_request=dict(stats["last_request"], spec_rounds=0))
        self.assertNotIn("verify_rounds_s", gate._decode_measurements(ar, dict(turn, accept_rate=0)))
        with_plain = dict(stats, last_request=dict(stats["last_request"], spec_plain_rounds=2))
        plain_metrics = gate._decode_measurements(with_plain, turn, "int8")
        self.assertEqual(plain_metrics["spec_plain_rounds"], 2)
        self.assertEqual(plain_metrics["verify_rounds_s"], 17 / 0.3752)
        self.assertEqual(gate.evaluate_case_floors("paired", plain_metrics), [])
        for bad_plain in (-1, True, "2"):
            with self.assertRaises(ValueError):
                gate._decode_measurements(
                    dict(stats, last_request=dict(stats["last_request"], spec_plain_rounds=bad_plain)),
                    turn,
                )
        rec = gate.parse_perf_lines("[seppia:perf] generated=1 decode=0.100s")["records"][0]
        self.assertEqual(rec["decode_tok_s"], 0)
        self.assertEqual(gate.parse_engine_telemetry("backing=file_mmap")["expert_backing"], "file_mmap")

    def test_merged_subcase_regressions_cannot_hide_behind_minimum(self) -> None:
        cid = "A4_kv_seal4_seal42"
        first = dict(SAMPLE_BASELINE["cases"]["A1_kv_8bit_reuse"], kv_format="seal4",
                     decode_tok_s=100.0)
        second = dict(first, kv_format="seal42", decode_tok_s=200.0)
        pair = gate._merge_two_turn_pair("qwen4_iq4xs", "seal4+seal42", "seal4", first, "seal42", second)
        baseline = dict(SAMPLE_BASELINE, cases={cid: pair})
        self.assertEqual(gate.compare_against_baseline({cid: pair}, baseline), [])
        for changed in (170.0, float("nan")):
            bad = copy.deepcopy(pair)
            bad["sub_cases"]["seal42"]["decode_tok_s"] = changed
            self.assertIn("seal42", str(gate.compare_against_baseline({cid: bad}, baseline)))
        self.assertTrue(gate.compare_against_baseline({cid: dict(pair, sub_cases={})}, baseline))

    def test_cuda_metadata_from_actual_binary_build(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch.object(gate, "collect_hardware_metadata", return_value={}):
            binary = Path(td) / "seppia"
            info = Path(td) / "CMakeFiles/4.2/CMakeCUDACompiler.cmake"
            info.parent.mkdir(parents=True)
            info.write_text('set(CMAKE_CUDA_COMPILER_VERSION "13.4.92")')
            with mock.patch.object(gate.platform, "release", return_value="6.6.1-microsoft-standard-WSL2"):
                self.assertEqual(gate._build_hardware(binary), {"os": "WSL", "cuda_toolkit": "13.4"})

    def test_every_single_violation_fails_closed(self) -> None:
        def clone() -> dict[str, dict]:
            return json.loads(json.dumps(SAMPLE_BASELINE["cases"]))

        # 1. reused_pct < 95%
        c = clone()
        c["A1_kv_8bit_reuse"]["reused_pct"] = 94.1
        self.assertTrue(gate.evaluate_case_floors("A1_kv_8bit_reuse", c["A1_kv_8bit_reuse"]))

        # 2. prefill_tok_s < 0.99x baseline
        c = clone()
        c["A1_kv_8bit_reuse"]["prefill_tok_s"] = 14200.0 * 0.985
        self.assertTrue(any("prefill_tok_s" in f for f in gate.compare_against_baseline(c, SAMPLE_BASELINE)))

        # 3. decode_tok_s < 0.99x baseline
        c = clone()
        c["A1_kv_8bit_reuse"]["decode_tok_s"] = 168.5 * 0.985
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
        self.assertTrue(any("reuse_mode" in f for f in gate.evaluate_case_floors("A5_kv_int8_seal4", merged_r)))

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

    def test_quality_gate_runs_the_server_and_checks_verified_measurements(self) -> None:
        tracks = {
            key: {"status": "completed", "tier": "core", "total": 3, "pass_pct": 66.67,
                  ("solved" if key == "agentic_swe" else "passed"): 2}
            for key in gate.QUALITY_TRACKS
        }
        tracks["multithread"] = {"status": "completed", "c1_agg_tps": 11.0, "c4_agg_tps": 12.0}
        raw = {
            "tracks": tracks,
            "model": {"name": "q4", "quant": "IQ4_XS", "kv_dtype": "int8"},
            "engine": {"name": "seppia", "version": "abcd1234", "drafter": "hybrid"},
            "eval_manifest_sha256": "a" * 64, "receipt_sha256": "b" * 64,
        }
        expected = gate._quality_metrics(raw, "q4", "abcd1234")
        self.assertEqual(expected["truetok_pass_rates"], dict.fromkeys(gate.QUALITY_TRACKS, 2 / 3))
        self.assertEqual((expected["kv_dtype"], expected["drafter"]), ("int8", "hybrid"))
        for model, revision in (("bad", "abcd1234"), ("q4", "bad")):
            with self.assertRaises(ValueError):
                gate._quality_metrics(raw, model, revision)
        for key in gate.QUALITY_TRACKS:
            for field, value in (("status", "skipped"), ("total", 0), ("total", True),
                                 ("pass_pct", 66.66), ("pass_pct", math.nan), ("tier", "full")):
                with self.subTest(key=key, field=field, value=value):
                    broken = copy.deepcopy(raw)
                    broken["tracks"][key][field] = value
                    with self.assertRaises(ValueError):
                        gate._quality_metrics(broken, "q4", "abcd1234")
            for bad in (0.5, None, math.inf, 1.1, True):
                changed = copy.deepcopy(expected)
                changed["truetok_pass_rates"][key] = bad
                self.assertTrue(gate._compare_row("E1", expected, changed,
                                                 gate.DEFAULT_RATCHET_POLICY, require_rates=False))
        for key in ("truetok_counts", "truetok_manifest", "truetok_pass_rates"):
            changed = copy.deepcopy(expected)
            del changed[key]
            self.assertTrue(gate._compare_row("E1", expected, changed,
                                             gate.DEFAULT_RATCHET_POLICY, require_rates=False))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "quality.json"
            paths = {"qwen4_iq4xs": Path("my model.gguf"), "qwen4_dflash2": Path("draft")}
            stats = {"model": "q4", "kv": {"format": "int8"},
                     "batch": {"max": 4},
                     "drafter": {"kind": "hybrid", "label": "Tree-DFlash2 (int8) + Suffix"}}
            plan_ok = {"is_feasible": True, "resolved_kv_format": "int8", "recommended_max_slots": 4,
                       "spec": {"kind": "hybrid"}}
            out.write_text(json.dumps(raw), encoding="utf-8")
            with (
                mock.patch.object(gate, "run_seppia_plan_json", return_value=plan_ok),
                mock.patch.object(gate, "managed_server", return_value=contextlib.nullcontext(
                    ("http://127.0.0.1:8000", Path(tmp)))) as srv,
                mock.patch.object(gate, "_http_json", return_value=stats),
                mock.patch.object(gate.subprocess, "run") as run,
            ):
                self.assertEqual(
                    gate._run_quality(Path("seppia"), paths, 8000, "abcd1234", out),
                    {**expected, "plan_stats_parity_ok": True},
                )
                self.assertEqual(srv.call_args.args[2], ["--drafter-path", "draft"])
                self.assertEqual(run.call_count, 2)
                cmd = run.call_args_list[0].args[0]
                self.assertEqual(cmd[:4], ["truetok", "eval", "--url", "http://127.0.0.1:8000/v1"])
                self.assertEqual(cmd[cmd.index("--model") + 1], "q4")
                self.assertEqual(cmd[cmd.index("--kv-dtype") + 1], "int8")
                self.assertEqual(cmd[cmd.index("--drafter") + 1], "hybrid")
                self.assertEqual(run.call_args.args[0], ["truetok", "verify", str(out)])
                self.assertTrue(all(call.kwargs["check"] for call in run.call_args_list))
                stats["drafter"]["kind"] = "mtp"
                with self.assertRaises(RuntimeError):
                    gate._run_quality(Path("seppia"), paths, 8000, "abcd1234", out)

    def test_binary_digest_changes_on_same_size_replacement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seppia"
            path.write_bytes(b"abc")
            original = gate.binary_digest(path)
            self.assertEqual(original, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
            path.write_bytes(b"abd")
            self.assertNotEqual(gate.binary_digest(path), original)

    def test_tight_pool_must_survive_loading(self) -> None:
        case = "B1_tight_20g_qwen4"
        row = dict(SAMPLE_BASELINE["cases"][case])
        line = "engine: batch pool slots=2 ckpt=1 verify_rows=48 neural=2 suffix=2 kv_pages=512/4096"
        self.assertEqual(gate.parse_engine_telemetry(line), {k: row[k] for k in gate.POOL_FIELDS})
        for corrupted in ("", line + "\n" + line, line.replace("verify_rows=48", "verify_rows=48x"),
                          line.replace("neural=2", "neural=-1"), line.replace("suffix=2", "suffix=2x")):
            self.assertFalse(set(gate.parse_engine_telemetry(corrupted)).intersection(gate.POOL_FIELDS))
        self.assertEqual(gate.evaluate_case_floors(case, row), [])
        collapsed = "engine: batch pool slots=1 ckpt=1 verify_rows=0 neural=0 suffix=0 kv_pages=128/4096"
        current = dict(row, **gate.parse_engine_telemetry(collapsed), server_batch_max=1)
        self.assertTrue(any("multi-slot" in err for err in gate.evaluate_case_floors(case, current)))
        for key in (*gate.POOL_FIELDS, "server_batch_max"):
            for value in (None, True, 0.5, "", -1, 1 << 64):
                with self.subTest(key=key, bad=value):
                    self.assertTrue(gate.evaluate_case_floors(case, {**row, key: value}))
            self.assertTrue(gate.evaluate_case_floors(case, {k: v for k, v in row.items() if k != key}))
        for key in ("pool_slots", "server_batch_max", "neural_slots", "suffix_slots"):
            self.assertTrue(gate.evaluate_case_floors(case, {**row, key: 3}))
        for key in gate.POOL_FIELDS:
            degraded = {**row, key: row[key] - 1}
            for cid in (case, "B2_tight_12g_qwen4"):
                self.assertTrue(any(key in e for e in gate._compare_row(
                    cid, row, degraded, gate.DEFAULT_RATCHET_POLICY, require_rates=True)))

    def test_b1_b2_tight_vram_allowed_warns_fail_closed(self) -> None:
        base_b1 = json.loads(json.dumps(SAMPLE_BASELINE["cases"]["B1_tight_20g_qwen4"]))
        allowed_warns = [
            "auto_embed_host(x1: embeddings placed on pinned host RAM by memory planner)",
            "auto_embed_host(x1)",
        ]
        for cid in ("B1_tight_20g_qwen4", "B2_tight_12g_qwen4", "B3_tight_12g_mistral5"):
            m = dict(base_b1, perf_warns=allowed_warns)
            self.assertEqual(gate.evaluate_case_floors(cid, m), [])

            # spill_mode_gpu_fallback, pruned_unembed_oom, tier_host_disabled MUST fail closed even on B1/B2
            for forbidden_tag in (
                "spill_mode_gpu_fallback",
                "pruned_unembed_oom",
                "tier_host_disabled",
                "pageable_h2d",
                "uncached_lt",
                "dequant_fallback",
            ):
                bad_m = dict(
                    base_b1,
                    perf_warns=[f"auto_embed_host(x1: pinned host); {forbidden_tag}(x1: fallback)"],
                )
                fails = gate.evaluate_case_floors(cid, bad_m)
                self.assertTrue(
                    any(forbidden_tag in f for f in fails),
                    f"{cid}: expected fail-closed on {forbidden_tag}, got {fails}",
                )

            gate_off = dict(base_b1, perf_warns=["decode_graph=OFF(eager_fallback)"])
            self.assertTrue(
                any("decode_graph=OFF" in f for f in gate.evaluate_case_floors(cid, gate_off))
            )

        # Non-tight cases (A1, Z1) MUST fail closed on auto_embed_host
        a1 = json.loads(json.dumps(SAMPLE_BASELINE["cases"]["A1_kv_8bit_reuse"]))
        a1["perf_warns"] = ["auto_embed_host(x1)"]
        self.assertTrue(any("auto_embed_host" in f for f in gate.evaluate_case_floors("A1_kv_8bit_reuse", a1)))
        z1 = {"decode_graph": "ON(replays=32)", "perf_warns": ["auto_embed_host(x1)"]}
        self.assertTrue(any("auto_embed_host" in f for f in gate.evaluate_case_floors("Z1_zero_flag_defaults", z1)))

    def test_b3_mistral5_no_vision_off_and_budgets(self) -> None:
        b3 = gate.build_b3_subcase_args()
        for key, expected_budget in (("mxfp4_24g", "24gb"), ("q4kxl_12g", "12gb")):
            argv = b3[key]
            self.assertNotIn("--vision", argv)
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

    def test_detect_backing_tier_ram_nvme_cgroup_nfs_and_unknown(self) -> None:
        gib = 1024 ** 3
        mounts = (
            "/dev/nvme0n1p2 / ext4 rw,relatime 0 0\n"
            "/dev/nvme1n1p1 /data/models xfs rw,relatime 0 0\n"
            "10.0.0.5:/exports/weights /workspace nfs4 rw,relatime 0 0\n"
            "//nas/share /mnt/cifs cifs rw 0 0\n"
            "sshfs#host:/models /mnt/remote fuse.sshfs rw 0 0\n"
        )
        mem_128g = "MemTotal:       134217728 kB\nMemAvailable:   125829120 kB\n"
        mem_24g = "MemTotal:       33554432 kB\nMemAvailable:   25165824 kB\n"

        # 1. Local NVMe + fits comfortably in host RAM & unbounded cgroup -> ram
        ram = gate.detect_backing_tier(
            Path("/data/models/qwen4.gguf"),
            mounts_text=mounts,
            meminfo_text=mem_128g,
            cgroup_max_text="max\n",
            cgroup_current_text="0\n",
            model_size_bytes=20 * gib,
        )
        self.assertEqual(ram["tier"], "ram")
        self.assertEqual(ram["fs_type"], "xfs")
        self.assertIsNone(ram["cgroup_limit_gib"])

        # 2. Local NVMe + huge host RAM (120 GiB) BUT cgroup memory.max=32 GiB -> nvme_mmap
        cg_spilled = gate.detect_backing_tier(
            Path("/data/models/big95b.gguf"),
            mounts_text=mounts,
            meminfo_text=mem_128g,
            cgroup_max_text=str(32 * gib) + "\n",
            cgroup_current_text=str(2 * gib) + "\n",
            model_size_bytes=48 * gib,
        )
        self.assertEqual(cg_spilled["tier"], "nvme_mmap")
        self.assertIn("cgroup memory.max", cg_spilled["reason"])
        self.assertAlmostEqual(cg_spilled["cgroup_limit_gib"], 32.0, places=2)

        # 3. Local NVMe + unbounded cgroup BUT exceeds host MemAvailable -> nvme_mmap
        host_spilled = gate.detect_backing_tier(
            Path("/data/models/big95b.gguf"),
            mounts_text=mounts,
            meminfo_text=mem_24g,
            cgroup_max_text="max\n",
            cgroup_current_text="0\n",
            model_size_bytes=30 * gib,
        )
        self.assertEqual(host_spilled["tier"], "nvme_mmap")
        self.assertIn("host MemAvailable", host_spilled["reason"])

        # 4. NFS / CIFS / FUSE mounts ALWAYS classify as nfs_mmap
        for remote_p, expected_fs in (
            ("/workspace/qwen4.gguf", "nfs4"),
            ("/mnt/cifs/qwen4.gguf", "cifs"),
            ("/mnt/remote/qwen4.gguf", "fuse.sshfs"),
        ):
            rem = gate.detect_backing_tier(
                Path(remote_p),
                mounts_text=mounts,
                meminfo_text=mem_128g,
                cgroup_max_text="max\n",
                cgroup_current_text="0\n",
                model_size_bytes=10 * gib,
            )
            self.assertEqual(rem["tier"], "nfs_mmap")
            self.assertEqual(rem["fs_type"], expected_fs)

        # 5. Warm reclaimable page cache in a 64 GiB cgroup MUST stay ram (not double-penalized)
        warm_cg = gate.detect_backing_tier(
            Path("/data/models/qwen4.gguf"),
            mounts_text=mounts,
            meminfo_text=mem_128g,
            cgroup_max_text=str(64 * gib) + "\n",
            cgroup_current_text=str(42 * gib) + "\n",
            cgroup_stat_text=f"inactive_file {40 * gib}\nactive_file 0\nfile_dirty 0\nfile_writeback 0\n",
            model_size_bytes=40 * gib,
        )
        self.assertEqual(warm_cg["tier"], "ram")
        self.assertAlmostEqual(warm_cg["effective_ram_gib"], 62.0, places=1)

        # 6. Real /proc/self/cgroup v2 ancestor walk picks tightest nested memory.max
        with tempfile.TemporaryDirectory(prefix="seppia_test_cg_") as tmp_s:
            tmp = Path(tmp_s)
            cg_root = tmp / "cgroup"
            nested = cg_root / "user.slice" / "sfumato.scope"
            nested.mkdir(parents=True)
            (cg_root / "user.slice" / "memory.max").write_text(str(64 * gib) + "\n", encoding="utf-8")
            (nested / "memory.max").write_text(str(24 * gib) + "\n", encoding="utf-8")
            (nested / "memory.current").write_text("0\n", encoding="utf-8")
            proc_cg = tmp / "proc_cgroup"
            proc_cg.write_text("0::/user.slice/sfumato.scope\n", encoding="utf-8")

            walked = gate.detect_backing_tier(
                Path("/data/models/big.gguf"),
                mounts_text=mounts,
                meminfo_text=mem_128g,
                proc_cgroup_path=proc_cg,
                cgroup_root=cg_root,
                model_size_bytes=30 * gib,
            )
            self.assertEqual(walked["tier"], "nvme_mmap")
            self.assertAlmostEqual(walked["cgroup_limit_gib"], 24.0, places=2)

            # Bracketed HuggingFace split-GGUF filenames & broken symlink safety (BUG-4)
            s1 = tmp / "Model-[IQ4_XS]-00001-of-00002.gguf"
            s2 = tmp / "Model-[IQ4_XS]-00002-of-00002.gguf"
            s1.write_bytes(b"a" * 1024)
            s2.write_bytes(b"b" * 2048)
            self.assertEqual(gate._measure_model_bytes(s1), 3072)

            d_model = tmp / "st_model"
            d_model.mkdir()
            (d_model / "weights.safetensors").write_bytes(b"w" * 4096)
            (d_model / "broken_link.safetensors").symlink_to(tmp / "does_not_exist")
            self.assertEqual(gate._measure_model_bytes(d_model), 4096)

        # 7. Missing model size or meminfo on local mount -> unknown
        unk = gate.detect_backing_tier(
            Path("/nonexistent_model_path_12345.gguf"),
            mounts_text=mounts,
            meminfo_text="",
            cgroup_max_text="max\n",
            cgroup_current_text="0\n",
        )
        self.assertEqual(unk["tier"], "unknown")

    def test_ledger_row_formatting_and_append_cli(self) -> None:
        receipt = json.loads(json.dumps(SAMPLE_BASELINE))
        receipt["hardware"]["backing_tier"] = "nvme_mmap"
        receipt["cases"]["A1_kv_8bit_reuse"]["backing_tier"] = "ram"
        receipt["cases"]["B1_tight_20g_qwen4"]["backing_tier"] = "nfs_mmap"
        receipt["failures"] = ["B1_tight_20g_qwen4: synthetic failure"]
        receipt["passed"] = False

        rows_text = gate.format_ledger_row(receipt)
        lines = rows_text.splitlines()
        self.assertEqual(len(lines), len(SAMPLE_BASELINE["cases"]))
        self.assertIn("`backing=ram`", lines[0])
        self.assertIn("`4c2ad6a`", lines[0])
        self.assertIn("RTX 4090 (sm_89, 24 GiB)", lines[0])
        self.assertIn("`kv=int8`", lines[0])
        self.assertIn("14200.0", lines[0])
        self.assertIn("168.5", lines[0])
        self.assertIn("| skipped |", lines[0])
        self.assertNotIn("core=0.8720", lines[0])
        self.assertTrue(lines[0].endswith("| PASS |"))

        e1_line = next(l for l in lines if "E1_mem_leak_and_quality" in l)
        self.assertIn("| core=0.8720 |", e1_line)

        b1_line = next(l for l in lines if "B1_tight_20g_qwen4" in l)
        self.assertIn("`backing=nfs_mmap`", b1_line)
        self.assertTrue(b1_line.endswith("| FAIL |"))

        c1_line = next(l for l in lines if "C1_batch3_kvgrow_identity" in l)
        self.assertIn("`backing=nvme_mmap`", c1_line)

        with tempfile.TemporaryDirectory(prefix="seppia_test_ledger_") as tmp_s:
            tmp = Path(tmp_s)
            ledger = tmp / "bench" / "INDEX.md"
            gate.append_ledger(ledger, receipt)
            first = ledger.read_text(encoding="utf-8")
            self.assertTrue(first.startswith("| Date (UTC) | Tag | SHA | GPU | Backing |"))
            self.assertEqual(first.count("| Date (UTC) | Tag |"), 1)

            gate.append_ledger(ledger, receipt)
            second = ledger.read_text(encoding="utf-8")
            # Header must NOT be duplicated on append
            self.assertEqual(second.count("| Date (UTC) | Tag |"), 1)
            self.assertEqual(len(second.splitlines()), 2 + 2 * len(SAMPLE_BASELINE["cases"]))

            # CLI --dry-run --ledger-row --append-ledger integration
            q4_file = tmp / "qwen4.gguf"
            df_dir = tmp / "dflash2"
            q4_file.write_bytes(b"stub")
            df_dir.mkdir()
            manifest_path = tmp / "manifest.json"
            manifest_path.write_text(
                json.dumps({"qwen4_iq4xs": str(q4_file), "qwen4_dflash2": str(df_dir)}),
                encoding="utf-8",
            )
            cli_ledger = tmp / "cli_ledger.md"
            out_json = tmp / "receipt.json"
            rc = gate.main(
                [
                    "--bin", str(tmp / "seppia"),
                    "--manifest", str(manifest_path),
                    "--tier", "quick",
                    "--allow-missing",
                    "--dry-run",
                    "--out", str(out_json),
                    "--ledger-row",
                    "--append-ledger", str(cli_ledger),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(cli_ledger.is_file())
            cli_text = cli_ledger.read_text(encoding="utf-8")
            self.assertIn("`backing=", cli_text)
            rec = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn(rec["hardware"]["backing_tier"], ("ram", "nvme_mmap", "nfs_mmap", "unknown"))
            self.assertIn("qwen4_iq4xs", rec["backing"])

    def test_adversarial_backing_tier_mounts_cgroups_symlinks_and_ledger(self) -> None:
        gib = 1024 ** 3
        mem_128g = "MemTotal:       134217728 kB\nMemAvailable:   125829120 kB\n"

        # 1. Longest-prefix mount table shadowing + prefix non-collision + escaped spaces + overlay
        shadow_mounts = (
            "/dev/sda1 / ext4 rw 0 0\n"
            "10.0.0.1:/exports /mnt/nfs nfs4 rw 0 0\n"
            "/dev/nvme0n1p1 /mnt/nfs/local xfs rw 0 0\n"
            "/dev/nvme1n1p1 /data ext4 rw 0 0\n"
            "10.0.0.2:/over /data nfs4 rw 0 0\n"
            "//nas/s /mnt/smb cifs rw 0 0\n"
            "sshfs#u@h:/m /mnt/ssh fuse.sshfs rw 0 0\n"
            "overlay /container overlay rw 0 0\n"
            "10.0.0.3:/sp /mnt/my\\040nfs nfs4 rw 0 0\n"
        )
        local_under_nfs = gate.detect_backing_tier(
            Path("/mnt/nfs/local/qwen4.gguf"),
            mounts_text=shadow_mounts,
            meminfo_text=mem_128g,
            cgroup_max_text="max\n",
            model_size_bytes=20 * gib,
        )
        self.assertEqual(local_under_nfs["tier"], "ram")
        self.assertEqual(local_under_nfs["fs_type"], "xfs")
        self.assertEqual(local_under_nfs["mount_point"], "/mnt/nfs/local")

        prefix_sibling = gate.detect_backing_tier(
            Path("/mnt/nfs_other/qwen4.gguf"),
            mounts_text=shadow_mounts,
            meminfo_text=mem_128g,
            cgroup_max_text="max\n",
            model_size_bytes=20 * gib,
        )
        self.assertEqual(prefix_sibling["tier"], "ram")
        self.assertEqual(prefix_sibling["fs_type"], "ext4")

        overmounted = gate.detect_backing_tier(
            Path("/data/qwen4.gguf"),
            mounts_text=shadow_mounts,
            meminfo_text=mem_128g,
            cgroup_max_text="max\n",
            model_size_bytes=20 * gib,
        )
        self.assertEqual(overmounted["tier"], "nfs_mmap")
        self.assertEqual(overmounted["fs_type"], "nfs4")

        escaped_nfs = gate.detect_backing_tier(
            Path("/mnt/my nfs/qwen4.gguf"),
            mounts_text=shadow_mounts,
            meminfo_text=mem_128g,
            cgroup_max_text="max\n",
            model_size_bytes=20 * gib,
        )
        self.assertEqual(escaped_nfs["tier"], "nfs_mmap")

        for path_s, expected_tier, expected_fs, sz in (
            ("/mnt/smb/m.gguf", "nfs_mmap", "cifs", 10 * gib),
            ("/mnt/ssh/m.gguf", "nfs_mmap", "fuse.sshfs", 10 * gib),
            ("/container/m.gguf", "ram", "overlay", 20 * gib),
            ("/container/big.gguf", "nvme_mmap", "overlay", 120 * gib),
        ):
            r = gate.detect_backing_tier(
                Path(path_s),
                mounts_text=shadow_mounts,
                meminfo_text=mem_128g,
                cgroup_max_text="max\n",
                model_size_bytes=sz,
            )
            self.assertEqual(r["tier"], expected_tier, path_s)
            self.assertEqual(r["fs_type"], expected_fs, path_s)

        # 2. Cgroup v2 ancestor tighter than leaf + "max" leaf + path traversal guard + cgroup v1 fallback
        with tempfile.TemporaryDirectory(prefix="seppia_test_adv_cg_") as tmp_s:
            tmp = Path(tmp_s)
            cg_root = tmp / "cg"
            leaf = cg_root / "user.slice" / "app.slice" / "leaf.scope"
            leaf.mkdir(parents=True)
            (cg_root / "user.slice" / "memory.max").write_text(f"{16 * gib}\n", encoding="utf-8")
            (cg_root / "user.slice" / "memory.current").write_text(f"{1 * gib}\n", encoding="utf-8")
            (cg_root / "user.slice" / "app.slice" / "memory.max").write_text(f"{64 * gib}\n", encoding="utf-8")
            (leaf / "memory.max").write_text("max\n", encoding="utf-8")
            proc_cg = tmp / "proc_cg_v2"
            proc_cg.write_text("0::/user.slice/app.slice/leaf.scope\n", encoding="utf-8")

            anc_win = gate.detect_backing_tier(
                Path("/mnt/nfs/local/m.gguf"),
                mounts_text=shadow_mounts,
                meminfo_text=mem_128g,
                proc_cgroup_path=proc_cg,
                cgroup_root=cg_root,
                model_size_bytes=20 * gib,
            )
            self.assertEqual(anc_win["tier"], "nvme_mmap")
            self.assertAlmostEqual(anc_win["cgroup_limit_gib"], 16.0, places=2)

            # Corrupt / traversal /proc/self/cgroup must safely ignore
            proc_bad = tmp / "proc_cg_bad"
            proc_bad.write_text("0::/../../etc\n", encoding="utf-8")
            self.assertEqual(gate._read_cgroup_memory(proc_cgroup_path=proc_bad, cgroup_root=cg_root), (None, None))

            # Cgroup v1 nested memory hierarchy + dirty/writeback stat accounting
            v1_root = tmp / "cg_v1"
            v1_sub = v1_root / "memory" / "docker" / "container42"
            v1_sub.mkdir(parents=True)
            (v1_root / "memory" / "memory.limit_in_bytes").write_text("9223372036854771712\n", encoding="utf-8")
            (v1_sub / "memory.limit_in_bytes").write_text(f"{24 * gib}\n", encoding="utf-8")
            (v1_sub / "memory.usage_in_bytes").write_text(f"{10 * gib}\n", encoding="utf-8")
            (v1_sub / "memory.stat").write_text(
                f"inactive_file {8 * gib}\nactive_file 0\ndirty {2 * gib}\nwriteback 0\n",
                encoding="utf-8",
            )
            proc_v1 = tmp / "proc_cg_v1"
            proc_v1.write_text("4:memory:/docker/container42\n", encoding="utf-8")
            v1_res = gate.detect_backing_tier(
                Path("/mnt/nfs/local/m.gguf"),
                mounts_text=shadow_mounts,
                meminfo_text=mem_128g,
                proc_cgroup_path=proc_v1,
                cgroup_root=v1_root,
                model_size_bytes=18 * gib,
            )
            self.assertEqual(v1_res["tier"], "nvme_mmap")
            self.assertAlmostEqual(v1_res["cgroup_limit_gib"], 24.0, places=2)
            self.assertAlmostEqual(v1_res["effective_ram_gib"], 20.0, places=1)

            # 3. Symlink loops, broken symlinks & glob metacharacters
            loop_a = tmp / "loop_a.gguf"
            loop_b = tmp / "loop_b.gguf"
            loop_a.symlink_to(loop_b)
            loop_b.symlink_to(loop_a)
            self.assertIsNone(gate._measure_model_bytes(loop_a))
            loop_tier = gate.detect_backing_tier(
                loop_a,
                mounts_text=shadow_mounts,
                meminfo_text=mem_128g,
                cgroup_max_text="max\n",
            )
            self.assertEqual(loop_tier["tier"], "unknown")

            broken = tmp / "broken.gguf"
            broken.symlink_to(tmp / "missing_target.gguf")
            self.assertIsNone(gate._measure_model_bytes(broken))

            loop_dir = tmp / "model_dir_loop"
            loop_dir.mkdir()
            (loop_dir / "w.safetensors").write_bytes(b"x" * 2048)
            (loop_dir / "self_loop").symlink_to(loop_dir)
            (loop_dir / "dead.safetensors").symlink_to(tmp / "nope")
            self.assertEqual(gate._measure_model_bytes(loop_dir), 2048)

            # Glob metacharacters: [], *, ? in split GGUF name must NOT match unrelated shards
            g1 = tmp / "model[v1]*(q)?-00001-of-00002.gguf"
            g2 = tmp / "model[v1]*(q)?-00002-of-00002.gguf"
            decoy = tmp / "modelX-00002-of-00002.gguf"
            g1.write_bytes(b"1" * 1000)
            g2.write_bytes(b"2" * 2500)
            decoy.write_bytes(b"9" * 9999)
            self.assertEqual(gate._measure_model_bytes(g1), 3500)

            # 4. Ledger edge cases: whitespace-only, missing trailing newline, CRLF, missing/adversarial fields
            ws_ledger = tmp / "ws_ledger.md"
            ws_ledger.write_text("   \n\n", encoding="utf-8")
            minimal_receipt: dict[str, object] = {"passed": True}
            gate.append_ledger(ws_ledger, minimal_receipt)
            ws_txt = ws_ledger.read_text(encoding="utf-8")
            self.assertTrue(ws_txt.startswith("| Date (UTC) | Tag |"))
            self.assertEqual(len(ws_txt.splitlines()), 3)
            self.assertEqual(ws_txt.splitlines()[-1].count("|"), 12)

            no_nl_ledger = tmp / "no_nl.md"
            no_nl_ledger.write_text("# Bench Log\n" + gate.LEDGER_HEADER + "| row0 |", encoding="utf-8")
            gate.append_ledger(no_nl_ledger, minimal_receipt)
            no_nl_lines = no_nl_ledger.read_text(encoding="utf-8").splitlines()
            self.assertEqual(no_nl_lines[-2], "| row0 |")
            self.assertIn("| `summary` |", no_nl_lines[-1])

            crlf_ledger = tmp / "crlf.md"
            crlf_ledger.write_bytes((gate.LEDGER_HEADER.replace("\n", "\r\n")).encode("utf-8"))
            gate.append_ledger(crlf_ledger, minimal_receipt)
            self.assertEqual(len(crlf_ledger.read_text(encoding="utf-8").splitlines()), 3)

            adversarial_receipt = {
                "recorded_utc": "2026-12-20T00:00:00Z",
                "tag": "v0.8.2|rc1\n",
                "git_sha": "abc|def",
                "hardware": {"gpu_name": "RTX|4090\nPro", "cc": "sm_89", "vram_gib": True},
                "cases": {
                    "A1": {
                        "model_id": "m|1",
                        "prefill_tok_s": True,
                        "decode_tok_s": float("inf"),
                        "truetok_core_score": float("nan"),
                    },
                    "A2": {
                        "prefill_tok_s": float("nan"),
                        "decode_tok_s": False,
                        "truetok_core_score": True,
                    },
                },
                "failures": "malformed_not_a_list",
                "passed": True,
            }
            adv_rows = gate.format_ledger_row(adversarial_receipt).splitlines()
            self.assertEqual(len(adv_rows), 2)
            for row in adv_rows:
                self.assertEqual(row.count("|"), 12, row)
                self.assertNotIn("1 GiB", row)
                self.assertNotIn("core=1.0000", row)
                self.assertNotIn("core=nan", row)
                self.assertNotIn("inf", row)
                self.assertIn("| - | - | skipped |", row)

    def test_z1_zero_flag_parity_and_l1_long_ctx_hooks(self) -> None:
        self.assertEqual(gate.assert_zero_tuning_flags([]), [])
        self.assertEqual(gate.assert_zero_tuning_flags(["--host", "127.0.0.1", "--port", "8080"]), [])
        bad_flags = gate.assert_zero_tuning_flags(["--quant", "kv=fp8", "--ctx=1048576", "--vram-budget", "20gb"])
        self.assertEqual(bad_flags, ["--quant", "--ctx=1048576", "--vram-budget"])

        plan_ok = {
            "is_feasible": True,
            "resolved_kv_format": "fp8",
            "recommended_max_slots": 4,
            "has_spilled_experts": True,
            "elastic_layers": 40,
            "spec": {
                "kind": "dflash2",
                "drafter_format": "int8",
                "max_verify_nodes": 8,
            },
        }
        stats_ok = {
            "kv": {"format": "fp8", "mapped_pages": 64, "reserved_pages": 4096, "max_tokens": 65536},
            "last_request": {"generated_tokens": 64, "spec_rounds": 15, "decode_s": 0.3752},
            "batch": {"current": 0, "max": 4},
            "drafter": {
                "kind": "dflash2",
                "format": "int8",
                "max_verify_nodes": 8,
                "workspace_bytes": 16 * 1024 * 1024,
            },
            "spill": {
                "active": True,
                "mode": "hybrid",
                "hit_pct": 94.5,
                "elastic_layers": 40,
                "min_layer_live_slots": 256,
                "max_layer_slots": 256,
            },
            "perf_gates": {
                "decode_graph": "ON(replays=64)",
                "spec_graph": "ON(replays=16)",
                "l2_hints": "ON",
                "fallback_notes": [],
            },
        }
        self.assertEqual(gate.validate_plan_vs_stats_parity(plan_ok, stats_ok), [])

        # Mutation checks: every parity mismatch MUST fail closed
        bad_kv = json.loads(json.dumps(stats_ok))
        bad_kv["kv"]["format"] = "int8"
        self.assertTrue(any("kv.format" in e for e in gate.validate_plan_vs_stats_parity(plan_ok, bad_kv)))

        bad_dfmt = json.loads(json.dumps(stats_ok))
        bad_dfmt["drafter"]["format"] = "int4"
        self.assertTrue(any("drafter.format" in e for e in gate.validate_plan_vs_stats_parity(plan_ok, bad_dfmt)))

        bad_nodes = json.loads(json.dumps(stats_ok))
        bad_nodes["drafter"]["max_verify_nodes"] = 4
        self.assertTrue(any("max_verify_nodes" in e for e in gate.validate_plan_vs_stats_parity(plan_ok, bad_nodes)))

        bad_el = json.loads(json.dumps(stats_ok))
        bad_el["spill"]["elastic_layers"] = 16
        self.assertTrue(any("elastic_layers" in e for e in gate.validate_plan_vs_stats_parity(plan_ok, bad_el)))

        bad_batch = json.loads(json.dumps(stats_ok))
        bad_batch["batch"]["max"] = 8
        self.assertTrue(any("batch.max" in e for e in gate.validate_plan_vs_stats_parity(plan_ok, bad_batch)))

        # Extended perf line parsing (cpu_misses, promotions, m_cross)
        ext_stderr = (
            "[seppia:perf] decode_graph=ON(replays=32) spec_graph=ON(replays=8) l2_hints=ON "
            "kv_format=fp8 spill_mode=hybrid spill_hit=94.2% cpu_misses=12 promotions=5 m_cross=48 "
            "reuse=extend reused=2000 prefilled=48 generated=64 accept=4.10/rnd "
            "prefill=0.010s decode=0.350s ttft=0.012s total=0.360s\n"
        )
        rec = gate.parse_perf_lines(ext_stderr)["records"][0]
        self.assertEqual(rec["cpu_misses"], 12)
        self.assertEqual(rec["promotions"], 5)
        self.assertEqual(rec["crossover_tokens"], 48)
        self.assertAlmostEqual(rec["spill_hit_pct"], 94.2, places=1)

        parsed_stats = gate.parse_server_stats(stats_ok)
        self.assertEqual(parsed_stats["l2_hints"], "ON")
        self.assertEqual(parsed_stats["drafter_format"], "int8")
        self.assertEqual(parsed_stats["drafter_max_verify_nodes"], 8)
        self.assertEqual(parsed_stats["spill_elastic_layers"], 40)
        self.assertEqual(parsed_stats["min_layer_live_slots"], 256)
        self.assertEqual(parsed_stats["max_layer_slots"], 256)

        # Elastic shrink bound: tight single-step passes, 2x overshrink fails
        mib = 1024 * 1024
        ok_shrink, lim = gate.check_elastic_shrink_bound(
            released_moe_bytes=128 * mib + 4 * mib,
            deficit_bytes=128 * mib,
            per_plane_stride_bytes=[2 * mib, 2 * mib],
            granularity_bytes=2 * mib,
        )
        self.assertTrue(ok_shrink)
        self.assertEqual(lim, 132 * mib)
        bad_shrink, _ = gate.check_elastic_shrink_bound(
            released_moe_bytes=256 * mib,
            deficit_bytes=128 * mib,
            per_plane_stride_bytes=[2 * mib, 2 * mib],
            granularity_bytes=2 * mib,
        )
        self.assertFalse(bad_shrink)

        # Floor evaluation catches degraded spill_hit_pct, failed regrow, l2_hints=OFF, parity mismatch
        z1_bad = {
            "zero_tuning_flags_ok": False,
            "forbidden_tuning_flags": ["--quant"],
            "plan_stats_parity_errors": ["drafter.format mismatch"],
            "require_l2_hints": True,
            "l2_hints": "OFF(disabled)",
            "decode_graph": "ON(replays=10)",
            "perf_warns": ["pageable_h2d(x1)"],
        }
        z1_fails = "\n".join(gate.evaluate_case_floors("Z1_zero_flag_defaults", z1_bad))
        self.assertIn("forbidden tuning flags", z1_fails)
        self.assertIn("plan --json != /v1/stats", z1_fails)
        self.assertIn("l2_hints", z1_fails)
        self.assertIn("non-zero perf warnings", z1_fails)

        l1_bad = {
            "decode_graph": "ON(replays=10)",
            "min_spill_hit_pct": 85.0,
            "spill_hit_pct": 52.7,
            "regrow_recovered": False,
            "elastic_shrink_within_bound": False,
            "perf_warns": [],
        }
        l1_fails = "\n".join(gate.evaluate_case_floors("L1_long_ctx_kv_grow", l1_bad))
        self.assertIn("spill_hit_pct=52.70% < floor 85.0%", l1_fails)
        self.assertIn("failed to regrow", l1_fails)
        self.assertIn("exceeded single-step granularity bound", l1_fails)

        # Mocked Z1_zero_flag_defaults _run_case E2E verifies zero tuning flags passed to both plan & serve
        z1_spec = next(s for s in gate.CASE_SPECS if s["id"] == "Z1_zero_flag_defaults")
        seen_serve_args: list[str] = []

        @contextlib.contextmanager
        def fake_z1_server(_bin: Path, _model: Path, extra: list[str], _port: int, **_kw):
            seen_serve_args.extend(extra)
            with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as tf:
                tf.write(SAMPLE_STDERR.replace("kv_format=int8", "kv_format=fp8"))
                p = Path(tf.name)
            try:
                yield "http://127.0.0.1:19998", p
            finally:
                p.unlink(missing_ok=True)

        with (
            mock.patch.object(gate, "managed_server", fake_z1_server),
            mock.patch.object(
                gate.subprocess,
                "run",
                return_value=mock.Mock(returncode=0, stdout=json.dumps(plan_ok), stderr=""),
            ),
            mock.patch.object(gate, "_chat_completion", return_value="ok"),
            mock.patch.object(gate, "_http_json", return_value=stats_ok),
        ):
            z1_res = gate._run_case(
                z1_spec,
                seppia_bin=Path("seppia"),
                manifest={"qwen4_iq4xs": Path("q4.gguf")},
                port=19998,
                with_nsys=False,
                with_truetok=False,
            )
        self.assertEqual(seen_serve_args, [])
        self.assertTrue(z1_res["zero_tuning_flags_ok"])
        self.assertEqual(z1_res["verify_rounds_s"], 15 / 0.3752)
        self.assertEqual(z1_res["fitted_ctx_tokens"], 65536)
        self.assertEqual(z1_res["plan_stats_parity_errors"], [])
        self.assertEqual(gate.evaluate_case_floors("Z1_zero_flag_defaults", z1_res), [])

    def test_v26_balloon_sm80_and_sampled_grammar_helpers(self) -> None:
        for leave_mib in (12288, 16384):
            cmd = gate.build_vram_balloon_profile_cmd(
                ["./seppia", "bench", "m.gguf"],
                leave_mib=leave_mib,
                balloon_bin=Path("build/sm89/vram_balloon"),
                ram_cap="32G",
                warm_max_write_mb=64.0,
            )
            self.assertIn("--vram-leave-mib", cmd)
            self.assertEqual(cmd[cmd.index("--vram-leave-mib") + 1], str(leave_mib))
            self.assertIn("--ram-cap", cmd)
            self.assertIn("--warm-max-write-mb", cmd)
            self.assertEqual(cmd[-3:], ["./seppia", "bench", "m.gguf"])

        with self.assertRaises(ValueError):
            gate.build_vram_balloon_profile_cmd(
                ["./seppia"], leave_mib=0, balloon_bin=Path("vram_balloon")
            )

        with tempfile.TemporaryDirectory(prefix="seppia_sm80_") as tmp_s:
            df = Path(tmp_s) / "dflash2"
            df.mkdir()
            sm80_args = gate.build_sm80_qwen4_gate_args({"qwen4_dflash2": df}, cc="sm_80")
            self.assertEqual(sm80_args, ["--drafter", "dflash2", "--drafter-path", str(df)])
            self.assertEqual(gate.assert_zero_tuning_flags(sm80_args), [])

        with self.assertRaises(ValueError):
            gate.build_sm80_qwen4_gate_args({}, cc="sm_50")

        ok_perf = {"mega_graph": "OFF(constraint)"}
        ok_stats = {"perf_gates": {"fallback_notes": []}}
        self.assertEqual(gate.validate_sampled_grammar_gate(ok_perf, ok_stats), [])

        bad_perf = {"mega_graph": "OFF(unsupported)"}
        bad_stats = {"perf_gates": {"fallback_notes": [{"tag": "grammar_fallback", "count": 1}]}}
        errs = gate.validate_sampled_grammar_gate(bad_perf, bad_stats)
        self.assertEqual(len(errs), 2)
        self.assertTrue(any("OFF(constraint)" in e for e in errs))
        self.assertTrue(any("fallback_notes" in e for e in errs))
        floor_fails = gate.evaluate_case_floors(
            "Z1_zero_flag_defaults", {"sampled_grammar_errors": errs, "perf_warns": []}
        )
        self.assertTrue(any("sampled-grammar gate failed" in f for f in floor_fails))

    def test_c2_c3_batch_matrix_floors_and_forbidden_warns(self) -> None:
        pr_ids = [s["id"] for s in gate.select_cases("pr")]
        self.assertIn("C2_batch_matrix_nemochonk", pr_ids)
        self.assertIn("C3_batch_matrix_qwen", pr_ids)
        rel_ids = [s["id"] for s in gate.select_cases("release")]
        self.assertIn("C2_batch_matrix_nemochonk", rel_ids)
        self.assertIn("C3_batch_matrix_qwen", rel_ids)

        good = {
            "model_id": "mistral5_mxfp4",
            "requested_slots": 4,
            "actual_slots": 4,
            "concurrency_levels": [2, 3, 4],
            "serve_identity_pass": True,
            "serve_identity_checks": {
                "repeat": "PASS",
                "post_batch_solo": "PASS",
                "long_prompt": "PASS",
                "tools": "PASS",
                "long_determinism": "PASS",
                "long_ctx_math": "PASS",
                "strict_perf": "PASS",
                "batch_c2": "PASS",
                "batch_c3": "PASS",
                "batch_c4": "PASS",
            },
            "require_spec_graph": True,
            "decode_graph": "ON(replays=96)",
            "spec_graph": "ON(replays=48)",
            "c2_accept_rate": 1.72,
            "post_c4_c2_accept_rate": 1.68,
            "perf_warns": [],
        }

        for cid in ("C2_batch_matrix_nemochonk", "C3_batch_matrix_qwen"):
            self.assertEqual(gate.evaluate_case_floors(cid, good), [])

            # Must fail closed on every forbidden MTP/dequant fallback tag
            for bad_tag in (
                "mtp_q4_head_row_major",
                "mtp_slot_eager",
                "mtp_q4_head_oom",
                "dequant_fallback",
            ):
                bad_w = dict(good, perf_warns=[f"{bad_tag}(x1: fallback)"])
                fails = gate.evaluate_case_floors(cid, bad_w)
                self.assertTrue(any(bad_tag in f for f in fails), f"{cid}: expected failure for {bad_tag}")

            # Must fail closed if C=2 neural MTP is inactive (accept <= 1.0)
            bad_c2 = dict(good, c2_accept_rate=1.0)
            self.assertTrue(any("c2_accept_rate" in f for f in gate.evaluate_case_floors(cid, bad_c2)))

            # Must fail closed if C=4 cooldown poisons post-C=4 C=2 MTP
            bad_post = dict(good, post_c4_c2_accept_rate=1.0)
            self.assertTrue(
                any("post_c4_c2_accept_rate" in f for f in gate.evaluate_case_floors(cid, bad_post))
            )

            # Must fail closed if spec_graph is N/A or OFF
            bad_sg = dict(good, spec_graph="N/A")
            self.assertTrue(any("spec_graph" in f for f in gate.evaluate_case_floors(cid, bad_sg)))

            # Must fail closed on slot mismatch or serve identity failure
            self.assertTrue(
                any("actual_slots" in f for f in gate.evaluate_case_floors(cid, dict(good, actual_slots=2)))
            )
            self.assertTrue(
                any(
                    "check_serve_identity" in f
                    for f in gate.evaluate_case_floors(cid, dict(good, serve_identity_pass=False))
                )
            )

        # C2 allows auto_embed_host on tight 24 GB spilled GPU, but still rejects forbidden tags
        c2_embed = dict(good, perf_warns=["auto_embed_host(x1: pinned host)"])
        self.assertEqual(gate.evaluate_case_floors("C2_batch_matrix_nemochonk", c2_embed), [])
        c2_mixed = dict(good, perf_warns=["auto_embed_host(x1); mtp_q4_head_row_major(x1)"])
        self.assertTrue(
            any("mtp_q4_head_row_major" in f for f in gate.evaluate_case_floors("C2_batch_matrix_nemochonk", c2_mixed))
        )
        # C3 does NOT allow auto_embed_host
        self.assertTrue(
            any("auto_embed_host" in f for f in gate.evaluate_case_floors("C3_batch_matrix_qwen", c2_embed))
        )

    def test_c2_batch_matrix_runner_sweeps_c2_c4_c2(self) -> None:
        with tempfile.TemporaryDirectory(prefix="seppia_test_c2_") as tmp_s:
            log_path = Path(tmp_s) / "srv.log"
            log_path.write_text("", encoding="utf-8")
            events: list[str] = []

            @contextlib.contextmanager
            def fake_server(_bin: Path, _model: Path, extra: list[str], _port: int):
                self.assertIn("--max-batch", extra)
                self.assertEqual(extra[extra.index("--max-batch") + 1], "4")
                self.assertIn("--kv-grow", extra)
                yield "http://127.0.0.1:19998", log_path

            def fake_chat(_url: str, _prompt: str, max_tokens: int = 96) -> str:
                events.append("c2_chat")
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(
                        "[seppia:perf] decode_graph=ON(replays=40) spec_graph=ON(replays=38) "
                        "kv_format=fp8 reuse=none reused=0 prefilled=40 generated=96 "
                        "accept=0.72/rnd prefill=0.050s decode=1.200s ttft=0.060s total=1.250s\n"
                    )
                return "deterministic reply"

            def fake_run(cmd: list[str], **_kwargs):
                if len(cmd) >= 2 and cmd[1] == "plan":
                    events.append("plan")
                    return mock.Mock(
                        returncode=0,
                        stdout=json.dumps({"is_feasible": True, "recommended_max_slots": 4}),
                        stderr="",
                    )
                events.append("check_serve_identity_c4")
                self.assertIn("--concurrency-levels", cmd)
                self.assertEqual(cmd[cmd.index("--concurrency-levels") + 1], "2,3,4")
                self.assertNotIn("--allow-top2-tie", cmd)
                json_out = Path(cmd[cmd.index("--json") + 1])
                json_out.write_text(
                    json.dumps(
                        {
                            "checks": {
                                "repeat": "PASS",
                                "post_batch_solo": "PASS",
                                "long_prompt": "PASS",
                                "tools": "PASS",
                                "long_determinism": "PASS",
                                "long_ctx_math": "PASS",
                                "strict_perf": "PASS",
                                "batch_c2": "PASS",
                                "batch_c3": "PASS",
                                "batch_c4": "PASS",
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                return mock.Mock(returncode=0, stdout="", stderr="")

            def fake_http_json(_url: str, _payload=None, timeout_s: float = 10.0):
                events.append("get:stats")
                return {
                    "batch": {"current": 0, "max": 4},
                    "perf_gates": {
                        "decode_graph": "ON(replays=120)",
                        "spec_graph": "ON(replays=80)",
                        "fallback_notes": [],
                    },
                }

            c2_spec = next(s for s in gate.CASE_SPECS if s["id"] == "C2_batch_matrix_nemochonk")
            manifest = {"mistral5_mxfp4": Path("nemochonk")}
            with (
                mock.patch.object(gate, "managed_server", fake_server),
                mock.patch.object(gate, "_chat_completion", fake_chat),
                mock.patch.object(gate.subprocess, "run", fake_run),
                mock.patch.object(gate, "_http_json", fake_http_json),
            ):
                res = gate._run_case(
                    c2_spec,
                    seppia_bin=Path("seppia"),
                    manifest=manifest,
                    port=19998,
                    with_nsys=False,
                    with_truetok=False,
                )

            self.assertEqual(
                events,
                ["plan", "c2_chat", "c2_chat", "check_serve_identity_c4", "c2_chat", "c2_chat", "get:stats"],
            )
            self.assertEqual(res["actual_slots"], 4)
            self.assertAlmostEqual(res["c2_accept_rate"], 1.72, places=2)
            self.assertAlmostEqual(res["post_c4_c2_accept_rate"], 1.72, places=2)
            self.assertEqual(gate.evaluate_case_floors("C2_batch_matrix_nemochonk", res), [])

    def test_c2_and_c3_never_pass_allow_top2_tie(self) -> None:
        for cid, spilled in (
            ("C2_batch_matrix_nemochonk", True),
            ("C2_batch_matrix_nemochonk", False),
            ("C3_batch_matrix_qwen", True),
        ):
            with self.subTest(cid=cid, spilled=spilled), tempfile.TemporaryDirectory(prefix="seppia_test_tie_") as tmp_s:
                log_path = Path(tmp_s) / "srv.log"
                log_path.write_text("", encoding="utf-8")
                seen_cmds: list[list[str]] = []

                @contextlib.contextmanager
                def fake_server(_bin: Path, _model: Path, _extra: list[str], _port: int):
                    yield "http://127.0.0.1:19997", log_path

                def fake_chat(_url: str, _prompt: str, max_tokens: int = 96) -> str:
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(
                            "[seppia:perf] decode_graph=ON(replays=10) spec_graph=ON(replays=10) "
                            "kv_format=fp8 reuse=none reused=0 prefilled=40 generated=96 "
                            "accept=1.50/rnd prefill=0.050s decode=0.500s ttft=0.060s total=0.550s\n"
                        )
                    return "ok"

                def fake_run(cmd: list[str], **_kwargs):
                    if len(cmd) >= 2 and cmd[1] == "plan":
                        return mock.Mock(
                            returncode=0,
                            stdout=json.dumps({
                                "is_feasible": True,
                                "recommended_max_slots": 4,
                                "has_spilled_experts": spilled,
                            }),
                            stderr="",
                        )
                    seen_cmds.append(list(cmd))
                    json_out = Path(cmd[cmd.index("--json") + 1])
                    json_out.write_text(json.dumps({"checks": {"repeat": "PASS"}}), encoding="utf-8")
                    return mock.Mock(returncode=0, stdout="", stderr="")

                def fake_http_json(_url: str, _payload=None, timeout_s: float = 10.0):
                    return {
                        "batch": {"current": 0, "max": 4},
                        "perf_gates": {"decode_graph": "ON(replays=10)", "spec_graph": "ON(replays=10)", "fallback_notes": []},
                    }

                with (
                    mock.patch.object(gate, "managed_server", fake_server),
                    mock.patch.object(gate, "_chat_completion", fake_chat),
                    mock.patch.object(gate.subprocess, "run", fake_run),
                    mock.patch.object(gate, "_http_json", fake_http_json),
                ):
                    gate._run_batch_matrix_case(
                        Path("seppia"), Path("model"), [], 19997, "m", cid,
                    )
                self.assertEqual(len(seen_cmds), 1)
                self.assertNotIn("--allow-top2-tie", seen_cmds[0], seen_cmds[0])

    def test_v083_harness_fixes_mtp_qproj_spec_decode_na_and_e1_single_prompt(self) -> None:
        self.assertFalse(gate._is_language_q_proj_key("mtp.layers.0.self_attn.q_proj.weight"))
        self.assertFalse(gate._is_language_q_proj_key("dspark.layers.0.self_attn.q_proj.weight"))
        self.assertTrue(
            gate._is_language_q_proj_key("model.language_model.layers.11.self_attn.q_proj.weight")
        )

        spec_only = {
            "decode_graph": "N/A",
            "spec_graph": "ON(replays=16)",
            "perf_warns": [],
        }
        self.assertEqual(gate.evaluate_case_floors("A3_kv_seal2_1m", spec_only), [])
        bad_off = dict(spec_only, decode_graph="OFF(cudaErrorMemoryAllocation)")
        self.assertTrue(any("decode_graph" in f for f in gate.evaluate_case_floors("A3_kv_seal2_1m", bad_off)))
        bad_both_na = {"decode_graph": "N/A", "spec_graph": "N/A", "perf_warns": []}
        self.assertTrue(any("decode_graph" in f for f in gate.evaluate_case_floors("A3_kv_seal2_1m", bad_both_na)))

        e1_spec = next(s for s in gate.CASE_SPECS if s["id"] == "E1_mem_leak_and_quality")
        seen_cmds: list[list[str]] = []
        with tempfile.TemporaryDirectory(prefix="seppia_test_e1_") as tmp_s:
            tmp = Path(tmp_s)
            missing_tmpdir = tmp / "nested_tmpdir"

            def fake_run(cmd: list[str], **_kw):
                seen_cmds.append(list(cmd))
                if any("profile_mem.py" in str(a) for a in cmd):
                    out_p = Path(cmd[cmd.index("--json") + 1])
                    out_p.write_text(
                        json.dumps({"runs": [{"vram_leak_mb": 0.0, "orphan_count": 0, "peak_fds": 10}]}),
                        encoding="utf-8",
                    )
                elif any("profile_nsys.sh" in str(a) for a in cmd):
                    self.assertTrue(missing_tmpdir.is_dir())
                    prefix = Path(cmd[cmd.index("-o") + 1])
                    Path(f"{prefix}.sqlite").write_bytes(b"sqlite")
                return mock.Mock(returncode=0, stdout="", stderr="")

            with (
                mock.patch.dict(gate.os.environ, {"TMPDIR": str(missing_tmpdir)}),
                mock.patch.object(gate.subprocess, "run", side_effect=fake_run),
            ):
                res = gate._run_case(
                    e1_spec,
                    seppia_bin=Path("seppia"),
                    manifest={"qwen4_iq4xs": tmp / "q4.gguf", "qwen4_dflash2": tmp / "df"},
                    port=19998,
                    with_nsys=True,
                    with_truetok=False,
                )
            self.assertTrue(res["nsys_checked"])
            nsys_cmd = next(c for c in seen_cmds if any("profile_nsys.sh" in a for a in c))
            self.assertIn("--concurrency", nsys_cmd)
            self.assertEqual(nsys_cmd[nsys_cmd.index("--concurrency") + 1], "1")
            self.assertIn("--requests", nsys_cmd)
            self.assertEqual(nsys_cmd[nsys_cmd.index("--requests") + 1], "1")

    def test_c1_c2_forward_allow_fallback_notes_to_serve_identity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="seppia_test_fwd_notes_") as tmp_s:
            log_path = Path(tmp_s) / "srv.log"
            log_path.write_text("", encoding="utf-8")
            seen_cmds: list[list[str]] = []

            @contextlib.contextmanager
            def fake_server(_bin: Path, _model: Path, _extra: list[str], _port: int):
                yield "http://127.0.0.1:19997", log_path

            def fake_chat(_url: str, _prompt: str, max_tokens: int = 96) -> str:
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(
                        "[seppia:perf] decode_graph=ON(replays=10) spec_graph=ON(replays=10) "
                        "kv_format=fp8 reuse=none reused=0 prefilled=40 generated=96 "
                        "accept=0.72/rnd prefill=0.050s decode=1.200s ttft=0.060s total=1.250s\n"
                    )
                return "ok"

            def fake_run(cmd: list[str], **_kwargs):
                seen_cmds.append(list(cmd))
                if len(cmd) >= 2 and cmd[1] == "plan":
                    return mock.Mock(
                        returncode=0,
                        stdout=json.dumps({"is_feasible": True, "recommended_max_slots": 4}),
                        stderr="",
                    )
                if "--json" in cmd:
                    Path(cmd[cmd.index("--json") + 1]).write_text(
                        json.dumps({"checks": {"repeat": "PASS"}}), encoding="utf-8"
                    )
                return mock.Mock(returncode=0, stdout="", stderr="")

            def fake_http_json(_url: str, _payload=None, timeout_s: float = 10.0):
                return {
                    "batch": {"current": 0, "max": 4},
                    "perf_gates": {
                        "decode_graph": "N/A",
                        "spec_graph": "ON(replays=20)",
                        "fallback_notes": [{"tag": "auto_embed_host", "count": 1}],
                    },
                }

            c2_spec = next(s for s in gate.CASE_SPECS if s["id"] == "C2_batch_matrix_nemochonk")
            with (
                mock.patch.object(gate, "managed_server", fake_server),
                mock.patch.object(gate, "_chat_completion", fake_chat),
                mock.patch.object(gate.subprocess, "run", fake_run),
                mock.patch.object(gate, "_http_json", fake_http_json),
            ):
                gate._run_case(
                    c2_spec,
                    seppia_bin=Path("seppia"),
                    manifest={"mistral5_mxfp4": Path("nemochonk")},
                    port=19997,
                    with_nsys=False,
                    with_truetok=False,
                )

            id_cmd = next(c for c in seen_cmds if any("check_serve_identity.py" in str(a) for a in c))
            self.assertIn("--allow-fallback-note", id_cmd)
            self.assertIn("auto_embed_host", id_cmd)

    def test_batch_matrix_concurrency_levels(self) -> None:
        self.assertEqual(gate.batch_matrix_concurrency_levels(4), (2, 3, 4))
        self.assertEqual(gate.batch_matrix_concurrency_levels(6), (2, 3, 4))
        self.assertEqual(gate.batch_matrix_concurrency_levels(8), (2, 3, 4, 8))
        self.assertEqual(gate.batch_matrix_concurrency_levels(15), (2, 3, 4, 8))
        self.assertEqual(gate.batch_matrix_concurrency_levels(16), (2, 3, 4, 8, 16))
        self.assertEqual(gate.batch_matrix_concurrency_levels(64), (2, 3, 4, 8, 16))
        self.assertEqual(gate.batch_matrix_concurrency_levels(12, min_floor=8), (2, 3, 4, 8))

        for bad in (0, 2, 3):
            with self.assertRaises(RuntimeError):
                gate.batch_matrix_concurrency_levels(bad, min_floor=4)
        for bad_hi in (4, 7):
            with self.assertRaises(RuntimeError):
                gate.batch_matrix_concurrency_levels(bad_hi, min_floor=8)

    def test_batch_matrix_baseline_upgrade_requested_slots(self) -> None:
        pol = gate.merge_ratchet_policy()
        for cid in ("C2_batch_matrix_nemochonk", "C3_batch_matrix_qwen"):
            base_4 = {"status": "RUN", "model_id": "m", "requested_slots": 4}
            cur_16 = {"status": "RUN", "model_id": "m", "requested_slots": 16}
            self.assertEqual(gate._compare_row(cid, base_4, cur_16, pol, require_rates=False), [])

            base_16 = {"status": "RUN", "model_id": "m", "requested_slots": 16}
            cur_8 = {"status": "RUN", "model_id": "m", "requested_slots": 8}
            fails = gate._compare_row(cid, base_16, cur_8, pol, require_rates=False)
            self.assertTrue(any("requested_slots" in f for f in fails), fails)

        c1_base = {"status": "RUN", "model_id": "qwen4_iq4xs", "requested_slots": 3}
        c1_cur = {"status": "RUN", "model_id": "qwen4_iq4xs", "requested_slots": 4}
        c1_fails = gate._compare_row("C1_batch3_kvgrow_identity", c1_base, c1_cur, pol, require_rates=False)
        self.assertTrue(any("requested_slots" in f for f in c1_fails), c1_fails)

    def test_run_batch_matrix_case_plan_flags_nvme_and_floors(self) -> None:
        c2_spec = next(s for s in gate.CASE_SPECS if s["id"] == "C2_batch_matrix_nemochonk")
        c3_spec = next(s for s in gate.CASE_SPECS if s["id"] == "C3_batch_matrix_qwen")
        for spec in (c2_spec, c3_spec):
            self.assertNotIn("enable_tools", spec)
            self.assertEqual(
                spec["serve_identity_flags"],
                ("--long-prompt", "--tools", "--long-determinism", "--long-ctx-math", "--strict-perf"),
            )

        with tempfile.TemporaryDirectory(prefix="seppia_test_bm_full_") as tmp_s:
            log_path = Path(tmp_s) / "srv.log"

            def run_mocked(
                *,
                spec: dict,
                manifest: dict,
                plan_doc: dict,
                vram_gib: float,
                backing_tier: str,
                actual_slots: int,
            ):
                log_path.write_text("", encoding="utf-8")
                seen_server_extra: list[str] = []
                seen_cmds: list[list[str]] = []

                @contextlib.contextmanager
                def fake_server(_bin: Path, _model: Path, extra: list[str], _port: int):
                    seen_server_extra[:] = list(extra)
                    yield "http://127.0.0.1:19996", log_path

                def fake_chat(_url: str, _prompt: str, max_tokens: int = 96) -> str:
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(
                            "[seppia:perf] decode_graph=ON(replays=40) spec_graph=ON(replays=38) "
                            "kv_format=fp8 reuse=none reused=0 prefilled=40 generated=96 "
                            "accept=0.72/rnd prefill=0.050s decode=1.200s ttft=0.060s total=1.250s\n"
                        )
                    return "ok"

                def fake_run(cmd: list[str], **_kwargs):
                    seen_cmds.append(list(cmd))
                    if len(cmd) >= 2 and cmd[1] == "plan":
                        return mock.Mock(returncode=0, stdout=json.dumps(plan_doc), stderr="")
                    levels_csv = cmd[cmd.index("--concurrency-levels") + 1]
                    lvls = [int(x) for x in levels_csv.split(",")]
                    checks = {
                        "repeat": "PASS",
                        "post_batch_solo": "PASS",
                        "long_prompt": "PASS",
                        "tools": "PASS",
                        "long_determinism": "PASS",
                        "long_ctx_math": "PASS",
                        "strict_perf": "PASS",
                    }
                    for c in lvls:
                        checks[f"batch_c{c}"] = "PASS"
                    Path(cmd[cmd.index("--json") + 1]).write_text(
                        json.dumps({"checks": checks}), encoding="utf-8"
                    )
                    return mock.Mock(returncode=0, stdout="", stderr="")

                def fake_http_json(_url: str, _payload=None, timeout_s: float = 10.0):
                    return {
                        "batch": {"current": 0, "max": actual_slots},
                        "perf_gates": {
                            "decode_graph": "ON(replays=120)",
                            "spec_graph": "ON(replays=80)",
                            "fallback_notes": [],
                        },
                    }

                with (
                    mock.patch.object(gate, "managed_server", fake_server),
                    mock.patch.object(gate, "_chat_completion", fake_chat),
                    mock.patch.object(gate.subprocess, "run", side_effect=fake_run),
                    mock.patch.object(gate, "_http_json", fake_http_json),
                ):
                    res = gate._run_case(
                        spec,
                        seppia_bin=Path("seppia"),
                        manifest=manifest,
                        port=19996,
                        with_nsys=False,
                        with_truetok=False,
                        vram_gib=vram_gib,
                        backing_tier=backing_tier,
                    )
                return res, seen_server_extra, seen_cmds

            # 1) High-VRAM PRO 6000 (96 GiB) + nvme_mmap -> C=2,3,4,8,16 + timeout 600 + overlap 1.15
            res_nvme, srv_extra, cmds_nvme = run_mocked(
                spec=c2_spec,
                manifest={"mistral5_mxfp4": Path("nemochonk")},
                plan_doc={"is_feasible": True, "recommended_max_slots": 24},
                vram_gib=96.0,
                backing_tier="nvme_mmap",
                actual_slots=16,
            )
            self.assertEqual(srv_extra[srv_extra.index("--max-batch") + 1], "16")
            plan_cmd = cmds_nvme[0]
            self.assertEqual(plan_cmd[1], "plan")
            self.assertIn("--max-batch", plan_cmd)
            self.assertEqual(plan_cmd[plan_cmd.index("--max-batch") + 1], "auto")
            self.assertIn("--kv-grow", plan_cmd)
            self.assertIn("--json", plan_cmd)
            id_cmd = cmds_nvme[1]
            self.assertEqual(id_cmd[id_cmd.index("--concurrency-levels") + 1], "2,3,4,8,16")
            for flag in c2_spec["serve_identity_flags"]:
                self.assertIn(flag, id_cmd)
            self.assertEqual(id_cmd[id_cmd.index("--timeout-s") + 1], "600.0")
            self.assertEqual(id_cmd[id_cmd.index("--max-overlap-ratio") + 1], "1.15")
            self.assertEqual(res_nvme["concurrency_levels"], [2, 3, 4, 8, 16])
            self.assertEqual(res_nvme["requested_slots"], 16)
            self.assertEqual(gate.evaluate_case_floors("C2_batch_matrix_nemochonk", res_nvme), [])

            # 2) RAM backing -> timeout 300, no --max-overlap-ratio override
            res_ram, srv_ram, cmds_ram = run_mocked(
                spec=c3_spec,
                manifest={"qwen4_iq4xs": Path("qwen4")},
                plan_doc={"is_feasible": True, "recommended_max_slots": 8},
                vram_gib=32.0,
                backing_tier="ram",
                actual_slots=8,
            )
            self.assertEqual(srv_ram[srv_ram.index("--max-batch") + 1], "8")
            id_cmd_ram = cmds_ram[1]
            self.assertEqual(id_cmd_ram[id_cmd_ram.index("--concurrency-levels") + 1], "2,3,4,8")
            self.assertEqual(id_cmd_ram[id_cmd_ram.index("--timeout-s") + 1], "300.0")
            self.assertNotIn("--max-overlap-ratio", id_cmd_ram)
            self.assertEqual(gate.evaluate_case_floors("C3_batch_matrix_qwen", res_ram), [])

            # 3) Fail-closed on infeasible plan, non-int recommended_max_slots, or < min_floor on >=80 GiB
            for bad_plan, vram in (
                ({"is_feasible": False, "recommended_max_slots": 8}, 24.0),
                ({"is_feasible": True, "recommended_max_slots": "8"}, 24.0),
                ({"is_feasible": True, "recommended_max_slots": 4}, 96.0),
            ):
                with self.assertRaises(RuntimeError):
                    run_mocked(
                        spec=c2_spec,
                        manifest={"mistral5_mxfp4": Path("nemochonk")},
                        plan_doc=bad_plan,
                        vram_gib=vram,
                        backing_tier="ram",
                        actual_slots=4,
                    )

            # 4) evaluate_case_floors fails closed if any check or concurrency wave is dropped or FAIL
            for dropped_key in (
                "repeat",
                "post_batch_solo",
                "long_prompt",
                "tools",
                "long_determinism",
                "long_ctx_math",
                "strict_perf",
                "batch_c8",
                "batch_c16",
            ):
                bad_checks = dict(res_nvme["serve_identity_checks"])
                bad_checks.pop(dropped_key)
                bad_row = dict(res_nvme, serve_identity_checks=bad_checks)
                fails = gate.evaluate_case_floors("C2_batch_matrix_nemochonk", bad_row)
                self.assertTrue(
                    any(dropped_key in f for f in fails),
                    f"expected floor failure when {dropped_key!r} is missing, got {fails}",
                )

            bad_max = dict(res_nvme, concurrency_levels=[2, 3, 4, 8])
            fails_max = gate.evaluate_case_floors("C2_batch_matrix_nemochonk", bad_max)
            self.assertTrue(any("max(concurrency_levels)" in f for f in fails_max), fails_max)

    def test_auto_baseline_discovery_fail_closed_and_comparison_table(self) -> None:
        self.assertTrue(hasattr(gate, "detect_gpu_tag"))
        self.assertTrue(hasattr(gate, "discover_latest_baseline"))
        self.assertTrue(hasattr(gate, "format_baseline_comparison_table"))

        self.assertEqual(gate.detect_gpu_tag({"gpu_name": "NVIDIA GeForce RTX 3090", "cc": "sm_86"}), "3090")
        self.assertEqual(gate.detect_gpu_tag({"gpu_name": "NVIDIA GeForce RTX 4090", "cc": "sm_89"}), "4090")
        self.assertEqual(gate.detect_gpu_tag({"gpu_name": "NVIDIA GeForce RTX 5090", "cc": "sm_120"}), "5090")
        self.assertEqual(
            gate.detect_gpu_tag({"gpu_name": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "cc": "sm_120"}),
            "pro6000",
        )
        self.assertEqual(gate.detect_gpu_tag({"gpu_name": "Unknown", "cc": "sm_120a"}), "sm120a")
        self.assertEqual(gate.detect_gpu_tag({"gpu_name": "Unknown", "cc": "sm_121"}), "sm121")
        self.assertEqual(gate.detect_gpu_tag({"gpu_name": "NVIDIA L40S", "cc": "sm_89"}), "l40s")

        with tempfile.TemporaryDirectory(prefix="seppia_test_auto_base_") as tmp_s:
            tmp = Path(tmp_s)
            base_dir = tmp / "ledger"
            base_dir.mkdir()
            older = base_dir / "v080_release_gate_4090_aaaa111.json"
            newer = base_dir / "v081_release_gate_4090_10fd1ce.json"
            other_gpu = base_dir / "v082_release_gate_3090_bbbb222.json"
            dry_newer = base_dir / "v083_release_gate_4090_cccc333.json"

            b_old = copy.deepcopy(SAMPLE_BASELINE)
            b_old["tag"] = "v0.8.0"
            older.write_text(json.dumps(b_old), encoding="utf-8")

            b_new = copy.deepcopy(SAMPLE_BASELINE)
            b_new["tag"] = "v0.8.1"
            newer.write_text(json.dumps(b_new), encoding="utf-8")

            b_3090 = copy.deepcopy(SAMPLE_BASELINE)
            b_3090["tag"] = "v0.8.2"
            b_3090["hardware"] = {"gpu_name": "NVIDIA GeForce RTX 3090", "cc": "sm_86"}
            other_gpu.write_text(json.dumps(b_3090), encoding="utf-8")

            b_dry = copy.deepcopy(SAMPLE_BASELINE)
            b_dry["tag"] = "v0.8.3"
            b_dry["dry_run"] = True
            dry_newer.write_text(json.dumps(b_dry), encoding="utf-8")

            picked = gate.discover_latest_baseline(
                base_dir, {"gpu_name": "NVIDIA GeForce RTX 4090", "cc": "sm_89"}
            )
            self.assertEqual(picked, newer)
            picked_3090 = gate.discover_latest_baseline(
                base_dir, {"gpu_name": "NVIDIA GeForce RTX 3090", "cc": "sm_86"}
            )
            self.assertEqual(picked_3090, other_gpu)
            self.assertIsNone(
                gate.discover_latest_baseline(
                    base_dir, {"gpu_name": "NVIDIA GeForce RTX 5090", "cc": "sm_120"}
                )
            )

            table = gate.format_baseline_comparison_table(b_new["cases"], b_new)
            self.assertIn("BEFORE", table)
            self.assertIn("AFTER", table)
            self.assertIn("A1_kv_8bit_reuse", table)

            fake_bin = tmp / "seppia"
            fake_bin.write_bytes(b"#!/bin/sh\n")
            fake_model = tmp / "qwen4.gguf"
            fake_model.write_bytes(b"GGUF")
            fake_df = tmp / "dflash2"
            fake_df.mkdir()
            manifest_path = tmp / "manifest.json"
            manifest_path.write_text(
                json.dumps({"qwen4_iq4xs": str(fake_model), "qwen4_dflash2": str(fake_df)}),
                encoding="utf-8",
            )
            empty_dir = tmp / "empty_ledger"
            empty_dir.mkdir()

            def fake_run_case(spec, **_kw):
                return copy.deepcopy(SAMPLE_BASELINE["cases"]["A1_kv_8bit_reuse"])

            with (
                mock.patch.object(
                    gate,
                    "collect_hardware_metadata",
                    return_value={"gpu_name": "NVIDIA GeForce RTX 4090", "cc": "sm_89", "vram_gib": 24.0},
                ),
                mock.patch.object(gate, "_run_case", side_effect=fake_run_case),
            ):
                rc_missing = gate.main(
                    [
                        "--bin", str(fake_bin),
                        "--manifest", str(manifest_path),
                        "--tier", "quick",
                        "--cases", "A1_kv_8bit_reuse",
                        "--baseline-dir", str(empty_dir),
                    ]
                )
                self.assertEqual(rc_missing, 2)

                rc_wrong_gpu = gate.main([
                    "--bin", str(fake_bin), "--manifest", str(manifest_path),
                    "--tier", "quick", "--cases", "A1_kv_8bit_reuse",
                    "--compare-baseline", str(other_gpu),
                ])
                self.assertEqual(rc_wrong_gpu, 2)

                rc_boot = gate.main(
                    [
                        "--bin", str(fake_bin),
                        "--manifest", str(manifest_path),
                        "--tier", "quick",
                        "--cases", "A1_kv_8bit_reuse",
                        "--baseline-dir", str(empty_dir),
                        "--allow-no-baseline",
                    ]
                )
                self.assertEqual(rc_boot, 0)

                rc_ok = gate.main(
                    [
                        "--bin", str(fake_bin),
                        "--manifest", str(manifest_path),
                        "--tier", "quick",
                        "--cases", "A1_kv_8bit_reuse",
                        "--baseline-dir", str(base_dir),
                    ]
                )
                self.assertEqual(rc_ok, 0)

            def fake_run_case_slow(spec, **_kw):
                slow = copy.deepcopy(SAMPLE_BASELINE["cases"]["A1_kv_8bit_reuse"])
                slow["decode_tok_s"] = slow["decode_tok_s"] * 0.80
                return slow

            with (
                mock.patch.object(
                    gate,
                    "collect_hardware_metadata",
                    return_value={"gpu_name": "NVIDIA GeForce RTX 4090", "cc": "sm_89", "vram_gib": 24.0},
                ),
                mock.patch.object(gate, "_run_case", side_effect=fake_run_case_slow),
            ):
                rc_reg = gate.main(
                    [
                        "--bin", str(fake_bin),
                        "--manifest", str(manifest_path),
                        "--tier", "quick",
                        "--cases", "A1_kv_8bit_reuse",
                        "--baseline-dir", str(base_dir),
                    ]
                )
                self.assertEqual(rc_reg, 1)

    def test_multiarch_l0_plan_and_runner(self) -> None:
        plan, errs = gate.build_multiarch_l0_plan({"sm_89": "build/sm89"}, require_base=True)
        self.assertEqual(plan, [])
        self.assertTrue(any("sm86" in e for e in errs))

        plan, errs = gate.build_multiarch_l0_plan(
            {
                "sm_89": "build/sm89",
                "sm_86": "gpu-sm86:/opt/seppia/build/sm86",
                "sm_120": "build/sm120",
            },
            require_base=True,
        )
        self.assertEqual(errs, [])
        self.assertEqual([p["arch"] for p in plan], ["sm_89", "sm_86", "sm_120"])
        self.assertIsNone(plan[0]["host"])
        self.assertEqual(plan[1]["host"], "gpu-sm86")
        self.assertEqual(plan[1]["cmd"][0], "ssh")
        self.assertIn("-L l0", plan[1]["cmd"][2])

        dry = gate.run_multiarch_l0_suite(plan, dry_run=True)
        self.assertTrue(dry["l0_multiarch_pass"])
        self.assertEqual(sorted(dry["arches"].keys()), ["sm_120", "sm_86", "sm_89"])

        def fake_run(cmd: list[str], **_kwargs):
            if cmd[0] == "ssh":
                return mock.Mock(returncode=1, stdout="", stderr="sm_86 l0 failed")
            return mock.Mock(
                returncode=0,
                stdout="1/1 Test #1: kernels_gdn ......................   Passed    0.42 sec\n"
                       "100% tests passed, 0 tests failed out of 1\n",
                stderr="",
            )

        with mock.patch.object(gate.subprocess, "run", fake_run):
            res = gate.run_multiarch_l0_suite(plan, dry_run=False)
        self.assertFalse(res["l0_multiarch_pass"])
        self.assertTrue(res["arches"]["sm_89"]["passed"])
        self.assertFalse(res["arches"]["sm_86"]["passed"])
        fails = gate.evaluate_case_floors("L0_multiarch_ctest", res)
        self.assertTrue(any("sm_86" in f for f in fails))

        # All-skipped (exit 77 -> ctest rc=0 with ***Skipped) MUST fail closed.
        def fake_all_skipped(cmd: list[str], **_kwargs):
            return mock.Mock(
                returncode=0,
                stdout="1/1 Test #1: kernels_gdn ......................***Skipped   0.01 sec\n"
                       "100% tests passed, 0 tests failed out of 1\n",
                stderr="",
            )

        with mock.patch.object(gate.subprocess, "run", fake_all_skipped):
            res_skip = gate.run_multiarch_l0_suite(plan[:1], dry_run=False)
        self.assertFalse(res_skip["l0_multiarch_pass"])
        self.assertFalse(res_skip["arches"]["sm_89"]["passed"])
        self.assertTrue(res_skip["arches"]["sm_89"]["skipped_detected"])

    def test_v1_vision_serve_matrix_floors(self) -> None:
        v1_spec = next(s for s in gate.CASE_SPECS if s["id"] == "V1_vision_serve_matrix")
        self.assertIn("release", v1_spec["tiers"])
        self.assertIn("V1_vision_serve_matrix", gate.PERFORMANCE_CASES)
        ok_metrics = {
            "decode_graph": "ON",
            "vision_repeat_exact": True,
            "vision_reuse_ok": True,
            "perf_warns": [],
        }
        self.assertEqual(gate.evaluate_case_floors("V1_vision_serve_matrix", ok_metrics), [])
        bad_metrics = {**ok_metrics, "vision_repeat_exact": False, "vision_reuse_ok": False}
        errs = "\n".join(gate.evaluate_case_floors("V1_vision_serve_matrix", bad_metrics))
        self.assertIn("determinism", errs)
        self.assertIn("KV reuse", errs)

        v1_base_row = {
            "model_id": "qwen4_iq4xs",
            "kv_format": "int8",
            "prefill_tok_s": 5000.0,
            "decode_tok_s": 120.0,
            "decode_graph": "ON(replays=16)",
            "vision_repeat_exact": True,
            "vision_reuse_ok": True,
            "perf_warns": [],
        }
        v1_base = dict(SAMPLE_BASELINE, cases={"V1_vision_serve_matrix": v1_base_row})
        v1_hwm = {
            "tag": "v0.8.9",
            "cases": {"V1_vision_serve_matrix": {"prefill_tok_s": 5000.0, "decode_tok_s": 120.0}},
            "hwm_tags": {"V1_vision_serve_matrix": {"prefill_tok_s": "v0.8.9", "decode_tok_s": "v0.8.9"}},
        }
        within_1pct = dict(v1_base_row, prefill_tok_s=5000.0 * 0.995, decode_tok_s=120.0 * 0.995)
        self.assertEqual(
            gate.compare_against_baselines({"V1_vision_serve_matrix": within_1pct}, v1_base, v1_hwm),
            [],
        )
        for metric in ("prefill_tok_s", "decode_tok_s"):
            reg = dict(v1_base_row, **{metric: v1_base_row[metric] * 0.985})
            fails_prev = gate.compare_against_baseline({"V1_vision_serve_matrix": reg}, v1_base)
            self.assertTrue(any(metric in f for f in fails_prev), f"PREV {metric}: {fails_prev}")
            fails_hwm = gate.compare_against_baselines({"V1_vision_serve_matrix": reg}, None, v1_hwm)
            self.assertTrue(any(metric in f and "HWM" in f for f in fails_hwm), f"HWM {metric}: {fails_hwm}")

    def test_v084_validate_json_fail_closed_pruned_head_and_host_kv_parity(self) -> None:
        self.assertEqual(
            set(gate.CANONICAL_ARCH_FAMILIES),
            {"inkling2", "qwen35", "qwen4", "deepseek", "nemochonk", "muse_glimmer"},
        )
        self.assertEqual(set(gate.FAMILY_MANIFEST_SLOTS), set(gate.CANONICAL_ARCH_FAMILIES))
        case_ids = {s["id"] for s in gate.CASE_SPECS}
        self.assertTrue({"A6_deepseek_golden", "A7_muse_glimmer_golden", "F1_tiny_fixtures_golden"} <= case_ids)
        self.assertFalse(hasattr(gate, "LOGIT_KL_RE"))

        good_val = {
            "pass": True,
            "max_kl": 0.0002,
            "mean_kl": 0.0001,
            "top1_rate": 1.0,
            "non_finite_stages": 0,
            "prompt_ids_match": True,
            "reference_oracle": "pytorch_fp32",
            "stages": 9,
        }
        parsed = gate.parse_validate_json_doc(good_val)
        self.assertEqual(parsed["max_kl"], 0.0002)
        self.assertEqual(parsed["reference_oracle"], "pytorch_fp32")

        for bad_mut in (
            lambda d: d.pop("max_kl"),
            lambda d: d.__setitem__("max_kl", None),
            lambda d: d.__setitem__("max_kl", float("nan")),
            lambda d: d.__setitem__("max_kl", float("inf")),
            lambda d: d.__setitem__("non_finite_stages", 1),
            lambda d: d.__setitem__("prompt_ids_match", False),
            lambda d: d.__setitem__("pass", False),
            lambda d: d.__setitem__("stages", 0),
        ):
            mut = dict(good_val)
            bad_mut(mut)
            with self.assertRaises(RuntimeError):
                gate.parse_validate_json_doc(mut)

        self.assertTrue(
            any("null or non-finite" in f for f in gate.evaluate_case_floors("E1_mem_leak_and_quality", {"logit_kl_max": None, "perf_warns": []}))
        )
        self.assertTrue(
            any("null or non-finite" in f for f in gate.evaluate_case_floors("E1_mem_leak_and_quality", {"logit_kl_max": float("nan"), "perf_warns": []}))
        )
        self.assertTrue(
            any("logit_non_finite_stages" in f for f in gate.evaluate_case_floors("E1_mem_leak_and_quality", {"logit_non_finite_stages": 2, "perf_warns": []}))
        )
        self.assertTrue(
            any("logit_prompt_ids_match" in f for f in gate.evaluate_case_floors("E1_mem_leak_and_quality", {"logit_prompt_ids_match": False, "perf_warns": []}))
        )
        self.assertTrue(
            any("pruned_unembed_active" in f for f in gate.evaluate_case_floors("B1_tight_20g_qwen4", {
                **SAMPLE_BASELINE["cases"]["B1_tight_20g_qwen4"],
                "require_pruned_unembed": True, "pruned_unembed_active": False, "perf_warns": [],
            }))
        )
        self.assertEqual(
            gate.evaluate_case_floors("B1_tight_20g_qwen4", {
                **SAMPLE_BASELINE["cases"]["B1_tight_20g_qwen4"],
                "require_pruned_unembed": True, "pruned_unembed_active": True, "perf_warns": [],
            }),
            [],
        )

        gib = 1024 ** 3
        plan = {
            "is_feasible": True,
            "host_kv_budget_bytes": 16 * gib,
            "host_kv_disable_reason": "",
        }
        stats_within_5pct = {
            "perf_gates": {"pruned_unembed_active": True, "fallback_notes": []},
            "parking": {"host": {"budget_bytes": int(15.6 * gib)}},
        }
        pstats = gate.parse_server_stats(stats_within_5pct)
        self.assertTrue(pstats["pruned_unembed_active"])
        self.assertEqual(pstats["host_kv_budget_bytes"], int(15.6 * gib))
        self.assertEqual(gate.validate_plan_vs_stats_parity(plan, stats_within_5pct), [])

        stats_collapsed = {
            "perf_gates": {"pruned_unembed_active": True, "fallback_notes": []},
            "parking": {"host": {"budget_bytes": 0}},
        }
        self.assertTrue(
            any("collapsed to 0" in e for e in gate.validate_plan_vs_stats_parity(plan, stats_collapsed))
        )

        stats_drift = {
            "perf_gates": {"pruned_unembed_active": True, "fallback_notes": []},
            "parking": {"host": {"budget_bytes": 10 * gib}},
        }
        self.assertTrue(
            any("drift >5%" in e for e in gate.validate_plan_vs_stats_parity(plan, stats_drift))
        )

        plan_no_reason = {"is_feasible": True, "host_kv_budget_bytes": 0, "host_kv_disable_reason": ""}
        self.assertTrue(
            any("host_kv_disable_reason" in e for e in gate.validate_plan_vs_stats_parity(plan_no_reason, stats_collapsed))
        )
        plan_with_reason = {"is_feasible": True, "host_kv_budget_bytes": 0, "host_kv_disable_reason": "cgroup memory.max tight"}
        self.assertEqual(gate.validate_plan_vs_stats_parity(plan_with_reason, stats_collapsed), [])

        mib = 1024 ** 2
        layer_ram = 416 * mib
        plan_partial_el = {
            "is_feasible": True,
            "total_layers": 40,
            "elastic_layers": 25,
            "expert_ram_bytes": 25 * layer_ram,
            "host_kv_budget_bytes": 2067 * mib,
            "host_kv_disable_reason": "",
        }
        stats_jitter_ok = {
            "spill": {"elastic_layers": 24},
            "parking": {"host": {"budget_bytes": 2458 * mib}},
        }
        self.assertEqual(gate.validate_plan_vs_stats_parity(plan_partial_el, stats_jitter_ok), [])

        plan_z1_30 = {
            "is_feasible": True,
            "total_layers": 40,
            "elastic_layers": 30,
            "expert_ram_bytes": 30 * layer_ram,
            "host_kv_budget_bytes": 2232365056,
            "host_kv_disable_reason": "",
        }
        stats_z1_29 = {
            "spill": {"elastic_layers": 29},
            "parking": {"host": {"budget_bytes": 2539941888}},
        }
        self.assertEqual(gate.validate_plan_vs_stats_parity(plan_z1_30, stats_z1_29), [])

        stats_z1_wrong_sign = {
            "spill": {"elastic_layers": 29},
            "parking": {"host": {"budget_bytes": 2232365056 + layer_ram + 100 * mib}},
        }
        errs_sign = gate.validate_plan_vs_stats_parity(plan_z1_30, stats_z1_wrong_sign)
        self.assertTrue(any("elastic_layers" in e for e in errs_sign))
        self.assertTrue(any("drift >5%" in e for e in errs_sign))

        stats_jitter_wrong_dir = {
            "spill": {"elastic_layers": 24},
            "parking": {"host": {"budget_bytes": 1650 * mib}},
        }
        errs_wrong = gate.validate_plan_vs_stats_parity(plan_partial_el, stats_jitter_wrong_dir)
        self.assertTrue(any("elastic_layers" in e for e in errs_wrong))
        self.assertTrue(any("drift >5%" in e for e in errs_wrong))

        stats_jitter_two_layers = {
            "spill": {"elastic_layers": 23},
            "parking": {"host": {"budget_bytes": 2067 * mib + 2 * layer_ram}},
        }
        self.assertTrue(
            any("elastic_layers" in e for e in gate.validate_plan_vs_stats_parity(plan_partial_el, stats_jitter_two_layers))
        )

        b1_spec = next(s for s in gate.CASE_SPECS if s["id"] == "B1_tight_20g_qwen4")
        with mock.patch.object(
            gate.subprocess,
            "run",
            return_value=mock.Mock(returncode=1, stdout="", stderr="plan error"),
        ):
            with self.assertRaises(RuntimeError):
                gate._run_case(
                    b1_spec,
                    seppia_bin=Path("seppia"),
                    manifest={"qwen4_iq4xs": Path("q4.gguf"), "qwen4_dflash2": Path("df")},
                    port=19997,
                    with_nsys=False,
                    with_truetok=False,
                )

    def test_resolve_family_golden_path_never_returns_tiny_for_real_weights(self) -> None:
        root = Path(__file__).resolve().parent.parent
        for fam in gate.CANONICAL_ARCH_FAMILIES:
            tiny_json = root / "tests" / "golden" / "logits" / fam / f"tiny_{fam}_2l.json"
            self.assertTrue(tiny_json.is_file(), f"expected committed tiny golden {tiny_json}")
            self.assertIsNone(
                gate.resolve_family_golden_path(fam, {}),
                f"{fam}: resolve_family_golden_path returned tiny golden without manifest ref",
            )
            self.assertIsNone(
                gate.resolve_family_golden_path(fam, {}, model_path=Path(f"/models/{fam}-30b-q4.gguf")),
                f"{fam}: resolve_family_golden_path returned tiny golden for real-weight model",
            )

        with tempfile.TemporaryDirectory(prefix="seppia_golden_resolve_") as td:
            tmp = Path(td)
            ckpt_dir = tmp / "muse-glimmer-30b"
            ckpt_dir.mkdir()
            (ckpt_dir / "config.json").write_text(
                json.dumps({"vocab_size": 128000, "num_hidden_layers": 40}),
                encoding="utf-8",
            )
            tiny_mg = root / "tests" / "golden" / "logits" / "muse_glimmer" / "tiny_muse_glimmer_2l.json"
            with self.assertRaisesRegex(RuntimeError, "refusing tiny fixture golden"):
                gate.resolve_family_golden_path(
                    "muse_glimmer",
                    {"muse_glimmer_logits_ref": tiny_mg},
                    model_path=ckpt_dir,
                )

            renamed_tiny = tmp / "custom_ref.json"
            renamed_tiny.write_text(tiny_mg.read_text(encoding="utf-8"), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "refusing tiny fixture golden"):
                gate.resolve_family_golden_path(
                    "muse_glimmer",
                    {"muse_glimmer_logits_ref": renamed_tiny},
                    model_path=ckpt_dir,
                )

            wrong_fam = tmp / "wrong_fam.json"
            wrong_fam.write_text(
                json.dumps({"schema_version": 1, "family": "qwen4", "checkpoint_id": "qwen4_30b", "cases": []}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "does not match expected family"):
                gate.resolve_family_golden_path(
                    "muse_glimmer",
                    {"muse_glimmer_logits_ref": wrong_fam},
                    model_path=ckpt_dir,
                )

            bad_vocab = tmp / "bad_vocab.json"
            bad_vocab.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "family": "muse_glimmer",
                        "checkpoint_id": "muse_glimmer_30b",
                        "cases": [{"name": "p", "prompt_ids": [1, 200000], "prefill": {"top_ids": [5]}, "decode": []}],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "vocab_size"):
                gate.resolve_family_golden_path(
                    "muse_glimmer",
                    {"muse_glimmer_logits_ref": bad_vocab},
                    model_path=ckpt_dir,
                )

            bad_layers = tmp / "bad_layers.json"
            bad_layers.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "family": "muse_glimmer",
                        "checkpoint_id": "muse_glimmer_30b",
                        "num_hidden_layers": 2,
                        "cases": [{"name": "p", "prompt_ids": [1, 2], "prefill": {"top_ids": [5]}, "decode": []}],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "checkpoint layers"):
                gate.resolve_family_golden_path(
                    "muse_glimmer",
                    {"muse_glimmer_logits_ref": bad_layers},
                    model_path=ckpt_dir,
                )

            with self.assertRaisesRegex(RuntimeError, "not found"):
                gate.resolve_family_golden_path(
                    "deepseek",
                    {"deepseek_logits_ref": tmp / "missing.json"},
                    model_path=ckpt_dir,
                )

            good_ref = tmp / "muse_glimmer_30b_ref.json"
            good_ref.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "family": "muse_glimmer",
                        "checkpoint_id": "muse_glimmer_30b_bf16",
                        "num_hidden_layers": 40,
                        "vocab_size": 128000,
                        "cases": [{"name": "p", "prompt_ids": [1, 42], "prefill": {"top_ids": [7]}, "decode": []}],
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                gate.resolve_family_golden_path(
                    "muse_glimmer",
                    {"muse_glimmer_logits_ref": good_ref},
                    model_path=ckpt_dir,
                ),
                good_ref,
            )

    def test_a6_a7_external_ref_vs_self_validate_no_external_ref(self) -> None:
        a6_spec = next(s for s in gate.CASE_SPECS if s["id"] == "A6_deepseek_golden")
        a7_spec = next(s for s in gate.CASE_SPECS if s["id"] == "A7_muse_glimmer_golden")

        with tempfile.TemporaryDirectory(prefix="seppia_a6_a7_") as td:
            tmp = Path(td)
            ds_model = tmp / "deepseek-v4.gguf"
            mg_model = tmp / "muse-glimmer-30b.gguf"
            ds_model.write_bytes(b"stub")
            mg_model.write_bytes(b"stub")
            mg_ref = tmp / "muse_glimmer_30b_ref.json"
            mg_ref.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "family": "muse_glimmer",
                        "checkpoint_id": "muse_glimmer_30b_bf16",
                        "cases": [{"name": "p", "prompt_ids": [1, 2], "prefill": {"top_ids": [3]}, "decode": []}],
                    }
                ),
                encoding="utf-8",
            )

            seen_cmds: list[list[str]] = []

            def fake_ext_run(cmd: list[str], **_kw):
                seen_cmds.append(cmd)
                out_p = Path(cmd[cmd.index("--json") + 1])
                out_p.write_text(
                    json.dumps(
                        {
                            "pass": True,
                            "max_kl": 0.0001,
                            "mean_kl": 0.00005,
                            "top1_rate": 1.0,
                            "non_finite_stages": 0,
                            "prompt_ids_match": True,
                            "reference_oracle": "seppia_bf16_eager",
                            "stages": 9,
                        }
                    ),
                    encoding="utf-8",
                )
                return mock.Mock(returncode=0, stdout="", stderr="")

            with mock.patch.object(gate.subprocess, "run", side_effect=fake_ext_run):
                ext_res = gate._run_case(
                    a7_spec,
                    seppia_bin=Path("seppia"),
                    manifest={"muse_glimmer_checkpoint": mg_model, "muse_glimmer_logits_ref": mg_ref},
                    port=19996,
                    with_nsys=False,
                    with_truetok=False,
                )
            self.assertEqual(ext_res["logit_oracle_mode"], "external_golden_ref")
            self.assertEqual(ext_res["golden_ref_path"], str(mg_ref))
            self.assertIn("--compare-logits", seen_cmds[0])
            self.assertEqual(gate.evaluate_case_floors("A7_muse_glimmer_golden", ext_res), [])

            def make_self_val_runner(
                *,
                decode_graph: str = "ON(replays=15)",
                stderr_warn: str = "",
                non_argmax: int = 0,
                non_finite: int = 0,
            ):
                def _runner(cmd: list[str], **_kw):
                    self.assertNotIn("--compare-logits", cmd)
                    out_p = Path(cmd[cmd.index("--json") + 1])
                    if "--gen-tokens" in cmd:
                        out_p.write_text(
                            json.dumps([{"id": "arith_short", "prompt_ids": [1, 2], "gen_ids": [3, 4]}]),
                            encoding="utf-8",
                        )
                        stderr = (
                            f"[seppia:perf] decode_graph={decode_graph} spec_graph=N/A "
                            "prefilled=8 generated=16 prefill=0.010s decode=0.050s ttft=0.011s total=0.060s\n"
                        )
                        if stderr_warn:
                            stderr += f"[seppia:perf:warn] {stderr_warn}\n"
                        return mock.Mock(returncode=0, stdout="", stderr=stderr)
                    self.assertIn("--verify-path", cmd)
                    out_p.write_text(
                        json.dumps(
                            {
                                "pass": non_argmax == 0 and non_finite == 0,
                                "tokens": 16,
                                "non_argmax": non_argmax,
                                "over_margin": non_argmax,
                                "max_gap": 0.0 if non_argmax == 0 else 0.42,
                                "non_finite_stages": non_finite,
                            }
                        ),
                        encoding="utf-8",
                    )
                    return mock.Mock(returncode=0, stdout="", stderr="")

                return _runner

            for spec, slot_key, model_p in (
                (a6_spec, "deepseek_checkpoint", ds_model),
                (a7_spec, "muse_glimmer_checkpoint", mg_model),
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "refusing silent self-determinism downgrade under --tier release"
                ):
                    gate._run_case(
                        spec,
                        seppia_bin=Path("seppia"),
                        manifest={slot_key: model_p},
                        port=19995,
                        with_nsys=False,
                        with_truetok=False,
                        tier="release",
                    )

                with mock.patch.object(gate.subprocess, "run", side_effect=make_self_val_runner()):
                    res_ok = gate._run_case(
                        spec,
                        seppia_bin=Path("seppia"),
                        manifest={slot_key: model_p},
                        port=19995,
                        with_nsys=False,
                        with_truetok=False,
                        tier="pr",
                    )
                self.assertEqual(res_ok["logit_oracle_mode"], "self_validate_no_external_ref")
                self.assertEqual(res_ok["reference_oracle"], "self_validate_no_external_ref")
                self.assertTrue(res_ok["self_validate_determinism_ok"])
                self.assertEqual(res_ok["logit_non_finite_stages"], 0)
                self.assertNotIn("logit_kl_max", res_ok)
                self.assertNotIn("logit_top1_rate", res_ok)
                self.assertEqual(gate.evaluate_case_floors(spec["id"], res_ok), [])

            for label, kwargs, expected_substr in (
                ("graph_off", {"decode_graph": "OFF(eager)"}, "decode_graph"),
                ("forbidden_warn", {"stderr_warn": "dequant_fallback(x1)"}, "non-zero perf warnings"),
                ("nondeterministic", {"non_argmax": 1}, "self_validate_determinism_ok"),
                ("non_finite", {"non_finite": 1}, "logit_non_finite_stages"),
            ):
                with mock.patch.object(gate.subprocess, "run", side_effect=make_self_val_runner(**kwargs)):
                    res_bad = gate._run_case(
                        a6_spec,
                        seppia_bin=Path("seppia"),
                        manifest={"deepseek_checkpoint": ds_model},
                        port=19994,
                        with_nsys=False,
                        with_truetok=False,
                        tier="pr",
                    )
                fails = "\n".join(gate.evaluate_case_floors("A6_deepseek_golden", res_bad))
                self.assertIn(expected_substr, fails, f"expected failure for {label}, got: {fails}")

    def test_f1_tiny_fixtures_golden_covers_hf_local_and_fixed_dim_all6(self) -> None:
        f1_spec = next(s for s in gate.CASE_SPECS if s["id"] == "F1_tiny_fixtures_golden")
        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import fetch_hf_fixtures as fh  # noqa: E402

        validated: dict[str, tuple[bytes, Path]] = {}

        def fake_validate(_bin: Path, model_path: Path, golden_path: Path, *, extra_args=None):
            self.assertTrue(model_path.is_file(), f"missing model {model_path}")
            self.assertTrue(golden_path.is_file(), f"missing golden {golden_path}")
            if golden_path.stem.startswith("tiny_"):
                self.assertIn("--drafter", extra_args or [])
            validated[golden_path.stem] = (model_path.read_bytes()[:4], golden_path)
            return {
                "pass": True,
                "max_kl": 0.0001,
                "mean_kl": 0.00005,
                "top1_rate": 1.0,
                "non_finite_stages": 0,
                "prompt_ids_match": True,
                "reference_oracle": "pytorch_fp32",
                "stages": 9,
                "perf_warns": [],
            }

        with tempfile.TemporaryDirectory(prefix="seppia_f1_test_") as td:
            tmp = Path(td)
            fake_hf = {}
            for fid in ("tiny_muse_glimmer_2l", "tiny_qwen35_2l"):
                p = tmp / f"{fid}.gguf"
                p.write_bytes(b"GGUF_HF_STUB")
                fake_hf[fid] = p
            ink_ckpt = tmp / "Inkling-2-Mini-Q4_K_M.gguf"
            ink_ckpt.write_bytes(b"GGUF_INK2")
            ink_ref = tmp / "inkling2_mini_ref.json"
            ink_ref.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "family": "inkling2",
                        "checkpoint_id": "inkling2_mini_bf16",
                        "cases": [{"name": "p", "prompt_ids": [1, 2], "prefill": {"top_ids": [3]}, "decode": []}],
                    }
                ),
                encoding="utf-8",
            )

            def fake_self_validate(_bin: Path, model_path: Path, **_kw):
                self.assertEqual(model_path, ink_ckpt)
                return {
                    "logit_oracle_mode": "self_validate_no_external_ref",
                    "reference_oracle": "self_validate_no_external_ref",
                    "logit_validate_pass": True,
                    "logit_non_finite_stages": 0,
                    "self_validate_determinism_ok": True,
                    "self_validate_tokens": 16,
                    "self_validate_non_argmax": 0,
                    "self_validate_max_gap": 0.0,
                    "decode_graph": "ON(replays=16)",
                    "spec_graph": "N/A",
                    "perf_warns": [],
                }

            with (
                mock.patch.object(fh, "fetch_fixtures", return_value=fake_hf),
                mock.patch.object(gate, "run_validate_logits_json", side_effect=fake_validate),
                mock.patch.object(gate, "run_self_validate_checkpoint", side_effect=fake_self_validate),
            ):
                # Non-release tier allows self-validate without fabricating max_kl/top1_rate/pass.
                res = gate._run_case(
                    f1_spec,
                    seppia_bin=Path("seppia"),
                    manifest={"inkling2_q4km": ink_ckpt},
                    port=19993,
                    with_nsys=False,
                    with_truetok=False,
                    tier="quick",
                )
                ink_sub = res["sub_cases"]["inkling2_real_validate"]
                self.assertEqual(ink_sub["logit_oracle_mode"], "self_validate_no_external_ref")
                self.assertTrue(ink_sub["self_validate_determinism_ok"])
                self.assertNotIn("max_kl", ink_sub)
                self.assertNotIn("mean_kl", ink_sub)
                self.assertNotIn("top1_rate", ink_sub)
                self.assertNotIn("pass", ink_sub)
                self.assertTrue(res["self_validate_determinism_ok"])
                self.assertEqual(gate.evaluate_case_floors("F1_tiny_fixtures_golden", res), [])

                # Release tier MUST fail closed when inkling2 external golden ref is missing.
                with self.assertRaisesRegex(
                    RuntimeError, "refusing silent self-determinism downgrade"
                ):
                    gate._run_case(
                        f1_spec,
                        seppia_bin=Path("seppia"),
                        manifest={"inkling2_q4km": ink_ckpt},
                        port=19993,
                        with_nsys=False,
                        with_truetok=False,
                        tier="release",
                    )

                # Release tier PASSES when inkling2 external golden ref is supplied.
                res_rel = gate._run_case(
                    f1_spec,
                    seppia_bin=Path("seppia"),
                    manifest={"inkling2_q4km": ink_ckpt, "inkling2_logits_ref": ink_ref},
                    port=19993,
                    with_nsys=False,
                    with_truetok=False,
                    tier="release",
                )
                self.assertTrue(res_rel["sub_cases"]["inkling2_real_validate"]["pass"])
                self.assertNotIn("self_validate_determinism_ok", res_rel)
                self.assertEqual(gate.evaluate_case_floors("F1_tiny_fixtures_golden", res_rel), [])

                # Release tier MUST fail closed if inkling2 checkpoint is omitted (no silent skip!)
                with self.assertRaisesRegex(RuntimeError, "refusing to skip live seppia validate"):
                    gate._run_case(
                        f1_spec,
                        seppia_bin=Path("seppia"),
                        manifest={},
                        port=19993,
                        with_nsys=False,
                        with_truetok=False,
                        tier="release",
                    )

        self.assertEqual(
            set(res["sub_cases"].keys()),
            {
                "tiny_muse_glimmer_2l",
                "tiny_qwen35_2l",
                "tiny_qwen4_2l",
                "tiny_nemochonk_2l",
                "tiny_deepseek_2l",
                "inkling2_real_validate",
            },
        )
        for fid, (magic, gpath) in validated.items():
            self.assertEqual(magic, b"GGUF", f"{fid}: generated/fetched model missing GGUF magic")
            if fid != "inkling2_mini_ref":
                self.assertTrue(gpath.name.startswith("tiny_"))
        self.assertNotIn("fixed_dim_schema_only_families", res)
        self.assertEqual(gate.evaluate_case_floors("F1_tiny_fixtures_golden", res), [])

    def test_v1_vision_turn2_reused_pct_does_not_trip_text_95_floor(self) -> None:
        ok = {
            "model_id": "qwen4_iq4xs",
            "decode_graph": "ON(replays=16)",
            "vision_repeat_exact": True,
            "vision_reuse_ok": True,
            "reuse_mode": "extend",
            "turn2_reused_pct": 62.5,
            "perf_warns": [],
        }
        self.assertEqual(gate.evaluate_case_floors("V1_vision_serve_matrix", ok), [])

    def test_self_verify_accepts_items_dict_schema(self) -> None:
        with tempfile.TemporaryDirectory(prefix="seppia_sv_test_") as td:
            model = Path(td) / "model.gguf"
            model.write_bytes(b"GGUF")

            def fake_run(cmd, **_kwargs):
                if "--gen-tokens" in cmd:
                    out_p = Path(cmd[cmd.index("--json") + 1])
                    out_p.write_text(
                        json.dumps({"model_id": "m", "items": [{"prompt": "hi", "tokens": [1, 2]}]}),
                        encoding="utf-8",
                    )
                    return mock.Mock(
                        returncode=0,
                        stdout="",
                        stderr="[seppia:perf] decode_graph=ON(replays=4) spec_graph=N/A kv_format=bf16 reuse=none reused=0 prefilled=4 generated=2 accept=N/A prefill=0.010s decode=0.020s ttft=0.010s total=0.030s\n",
                    )
                ver_p = Path(cmd[cmd.index("--json") + 1])
                ver_p.write_text(
                    json.dumps({
                        "pass": True,
                        "tokens": 2,
                        "non_argmax": 0,
                        "over_margin": 0,
                        "max_gap": 0.0,
                        "non_finite_stages": 0,
                    }),
                    encoding="utf-8",
                )
                return mock.Mock(returncode=0, stdout="", stderr="")

            with mock.patch.object(gate.subprocess, "run", side_effect=fake_run):
                out = gate.run_self_validate_checkpoint(Path("seppia"), model, gen_tokens=2)
            self.assertTrue(out["self_validate_determinism_ok"])

    def test_a6_deepseek_nvme_offload_allows_decode_graph_off(self) -> None:
        ok = {
            "model_id": "deepseek_checkpoint",
            "logit_validate_pass": True,
            "logit_non_finite_stages": 0,
            "self_validate_determinism_ok": True,
            "decode_graph": "OFF(tier3_nvme_experts)",
            "spec_graph": "N/A",
            "backing_tier": "nvme_mmap",
            "perf_warns": [
                "decode_graph_off_offload_tier(x1: decode graph disabled: Tier-3 NVMe or non-P2P/pageable expert offload active)"
            ],
        }
        self.assertEqual(gate.evaluate_case_floors("A6_deepseek_golden", ok), [])
        bad_non_nvme = dict(ok, backing_tier="resident")
        self.assertTrue(any("decode_graph" in f for f in gate.evaluate_case_floors("A6_deepseek_golden", bad_non_nvme)))
        bad_other_off = dict(ok, decode_graph="OFF(eager_fallback)")
        self.assertTrue(any("decode_graph" in f for f in gate.evaluate_case_floors("A6_deepseek_golden", bad_other_off)))

    def test_v086_hwm_ratchet_cumulative_drift_and_single_step_tightening(self) -> None:
        self.assertEqual(gate.DEFAULT_RATCHET_POLICY["min_prefill_ratio"], 0.99)
        self.assertEqual(gate.DEFAULT_RATCHET_POLICY["min_decode_ratio"], 0.99)
        self.assertEqual(gate.DEFAULT_RATCHET_POLICY["min_verify_ratio"], 0.99)
        self.assertEqual(gate.DEFAULT_RATCHET_POLICY["min_ctx_ratio"], 1.0)
        self.assertEqual(gate.DEFAULT_RATCHET_POLICY["min_hwm_ratio"], 0.99)

        cid = "A1_kv_8bit_reuse"
        base_row = dict(
            SAMPLE_BASELINE["cases"][cid],
            prefill_tok_s=10000.0,
            decode_tok_s=200.0,
            verify_rounds_s=100.0,
            fitted_ctx_tokens=65536,
        )

        with tempfile.TemporaryDirectory(prefix="seppia_hwm_") as td:
            bdir = Path(td)
            for tag, stem, dec, ver in (
                ("v0.8.0", "v0.8.0_release_gate_rtx4090_aaa.json", 200.0, 100.0),
                ("v0.8.3", "v0.8.3_release_gate_rtx4090_bbb.json", 198.4, 99.2),
                ("v0.8.5", "v0.8.5_release_gate_rtx4090_ccc.json", 197.0, 98.5),
            ):
                doc = copy.deepcopy(SAMPLE_BASELINE)
                doc["tag"] = tag
                doc["hardware"] = {"gpu_name": "NVIDIA GeForce RTX 4090", "cc": "sm_89", "vram_gib": 24.0}
                doc["cases"] = {cid: dict(base_row, decode_tok_s=dec, verify_rounds_s=ver)}
                (bdir / stem).write_text(json.dumps(doc), encoding="utf-8")

            hwm = gate.discover_hwm_baseline(bdir, "rtx4090", "v0.8")
            self.assertIsNotNone(hwm)
            assert hwm is not None
            self.assertEqual(hwm["cases"][cid]["decode_tok_s"], 200.0)
            self.assertEqual(hwm["hwm_tags"][cid]["decode_tok_s"], "v0.8.0")

            prev_v085 = json.loads((bdir / "v0.8.5_release_gate_rtx4090_ccc.json").read_text(encoding="utf-8"))

            drifted = dict(base_row, decode_tok_s=195.5, verify_rounds_s=97.8)
            self.assertEqual(gate.compare_against_baseline({cid: drifted}, prev_v085), [])
            hwm_fails = gate.compare_against_baselines({cid: drifted}, prev_v085, hwm)
            self.assertTrue(any("HWM(v0.8.0)" in f and "decode_tok_s" in f for f in hwm_fails), hwm_fails)
            self.assertTrue(any("HWM(v0.8.0)" in f and "verify_rounds_s" in f for f in hwm_fails), hwm_fails)

            prev_v080 = json.loads((bdir / "v0.8.0_release_gate_rtx4090_aaa.json").read_text(encoding="utf-8"))
            drop_15 = dict(base_row, decode_tok_s=200.0 * 0.985, verify_rounds_s=100.0)
            fails_15 = gate.compare_against_baselines({cid: drop_15}, prev_v080, hwm)
            self.assertTrue(any("decode_tok_s" in f and "baseline floor" in f for f in fails_15), fails_15)

            prev_lower_ctx = copy.deepcopy(prev_v085)
            prev_lower_ctx["cases"][cid]["fitted_ctx_tokens"] = int(65536 * 0.98)
            ctx_drop_cur = dict(base_row, decode_tok_s=199.0, verify_rounds_s=99.0, fitted_ctx_tokens=int(65536 * 0.98))
            fails_ctx_prev = gate.compare_against_baseline({cid: ctx_drop_cur}, prev_v085)
            self.assertTrue(any("fitted_ctx_tokens" in f for f in fails_ctx_prev), fails_ctx_prev)
            fails_ctx_hwm = gate.compare_against_baselines({cid: ctx_drop_cur}, prev_lower_ctx, hwm)
            self.assertTrue(any("fitted_ctx_tokens" in f and "HWM" in f for f in fails_ctx_hwm), fails_ctx_hwm)

            table = gate.format_baseline_comparison_table({cid: drifted}, prev_v085, hwm_doc=hwm)
            for col in ("HWM (tag)", "PREV (tag)", "AFTER", "vs PREV", "vs HWM"):
                self.assertIn(col, table)
            self.assertIn("200.0 (v0.8.0)", table)
            self.assertIn("197.0 (v0.8.5)", table)
            self.assertIn("FAIL", table)

    def test_hwm_verify_rounds_s_exempt_when_decode_and_accept_improve(self) -> None:
        cid = "A2_kv_fp8_reuse"
        base_row = dict(
            SAMPLE_BASELINE["cases"]["A1_kv_8bit_reuse"],
            prefill_tok_s=23000.0,
            fitted_ctx_tokens=65536,
            generated_tokens=64,
        )
        with tempfile.TemporaryDirectory(prefix="seppia_hwm_vrs_") as td:
            bdir = Path(td)
            for tag, stem, dec, acc, rounds in (
                ("v0.8.4", "v0.8.4_release_gate_rtx4090_aaa.json", 487.2, 2.00, 21),
                ("v0.8.7", "v0.8.7_release_gate_rtx4090_bbb.json", 526.9, 2.88, 16),
            ):
                dec_s = 63.0 / dec
                doc = copy.deepcopy(SAMPLE_BASELINE)
                doc["tag"] = tag
                doc["hardware"] = {"gpu_name": "NVIDIA GeForce RTX 4090", "cc": "sm_89", "vram_gib": 24.0}
                doc["cases"] = {
                    cid: dict(
                        base_row,
                        decode_tok_s=dec,
                        accept_rate=acc,
                        spec_rounds=rounds,
                        decode_s=dec_s,
                        verify_rounds_s=rounds / dec_s,
                    )
                }
                (bdir / stem).write_text(json.dumps(doc), encoding="utf-8")

            hwm = gate.discover_hwm_baseline(bdir, "rtx4090", "v0.8")
            assert hwm is not None
            self.assertAlmostEqual(hwm["cases"][cid]["verify_rounds_s"], 21 / (63.0 / 487.2), places=2)
            self.assertEqual(hwm["cases"][cid]["verify_rounds_s_accept_rate"], 2.00)
            prev_v087 = json.loads((bdir / "v0.8.7_release_gate_rtx4090_bbb.json").read_text(encoding="utf-8"))

            fast_s = 63.0 / 528.6
            faster = dict(
                base_row,
                decode_tok_s=528.6,
                accept_rate=2.88,
                spec_rounds=16,
                decode_s=fast_s,
                verify_rounds_s=16 / fast_s,
            )
            self.assertEqual(gate.compare_against_baselines({cid: faster}, prev_v087, hwm), [])
            tbl = gate.format_baseline_comparison_table({cid: faster}, prev_v087, hwm_doc=hwm)
            self.assertEqual(tbl.count("FAIL"), 0, tbl)

            same_acc = dict(faster, accept_rate=2.00)
            fails_acc = gate.compare_against_baselines({cid: same_acc}, None, hwm)
            self.assertTrue(any("verify_rounds_s" in f and "HWM(v0.8.4)" in f for f in fails_acc), fails_acc)

            slow_dec_val = 526.9 * 0.90
            slow_s = 63.0 / slow_dec_val
            slow_dec = dict(faster, decode_tok_s=slow_dec_val, decode_s=slow_s, verify_rounds_s=16 / slow_s)
            fails_dec = gate.compare_against_baselines({cid: slow_dec}, None, hwm)
            self.assertTrue(any("verify_rounds_s" in f and "HWM(v0.8.4)" in f for f in fails_dec), fails_dec)

    def test_v086_directional_non_relaxing_policy_merge(self) -> None:
        looser_old_policy = {
            "min_decode_ratio": 0.97,
            "min_prefill_ratio": 0.97,
            "min_verify_ratio": 0.97,
            "min_hwm_ratio": 0.95,
            "max_vram_leak_mb": 32.0,
            "max_logit_kl": 0.01,
            "max_fd_leak": 16,
        }
        merged = gate.merge_ratchet_policy(looser_old_policy)
        self.assertEqual(merged["min_decode_ratio"], 0.99)
        self.assertEqual(merged["min_prefill_ratio"], 0.99)
        self.assertEqual(merged["min_verify_ratio"], 0.99)
        self.assertEqual(merged["min_hwm_ratio"], 0.99)
        self.assertEqual(merged["max_vram_leak_mb"], 0.0)
        self.assertEqual(merged["max_logit_kl"], 0.001)
        self.assertEqual(merged["max_fd_leak"], 2)

        tighter = {"min_decode_ratio": 0.995, "max_logit_kl": 0.0005}
        merged_tight = gate.merge_ratchet_policy(tighter)
        self.assertEqual(merged_tight["min_decode_ratio"], 0.995)
        self.assertEqual(merged_tight["max_logit_kl"], 0.0005)

        overridden = gate.merge_ratchet_policy(looser_old_policy, {"min_decode_ratio": 0.92, "max_vram_leak_mb": 4.0})
        self.assertEqual(overridden["min_decode_ratio"], 0.92)
        self.assertEqual(overridden["max_vram_leak_mb"], 4.0)

        with self.assertRaisesRegex(ValueError, "unknown ratchet_policy key prefix"):
            gate.merge_ratchet_policy({"decode_ratio": 0.95})

        cid = "A1_kv_8bit_reuse"
        old_base = copy.deepcopy(SAMPLE_BASELINE)
        old_base["ratchet_policy"] = dict(looser_old_policy)
        old_base["cases"] = {cid: dict(SAMPLE_BASELINE["cases"][cid], decode_tok_s=200.0)}
        cur_985 = {cid: dict(SAMPLE_BASELINE["cases"][cid], decode_tok_s=200.0 * 0.985)}
        fails = gate.compare_against_baseline(cur_985, old_base)
        self.assertTrue(any("decode_tok_s" in f for f in fails), fails)

    def test_v086_hwm_isolation_corrupt_json_and_allow_hwm_reset(self) -> None:
        cid = "A1_kv_8bit_reuse"
        with tempfile.TemporaryDirectory(prefix="seppia_hwm_iso_") as td:
            tmp = Path(td)
            bdir = tmp / "ledger"
            bdir.mkdir()

            def write_rec(name: str, tag: str, gpu_name: str, cc: str, dec: float) -> Path:
                doc = copy.deepcopy(SAMPLE_BASELINE)
                doc["tag"] = tag
                doc["hardware"] = {"gpu_name": gpu_name, "cc": cc, "vram_gib": 24.0}
                doc["cases"] = {cid: dict(SAMPLE_BASELINE["cases"][cid], decode_tok_s=dec)}
                p = bdir / name
                p.write_text(json.dumps(doc), encoding="utf-8")
                return p

            write_rec("v0.7.9_release_gate_rtx4090_old.json", "v0.7.9", "NVIDIA GeForce RTX 4090", "sm_89", 999.0)
            write_rec("v0.8.0_release_gate_rtx3090_other.json", "v0.8.0", "NVIDIA GeForce RTX 3090", "sm_86", 888.0)
            write_rec("v0.8.0_release_gate_rtx4090_a.json", "v0.8.0", "NVIDIA GeForce RTX 4090", "sm_89", 200.0)
            write_rec("v0.8.5_release_gate_rtx4090_b.json", "v0.8.5", "NVIDIA GeForce RTX 4090", "sm_89", 198.5)

            hwm_4090 = gate.discover_hwm_baseline(bdir, "rtx4090", "v0.8")
            assert hwm_4090 is not None
            self.assertEqual(hwm_4090["cases"][cid]["decode_tok_s"], 200.0)
            self.assertEqual(hwm_4090["source_tags"], ["v0.8.0", "v0.8.5"])

            hwm_3090 = gate.discover_hwm_baseline(bdir, "rtx3090", "v0.8")
            assert hwm_3090 is not None
            self.assertEqual(hwm_3090["cases"][cid]["decode_tok_s"], 888.0)

            (bdir / "v0.8.4_release_gate_rtx3090_corrupt.json").write_text("{bad json", encoding="utf-8")
            self.assertIsNotNone(gate.discover_hwm_baseline(bdir, "rtx4090", "v0.8"))
            with self.assertRaisesRegex(ValueError, "corrupt baseline JSON"):
                gate.discover_hwm_baseline(bdir, "rtx3090", "v0.8")

            corrupt_4090 = bdir / "v0.8.4_release_gate_rtx4090_corrupt.json"
            corrupt_4090.write_text("{truncated", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "corrupt baseline JSON"):
                gate.discover_hwm_baseline(bdir, "rtx4090", "v0.8")
            corrupt_4090.unlink()

            fake_bin = tmp / "seppia"
            fake_bin.write_bytes(b"#!/bin/sh\n")
            fake_model = tmp / "qwen4.gguf"
            fake_model.write_bytes(b"GGUF")
            fake_df = tmp / "dflash2"
            fake_df.mkdir()
            manifest_path = tmp / "manifest.json"
            manifest_path.write_text(
                json.dumps({"qwen4_iq4xs": str(fake_model), "qwen4_dflash2": str(fake_df)}),
                encoding="utf-8",
            )
            for empty_reason in ("", "   \t\n "):
                rc_empty = gate.main([
                    "--bin", str(fake_bin), "--manifest", str(manifest_path),
                    "--tier", "quick", "--cases", cid, "--dry-run",
                    "--allow-hwm-reset", empty_reason,
                ])
                self.assertEqual(rc_empty, 2)

            out_receipt = tmp / "receipt_reset.json"

            def fake_run_case(_spec, **_kw):
                return dict(SAMPLE_BASELINE["cases"][cid], decode_tok_s=197.0)

            with (
                mock.patch.object(
                    gate,
                    "collect_hardware_metadata",
                    return_value={"gpu_name": "NVIDIA GeForce RTX 4090", "cc": "sm_89", "vram_gib": 24.0},
                ),
                mock.patch.object(gate, "_run_case", side_effect=fake_run_case),
            ):
                rc_no_reset = gate.main([
                    "--bin", str(fake_bin), "--manifest", str(manifest_path),
                    "--tier", "quick", "--cases", cid, "--tag", "v0.8.6",
                    "--baseline-dir", str(bdir),
                ])
                self.assertEqual(rc_no_reset, 1)

                rc_reset = gate.main([
                    "--bin", str(fake_bin), "--manifest", str(manifest_path),
                    "--tier", "quick", "--cases", cid, "--tag", "v0.8.6",
                    "--baseline-dir", str(bdir),
                    "--allow-hwm-reset", "v0.8.6 precision safety fix",
                    "--out", str(out_receipt),
                ])
                self.assertEqual(rc_reset, 0)
            rec = json.loads(out_receipt.read_text(encoding="utf-8"))
            self.assertEqual(rec["hwm_reset_reason"], "v0.8.6 precision safety fix")

    def test_v086_warn_taxonomy_and_m1_m2_m3_m4_cases(self) -> None:
        self.assertIn("kv_grow_oom_clamped", gate.FORBIDDEN_ALWAYS_WARN_TAGS)
        self.assertNotIn("ple_mmap_fallback", gate.FORBIDDEN_ALWAYS_WARN_TAGS)
        self.assertEqual(
            gate.CASE_ALLOWED_WARN_TAGS["M1_auto_ctx_near_max_admit"],
            frozenset({"auto_embed_host", "ctx_reconciled_post_capture"}),
        )
        self.assertEqual(
            gate.CASE_ALLOWED_WARN_TAGS["M4_soak_smoke"],
            frozenset({"auto_embed_host", "ctx_reconciled_post_capture"}),
        )
        self.assertIn("ple_mmap_fallback", gate.CASE_ALLOWED_WARN_TAGS["M2_wsl2_sim_ple_verify"])

        for cid in ("A1_kv_8bit_reuse", "B1_tight_20g_qwen4", "M1_auto_ctx_near_max_admit", "M2_wsl2_sim_ple_verify", "M4_soak_smoke"):
            row = {"decode_graph": "ON(replays=10)", "perf_warns": ["kv_grow_oom_clamped(x1: oom)"]}
            if cid == "B1_tight_20g_qwen4":
                row = {**SAMPLE_BASELINE["cases"][cid], "perf_warns": ["kv_grow_oom_clamped(x1: oom)"]}
            fails = gate.evaluate_case_floors(cid, row)
            self.assertTrue(any("kv_grow_oom_clamped" in f for f in fails), f"{cid}: {fails}")

        for non_wl in ("A1_kv_8bit_reuse", "M1_auto_ctx_near_max_admit", "M4_soak_smoke", "Z1_zero_flag_defaults"):
            fails = gate.evaluate_case_floors(non_wl, {"decode_graph": "ON(replays=10)", "perf_warns": ["ple_mmap_fallback(x1)"]})
            self.assertTrue(any("ple_mmap_fallback" in f for f in fails), f"{non_wl}: {fails}")
        self.assertEqual(
            gate.evaluate_case_floors("M2_wsl2_sim_ple_verify", {"decode_graph": "ON(replays=10)", "perf_warns": ["ple_mmap_fallback(x1)"]}),
            [],
        )
        self.assertEqual(
            gate.evaluate_case_floors(
                "M1_auto_ctx_near_max_admit",
                {
                    "fitted_ctx_tokens": 32768,
                    "rejected_exact_max_tokens": True,
                    "decode_graph": "ON(replays=10)",
                    "decode_graph_off_count": 0,
                    "perf_warns": ["auto_embed_host(x1)", "ctx_reconciled_post_capture(x1)"],
                },
            ),
            [],
        )

        by_id = {s["id"]: s for s in gate.CASE_SPECS}
        self.assertEqual(by_id["M1_auto_ctx_near_max_admit"]["tiers"], ("quick", "release"))
        self.assertEqual(by_id["M2_wsl2_sim_ple_verify"]["tiers"], ("release",))
        self.assertEqual(by_id["M3_deepseek_paged_mla"]["tiers"], ("release",))
        self.assertEqual(by_id["M3_deepseek_paged_mla"]["required_slots"], ("deepseek_checkpoint",))
        self.assertEqual(by_id["M4_soak_smoke"]["tiers"], ("release",))

    def test_v086_m1_m2_m3_run_case_wiring(self) -> None:
        by_id = {s["id"]: s for s in gate.CASE_SPECS}
        import memory_growth

        with tempfile.TemporaryDirectory(prefix="seppia_m1_wire_") as td:
            log = Path(td) / "srv.log"
            log.write_text("", encoding="utf-8")
            seen_m1_args: list[str] = []

            @contextlib.contextmanager
            def fake_m1_server(_bin: Path, _model: Path, extra: list[str], _port: int):
                seen_m1_args.extend(extra)
                yield "http://127.0.0.1:19990", log

            with (
                mock.patch.object(gate, "managed_server", fake_m1_server),
                mock.patch.object(
                    gate,
                    "_http_json",
                    return_value={
                        "kv": {"format": "seal3", "max_tokens": 32768},
                        "perf_gates": {"decode_graph": "ON(replays=8)", "spec_graph": "ON(replays=8)", "fallback_notes": []},
                    },
                ),
                mock.patch.object(
                    memory_growth,
                    "exercise_auto_max_ctx",
                    return_value={
                        "fitted_ctx_tokens": 32768,
                        "auto_max_ctx_tokens": 32768,
                        "near_max_prompt_tokens": 31129,
                        "exact_max_minus_1_tokens": 32767,
                        "rejected_exact_max_tokens": True,
                        "decode_graph": "ON(replays=8)",
                        "decode_graph_off_count": 0,
                        "perf_warns": [],
                        "log_offset": 0,
                    },
                ) as probe_mock,
            ):
                m1_res = gate._run_case(
                    by_id["M1_auto_ctx_near_max_admit"],
                    seppia_bin=Path("seppia"),
                    manifest={"qwen4_iq4xs": Path("q4.gguf"), "qwen4_dflash2": Path("df")},
                    port=19990,
                    with_nsys=False,
                    with_truetok=False,
                )
            self.assertIn("--ctx", seen_m1_args)
            self.assertEqual(seen_m1_args[seen_m1_args.index("--ctx") + 1], "auto")
            self.assertIn("--embed-host", seen_m1_args)
            self.assertEqual(probe_mock.call_count, 1)
            self.assertEqual(m1_res["fitted_ctx_tokens"], 32768)
            self.assertEqual(gate.evaluate_case_floors("M1_auto_ctx_near_max_admit", m1_res), [])

        captured_env: dict[str, str] = {}

        def fake_reuse(_bin, _model, extra, _port, _kv, _mid, *, env=None, **_kw):
            self.assertIn("--embed-host", extra)
            self.assertIsNotNone(env)
            captured_env.update(env)
            return {
                "model_id": "qwen4_iq4xs",
                "kv_format": "seal3",
                "prefill_tok_s": 10000.0,
                "decode_tok_s": 120.0,
                "decode_graph": "ON(replays=16)",
                "spec_graph": "ON(replays=16)",
                "reuse_mode": "extend",
                "reused_pct": 99.0,
                "perf_warns": ["ple_mmap_fallback(x1)"],
            }

        with (
            mock.patch.object(gate, "collect_hardware_metadata", return_value={"host_ram_gib": 64.0}),
            mock.patch.object(gate, "_run_reuse", side_effect=fake_reuse),
        ):
            m2_res = gate._run_case(
                by_id["M2_wsl2_sim_ple_verify"],
                seppia_bin=Path("seppia"),
                manifest={"qwen4_iq4xs": Path("q4.gguf"), "qwen4_dflash2": Path("df")},
                port=19989,
                with_nsys=False,
                with_truetok=False,
            )
        self.assertEqual(captured_env.get("SEPPIA_SIMULATE_WSL2"), "1")
        self.assertEqual(captured_env.get("SEPPIA_HOST_PIN_LIMIT_MB"), "32768")
        self.assertEqual(gate.evaluate_case_floors("M2_wsl2_sim_ple_verify", m2_res), [])

        with tempfile.TemporaryDirectory(prefix="seppia_m3_wire_") as td:
            log = Path(td) / "m3.log"
            log.write_text(SAMPLE_STDERR, encoding="utf-8")
            seen_m3_args: list[str] = []

            @contextlib.contextmanager
            def fake_m3_server(_bin: Path, _model: Path, extra: list[str], _port: int):
                seen_m3_args.extend(extra)
                yield "http://127.0.0.1:19988", log

            with (
                mock.patch.object(gate, "managed_server", fake_m3_server),
                mock.patch.object(gate.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="", stderr="")),
                mock.patch.object(gate, "_chat_completion", return_value="ok"),
                mock.patch.object(
                    gate,
                    "_http_json",
                    return_value={
                        "kv": {"format": "int8", "max_tokens": 32768},
                        "batch": {"max": 4},
                        "drafter": {"kind": "none"},
                        "last_request": {"generated_tokens": 64, "spec_rounds": 16, "decode_s": 0.375},
                        "perf_gates": {"decode_graph": "ON(replays=64)", "spec_graph": "N/A", "fallback_notes": []},
                    },
                ),
            ):
                m3_res = gate._run_case(
                    by_id["M3_deepseek_paged_mla"],
                    seppia_bin=Path("seppia"),
                    manifest={"deepseek_checkpoint": Path("ds.gguf")},
                    port=19988,
                    with_nsys=False,
                    with_truetok=False,
                )
            self.assertIn("--kv-resident", seen_m3_args)
            self.assertEqual(seen_m3_args[seen_m3_args.index("--kv-resident") + 1], "auto")
            self.assertEqual(m3_res["actual_slots"], 4)
            self.assertTrue(m3_res["serve_identity_pass"])
            self.assertEqual(gate.evaluate_case_floors("M3_deepseek_paged_mla", m3_res), [])

            nvme_ok = dict(
                m3_res,
                backing_tier="nvme_mmap",
                decode_graph="OFF(tier3_nvme_experts)",
                perf_warns=["decode_graph_off_offload_tier(x1)"],
            )
            self.assertEqual(gate.evaluate_case_floors("M3_deepseek_paged_mla", nvme_ok), [])
            ram_bad = dict(nvme_ok, backing_tier="ram")
            self.assertTrue(
                any("decode_graph" in f for f in gate.evaluate_case_floors("M3_deepseek_paged_mla", ram_bad))
            )
            other_off_bad = dict(nvme_ok, decode_graph="OFF(oom)")
            self.assertTrue(
                any("decode_graph" in f for f in gate.evaluate_case_floors("M3_deepseek_paged_mla", other_off_bad))
            )

    def test_v086_m5_m6_m7_m8_m9_specs_floors_and_red_failures(self) -> None:
        by_id = {s["id"]: s for s in gate.CASE_SPECS}
        all_m = (
            "M1_auto_ctx_near_max_admit",
            "M2_wsl2_sim_ple_verify",
            "M3_deepseek_paged_mla",
            "M4_soak_smoke",
            "M5_vram_budget_ladder",
            "M6_1m_grow_shrink_direct_recovery",
            "M7_mixed_soak_vision_abort_diskfull",
            "M8_wddm_wsl2_native_parity",
            "M9_multigpu_isolation",
        )
        for cid in all_m:
            self.assertIn(cid, by_id)
        self.assertEqual(len(gate.CASE_SPECS), len(by_id))
        self.assertEqual(by_id["M5_vram_budget_ladder"]["tiers"], ("quick", "release"))
        self.assertEqual(gate.M5_QUICK_BUDGETS_GB, (18.0, 22.0, 23.0))
        self.assertEqual(gate.M5_RELEASE_BUDGETS_GB, (16.0, 18.0, 20.0, 21.0, 22.0, 22.5, 23.0, 23.5, 24.0))
        self.assertEqual(by_id["M6_1m_grow_shrink_direct_recovery"]["tiers"], ("release",))
        self.assertEqual(by_id["M7_mixed_soak_vision_abort_diskfull"]["tiers"], ("release",))
        self.assertEqual(by_id["M8_wddm_wsl2_native_parity"]["tiers"], ("release",))
        self.assertEqual(by_id["M9_multigpu_isolation"]["tiers"], ("release",))
        self.assertEqual(by_id["M9_multigpu_isolation"]["min_gpus"], 2)
        # ple_mmap_fallback remains forbidden on M5..M9 (allowed ONLY on M2)
        for cid in all_m:
            if cid == "M2_wsl2_sim_ple_verify":
                continue
            fails = gate.evaluate_case_floors(cid, {"decode_graph": "ON(replays=1)", "perf_warns": ["ple_mmap_fallback(x1)"]})
            self.assertTrue(any("ple_mmap_fallback" in f for f in fails), f"{cid}: {fails}")

        # M5_vram_budget_ladder GREEN & RED checks
        gib = 1024 ** 3
        good_rungs = [
            {"budget_gb": 18.0, "budget_bytes": 18 * gib, "nvml_process_vram_bytes": 17 * gib, "fitted_ctx_tokens": 32768, "live_moe_slots": 160, "decode_tok_s": 100.0, "max_batch_slots": 2, "floor_collapsed": False, "perf_warns": []},
            {"budget_gb": 22.0, "budget_bytes": 22 * gib, "nvml_process_vram_bytes": 21 * gib, "fitted_ctx_tokens": 65536, "live_moe_slots": 220, "decode_tok_s": 110.0, "max_batch_slots": 3, "floor_collapsed": False, "perf_warns": []},
            {"budget_gb": 23.0, "budget_bytes": 23 * gib, "nvml_process_vram_bytes": 22 * gib, "fitted_ctx_tokens": 65536, "live_moe_slots": 240, "decode_tok_s": 108.0, "max_batch_slots": 4, "floor_collapsed": False, "perf_warns": []},
        ]
        self.assertEqual(
            gate.evaluate_case_floors(
                "M5_vram_budget_ladder",
                {"ladder_rungs": good_rungs, "decode_graph": "ON(ladder)", "perf_warns": []},
            ),
            [],
        )

        for label, mutate, needle in (
            ("over_budget", lambda r: r[0].__setitem__("nvml_process_vram_bytes", 19 * gib), "exceeds budget_bytes"),
            ("ctx_drop", lambda r: r[2].__setitem__("fitted_ctx_tokens", 32768), "non-monotonic fitted_ctx_tokens"),
            ("slot_drop", lambda r: r[2].__setitem__("live_moe_slots", 200), "non-monotonic live_moe_slots"),
            ("decode_cliff", lambda r: r[2].__setitem__("decode_tok_s", 100.0), "non-monotonic decode_tok_s"),
            ("batch_drop", lambda r: r[2].__setitem__("max_batch_slots", 2), "non-monotonic max_batch_slots"),
            ("floor_collapse", lambda r: r[1].__setitem__("floor_collapsed", True), "floor-collapse"),
            ("tier_host_disabled", lambda r: r[1].__setitem__("perf_warns", ["tier_host_disabled(x1)"]), "tier_host_disabled"),
        ):
            rungs = copy.deepcopy(good_rungs)
            mutate(rungs)
            with self.subTest(m5=label):
                fails = gate.evaluate_case_floors(
                    "M5_vram_budget_ladder",
                    {"ladder_rungs": rungs, "decode_graph": "ON(replays=12)", "perf_warns": []},
                )
                self.assertTrue(any(needle in f for f in fails), f"{label}: {fails}")

        # Real _run_case("M5_vram_budget_ladder") propagation: decode_graph=OFF & floor_collapsed must FAIL closed.
        with tempfile.TemporaryDirectory(prefix="seppia_m5_prop_") as td:
            m5_log_off = Path(td) / "off.log"
            m5_log_off.write_text(
                "[seppia:perf] decode_graph=OFF(disabled) spec_graph=N/A l2_hints=ON "
                "kv_format=int8 reuse=none reused=0 prefilled=2048 generated=64 "
                "prefill=0.200s decode=0.640s ttft=0.200s total=0.840s vram=17.00/24.00GiB\n",
                encoding="utf-8",
            )
            m5_log_clamp = Path(td) / "clamp.log"
            m5_log_clamp.write_text(
                "[seppia:perf] decode_graph=ON(replays=32) spec_graph=N/A l2_hints=ON "
                "kv_format=int8 reuse=none reused=0 prefilled=2048 generated=64 "
                "prefill=0.200s decode=0.640s ttft=0.200s total=0.840s vram=17.00/24.00GiB\n"
                "[seppia:perf:warn] kv_grow_oom_clamped(x1): clamped\n",
                encoding="utf-8",
            )
            for tag, log_f, expect_needle in (
                ("m5_decode_graph_off", m5_log_off, "decode_graph"),
                ("m5_floor_collapse_from_warn", m5_log_clamp, "floor-collapse"),
            ):
                @contextlib.contextmanager
                def fake_m5_srv(_bin: Path, _model: Path, _extra: list[str], _port: int, *, pid_out=None, _lf=log_f):
                    if pid_out is not None:
                        pid_out.append(7777)
                    yield "http://127.0.0.1:19985", _lf

                class _FakeGpuMon:
                    def __init__(self, *_a: Any) -> None:
                        pass

                    def sample(self) -> tuple[float, dict[int, float]]:
                        return 17000.0, {7777: 17000.0}

                    def close(self) -> None:
                        pass

                with (
                    mock.patch.object(gate, "managed_server", fake_m5_srv),
                    mock.patch.object(gate, "_chat_completion", return_value="ok"),
                    mock.patch.object(
                        gate,
                        "_http_json",
                        return_value={
                            "gpu": {"vram_used_bytes": 17 * gib},
                            "kv": {"max_tokens": 32768},
                            "moe_cache": {"live_slots": 160},
                            "batch": {"max": 2},
                            "perf_gates": {"decode_graph": "ON(replays=32)", "fallback_notes": []},
                        },
                    ),
                    mock.patch.object(gate.profile_mem, "GpuMonitor", _FakeGpuMon),
                ):
                    m5_res = gate._run_case(
                        by_id["M5_vram_budget_ladder"],
                        seppia_bin=Path("seppia"),
                        manifest={"qwen4_iq4xs": Path("q4.gguf"), "qwen4_dflash2": Path("df")},
                        port=19985,
                        with_nsys=False,
                        with_truetok=False,
                        tier="quick",
                    )
                fails = gate.evaluate_case_floors("M5_vram_budget_ladder", m5_res)
                self.assertTrue(any(expect_needle in f for f in fails), f"{tag}: {fails}")
                if tag == "m5_floor_collapse_from_warn":
                    self.assertTrue(all(r["floor_collapsed"] for r in m5_res["ladder_rungs"]))

        # _check_graph_gate(required=True) must fail closed on val=None.
        none_fails: list[str] = []
        gate._check_graph_gate("decode_graph", None, none_fails, "X_none", required=True)
        self.assertTrue(any("missing" in f for f in none_fails), none_fails)

        # M6_1m_grow_shrink_direct_recovery GREEN & RED checks
        good_m6 = {
            "near_1m_http_200": True,
            "fitted_ctx_tokens": 1_048_576,
            "baseline_live_slots": 240,
            "post_live_slots": 240,
            "baseline_direct_experts": 128,
            "post_direct_experts": 128,
            "baseline_decode_tok_s": 100.0,
            "post_decode_tok_s": 99.2,
            "baseline_vram_mib": 18432.0,
            "post_vram_mib": 18432.0,
            "vram_leak_mb": 0.0,
            "live_graph_inst_count": 0,
            "decode_graph": "ON(replays=32)",
            "perf_warns": [],
        }
        self.assertEqual(gate.evaluate_case_floors("M6_1m_grow_shrink_direct_recovery", good_m6), [])
        for field, bad_val, needle in (
            ("near_1m_http_200", False, "HTTP 200"),
            ("post_live_slots", 220, "live_slots"),
            ("post_direct_experts", 120, "direct_experts"),
            ("post_decode_tok_s", 98.5, "post_decode_tok_s"),
            ("vram_leak_mb", 8.0, "vram_leak_mb"),
            ("live_graph_inst_count", 2, "live_graph_inst_count"),
        ):
            with self.subTest(m6=field):
                bad = dict(good_m6)
                bad[field] = bad_val
                fails = gate.evaluate_case_floors("M6_1m_grow_shrink_direct_recovery", bad)
                self.assertTrue(any(needle in f for f in fails), f"{field}: {fails}")

        # M7_mixed_soak_vision_abort_diskfull GREEN & RED checks + _run_case wiring
        good_m7 = {
            "soak": {"passed": True, "failures": []},
            "admin_control_cycles": 10,
            "disk_tmp_files_remaining": 0,
            "vram_leak_mb": 0.0,
            "fd_leak": 0,
            "orphans": 0,
            "decode_graph": "ON(soak)",
            "perf_warns": [],
        }
        self.assertEqual(gate.evaluate_case_floors("M7_mixed_soak_vision_abort_diskfull", good_m7), [])
        self.assertTrue(any("disk_tmp_files_remaining" in f for f in gate.evaluate_case_floors("M7_mixed_soak_vision_abort_diskfull", {**good_m7, "disk_tmp_files_remaining": 1})))
        self.assertTrue(any("admin_control_cycles" in f for f in gate.evaluate_case_floors("M7_mixed_soak_vision_abort_diskfull", {**good_m7, "admin_control_cycles": 0})))

        import soak_test

        seen_m7_args: list[str] = []

        @contextlib.contextmanager
        def fake_m7_server(_bin: Path, _model: Path, extra: list[str], _port: int, *, pid_out=None):
            seen_m7_args.extend(extra)
            if pid_out is not None:
                pid_out.append(5555)
            yield "http://127.0.0.1:19980", Path("/dev/null")

        with (
            mock.patch.object(gate, "managed_server", fake_m7_server),
            mock.patch.object(gate.profile_mem, "discover_tree", return_value=(set(), {})),
            mock.patch.object(
                soak_test,
                "run_soak",
                return_value={
                    "passed": True,
                    "failures": [],
                    "admin_control_cycles": 10,
                    "disk_tmp_files_remaining": 0,
                    "vram_delta_mib": 0.0,
                    "fd_delta": 0,
                    "decode_graph_off_count": 0,
                    "decode_graph_on_count": 10,
                    "perf_lines_seen": 10,
                    "forbidden_warns": [],
                },
            ) as m7_soak_mock,
        ):
            m7_res = gate._run_case(
                by_id["M7_mixed_soak_vision_abort_diskfull"],
                seppia_bin=Path("seppia"),
                manifest={"qwen4_iq4xs": Path("q4.gguf"), "qwen4_dflash2": Path("df")},
                port=19980,
                with_nsys=False,
                with_truetok=False,
            )
        self.assertIn("--admin-port", seen_m7_args)
        self.assertIn("--kv-disk", seen_m7_args)
        self.assertNotIn("--kv-disk-dir", seen_m7_args)
        self.assertNotIn("--mmproj", seen_m7_args)
        self.assertNotIn("--vision-path", seen_m7_args)
        self.assertEqual(seen_m7_args[seen_m7_args.index("--admin-port") + 1], "19981")
        self.assertEqual(m7_soak_mock.call_args.kwargs["admin_url"], "http://127.0.0.1:19981")
        self.assertTrue(m7_soak_mock.call_args.kwargs["exercise_admin_controls"])
        self.assertIsNotNone(m7_soak_mock.call_args.kwargs["vision_fixture"])
        self.assertEqual(gate.evaluate_case_floors("M7_mixed_soak_vision_abort_diskfull", m7_res), [])

        with tempfile.TemporaryDirectory(prefix="seppia_m7_mmproj_") as td:
            existing_mmproj = Path(td) / "mmproj-BF16.gguf"
            existing_mmproj.write_bytes(b"GGUF")
            missing_mmproj = Path(td) / "missing-mmproj.gguf"

            for mmproj_p, expect_present in ((existing_mmproj, True), (missing_mmproj, False)):
                seen_m7_args.clear()
                with (
                    mock.patch.object(gate, "managed_server", fake_m7_server),
                    mock.patch.object(gate.profile_mem, "discover_tree", return_value=(set(), {})),
                    mock.patch.object(
                        soak_test,
                        "run_soak",
                        return_value={
                            "passed": True,
                            "failures": [],
                            "admin_control_cycles": 10,
                            "disk_tmp_files_remaining": 0,
                            "vram_delta_mib": 0.0,
                            "fd_delta": 0,
                            "decode_graph_off_count": 0,
                            "decode_graph_on_count": 10,
                            "perf_lines_seen": 10,
                            "forbidden_warns": [],
                        },
                    ),
                ):
                    gate._run_case(
                        by_id["M7_mixed_soak_vision_abort_diskfull"],
                        seppia_bin=Path("seppia"),
                        manifest={
                            "qwen4_iq4xs": Path("q4.gguf"),
                            "qwen4_dflash2": Path("df"),
                            "qwen4_mmproj": mmproj_p,
                        },
                        port=19980,
                        with_nsys=False,
                        with_truetok=False,
                    )
                self.assertNotIn("--mmproj", seen_m7_args)
                if expect_present:
                    self.assertIn("--vision-path", seen_m7_args)
                    self.assertEqual(
                        seen_m7_args[seen_m7_args.index("--vision-path") + 1], str(mmproj_p)
                    )
                else:
                    self.assertNotIn("--vision-path", seen_m7_args)

        # M8_wddm_wsl2_native_parity GREEN & RED checks
        good_m8 = {
            "is_wddm": True,
            "vmm_ram_parking": False,
            "host_pin_limit_bytes": 14 * gib,
            "host_ram_total_bytes": 32 * gib,
            "os_reserve_bytes": 2 * gib,
            "dedicated_vram_used_bytes": 20 * gib,
            "physical_vram_bytes": 24 * gib,
            "tdr_or_304_crashes": 0,
            "decode_graph": "ON(replays=10)",
            "perf_warns": [],
        }
        self.assertEqual(gate.evaluate_case_floors("M8_wddm_wsl2_native_parity", good_m8), [])
        for field, bad_val, needle in (
            ("is_wddm", False, "is_wddm"),
            ("vmm_ram_parking", True, "vmm_ram_parking"),
            ("host_pin_limit_bytes", 15 * gib, "host_pin_limit_bytes"),
            ("dedicated_vram_used_bytes", 25 * gib, "dedicated_vram_used_bytes"),
            ("tdr_or_304_crashes", 1, "tdr_or_304_crashes"),
        ):
            with self.subTest(m8=field):
                bad = dict(good_m8)
                bad[field] = bad_val
                fails = gate.evaluate_case_floors("M8_wddm_wsl2_native_parity", bad)
                self.assertTrue(any(needle in f for f in fails), f"{field}: {fails}")

        # M9_multigpu_isolation GREEN & RED checks
        good_m9 = {
            "soak_gpu0": {"passed": True, "failures": []},
            "soak_gpu1": {"passed": True, "failures": []},
            "cross_gpu_exhausted_count": 0,
            "bit_exact_parity": True,
            "decode_graph": "ON(soak)",
            "perf_warns": [],
        }
        self.assertEqual(gate.evaluate_case_floors("M9_multigpu_isolation", good_m9), [])
        self.assertTrue(any("cross_gpu_exhausted_count" in f for f in gate.evaluate_case_floors("M9_multigpu_isolation", {**good_m9, "cross_gpu_exhausted_count": 1})))
        self.assertTrue(any("bit_exact_parity" in f for f in gate.evaluate_case_floors("M9_multigpu_isolation", {**good_m9, "bit_exact_parity": False})))
        self.assertTrue(any("soak_gpu1" in f for f in gate.evaluate_case_floors("M9_multigpu_isolation", {**good_m9, "soak_gpu1": {"passed": False, "failures": ["vram leak"]}})))

    def test_v086_bug1_m8_fail_closed_missing_fields_small_host_and_tdr_scan(self) -> None:
        by_id = {s["id"]: s for s in gate.CASE_SPECS}
        gib = 1024 ** 3

        # Pin cap math consistent on < 12 GiB hosts (8 GiB -> 2 GiB, 10 GiB -> 3 GiB, never clamped up to 4 GiB)
        self.assertEqual(gate.compute_wddm_pin_cap_bytes(8 * gib, 2 * gib), 2 * gib)
        self.assertEqual(gate.compute_wddm_pin_cap_bytes(10 * gib, 2 * gib), 3 * gib)
        self.assertEqual(gate.compute_wddm_pin_cap_bytes(32 * gib, 2 * gib), 14 * gib)
        self.assertEqual(gate.compute_wddm_pin_cap_bytes(4 * gib, 2 * gib), 0)

        # TDR / 304 / 702 crash scanner: missing log fails closed; clean log with 304/702 tokens == 0; crash markers > 0
        with tempfile.TemporaryDirectory(prefix="seppia_m8_tdr_") as td:
            tmp = Path(td)
            with self.assertRaisesRegex(RuntimeError, "missing or unreadable"):
                gate.count_tdr_or_304_crashes(tmp / "nonexistent.log")
            clean_log = tmp / "clean.log"
            clean_log.write_text(
                "[seppia:perf] decode_graph=ON(replays=304) reused=702 prefilled=304 current=702\n",
                encoding="utf-8",
            )
            self.assertEqual(gate.count_tdr_or_304_crashes(clean_log), 0)

            for marker in (
                "CUDA error 304: operating system call failed",
                "cuMemMap failed with status 304",
                "CUDA error 702: launch timeout",
                "cudaErrorOperatingSystem during allocation",
                "cudaErrorLaunchTimeout on decode kernel",
                "Windows WDDM TDR reset detected",
            ):
                bad_log = tmp / "bad.log"
                bad_log.write_text(marker + "\n", encoding="utf-8")
                with self.subTest(marker=marker):
                    self.assertEqual(gate.count_tdr_or_304_crashes(bad_log), 1)

        # _run_case M8: missing plan_doc fields fail closed; < 12 GiB host passes exact cap; TDR in log recorded
        with tempfile.TemporaryDirectory(prefix="seppia_m8_run_") as td:
            log = Path(td) / "m8.log"
            log.write_text("[seppia:perf] decode_graph=ON(replays=8)\n", encoding="utf-8")
            seen_env: dict[str, str] = {}

            @contextlib.contextmanager
            def fake_m8_server(_bin: Path, _model: Path, _extra: list[str], _port: int, *, env=None):
                seen_env.clear()
                if env:
                    seen_env.update(env)
                yield "http://127.0.0.1:19975", log

            stats_ok = {
                "gpu": {"vram_total_bytes": 24 * gib, "vram_used_bytes": 18 * gib},
                "perf_gates": {"decode_graph": "ON(replays=8)", "fallback_notes": []},
            }
            probe_ok = {"fitted_ctx_tokens": 65536, "decode_graph": "ON(replays=8)", "perf_warns": []}

            # RED: empty plan_doc (missing is_wddm, vmm_ram_parking, host_pin_limit_bytes) must raise RuntimeError
            for missing_field in ("is_wddm", "vmm_ram_parking", "host_pin_limit_bytes"):
                partial_plan = {
                    "is_wddm": True,
                    "vmm_ram_parking": False,
                    "host_pin_limit_bytes": 2 * gib,
                }
                del partial_plan[missing_field]
                with (
                    self.subTest(missing=missing_field),
                    mock.patch.object(gate, "collect_hardware_metadata", return_value={"host_ram_gib": 8.0, "vram_gib": 24.0}),
                    mock.patch.object(gate.platform, "system", return_value="Linux"),
                    mock.patch.object(gate.platform, "release", return_value="6.8.0"),
                    mock.patch.object(gate.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=json.dumps(partial_plan), stderr="")),
                    mock.patch.object(gate, "managed_server", fake_m8_server),
                    mock.patch.object(gate, "_http_json", return_value=stats_ok),
                    mock.patch.object(gate.memory_growth, "exercise_auto_max_ctx", return_value=probe_ok),
                    self.assertRaisesRegex(RuntimeError, missing_field),
                ):
                    gate._run_case(
                        by_id["M8_wddm_wsl2_native_parity"],
                        seppia_bin=Path("seppia"),
                        manifest={"qwen4_iq4xs": Path("q4.gguf"), "qwen4_dflash2": Path("df")},
                        port=19975,
                        with_nsys=False,
                        with_truetok=False,
                    )

            # GREEN on 8 GiB (< 12 GiB) host: SEPPIA_HOST_PIN_LIMIT_MB == 2048, passes evaluate_case_floors
            full_plan_8g = {"is_wddm": True, "vmm_ram_parking": False, "host_pin_limit_bytes": 2 * gib}
            with (
                mock.patch.object(gate, "collect_hardware_metadata", return_value={"host_ram_gib": 8.0, "vram_gib": 24.0}),
                mock.patch.object(gate.platform, "system", return_value="Linux"),
                mock.patch.object(gate.platform, "release", return_value="6.8.0"),
                mock.patch.object(gate.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=json.dumps(full_plan_8g), stderr="")),
                mock.patch.object(gate, "managed_server", fake_m8_server),
                mock.patch.object(gate, "_http_json", return_value=stats_ok),
                mock.patch.object(gate.memory_growth, "exercise_auto_max_ctx", return_value=probe_ok),
            ):
                m8_res = gate._run_case(
                    by_id["M8_wddm_wsl2_native_parity"],
                    seppia_bin=Path("seppia"),
                    manifest={"qwen4_iq4xs": Path("q4.gguf"), "qwen4_dflash2": Path("df")},
                    port=19975,
                    with_nsys=False,
                    with_truetok=False,
                )
            self.assertEqual(seen_env.get("SEPPIA_HOST_PIN_LIMIT_MB"), "2048")
            self.assertEqual(m8_res["tdr_or_304_crashes"], 0)
            self.assertEqual(gate.evaluate_case_floors("M8_wddm_wsl2_native_parity", m8_res), [])

            # RED: real TDR / 304 crash line in server log is counted and fails floor check
            log.write_text("[seppia:perf] decode_graph=ON(replays=8)\ncudaErrorOperatingSystem (304)\n", encoding="utf-8")
            with (
                mock.patch.object(gate, "collect_hardware_metadata", return_value={"host_ram_gib": 8.0, "vram_gib": 24.0}),
                mock.patch.object(gate.platform, "system", return_value="Linux"),
                mock.patch.object(gate.platform, "release", return_value="6.8.0"),
                mock.patch.object(gate.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=json.dumps(full_plan_8g), stderr="")),
                mock.patch.object(gate, "managed_server", fake_m8_server),
                mock.patch.object(gate, "_http_json", return_value=stats_ok),
                mock.patch.object(gate.memory_growth, "exercise_auto_max_ctx", return_value=probe_ok),
            ):
                m8_tdr = gate._run_case(
                    by_id["M8_wddm_wsl2_native_parity"],
                    seppia_bin=Path("seppia"),
                    manifest={"qwen4_iq4xs": Path("q4.gguf"), "qwen4_dflash2": Path("df")},
                    port=19975,
                    with_nsys=False,
                    with_truetok=False,
                )
            self.assertEqual(m8_tdr["tdr_or_304_crashes"], 1)
            self.assertTrue(any("tdr_or_304_crashes" in f for f in gate.evaluate_case_floors("M8_wddm_wsl2_native_parity", m8_tdr)))

    def test_v086_bug2_m6_vram_zero_direct_experts_1m_floor_and_graph_inst(self) -> None:
        by_id = {s["id"]: s for s in gate.CASE_SPECS}
        good_m6 = {
            "near_1m_http_200": True,
            "fitted_ctx_tokens": 1_048_576,
            "baseline_live_slots": 240,
            "post_live_slots": 240,
            "baseline_direct_experts": 128,
            "post_direct_experts": 128,
            "baseline_decode_tok_s": 100.0,
            "post_decode_tok_s": 99.2,
            "baseline_vram_mib": 18432.0,
            "post_vram_mib": 18432.0,
            "vram_leak_mb": 0.0,
            "live_graph_inst_count": 0,
            "decode_graph": "ON(replays=32)",
            "perf_warns": [],
        }
        # Floor checks: 0 live_slots, 0 direct_experts, sub-1M fitted_ctx, 0 VRAM, unmeasured graph_inst all FAIL
        for field, bad_val, needle in (
            ("baseline_live_slots", 0, "invalid live_slots"),
            ("baseline_direct_experts", 0, "invalid direct_experts"),
            ("fitted_ctx_tokens", 65536, "near-1M floor"),
            ("baseline_vram_mib", 0.0, "invalid VRAM"),
            ("post_vram_mib", 0.0, "invalid VRAM"),
            ("live_graph_inst_count", None, "missing required metrics"),
        ):
            with self.subTest(m6_floor=field):
                bad = dict(good_m6)
                bad[field] = bad_val
                if field == "baseline_live_slots":
                    bad["post_live_slots"] = 0
                if field == "baseline_direct_experts":
                    bad["post_direct_experts"] = 0
                fails = gate.evaluate_case_floors("M6_1m_grow_shrink_direct_recovery", bad)
                self.assertTrue(any(needle in f for f in fails), f"{field}: {fails}")

        # _run_case M6 wiring: fail closed on 0 VRAM, missing direct_experts, unmeasured live_graph_inst; detect real log hit
        with tempfile.TemporaryDirectory(prefix="seppia_m6_run_") as td:
            log = Path(td) / "m6.log"
            base_line = (
                "[seppia:perf] decode_graph=ON(replays=16) spec_graph=N/A kv_format=seal2 "
                "reuse=none reused=0 prefilled=32 generated=64 accept=N/A "
                "prefill=0.010s decode=0.500s ttft=0.010s total=0.510s\n"
            )

            def run_m6(
                *,
                vram_samples: list[float],
                base_stats: dict[str, Any],
                post_stats: dict[str, Any],
                extra_post_log: str = "",
                fitted_ctx: int = 1_048_576,
            ) -> dict[str, Any]:
                log.write_text(base_line, encoding="utf-8")
                v_iter = iter(vram_samples)
                s_iter = iter([base_stats, post_stats])

                class FakeGpuMon:
                    def __init__(self, _idx: Any) -> None:
                        pass

                    def sample(self) -> tuple[float, dict[int, float]]:
                        val = next(v_iter)
                        return val, {7001: val}

                    def close(self) -> None:
                        return

                @contextlib.contextmanager
                def fake_srv(_bin: Path, _model: Path, _extra: list[str], _port: int, **kw: Any):
                    if kw.get("pid_out") is not None:
                        kw["pid_out"].append(7001)
                    yield "http://127.0.0.1:19974", log

                def fake_chat(_url: str, _prompt: str, **_kw: Any) -> str:
                    with log.open("a", encoding="utf-8") as fh:
                        fh.write(base_line + extra_post_log)
                    return "ok"

                with (
                    mock.patch.object(gate.profile_mem, "GpuMonitor", FakeGpuMon),
                    mock.patch.object(gate, "managed_server", fake_srv),
                    mock.patch.object(gate, "_chat_completion", side_effect=fake_chat),
                    mock.patch.object(gate, "_http_json", side_effect=lambda *_a, **_kw: next(s_iter)),
                    mock.patch.object(
                        gate.memory_growth,
                        "exercise_auto_max_ctx",
                        return_value={"fitted_ctx_tokens": fitted_ctx, "rejected_exact_max_tokens": True},
                    ),
                ):
                    return gate._run_case(
                        by_id["M6_1m_grow_shrink_direct_recovery"],
                        seppia_bin=Path("seppia"),
                        manifest={"qwen4_iq4xs": Path("q4.gguf"), "qwen4_dflash2": Path("df")},
                        port=19974,
                        with_nsys=False,
                        with_truetok=False,
                    )

            stats_full = {
                "moe_cache": {"live_slots": 240, "direct_experts": 128},
                "spill": {"min_layer_live_slots": 240},
                "perf_gates": {"decode_graph": "ON(replays=16)", "live_graph_inst_count": 0, "fallback_notes": []},
            }

            # RED: 0.0 -> 0.0 VRAM must fail closed (never 0.0 - 0.0 = 0.0)
            with self.assertRaisesRegex(RuntimeError, "VRAM measurement failed closed"):
                run_m6(vram_samples=[0.0, 0.0], base_stats=stats_full, post_stats=stats_full)

            # RED: missing direct_experts must fail closed (never alias live_slots)
            stats_no_direct = copy.deepcopy(stats_full)
            del stats_no_direct["moe_cache"]["direct_experts"]
            with self.assertRaisesRegex(RuntimeError, "direct_experts"):
                run_m6(vram_samples=[18000.0, 18000.0], base_stats=stats_no_direct, post_stats=stats_no_direct)

            # RED: unmeasured live_graph_inst_count must fail closed
            stats_no_lgi = copy.deepcopy(stats_full)
            del stats_no_lgi["perf_gates"]["live_graph_inst_count"]
            with self.assertRaisesRegex(RuntimeError, "live_graph_inst_count unmeasured"):
                run_m6(vram_samples=[18000.0, 18000.0], base_stats=stats_no_lgi, post_stats=stats_no_lgi)

            # RED: cudaGraphInstantiate marker in post-baseline log is detected and fails floor
            m6_rebuild = run_m6(
                vram_samples=[18000.0, 18000.0],
                base_stats=stats_full,
                post_stats=stats_full,
                extra_post_log="WARN: cudaGraphInstantiate triggered after VMM shrink\n",
            )
            self.assertGreater(m6_rebuild["live_graph_inst_count"], 0)
            self.assertTrue(any("live_graph_inst_count" in f for f in gate.evaluate_case_floors("M6_1m_grow_shrink_direct_recovery", m6_rebuild)))

            # GREEN: real VRAM, real direct_experts, >= 900K ctx, measured 0 graph inst
            m6_ok = run_m6(vram_samples=[18000.0, 18000.0], base_stats=stats_full, post_stats=stats_full)
            self.assertEqual(gate.evaluate_case_floors("M6_1m_grow_shrink_direct_recovery", m6_ok), [])

    def test_v086_bug3_bug7_bug8_m9_gpu_index_required_keys_m5_dups_m7_orphans_hwm_and_zero_cases(self) -> None:
        by_id = {s["id"]: s for s in gate.CASE_SPECS}
        gib = 1024 ** 3

        # CUT 1: single source of truth FORBIDDEN_ALWAYS_WARN_TAGS
        self.assertIs(gate.FORBIDDEN_ALWAYS_WARN_TAGS, gate.memory_growth.FORBIDDEN_ALWAYS_WARN_TAGS)

        # BUG 7a: Empty dict {} AND partial dict {"perf_warns": []} fail closed for ALL of M1, M4, M5, M6, M7, M8, M9
        for cid in (
            "M1_auto_ctx_near_max_admit",
            "M4_soak_smoke",
            "M5_vram_budget_ladder",
            "M6_1m_grow_shrink_direct_recovery",
            "M7_mixed_soak_vision_abort_diskfull",
            "M8_wddm_wsl2_native_parity",
            "M9_multigpu_isolation",
        ):
            with self.subTest(empty_case=cid):
                empty_fails = gate.evaluate_case_floors(cid, {})
                self.assertTrue(len(empty_fails) > 0, f"{cid}: empty dict must fail closed")
                partial_fails = gate.evaluate_case_floors(cid, {"perf_warns": []})
                self.assertTrue(
                    any("missing required metrics" in f for f in partial_fails),
                    f"{cid}: {partial_fails}",
                )

        # BUG 7b: M5 fails closed on duplicate or non-strictly-increasing budget_gb
        rung_a = {
            "budget_gb": 18.0, "budget_bytes": 18 * gib, "nvml_process_vram_bytes": 17 * gib,
            "fitted_ctx_tokens": 32768, "live_moe_slots": 160, "decode_tok_s": 100.0,
            "max_batch_slots": 2, "floor_collapsed": False, "perf_warns": [],
        }
        rung_b = {
            "budget_gb": 22.0, "budget_bytes": 22 * gib, "nvml_process_vram_bytes": 21 * gib,
            "fitted_ctx_tokens": 65536, "live_moe_slots": 220, "decode_tok_s": 110.0,
            "max_batch_slots": 3, "floor_collapsed": False, "perf_warns": [],
        }
        dup_fails = gate.evaluate_vram_budget_ladder("M5_vram_budget_ladder", [rung_a, copy.deepcopy(rung_a), rung_b])
        self.assertTrue(any("duplicate or non-strictly-increasing" in f for f in dup_fails), dup_fails)
        rev_fails = gate.evaluate_vram_budget_ladder("M5_vram_budget_ladder", [rung_b, rung_a])
        self.assertTrue(any("duplicate or non-strictly-increasing" in f for f in rev_fails), rev_fails)

        # BUG 7c: M7 fails closed on missing vision fixture & records real orphan count
        with (
            tempfile.TemporaryDirectory(prefix="seppia_m7_nofix_") as td,
            mock.patch.object(gate, "ROOT", Path(td)),
            self.assertRaisesRegex(RuntimeError, "vision fixture not found"),
        ):
            gate._run_case(
                by_id["M7_mixed_soak_vision_abort_diskfull"],
                seppia_bin=Path("seppia"),
                manifest={"qwen4_iq4xs": Path("q4.gguf"), "qwen4_dflash2": Path("df")},
                port=19973,
                with_nsys=False,
                with_truetok=False,
            )

        @contextlib.contextmanager
        def fake_m7_srv(_bin: Path, _model: Path, _extra: list[str], _port: int, *, pid_out=None):
            if pid_out is not None:
                pid_out.append(6666)
            yield "http://127.0.0.1:19973", Path("/dev/null")

        with (
            mock.patch.object(gate, "managed_server", fake_m7_srv),
            mock.patch.object(
                gate.profile_mem,
                "discover_tree",
                side_effect=[({6666, 6667}, {}), ({6666, 6667}, {}), ({6667}, {})],
            ),
            mock.patch.object(
                gate.soak_test,
                "run_soak",
                return_value={
                    "passed": True, "failures": [], "admin_control_cycles": 10,
                    "disk_tmp_files_remaining": 0, "vram_delta_mib": 0.0, "fd_delta": 0,
                    "decode_graph_off_count": 0,
                    "decode_graph_on_count": 10,
                    "perf_lines_seen": 10,
                    "forbidden_warns": [],
                },
            ),
        ):
            m7_orph = gate._run_case(
                by_id["M7_mixed_soak_vision_abort_diskfull"],
                seppia_bin=Path("seppia"),
                manifest={"qwen4_iq4xs": Path("q4.gguf"), "qwen4_dflash2": Path("df")},
                port=19973,
                with_nsys=False,
                with_truetok=False,
            )
        self.assertEqual(m7_orph["orphans"], 1)
        self.assertTrue(any("orphans=1" in f for f in gate.evaluate_case_floors("M7_mixed_soak_vision_abort_diskfull", m7_orph)))

        # BUG 3: M9 passes gpu_index=0 and gpu_index=1 to soak_test.run_soak
        with tempfile.TemporaryDirectory(prefix="seppia_m9_gpu_") as td:
            log0 = Path(td) / "g0.log"
            log1 = Path(td) / "g1.log"
            log0.write_text("ok\n", encoding="utf-8")
            log1.write_text("ok\n", encoding="utf-8")
            seen_m9_gpu_indices: list[int | None] = []

            @contextlib.contextmanager
            def fake_m9_srv(_bin: Path, _model: Path, extra: list[str], port: int, *, pid_out=None):
                dev = extra[extra.index("--device") + 1]
                if pid_out is not None:
                    pid_out.append(8000 + int(dev))
                yield f"http://127.0.0.1:{port}", (log0 if dev == "0" else log1)

            def fake_m9_soak(*_args: Any, **kwargs: Any) -> dict[str, Any]:
                seen_m9_gpu_indices.append(kwargs.get("gpu_index"))
                return {
                    "passed": True,
                    "failures": [],
                    "decode_graph_off_count": 0,
                    "decode_graph_on_count": 10,
                    "perf_lines_seen": 10,
                    "forbidden_warns": [],
                }

            with (
                mock.patch.object(gate, "managed_server", fake_m9_srv),
                mock.patch.object(gate.soak_test, "run_soak", side_effect=fake_m9_soak),
                mock.patch.object(gate, "_chat_completion", return_value="1147"),
            ):
                m9_res = gate._run_case(
                    by_id["M9_multigpu_isolation"],
                    seppia_bin=Path("seppia"),
                    manifest={"qwen4_iq4xs": Path("q4.gguf"), "qwen4_dflash2": Path("df")},
                    port=19970,
                    with_nsys=False,
                    with_truetok=False,
                )
            self.assertEqual(sorted(seen_m9_gpu_indices), [0, 1])
            self.assertEqual(gate.evaluate_case_floors("M9_multigpu_isolation", m9_res), [])

        # BUG 8a: compare_against_baselines fails closed on 0 overlapping cases when hwm_active (even if prev_doc is None)
        hwm_only = {
            "tag": "v0.8.0",
            "cases": {"A1_kv_8bit_reuse": {"decode_tok_s": 200.0}},
            "hwm_tags": {"A1_kv_8bit_reuse": {"decode_tok_s": "v0.8.0"}},
        }
        zero_ov_fails = gate.compare_against_baselines(
            {"A3_kv_seal2_1m": {"decode_tok_s": 180.0}}, None, hwm_only
        )
        self.assertTrue(any("0 overlapping" in f for f in zero_ov_fails), zero_ov_fails)

        # BUG 8b & 8c: --compare-baseline still runs HWM discovery in --tier quick; explicit --cases with 0 executed fails closed
        with tempfile.TemporaryDirectory(prefix="seppia_bug8_") as td:
            tmp = Path(td)
            bdir = tmp / "ledger"
            bdir.mkdir()
            cid = "A1_kv_8bit_reuse"
            for name, tag, dec in (
                ("v0.8.0_release_gate_rtx4090_a.json", "v0.8.0", 200.0),
                ("v0.8.5_release_gate_rtx4090_b.json", "v0.8.5", 198.5),
            ):
                doc = copy.deepcopy(SAMPLE_BASELINE)
                doc["tag"] = tag
                doc["hardware"] = {"gpu_name": "NVIDIA GeForce RTX 4090", "cc": "sm_89", "vram_gib": 24.0}
                doc["cases"] = {cid: dict(SAMPLE_BASELINE["cases"][cid], decode_tok_s=dec)}
                (bdir / name).write_text(json.dumps(doc), encoding="utf-8")

            fake_bin = tmp / "seppia"
            fake_bin.write_bytes(b"#!/bin/sh\n")
            fake_model = tmp / "qwen4.gguf"
            fake_model.write_bytes(b"GGUF")
            fake_df = tmp / "dflash2"
            fake_df.mkdir()
            manifest_path = tmp / "manifest.json"
            manifest_path.write_text(
                json.dumps({"qwen4_iq4xs": str(fake_model), "qwen4_dflash2": str(fake_df)}),
                encoding="utf-8",
            )

            with (
                mock.patch.object(
                    gate,
                    "collect_hardware_metadata",
                    return_value={"gpu_name": "NVIDIA GeForce RTX 4090", "cc": "sm_89", "vram_gib": 24.0, "gpu_count": 1},
                ),
                mock.patch.object(
                    gate,
                    "_run_case",
                    return_value=dict(SAMPLE_BASELINE["cases"][cid], decode_tok_s=197.0),
                ),
            ):
                # 197.0 passes PREV (198.5 * 0.99 = 196.515), but MUST FAIL HWM (200.0 * 0.99 = 198.0) even with --compare-baseline!
                rc_cmp_hwm = gate.main([
                    "--bin", str(fake_bin),
                    "--manifest", str(manifest_path),
                    "--tier", "quick",
                    "--cases", cid,
                    "--tag", "v0.8.6",
                    "--compare-baseline", str(bdir / "v0.8.5_release_gate_rtx4090_b.json"),
                ])
                self.assertEqual(rc_cmp_hwm, 1)

                # Explicit --cases M9_multigpu_isolation on a 1-GPU host executes 0 cases -> MUST fail closed (rc=1)
                empty_bdir = tmp / "empty_ledger"
                empty_bdir.mkdir()
                rc_zero_exec = gate.main([
                    "--bin", str(fake_bin),
                    "--manifest", str(manifest_path),
                    "--tier", "release",
                    "--cases", "M9_multigpu_isolation",
                    "--baseline-dir", str(empty_bdir),
                    "--allow-no-baseline",
                ])
                self.assertEqual(rc_zero_exec, 1)

    def test_l1_uneven_baseline_regrow_and_m3_nvme_overlap_ratio(self) -> None:
        by_id = {s["id"]: s for s in gate.CASE_SPECS}
        perf_line = SAMPLE_STDERR.replace("kv_format=int8", "kv_format=fp8")
        three_recs = perf_line + "\n" + perf_line + "\n" + perf_line + "\n"

        def run_l1(min_before: int, min_peak: int, min_after: int, max_slots: int) -> dict:
            last_req = {"generated_tokens": 64, "decode_s": 0.375, "spec_rounds": 16}
            drafter = {"kind": "dflash2"}
            stats_seq = iter([
                {
                    "kv": {"format": "fp8", "mapped_pages": 1024, "max_tokens": 1048576},
                    "drafter": drafter,
                    "last_request": last_req,
                    "moe_cache": {"max_slots": max_slots},
                    "spill": {"min_layer_live_slots": min_before, "elastic_layers": 40, "hit_pct": 99.0},
                    "perf_gates": {"decode_graph": "ON(replays=16)", "fallback_notes": []},
                },
                {
                    "kv": {"format": "fp8", "mapped_pages": 32768, "max_tokens": 1048576},
                    "drafter": drafter,
                    "last_request": last_req,
                    "moe_cache": {"max_slots": max_slots},
                    "spill": {"min_layer_live_slots": min_peak, "elastic_layers": 40, "hit_pct": 92.0},
                    "perf_gates": {"decode_graph": "ON(replays=16)", "fallback_notes": []},
                },
                {
                    "kv": {"format": "fp8", "mapped_pages": 1024, "max_tokens": 1048576},
                    "drafter": drafter,
                    "last_request": last_req,
                    "moe_cache": {"max_slots": max_slots},
                    "spill": {"min_layer_live_slots": min_after, "elastic_layers": 40, "hit_pct": 99.0},
                    "perf_gates": {"decode_graph": "ON(replays=16)", "fallback_notes": []},
                },
            ])

            @contextlib.contextmanager
            def fake_l1_server(_bin: Path, _model: Path, _extra: list[str], _port: int, **_kw):
                with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as tf:
                    tf.write(three_recs)
                    p = Path(tf.name)
                try:
                    yield "http://127.0.0.1:19972", p
                finally:
                    p.unlink(missing_ok=True)

            with (
                mock.patch.object(gate, "managed_server", fake_l1_server),
                mock.patch.object(gate, "make_reuse_prompt", return_value="short_mock_prompt"),
                mock.patch.object(gate, "_chat_completion", return_value="ok"),
                mock.patch.object(gate, "_http_json", side_effect=lambda *_a, **_kw: next(stats_seq)),
            ):
                return gate._run_case(
                    by_id["L1_long_ctx_kv_grow"],
                    seppia_bin=Path("seppia"),
                    manifest={"qwen4_iq4xs": Path("q4.gguf")},
                    port=19972,
                    with_nsys=False,
                    with_truetok=False,
                )

        # Uneven baseline 250/251 -> shrink 180 -> regrow 250/251 MUST pass
        l1_even_recovery = run_l1(min_before=250, min_peak=180, min_after=250, max_slots=251)
        self.assertEqual(l1_even_recovery["min_layer_live_slots_before"], 250)
        self.assertEqual(l1_even_recovery["min_layer_live_slots_after"], 250)
        self.assertEqual(l1_even_recovery["max_layer_slots"], 251)
        self.assertTrue(l1_even_recovery["regrow_recovered"])

        # Incomplete recovery 250/251 -> shrink 180 -> 249/251 MUST fail
        l1_short_recovery = run_l1(min_before=250, min_peak=180, min_after=249, max_slots=251)
        self.assertFalse(l1_short_recovery["regrow_recovered"])

        # M3 nvme_mmap passes --max-overlap-ratio 1.15; non-nvme_mmap omits it
        for tier, expect_flag in (("nvme_mmap", True), ("vram", False)):
            seen_cmds: list[list[str]] = []

            @contextlib.contextmanager
            def fake_m3_server(_bin: Path, _model: Path, _extra: list[str], _port: int, **_kw):
                with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as tf:
                    tf.write(perf_line + "\n" + perf_line + "\n")
                    p = Path(tf.name)
                try:
                    yield "http://127.0.0.1:19971", p
                finally:
                    p.unlink(missing_ok=True)

            def fake_subproc_run(cmd, **_kw):
                seen_cmds.append(list(cmd))
                return mock.Mock(returncode=0, stdout="", stderr="")

            with (
                mock.patch.object(gate, "detect_backing_tier", return_value={"tier": tier}),
                mock.patch.object(gate, "managed_server", fake_m3_server),
                mock.patch.object(gate.subprocess, "run", side_effect=fake_subproc_run),
                mock.patch.object(gate, "_chat_completion", return_value="ok"),
                mock.patch.object(
                    gate,
                    "_http_json",
                    return_value={
                        "kv": {"format": "fp8", "max_tokens": 32768},
                        "drafter": {"kind": "none"},
                        "last_request": {"generated_tokens": 64, "decode_s": 0.375, "spec_rounds": 16},
                        "slots": {"max": 4},
                        "perf_gates": {"decode_graph": "ON(replays=16)", "fallback_notes": []},
                    },
                ),
            ):
                m3_res = gate._run_case(
                    by_id["M3_deepseek_paged_mla"],
                    seppia_bin=Path("seppia"),
                    manifest={"deepseek_checkpoint": Path("ds.gguf")},
                    port=19971,
                    with_nsys=False,
                    with_truetok=False,
                )
            self.assertTrue(m3_res["serve_identity_pass"])
            self.assertEqual(len(seen_cmds), 1)
            if expect_flag:
                idx = seen_cmds[0].index("--max-overlap-ratio")
                self.assertEqual(seen_cmds[0][idx + 1], "1.15")
            else:
                self.assertNotIn("--max-overlap-ratio", seen_cmds[0])

    def test_cloud_gpu_32g_96g_vram_budget_and_startup_timeout_floor(self) -> None:
        by_id = {s["id"]: s for s in gate.CASE_SPECS}
        perf_line = SAMPLE_STDERR.replace("kv_format=int8", "kv_format=fp8")
        three_recs = perf_line + "\n" + perf_line + "\n" + perf_line + "\n"

        # L1 & M6 NEVER clamp 32/96 GiB Blackwell GPUs down to --vram-budget 24gb
        for vram_gib in (24.0, 32.0, 96.0):
            seen_l1_args: list[str] = []

            @contextlib.contextmanager
            def fake_l1(_bin: Path, _model: Path, extra: list[str], _port: int, **_kw):
                seen_l1_args.extend(extra)
                with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as tf:
                    tf.write(three_recs)
                    p = Path(tf.name)
                try:
                    yield "http://127.0.0.1:19968", p
                finally:
                    p.unlink(missing_ok=True)

            last_req = {"generated_tokens": 64, "decode_s": 0.375, "spec_rounds": 16}
            stats_base = {
                "kv": {"format": "fp8", "mapped_pages": 1024, "max_tokens": 1048576},
                "drafter": {"kind": "dflash2"},
                "last_request": last_req,
                "moe_cache": {"max_slots": 256},
                "spill": {"min_layer_live_slots": 256, "elastic_layers": 40, "hit_pct": 99.0},
                "perf_gates": {"decode_graph": "ON(replays=16)", "fallback_notes": []},
            }
            with (
                mock.patch.object(gate, "collect_hardware_metadata", return_value={"vram_gib": vram_gib}),
                mock.patch.object(gate, "managed_server", fake_l1),
                mock.patch.object(gate, "make_reuse_prompt", return_value="short"),
                mock.patch.object(gate, "_chat_completion", return_value="ok"),
                mock.patch.object(gate, "_http_json", return_value=stats_base),
            ):
                gate._run_case(
                    by_id["L1_long_ctx_kv_grow"],
                    seppia_bin=Path("seppia"),
                    manifest={"qwen4_iq4xs": Path("q4.gguf")},
                    port=19968,
                    with_nsys=False,
                    with_truetok=False,
                )
            self.assertNotIn("--vram-budget", seen_l1_args)

            # A3 derives moe_slot_floor dynamically from seppia plan --json (not hardcoded 28.0 GiB)
            seen_a3_floors: list[int | None] = []

            def fake_run_reuse(*_a, moe_slot_floor=None, **_kw):
                seen_a3_floors.append(moe_slot_floor)
                return {"kv_format": "seal2"}

            spilled = vram_gib <= 24.0
            plan_a3 = {
                "is_feasible": True,
                "has_spilled_experts": spilled,
                "expert_layers": [{"layer": 0, "primary_vram_slots": 212 if spilled else 256}],
            }
            with (
                mock.patch.object(gate, "run_seppia_plan_json", return_value=plan_a3),
                mock.patch.object(gate, "_run_reuse", side_effect=fake_run_reuse),
            ):
                gate._run_case(
                    by_id["A3_kv_seal2_1m"],
                    seppia_bin=Path("seppia"),
                    manifest={"qwen4_iq4xs": Path("q4.gguf"), "qwen4_dflash2": Path("df")},
                    port=19967,
                    with_nsys=False,
                    with_truetok=False,
                )
            self.assertEqual(seen_a3_floors, [212 if spilled else None])

            # M6 NEVER clamps 32/96 GiB GPUs to --vram-budget 24gb
            seen_m6_args: list[str] = []

            @contextlib.contextmanager
            def fake_m6(_bin: Path, _model: Path, extra: list[str], _port: int, **_kw):
                seen_m6_args.extend(extra)
                with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as tf:
                    tf.write(perf_line + "\n")
                    p = Path(tf.name)
                try:
                    yield "http://127.0.0.1:19966", p
                finally:
                    p.unlink(missing_ok=True)

            class FakeMon:
                def __init__(self, *_a, **_kw):
                    pass

                def sample(self):
                    return 0.0, {-1: 18000.0}

                def close(self):
                    pass

            m6_stats = {
                "moe_cache": {"live_slots": 256, "direct_experts": 10240},
                "spill": {"min_layer_live_slots": 256},
                "perf_gates": {"decode_graph": "ON(replays=16)", "live_graph_inst_count": 0, "fallback_notes": []},
            }
            with (
                mock.patch.object(gate, "collect_hardware_metadata", return_value={"vram_gib": vram_gib}),
                mock.patch.object(gate.profile_mem, "GpuMonitor", FakeMon),
                mock.patch.object(gate, "managed_server", fake_m6),
                mock.patch.object(gate, "make_reuse_prompt", return_value="short"),
                mock.patch.object(gate, "_chat_completion", return_value="ok"),
                mock.patch.object(gate, "_http_json", return_value=m6_stats),
                mock.patch.object(
                    gate.memory_growth,
                    "exercise_auto_max_ctx",
                    return_value={"fitted_ctx_tokens": 1048576, "rejected_exact_max_tokens": True},
                ),
            ):
                gate._run_case(
                    by_id["M6_1m_grow_shrink_direct_recovery"],
                    seppia_bin=Path("seppia"),
                    manifest={"qwen4_iq4xs": Path("q4.gguf"), "qwen4_dflash2": Path("df")},
                    port=19966,
                    with_nsys=False,
                    with_truetok=False,
                )
            self.assertNotIn("--vram-budget", seen_m6_args)

        # managed_server honors SEPPIA_GATE_STARTUP_TIMEOUT_S as a floor
        class FakeProc:
            pid = 424242

            def poll(self):
                return None

        @contextlib.contextmanager
        def fake_logged_process(*_a, **_kw):
            yield FakeProc()

        t_calls = iter([100.0, 101.0, 420.0])
        with (
            mock.patch.dict(os.environ, {"SEPPIA_GATE_STARTUP_TIMEOUT_S": "300"}),
            mock.patch.object(gate, "logged_process", fake_logged_process),
            mock.patch.object(gate.time, "monotonic", side_effect=lambda: next(t_calls)),
            mock.patch.object(gate.time, "sleep"),
            mock.patch.object(gate, "_http_json", side_effect=OSError("not ready")),
        ):
            with self.assertRaisesRegex(RuntimeError, r"timed out after 300\.0s"):
                with gate.managed_server(Path("seppia"), Path("m.gguf"), [], 19965, startup_timeout_s=180.0):
                    pass

    def test_m6_accounts_exact_vmm_committed_kv_delta(self) -> None:
        by_id = {c["id"]: c for c in gate.CASE_SPECS}
        perf_line = (
            "[seppia:perf] decode_graph=ON(replays=16) spec_graph=ON(replays=4) "
            "l2_hints=ON kv_format=seal2 reuse=none reused=0 prefilled=16 generated=64 "
            "accept=3.00/rnd prefill=0.010s decode=0.080s ttft=0.010s total=0.090s "
            "vram=22.90/24.00GiB"
        )

        @contextlib.contextmanager
        def fake_m6(_bin: Path, _model: Path, _extra: list[str], _port: int, **_kw):
            with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as tf:
                tf.write(perf_line + "\n")
                p = Path(tf.name)
            try:
                yield "http://127.0.0.1:19967", p
            finally:
                p.unlink(missing_ok=True)

        mib = 1024 * 1024
        for post_vram_mib, expected_leak in ((23575.688, 0.0), (23576.688, 1.0)):
            samples = iter([23495.688, post_vram_mib])

            class FakeMon:
                def __init__(self, *_a, **_kw):
                    pass

                def sample(self):
                    return 0.0, {-1: next(samples)}

                def close(self):
                    pass

            stats_seq = iter([
                {
                    "moe_cache": {"live_slots": 256, "direct_experts": 10240},
                    "spill": {"min_layer_live_slots": 256},
                    "kv": {"mapped_pages": 512, "vmm_committed_bytes": 80 * mib},
                    "perf_gates": {"decode_graph": "ON(replays=16)", "live_graph_inst_count": 0, "fallback_notes": []},
                },
                {
                    "moe_cache": {"live_slots": 256, "direct_experts": 10240},
                    "spill": {"min_layer_live_slots": 256},
                    "kv": {"mapped_pages": 1948, "vmm_committed_bytes": 160 * mib},
                    "perf_gates": {"decode_graph": "ON(replays=16)", "live_graph_inst_count": 0, "fallback_notes": []},
                },
            ])
            chat_calls: list[tuple[str, int | None]] = []

            def record_chat(_url: str, prompt: str, **kw: Any) -> str:
                chat_calls.append((prompt, kw.get("max_tokens")))
                return "ok"

            with (
                mock.patch.object(gate, "collect_hardware_metadata", return_value={"vram_gib": 95.6}),
                mock.patch.object(gate.profile_mem, "GpuMonitor", FakeMon),
                mock.patch.object(gate, "managed_server", fake_m6),
                mock.patch.object(gate, "make_reuse_prompt", return_value="short"),
                mock.patch.object(gate, "_chat_completion", side_effect=record_chat),
                mock.patch.object(gate, "_http_json", side_effect=lambda *_a, **_kw: next(stats_seq)),
                mock.patch.object(
                    gate.memory_growth,
                    "exercise_auto_max_ctx",
                    return_value={"fitted_ctx_tokens": 1048576, "rejected_exact_max_tokens": True},
                ),
            ):
                res = gate._run_case(
                    by_id["M6_1m_grow_shrink_direct_recovery"],
                    seppia_bin=Path("seppia"),
                    manifest={"qwen4_iq4xs": Path("q4.gguf"), "qwen4_dflash2": Path("df")},
                    port=19967,
                    with_nsys=False,
                    with_truetok=False,
                )
            self.assertGreaterEqual(len(chat_calls), 2)
            self.assertEqual(chat_calls[0][1], 8)
            self.assertEqual(chat_calls[1][1], 8)
            self.assertEqual(res["kv_vmm_committed_delta_mib"], 80.0)
            self.assertEqual(res["vram_leak_mb"], expected_leak)

    def test_m6_reports_kv_reservoir_bytes_without_masking_vram_leak(self) -> None:
        by_id = {c["id"]: c for c in gate.CASE_SPECS}
        perf_line = (
            "[seppia:perf] decode_graph=ON(replays=16) spec_graph=ON(replays=4) "
            "l2_hints=ON kv_format=seal2 reuse=none reused=0 prefilled=16 generated=64 "
            "accept=3.00/rnd prefill=0.010s decode=0.080s ttft=0.010s total=0.090s "
            "vram=22.90/24.00GiB"
        )

        @contextlib.contextmanager
        def fake_m6(_bin: Path, _model: Path, _extra: list[str], _port: int, **_kw):
            with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as tf:
                tf.write(perf_line + "\n")
                p = Path(tf.name)
            try:
                yield "http://127.0.0.1:19968", p
            finally:
                p.unlink(missing_ok=True)

        mib = 1024 * 1024
        samples = iter([23495.688, 23577.688])

        class FakeMon:
            def __init__(self, *_a, **_kw):
                pass

            def sample(self):
                return 0.0, {-1: next(samples)}

            def close(self):
                pass

        stats_seq = iter([
            {
                "moe_cache": {"live_slots": 256, "direct_experts": 10240},
                "spill": {"min_layer_live_slots": 256},
                "kv": {
                    "mapped_pages": 512,
                    "vmm_committed_bytes": 80 * mib,
                    "reservoir_bytes": 0,
                },
                "perf_gates": {
                    "decode_graph": "ON(replays=16)",
                    "live_graph_inst_count": 0,
                    "fallback_notes": [],
                },
            },
            {
                "moe_cache": {"live_slots": 256, "direct_experts": 10240},
                "spill": {"min_layer_live_slots": 256},
                "kv": {
                    "mapped_pages": 1948,
                    "vmm_committed_bytes": 160 * mib,
                    "reservoir_bytes": 2 * mib,
                },
                "perf_gates": {
                    "decode_graph": "ON(replays=16)",
                    "live_graph_inst_count": 0,
                    "fallback_notes": [],
                },
            },
        ])
        with (
            mock.patch.object(gate, "collect_hardware_metadata", return_value={"vram_gib": 95.6}),
            mock.patch.object(gate.profile_mem, "GpuMonitor", FakeMon),
            mock.patch.object(gate, "managed_server", fake_m6),
            mock.patch.object(gate, "make_reuse_prompt", return_value="short"),
            mock.patch.object(gate, "_chat_completion", return_value="ok"),
            mock.patch.object(gate, "_http_json", side_effect=lambda *_a, **_kw: next(stats_seq)),
            mock.patch.object(
                gate.memory_growth,
                "exercise_auto_max_ctx",
                return_value={"fitted_ctx_tokens": 1048576, "rejected_exact_max_tokens": True},
            ),
        ):
            res = gate._run_case(
                by_id["M6_1m_grow_shrink_direct_recovery"],
                seppia_bin=Path("seppia"),
                manifest={"qwen4_iq4xs": Path("q4.gguf"), "qwen4_dflash2": Path("df")},
                port=19968,
                with_nsys=False,
                with_truetok=False,
            )
        self.assertEqual(res["baseline_kv_reservoir_bytes"], 0)
        self.assertEqual(res["post_kv_reservoir_bytes"], 2 * mib)
        self.assertEqual(res["kv_vmm_committed_delta_mib"], 80.0)
        self.assertEqual(res["vram_leak_mb"], 2.0)
        floors = gate.evaluate_case_floors("M6_1m_grow_shrink_direct_recovery", res)
        self.assertTrue(any("vram_leak_mb" in ln for ln in floors), floors)

    def test_serve_identity_failure_extraction_and_floor_reporting(self) -> None:
        proc = gate.subprocess.CompletedProcess(
            args=["python3", "scripts/check_serve_identity.py"],
            returncode=1,
            stdout=(
                "[PASS] repeat\n"
                "[FAIL] batch\n"
                "  batch[prose]: token[38] logprob gap 0.2500 nats > 0.1500\n"
                "[FAIL] concurrency: overlap 1.00 > 0.85\n"
            ),
            stderr="",
        )
        extracted = gate._extract_serve_identity_failures(proc)
        self.assertEqual(len(extracted), 3)
        self.assertTrue(any("token[38]" in ln for ln in extracted))
        self.assertTrue(any("concurrency" in ln for ln in extracted))

        floors = gate.evaluate_case_floors(
            "C2_batch_matrix_nemochonk",
            {
                "serve_identity_pass": False,
                "serve_identity_failures": extracted,
                "decode_graph": "ON(replays=10)",
                "perf_warns": [],
            },
        )
        joined = "\n".join(floors)
        self.assertIn("check_serve_identity.py failed", joined)
        self.assertIn("token[38]", joined)
        self.assertIn("concurrency", joined)

    def test_m5_prefers_process_vram_bytes_on_pid_namespace_miss(self) -> None:
        by_id = {c["id"]: c for c in gate.CASE_SPECS}
        gib = 1024 ** 3
        mib = 1024 ** 2
        with tempfile.TemporaryDirectory(prefix="seppia_m5_proc_vram_") as td:
            log_path = Path(td) / "srv.log"
            log_path.write_text(
                "[seppia:perf] decode_graph=ON(replays=32) spec_graph=ON(replays=8) l2_hints=ON "
                "kv_format=int8 reuse=extend reused=2032 prefilled=16 generated=128 "
                "prefill=0.010s decode=1.000s ttft=0.015s total=1.010s vram=17.94/95.60GiB\n",
                encoding="utf-8",
            )

            @contextlib.contextmanager
            def fake_srv(_bin: Path, _model: Path, _extra: list[str], _port: int, *, pid_out=None):
                if pid_out is not None:
                    pid_out.append(4242)
                yield "http://127.0.0.1:19988", log_path

            class FakeMon:
                def __init__(self, _idx):
                    pass

                def sample(self):
                    return 0.0, {}

                def close(self):
                    pass

            # Rung 1 (18 GiB): raw vram_used_bytes includes 576 MiB ECC carveout (> 18 GiB),
            # but process_vram_bytes is 17.94 GiB (<= 18 GiB) -> must prefer process_vram_bytes.
            # Rung 2 (22 GiB): process_vram_bytes is None -> must fall back to vram_used_bytes.
            # Rung 3 (23 GiB): process_vram_bytes is 0 -> must fall back to vram_used_bytes.
            stats_seq = iter([
                {
                    "gpu": {
                        "vram_used_bytes": int(18 * gib + 515 * mib),
                        "process_vram_bytes": int(18 * gib - 61 * mib),
                    },
                    "kv": {"max_tokens": 32768},
                    "batch": {"max": 2},
                    "moe_cache": {"live_slots": 160},
                    "spill": {"min_layer_live_slots": 160},
                    "perf_gates": {"decode_graph": "ON(replays=32)", "fallback_notes": []},
                },
                {
                    "gpu": {
                        "vram_used_bytes": int(21 * gib),
                        "process_vram_bytes": None,
                    },
                    "kv": {"max_tokens": 65536},
                    "batch": {"max": 3},
                    "moe_cache": {"live_slots": 220},
                    "spill": {"min_layer_live_slots": 220},
                    "perf_gates": {"decode_graph": "ON(replays=32)", "fallback_notes": []},
                },
                {
                    "gpu": {
                        "vram_used_bytes": int(22 * gib),
                        "process_vram_bytes": 0,
                    },
                    "kv": {"max_tokens": 65536},
                    "batch": {"max": 4},
                    "moe_cache": {"live_slots": 240},
                    "spill": {"min_layer_live_slots": 240},
                    "perf_gates": {"decode_graph": "ON(replays=32)", "fallback_notes": []},
                },
            ])
            with (
                mock.patch.object(gate.profile_mem, "GpuMonitor", FakeMon),
                mock.patch.object(gate, "managed_server", fake_srv),
                mock.patch.object(gate, "make_reuse_prompt", return_value="prompt"),
                mock.patch.object(gate, "_chat_completion", return_value="ok"),
                mock.patch.object(gate, "_http_json", side_effect=lambda *_a, **_kw: next(stats_seq)),
            ):
                res = gate._run_case(
                    by_id["M5_vram_budget_ladder"],
                    seppia_bin=Path("seppia"),
                    manifest={"qwen4_iq4xs": Path("q4.gguf"), "qwen4_dflash2": Path("df")},
                    port=19988,
                    with_nsys=False,
                    with_truetok=False,
                    tier="quick",
                )
            rungs = res["ladder_rungs"]
            self.assertEqual(len(rungs), 3)
            self.assertEqual(rungs[0]["nvml_process_vram_bytes"], int(18 * gib - 61 * mib))
            self.assertEqual(rungs[1]["nvml_process_vram_bytes"], int(21 * gib))
            self.assertEqual(rungs[2]["nvml_process_vram_bytes"], int(22 * gib))
            self.assertEqual(gate.evaluate_case_floors("M5_vram_budget_ladder", res), [])

    def test_release_tier_forces_truetok_and_rejects_baseline_without_truetok(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fake_bin = tmp / "seppia"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            manifest_path = tmp / "manifest.json"
            manifest_path.write_text("{}", encoding="utf-8")
            with mock.patch.object(gate.shutil, "which", return_value=None):
                rc = gate.main([
                    "--bin", str(fake_bin),
                    "--manifest", str(manifest_path),
                    "--tier", "release",
                ])
            self.assertEqual(rc, 2)

        prev_no_truetok = {
            "schema_version": 1,
            "cases": {
                "E1_mem_leak_and_quality": {
                    "status": "RUN",
                    "vram_leak_mb": 0.0,
                    "fd_leak": 0,
                    "orphans": 0,
                }
            },
        }
        cur_with_truetok = {
            "E1_mem_leak_and_quality": {
                "status": "RUN",
                "vram_leak_mb": 0.0,
                "fd_leak": 0,
                "orphans": 0,
                "truetok_pass_rates": dict.fromkeys(gate.QUALITY_TRACKS, 0.9),
            }
        }
        fails = gate.compare_against_baselines(
            cur_with_truetok,
            prev_no_truetok,
            require_all_baseline_cases=True,
            require_baseline_truetok=True,
        )
        self.assertTrue(
            any("baseline missing truetok_pass_rates" in f for f in fails),
            f"expected fail-closed missing baseline truetok, got: {fails}",
        )

    def _make_truetok_receipt(
        self,
        *,
        model: str = "m",
        revision: str = "abcd1234",
        drafter: str = "hybrid",
        quant: str = "NVFP4",
        kv_dtype: str = "fp8",
        mode: str = "core",
        c8_tps: float = 1500.0,
    ) -> dict:
        req = gate.QUALITY_TRACKS if mode == "core" else gate.TRUETOK_FAST_TRACKS
        tracks = {}
        for key in req:
            row = {
                "status": "completed",
                "tier": "core",
                "total": 4,
                "pass_pct": 75.0,
                ("solved" if key == "agentic_swe" else "passed"): 3,
                "median_decode_tps": 500.0,
            }
            if key == "ruler":
                row["median_cold_prefill_tps"] = 24000.0
                row["median_warm_next_turn_ttft_ms"] = 42.5
            tracks[key] = row
        tracks["multithread"] = {
            "status": "completed",
            "c1_agg_tps": 420.0,
            "c4_agg_tps": 980.0,
            "c8_agg_tps": c8_tps,
        }
        return {
            "engine": {"name": "seppia", "version": revision, "drafter": drafter},
            "model": {"name": model, "quant": quant, "kv_dtype": kv_dtype},
            "tracks": tracks,
            "eval_manifest_sha256": "1" * 64,
            "receipt_sha256": "2" * 64,
        }

    def test_truetok_model_specs_all_five_families_and_vram_tiers(self) -> None:
        self.assertEqual(
            tuple(gate.TRUETOK_MODEL_SPECS.keys()),
            ("qwen4", "qwen36", "nemochonk", "muse_glimmer", "inkling2"),
        )
        forbidden_flags = {"--quant", "--ctx", "--spill-mode", "--drafter", "--max-batch"}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = {
                "qwen4_nvfp4": root / "Qwen4-35B-A3B-NVFP4",
                "qwen4_iq4xs": root / "Qwen4-35B-A3B-UD-IQ4_XS.gguf",
                "qwen4_dflash2": root / "Qwen4-35B-A3B-DFlash2",
                "qwen36_fp8_or_nvfp4": root / "Qwen3.6-35B-A3B-NVFP4",
                "qwen36_dflash2": root / "Qwen3.6-35B-A3B-DFlash2",
                "mistral5_mxfp4": root / "NemoChonk-Nano-95B-A7B-Preview",
                "mistral5_q4kxl": root / "NemoChonk-Nano-95B-UD-Q4_K_XL.gguf",
                "muse_glimmer_checkpoint": root / "Muse-Glimmer-1.5-30B-NVFP4",
                "muse_glimmer_dflash2": root / "Muse-Glimmer-1.5-30B-NVFP4-assistant",
                "inkling2_q4km": root / "Inkling-2-Mini-Q4_K_M.gguf",
                "inkling2_dflash2": root / "Inkling-2-Mini-DFlash2",
            }
            for p in paths.values():
                if p.suffix == ".gguf":
                    p.write_bytes(b"gguf")
                else:
                    p.mkdir()

            def _assert_plain_default_flags(plan: dict, expected_dpath: Path | None) -> None:
                self.assertEqual(plan["kv_dtype"], "auto")
                self.assertEqual(plan["drafter"], "auto")
                self.assertEqual(plan["drafter_path"], expected_dpath)
                expected_flags = ["--drafter-path", str(expected_dpath)] if expected_dpath is not None else []
                self.assertEqual(plan["flags"], expected_flags)
                self.assertTrue(forbidden_flags.isdisjoint(plan["flags"]))
                srv_cmd = gate._server_command(Path("seppia"), plan["model_path"], plan["flags"], 8000)
                self.assertTrue(forbidden_flags.isdisjoint(srv_cmd))

            # Qwen4: Blackwell >= 28 GiB prefers NVFP4 + 1,4,8; 24 GiB sm_89 picks IQ4_XS + 1,4; no hardcoded overrides
            q4_bw = gate.resolve_truetok_plan("qwen4", paths, vram_gib=32.0, cc="sm_120", check_exists=True)
            self.assertEqual((q4_bw["slot"], q4_bw["quant"], q4_bw["concurrencies"]), ("qwen4_nvfp4", "NVFP4", "1,4,8"))
            _assert_plain_default_flags(q4_bw, paths["qwen4_dflash2"])

            q4_ada = gate.resolve_truetok_plan("qwen4", paths, vram_gib=24.0, cc="sm_89", check_exists=True)
            self.assertEqual((q4_ada["slot"], q4_ada["quant"], q4_ada["concurrencies"]), ("qwen4_iq4xs", "IQ4_XS", "1,4"))
            _assert_plain_default_flags(q4_ada, paths["qwen4_dflash2"])

            # Qwen4 without sidecar drafter launches with zero extra flags
            q4_nod = gate.resolve_truetok_plan("qwen4", {"qwen4_iq4xs": paths["qwen4_iq4xs"]}, vram_gib=24.0, cc="sm_89", check_exists=True)
            _assert_plain_default_flags(q4_nod, None)

            # Qwen3.6: explicit drafter -> --drafter-path; sibling discovery -> --drafter-path; isolated GGUF -> no extra flags
            q36 = gate.resolve_truetok_plan("qwen36", paths, vram_gib=32.0, cc="sm_120", check_exists=True)
            self.assertEqual(q36["quant"], "NVFP4")
            _assert_plain_default_flags(q36, paths["qwen36_dflash2"])
            q36_sib = gate.resolve_truetok_plan("qwen36", {"qwen36_fp8_or_nvfp4": paths["qwen36_fp8_or_nvfp4"]}, vram_gib=32.0, cc="sm_120", check_exists=True)
            _assert_plain_default_flags(q36_sib, paths["qwen36_dflash2"])
            q36_iso_dir = root / "isolated_q36"
            q36_iso_dir.mkdir()
            q36_gguf = q36_iso_dir / "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf"
            q36_gguf.write_bytes(b"gguf")
            q36_g = gate.resolve_truetok_plan("qwen36", {"qwen36_fp8_or_nvfp4": q36_gguf}, vram_gib=24.0, cc="sm_89", check_exists=True)
            self.assertEqual(q36_g["quant"], "IQ4_XS")
            _assert_plain_default_flags(q36_g, None)

            # NemoChonk: >=28G picks MXFP4, <=28G picks Q4_K_XL; zero hardcoded --quant/--ctx/--spill-mode/--drafter
            nc_96 = gate.resolve_truetok_plan("nemochonk", paths, vram_gib=96.0, cc="sm_120a", check_exists=True)
            self.assertEqual((nc_96["slot"], nc_96["quant"], nc_96["concurrencies"]), ("mistral5_mxfp4", "MXFP4", "1,4,8"))
            _assert_plain_default_flags(nc_96, None)
            nc_32 = gate.resolve_truetok_plan("nemochonk", paths, vram_gib=32.0, cc="sm_120", check_exists=True)
            self.assertEqual((nc_32["slot"], nc_32["quant"], nc_32["concurrencies"]), ("mistral5_mxfp4", "MXFP4", "1,4,8"))
            _assert_plain_default_flags(nc_32, None)
            nc_24 = gate.resolve_truetok_plan("nemochonk", paths, vram_gib=24.0, cc="sm_89", check_exists=True)
            self.assertEqual((nc_24["slot"], nc_24["quant"], nc_24["concurrencies"]), ("mistral5_q4kxl", "Q4_K_XL", "1,4"))
            _assert_plain_default_flags(nc_24, None)

            # MuseGlimmer: sidecar drafter adds only --drafter-path; without sidecar launches plain
            mg = gate.resolve_truetok_plan("muse_glimmer", paths, vram_gib=96.0, cc="sm_120a", check_exists=True)
            self.assertEqual(mg["quant"], "NVFP4")
            _assert_plain_default_flags(mg, paths["muse_glimmer_dflash2"])
            mg_g = root / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
            mg_g.write_bytes(b"gguf")
            mg_gguf = gate.resolve_truetok_plan("muse_glimmer", {"muse_glimmer_checkpoint": mg_g}, vram_gib=24.0, cc="sm_89", check_exists=True)
            self.assertEqual(mg_gguf["quant"], "Q4_K")
            _assert_plain_default_flags(mg_gguf, None)

            # Inkling2: never hardcodes kv=seal2; sidecar adds only --drafter-path
            ink = gate.resolve_truetok_plan("inkling2", paths, vram_gib=32.0, cc="sm_120", check_exists=True)
            self.assertEqual(ink["quant"], "Q4_K_M")
            _assert_plain_default_flags(ink, paths["inkling2_dflash2"])
            ink_nd = gate.resolve_truetok_plan("inkling2", {"inkling2_q4km": paths["inkling2_q4km"]}, vram_gib=24.0, cc="sm_89", check_exists=True)
            _assert_plain_default_flags(ink_nd, None)

            # Safetensors config.json quant inference: slot inkling2_q4km MUST NOT mislabel safetensors dir as Q4_K_M
            st_cases = (
                ("Inkling-2-Mini", {"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}, "NVFP4"),
                ("Inkling-2-FP8Dir", {"quantization_config": {"quant_method": "fp8"}}, "FP8"),
                ("Inkling-2-MXDir", {"quantization_config": {"quant_method": "mxfp4"}}, "MXFP4"),
                (
                    "Inkling-2-Mixed",
                    {"quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
                                             "quantized_layers": {"l0.attn": {"quant_algo": "FP8"}, "l0.mlp": {"quant_algo": "W4A16_NVFP4"}}}},
                    "NVFP4",
                ),
                (
                    "Inkling-2-CT",
                    {"quantization_config": {"quant_method": "compressed-tensors", "config_groups": {
                        "g0": {"weights": {"num_bits": 8, "type": "float"}},
                        "g1": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}},
                    }}},
                    "NVFP4",
                ),
                ("Inkling-2-PlainBF16", {"dtype": "bfloat16"}, "BF16"),
            )
            for dname, cfg_doc, expected_q in st_cases:
                with self.subTest(dname=dname, expected_q=expected_q):
                    d = root / "fp8_cache" / dname
                    d.mkdir(parents=True, exist_ok=True)
                    (d / "config.json").write_text(json.dumps(cfg_doc), encoding="utf-8")
                    (d / "model-00001-of-00001.safetensors").write_bytes(b"st")
                    self.assertEqual(gate._infer_quant_label(d, "Q4_K_M"), expected_q)
                    ink_st = gate.resolve_truetok_plan("inkling2", {"inkling2_q4km": d}, vram_gib=24.0, cc="sm_89", check_exists=True)
                    self.assertEqual(ink_st["quant"], expected_q)
                    self.assertNotEqual(ink_st["quant"], "Q4_K_M")

            # ModelOpt hf_quant_config.json takes precedence over plain config.json dtype=bfloat16
            hfq_dir = root / "fp8_cache" / "Inkling-2-HfQuant"
            hfq_dir.mkdir(parents=True, exist_ok=True)
            (hfq_dir / "config.json").write_text(json.dumps({"dtype": "bfloat16"}), encoding="utf-8")
            (hfq_dir / "hf_quant_config.json").write_text(
                json.dumps({"quantization": {"quant_algo": "W4A16_NVFP4"}}),
                encoding="utf-8",
            )
            (hfq_dir / "model.safetensors").write_bytes(b"st")
            self.assertEqual(gate._infer_quant_label(hfq_dir, "Q4_K_M"), "NVFP4")

            # Safetensors dir WITHOUT config.json still never falls back to legacy slot GGUF label Q4_K_M
            raw_st_dir = root / "Inkling-2-NoConfig"
            raw_st_dir.mkdir()
            (raw_st_dir / "model.safetensors").write_bytes(b"st")
            self.assertEqual(gate._infer_quant_label(raw_st_dir, "Q4_K_M"), "BF16")

            # Quant label prefers filename over parent dir, falling back to parent dir for split GGUFs
            self.assertEqual(gate._infer_quant_label(Path("/workspace/fp8_cache/Qwen4-35B-UD-IQ4_XS.gguf")), "IQ4_XS")
            self.assertEqual(gate._infer_quant_label(Path("/workspace/Qwen4-IQ4_XS/model-00001-of-00002.gguf")), "IQ4_XS")

            # Fast mode command construction includes ruler + limits + 1,4 concurrency even on 96 GiB
            fast_plan = gate.resolve_truetok_plan("qwen4", paths, vram_gib=96.0, cc="sm_120a", mode="fast", check_exists=True)
            self.assertEqual(fast_plan["concurrencies"], "1,4")
            cmd = gate.build_truetok_eval_cmd("http://127.0.0.1:8000", "qwen4", "abcd1234", ["seppia"], fast_plan, root / "o.json")
            self.assertEqual(cmd[cmd.index("--suites") + 1], "multithread,ruler,humanevalplus,bfcl")
            self.assertEqual(cmd[cmd.index("--humaneval-limit") + 1], "10")
            self.assertEqual(cmd[cmd.index("--bfcl-limit") + 1], "15")
            self.assertEqual(cmd[cmd.index("--contexts") + 1], "32768")
            self.assertEqual(cmd[cmd.index("--concurrencies") + 1], "1,4")

    def test_quality_metrics_non_qwen4_and_fast_mode_and_run_quality(self) -> None:
        # Live /v1/stats extraction helper covers nested kv/drafter and clean fallback to "auto"
        self.assertEqual(
            gate._extract_live_truetok_config({"kv": {"format": "k8v4"}, "drafter": {"kind": "hybrid", "label": "DFlash2"}}),
            ("k8v4", "hybrid"),
        )
        self.assertEqual(
            gate._extract_live_truetok_config({"kv": {"format": "FP8"}, "drafter": {"kind": "MTP"}}),
            ("fp8", "mtp"),
        )
        self.assertEqual(gate._extract_live_truetok_config({"model": "legacy"}), ("auto", "auto"))

        # Non-Qwen4 core validation: NVFP4/fp8/hybrid, MXFP4/int8/mtp, NVFP4/k8v4/suffix
        for quant, kv, drafter in (("NVFP4", "fp8", "hybrid"), ("MXFP4", "int8", "mtp"), ("NVFP4", "k8v4", "suffix")):
            rec = self._make_truetok_receipt(model="m1", drafter=drafter, quant=quant, kv_dtype=kv, c8_tps=1500.0)
            m = gate._quality_metrics(rec, "m1", "abcd1234", expected_quant=quant, expected_kv_dtype=kv, expected_drafter=drafter, require_c8=True)
            self.assertEqual(m["truetok_mode"], "core")
            self.assertEqual((m["kv_dtype"], m["drafter"]), (kv, drafter))
            self.assertEqual(m["truetok_quality_pct"], 75.0)
            self.assertEqual(m["solo_decode_tps"], 500.0)
            self.assertEqual(m["cold_prefill_tps"], 24000.0)
            self.assertEqual(m["warm_ttft_ms"], 42.5)
            self.assertEqual((m["c1_agg_tps"], m["c4_agg_tps"], m["c8_agg_tps"]), (420.0, 980.0, 1500.0))
            with self.assertRaises(ValueError):
                gate._quality_metrics(rec, "m1", "abcd1234", expected_quant="WRONG", expected_kv_dtype=kv, expected_drafter=drafter)
            with self.assertRaises(ValueError):
                gate._quality_metrics(rec, "m1", "abcd1234", expected_quant=quant, expected_kv_dtype="bf16", expected_drafter=drafter)
            with self.assertRaises(ValueError):
                gate._quality_metrics(rec, "m1", "abcd1234", expected_quant=quant, expected_kv_dtype=kv, expected_drafter="none")

        # require_c8 rejects missing/zero c8_agg_tps
        no_c8 = self._make_truetok_receipt(model="m1", drafter="mtp", quant="MXFP4", kv_dtype="int8", c8_tps=0.0)
        with self.assertRaises(ValueError):
            gate._quality_metrics(no_c8, "m1", "abcd1234", expected_quant="MXFP4", expected_kv_dtype="int8", expected_drafter="mtp", require_c8=True)

        # Fast mode accepts multithread+ruler+humanevalplus+bfcl_v3 and surfaces speed fields
        fast_rec = self._make_truetok_receipt(model="m_fast", drafter="hybrid", quant="NVFP4", kv_dtype="fp8", mode="fast", c8_tps=0.0)
        fm = gate._quality_metrics(fast_rec, "m_fast", "abcd1234", expected_quant="NVFP4", expected_kv_dtype="fp8", expected_drafter="hybrid", mode="fast")
        self.assertEqual(fm["truetok_mode"], "fast")
        self.assertEqual(set(fm["truetok_pass_rates"].keys()), set(gate.TRUETOK_FAST_TRACKS))
        self.assertEqual(fm["cold_prefill_tps"], 24000.0)
        self.assertEqual(fm["warm_ttft_ms"], 42.5)
        self.assertIsNone(fm["c8_agg_tps"])

        # End-to-end _run_quality: plain default launch + live /v1/stats kv_format & drafter propagation
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mxfp4 = root / "NemoChonk-Nano-95B"
            mxfp4.mkdir()
            ink_st = root / "Inkling-2-Mini"
            ink_st.mkdir()
            (ink_st / "config.json").write_text(
                json.dumps({"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}),
                encoding="utf-8",
            )
            (ink_st / "model.safetensors").write_bytes(b"st")
            ink_dspark = root / "Inkling-2-Mini-DSpark"
            ink_dspark.mkdir()
            out = root / "tt.json"

            # NemoChonk launches with zero extra flags and propagates live kv=int8, drafter=mtp
            out.write_text(json.dumps(self._make_truetok_receipt(model="nemochonk", drafter="mtp", quant="MXFP4", kv_dtype="int8")), encoding="utf-8")
            with (
                mock.patch.object(gate, "run_seppia_plan_json", return_value={"is_feasible": True, "resolved_kv_format": "int8", "recommended_max_slots": 8, "spec": {"kind": "mtp"}}),
                mock.patch.object(gate, "managed_server", return_value=contextlib.nullcontext(("http://127.0.0.1:8000", root))) as srv,
                mock.patch.object(gate, "_http_json", return_value={"model": "nemochonk", "batch": {"max": 8}, "kv": {"format": "int8"}, "drafter": {"kind": "mtp", "label": "MTP-1"}}),
                mock.patch.object(gate.subprocess, "run") as run,
            ):
                res = gate._run_quality(Path("seppia"), {"mistral5_mxfp4": mxfp4}, 8000, "abcd1234", out, family="nemochonk", vram_gib=96.0, cc="sm_120a", check_exists=True)
                self.assertEqual(srv.call_args.args[2], [])
                self.assertEqual((res["kv_dtype"], res["drafter"], res["c8_agg_tps"]), ("int8", "mtp", 1500.0))
                eval_cmd = run.call_args_list[0].args[0]
                self.assertEqual(eval_cmd[eval_cmd.index("--quant") + 1], "MXFP4")
                self.assertEqual(eval_cmd[eval_cmd.index("--kv-dtype") + 1], "int8")
                self.assertEqual(eval_cmd[eval_cmd.index("--drafter") + 1], "mtp")
                self.assertEqual(eval_cmd[eval_cmd.index("--concurrencies") + 1], "1,4,8")
                self.assertNotIn("--quant", eval_cmd[eval_cmd.index("--launch-cmd") + 1])
                self.assertNotIn("--ctx", eval_cmd[eval_cmd.index("--launch-cmd") + 1])
                self.assertNotIn("--spill-mode", eval_cmd[eval_cmd.index("--launch-cmd") + 1])

            # Inkling2 NVFP4 safetensors in legacy inkling2_q4km slot: live /v1/stats k8v4 + dspark (NEVER seal2 / Q4_K_M!)
            out.write_text(json.dumps(self._make_truetok_receipt(model="inkling2", drafter="dspark", quant="NVFP4", kv_dtype="k8v4", mode="fast", c8_tps=0.0)), encoding="utf-8")
            with (
                mock.patch.object(gate, "run_seppia_plan_json", return_value={"is_feasible": True, "resolved_kv_format": "k8v4", "recommended_max_slots": 4, "spec": {"kind": "dspark"}}),
                mock.patch.object(gate, "managed_server", return_value=contextlib.nullcontext(("http://127.0.0.1:8000", root))) as srv,
                mock.patch.object(gate, "_http_json", return_value={"model": "inkling2", "batch": {"max": 4}, "kv": {"format": "k8v4"}, "drafter": {"kind": "dspark", "label": "inkling2-dspark"}}),
                mock.patch.object(gate.subprocess, "run") as run,
            ):
                res_i = gate._run_quality(
                    Path("seppia"), {"inkling2_q4km": ink_st, "inkling2_dflash2": ink_dspark},
                    8000, "abcd1234", out, family="inkling2", vram_gib=24.0, cc="sm_89", mode="fast", check_exists=True,
                )
                self.assertEqual(srv.call_args.args[2], ["--drafter-path", str(ink_dspark)])
                self.assertEqual((res_i["truetok_mode"], res_i["kv_dtype"], res_i["drafter"]), ("fast", "k8v4", "dspark"))
                eval_cmd = run.call_args_list[0].args[0]
                self.assertEqual(eval_cmd[eval_cmd.index("--quant") + 1], "NVFP4")
                self.assertEqual(eval_cmd[eval_cmd.index("--kv-dtype") + 1], "k8v4")
                self.assertEqual(eval_cmd[eval_cmd.index("--drafter") + 1], "dspark")
                self.assertEqual(eval_cmd[eval_cmd.index("--suites") + 1], gate.TRUETOK_FAST_SUITES)

            # Older binary omitting kv/drafter in /v1/stats falls back cleanly to "auto" (never fabricates "seal2")
            out.write_text(json.dumps(self._make_truetok_receipt(model="inkling2", drafter="auto", quant="NVFP4", kv_dtype="auto", mode="fast", c8_tps=0.0)), encoding="utf-8")
            with (
                mock.patch.object(gate, "run_seppia_plan_json", return_value={"is_feasible": True}),
                mock.patch.object(gate, "managed_server", return_value=contextlib.nullcontext(("http://127.0.0.1:8000", root))),
                mock.patch.object(gate, "_http_json", return_value={"model": "inkling2"}),
                mock.patch.object(gate.subprocess, "run") as run,
            ):
                res_auto = gate._run_quality(
                    Path("seppia"), {"inkling2_q4km": ink_st},
                    8000, "abcd1234", out, family="inkling2", vram_gib=24.0, cc="sm_89", mode="fast", check_exists=True,
                )
                eval_cmd = run.call_args_list[0].args[0]
                self.assertEqual((eval_cmd[eval_cmd.index("--kv-dtype") + 1], eval_cmd[eval_cmd.index("--drafter") + 1]), ("auto", "auto"))
                self.assertEqual((res_auto["kv_dtype"], res_auto["drafter"]), ("auto", "auto"))

            # Sweep records live resolved kv_dtype & drafter in truetok_models (overwriting "auto")
            out.write_text(json.dumps(self._make_truetok_receipt(model="inkling2", drafter="hybrid", quant="NVFP4", kv_dtype="k8v4", mode="fast", c8_tps=0.0)), encoding="utf-8")
            plans, errs = gate.resolve_truetok_plans(["inkling2"], select_all=False, manifest={"inkling2_q4km": ink_st, "inkling2_dflash2": ink_dspark}, vram_gib=24.0, cc="sm_89", mode="fast", check_exists=True)
            self.assertEqual(errs, [])
            with (
                mock.patch.object(gate, "run_seppia_plan_json", return_value={"is_feasible": True, "resolved_kv_format": "k8v4", "recommended_max_slots": 4, "spec": {"kind": "hybrid"}}),
                mock.patch.object(gate, "managed_server", return_value=contextlib.nullcontext(("http://127.0.0.1:8000", root))),
                mock.patch.object(gate, "_http_json", return_value={"model": "inkling2", "batch": {"max": 4}, "kv": {"format": "k8v4"}, "drafter": {"kind": "hybrid", "label": "inkling2-dspark-hybrid"}}),
                mock.patch.object(gate.subprocess, "run", side_effect=lambda cmd, **_kw: (
                    Path(cmd[cmd.index("--out") + 1]).write_text(out.read_text(encoding="utf-8"), encoding="utf-8")
                    if cmd[:2] == ["truetok", "eval"] else None
                )),
            ):
                sweep_out, sweep_errs = gate._run_truetok_sweep(
                    plans, binary=Path("seppia"), manifest={"inkling2_q4km": ink_st, "inkling2_dflash2": ink_dspark},
                    port=8000, build_sha="abcd1234", vram_gib=24.0, gpu_cc="sm_89", base_out=root / "sweep.json",
                )
                self.assertEqual(sweep_errs, [])
                self.assertEqual((sweep_out["inkling2"]["quant"], sweep_out["inkling2"]["kv_dtype"], sweep_out["inkling2"]["drafter"]), ("NVFP4", "k8v4", "hybrid"))

            # Receipt kv_dtype mismatch against live /v1/stats fails closed
            out.write_text(json.dumps(self._make_truetok_receipt(model="inkling2", drafter="hybrid", quant="NVFP4", kv_dtype="int8", mode="fast", c8_tps=0.0)), encoding="utf-8")
            with (
                mock.patch.object(gate, "run_seppia_plan_json", return_value={"is_feasible": True, "resolved_kv_format": "k8v4", "recommended_max_slots": 4, "spec": {"kind": "hybrid"}}),
                mock.patch.object(gate, "managed_server", return_value=contextlib.nullcontext(("http://127.0.0.1:8000", root))),
                mock.patch.object(gate, "_http_json", return_value={"model": "inkling2", "batch": {"max": 4}, "kv": {"format": "k8v4"}, "drafter": {"kind": "hybrid"}}),
                mock.patch.object(gate.subprocess, "run"),
                self.assertRaises(ValueError),
            ):
                gate._run_quality(
                    Path("seppia"), {"inkling2_q4km": ink_st, "inkling2_dflash2": ink_dspark},
                    8000, "abcd1234", out, family="inkling2", vram_gib=24.0, cc="sm_89", mode="fast", check_exists=True,
                )

    def test_truetok_cli_defaults_validation_only_sweep_and_comparison(self) -> None:
        # Default model selection: release -> all; quick or single E1 -> qwen4; truetok_only -> all
        self.assertEqual(gate.parse_truetok_models(None, tier="release"), (list(gate.TRUETOK_MODEL_SPECS), True))
        self.assertEqual(gate.parse_truetok_models(None, tier="release", case_filter=["E1_mem_leak_and_quality"]), (["qwen4"], False))
        self.assertEqual(gate.parse_truetok_models(None, tier="quick"), (["qwen4"], False))
        self.assertEqual(gate.parse_truetok_models(None, tier="quick", truetok_only=True), (list(gate.TRUETOK_MODEL_SPECS), True))
        self.assertEqual(gate.parse_truetok_models("all", tier="quick"), (list(gate.TRUETOK_MODEL_SPECS), True))
        self.assertEqual(gate.parse_truetok_models("qwen4,inkling2,qwen4", tier="quick"), (["qwen4", "inkling2"], False))
        for bad in ("", "qwen4,", "unknown_family", "all,qwen4"):
            with self.assertRaises(ValueError):
                gate.parse_truetok_models(bad, tier="quick")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_bin = root / "seppia"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            q4 = root / "Qwen4-UD-IQ4_XS.gguf"
            ink = root / "Inkling-2-Mini-Q4_K_M.gguf"
            q4.write_bytes(b"gguf")
            ink.write_bytes(b"gguf")
            mpath = root / "manifest.json"
            mpath.write_text(json.dumps({"qwen4_iq4xs": str(q4), "inkling2_q4km": str(ink)}), encoding="utf-8")

            # --truetok-mode fast MUST be rejected under --tier release (exit 2)
            self.assertEqual(gate.main(["--bin", str(fake_bin), "--manifest", str(mpath), "--tier", "release", "--truetok-mode", "fast", "--dry-run"]), 2)
            self.assertEqual(gate.main(["--bin", str(fake_bin), "--manifest", str(mpath), "--tier", "release", "--truetok-only", "--truetok-mode", "fast", "--dry-run"]), 2)
            # --truetok-only combined with --cases MUST fail closed (exit 2)
            self.assertEqual(gate.main(["--bin", str(fake_bin), "--manifest", str(mpath), "--truetok-only", "--cases", "A1_kv_8bit_reuse", "--dry-run"]), 2)
            # Unknown --truetok-models MUST fail closed (exit 2)
            self.assertEqual(gate.main(["--bin", str(fake_bin), "--manifest", str(mpath), "--truetok-only", "--truetok-models", "bogus", "--dry-run"]), 2)
            # Explicit missing model MUST fail closed (exit 2)
            self.assertEqual(gate.main(["--bin", str(fake_bin), "--manifest", str(mpath), "--truetok-only", "--truetok-models", "qwen4,nemochonk", "--dry-run"]), 2)
            # Explicit --truetok-models without --with-truetok still enables truetok sweep
            implicit_out = root / "implicit.json"
            self.assertEqual(gate.main([
                "--bin", str(fake_bin), "--manifest", str(mpath), "--tier", "quick",
                "--allow-missing", "--truetok-models", "inkling2", "--dry-run", "--out", str(implicit_out),
            ]), 0)
            self.assertEqual(list(json.loads(implicit_out.read_text(encoding="utf-8"))["truetok_models"].keys()), ["inkling2"])

            # --truetok-only --truetok-mode fast --truetok-models all --dry-run runs only manifest-present families
            dry_out = root / "dry.json"
            rc_dry = gate.main([
                "--bin", str(fake_bin), "--manifest", str(mpath),
                "--truetok-only", "--truetok-mode", "fast", "--truetok-models", "all",
                "--dry-run", "--out", str(dry_out),
            ])
            self.assertEqual(rc_dry, 0)
            dry_doc = json.loads(dry_out.read_text(encoding="utf-8"))
            self.assertEqual(dry_doc["cases"], {})
            self.assertEqual(list(dry_doc["truetok_models"].keys()), ["qwen4", "inkling2"])
            self.assertEqual(dry_doc["truetok_models"]["qwen4"]["mode"], "fast")

            # Live --truetok-only sweep writes per-model receipts, populates truetok_models, skips all 24 cases
            live_out = root / "sweep.json"
            def fake_run_quality(_bin, _man, _port, _rev, output, *, family, **_kw):
                output.write_text("{}", encoding="utf-8")
                return {
                    "truetok_pass_rates": dict.fromkeys(gate.TRUETOK_FAST_TRACKS, 0.8),
                    "truetok_counts": dict.fromkeys(gate.TRUETOK_FAST_TRACKS, 10),
                    "truetok_manifest": "a" * 64,
                    "truetok_receipt_sha256": "b" * 64,
                    "truetok_mode": "fast",
                    "truetok_quality_pct": 80.0,
                    "solo_decode_tps": 550.0,
                    "cold_prefill_tps": 19500.0,
                    "warm_ttft_ms": 31.2,
                    "c1_agg_tps": 410.0,
                    "c4_agg_tps": 890.0,
                    "c8_agg_tps": None,
                }

            with (
                mock.patch.object(gate.shutil, "which", return_value="/usr/bin/truetok"),
                mock.patch.object(gate, "_build_hardware", return_value={"gpu_name": "RTX 4090", "cc": "sm_89", "vram_gib": 24.0, "gpu_count": 1}),
                mock.patch.object(gate, "_run_quality", side_effect=fake_run_quality) as rq,
                mock.patch.object(gate, "_run_case", side_effect=AssertionError("_run_case must not run under --truetok-only")),
            ):
                rc_live = gate.main([
                    "--bin", str(fake_bin), "--manifest", str(mpath),
                    "--truetok-only", "--truetok-mode", "fast", "--truetok-models", "qwen4,inkling2",
                    "--out", str(live_out),
                ])
            self.assertEqual(rc_live, 0)
            self.assertEqual(rq.call_count, 2)
            self.assertTrue(live_out.with_suffix(".qwen4.truetok.json").is_file())
            self.assertTrue(live_out.with_suffix(".inkling2.truetok.json").is_file())
            live_doc = json.loads(live_out.read_text(encoding="utf-8"))
            self.assertEqual(live_doc["cases"], {})
            self.assertEqual(set(live_doc["truetok_models"].keys()), {"qwen4", "inkling2"})
            table = gate.format_truetok_summary_table(live_doc["truetok_models"])
            self.assertIn("| Model | Quant | Mode | Quality | Solo | Prefill | Cache TTFT | C=4 | C=8 | Status |", table)
            self.assertIn("`inkling2`", table)
            self.assertIn("19,500", table)

            # Baseline comparison across multi-model truetok_models
            base_m = {
                "qwen36": {
                    "mode": "core",
                    "truetok_manifest": "m" * 64,
                    "truetok_counts": dict.fromkeys(gate.QUALITY_TRACKS, 10),
                    "truetok_pass_rates": dict.fromkeys(gate.QUALITY_TRACKS, 0.8),
                }
            }
            self.assertEqual(gate.compare_truetok_models(base_m, base_m, gate.DEFAULT_RATCHET_POLICY, require_all=True), [])
            reg = copy.deepcopy(base_m)
            reg["qwen36"]["truetok_pass_rates"]["humanevalplus"] = 0.7
            self.assertTrue(any("humanevalplus" in f for f in gate.compare_truetok_models(reg, base_m, gate.DEFAULT_RATCHET_POLICY)))
            self.assertTrue(any("missing" in f for f in gate.compare_truetok_models({}, base_m, gate.DEFAULT_RATCHET_POLICY, require_all=True)))

            # Legacy v0.9.0 baseline (E1 truetok_pass_rates, no truetok_models) still ratchets --truetok-only qwen4
            legacy_base = root / "v0.9.0_legacy.json"
            legacy_base.write_text(json.dumps({
                "schema_version": 1,
                "tag": "v0.9.0",
                "hardware": {"gpu_name": "RTX 4090", "cc": "sm_89", "vram_gib": 24.0},
                "ratchet_policy": dict(gate.DEFAULT_RATCHET_POLICY),
                "cases": {
                    "E1_mem_leak_and_quality": {
                        "status": "RUN",
                        "vram_leak_mb": 0.0,
                        "fd_leak": 0,
                        "orphans": 0,
                        "truetok_manifest": "a" * 64,
                        "truetok_counts": dict.fromkeys(gate.QUALITY_TRACKS, 10),
                        "truetok_pass_rates": dict.fromkeys(gate.QUALITY_TRACKS, 0.9),
                    }
                },
            }), encoding="utf-8")

            def fake_regressed_q4(_bin, _man, _port, _rev, output, *, family, **_kw):
                output.write_text("{}", encoding="utf-8")
                rates = dict.fromkeys(gate.QUALITY_TRACKS, 0.9)
                rates["humanevalplus"] = 0.5
                return {
                    "truetok_pass_rates": rates,
                    "truetok_counts": dict.fromkeys(gate.QUALITY_TRACKS, 10),
                    "truetok_manifest": "a" * 64,
                    "truetok_receipt_sha256": "b" * 64,
                    "truetok_mode": "core",
                    "truetok_quality_pct": 82.0,
                    "solo_decode_tps": 500.0,
                    "cold_prefill_tps": 20000.0,
                    "warm_ttft_ms": 30.0,
                    "c1_agg_tps": 400.0,
                    "c4_agg_tps": 900.0,
                    "c8_agg_tps": None,
                }

            with (
                mock.patch.object(gate.shutil, "which", return_value="/usr/bin/truetok"),
                mock.patch.object(gate, "_build_hardware", return_value={"gpu_name": "RTX 4090", "cc": "sm_89", "vram_gib": 24.0, "gpu_count": 1}),
                mock.patch.object(gate, "_run_quality", side_effect=fake_regressed_q4),
            ):
                rc_reg = gate.main([
                    "--bin", str(fake_bin), "--manifest", str(mpath),
                    "--truetok-only", "--truetok-models", "qwen4",
                    "--compare-baseline", str(legacy_base),
                ])
            self.assertEqual(rc_reg, 1)

            # --truetok-only --record-baseline produces a baseline accepted by --truetok-only --compare-baseline
            tt_base = root / "tt_only_baseline.json"
            def fake_good_q4(_bin, _man, _port, _rev, output, *, family, **_kw):
                output.write_text("{}", encoding="utf-8")
                return {
                    "truetok_pass_rates": dict.fromkeys(gate.QUALITY_TRACKS, 0.9),
                    "truetok_counts": dict.fromkeys(gate.QUALITY_TRACKS, 10),
                    "truetok_manifest": "a" * 64,
                    "truetok_receipt_sha256": "b" * 64,
                    "truetok_mode": "core",
                    "truetok_quality_pct": 90.0,
                    "solo_decode_tps": 500.0,
                    "cold_prefill_tps": 20000.0,
                    "warm_ttft_ms": 30.0,
                    "c1_agg_tps": 400.0,
                    "c4_agg_tps": 900.0,
                    "c8_agg_tps": None,
                }
            with (
                mock.patch.object(gate.shutil, "which", return_value="/usr/bin/truetok"),
                mock.patch.object(gate, "_build_hardware", return_value={"gpu_name": "RTX 4090", "cc": "sm_89", "vram_gib": 24.0, "gpu_count": 1}),
                mock.patch.object(gate, "_run_quality", side_effect=fake_good_q4),
            ):
                self.assertEqual(gate.main([
                    "--bin", str(fake_bin), "--manifest", str(mpath),
                    "--truetok-only", "--truetok-models", "qwen4",
                    "--record-baseline", str(tt_base),
                ]), 0)
                self.assertEqual(gate.main([
                    "--bin", str(fake_bin), "--manifest", str(mpath),
                    "--truetok-only", "--truetok-models", "qwen4",
                    "--compare-baseline", str(tt_base),
                ]), 0)
            with (
                mock.patch.object(gate.shutil, "which", return_value="/usr/bin/truetok"),
                mock.patch.object(gate, "_build_hardware", return_value={"gpu_name": "RTX 4090", "cc": "sm_89", "vram_gib": 24.0, "gpu_count": 1}),
                mock.patch.object(gate, "_run_quality", side_effect=fake_regressed_q4),
            ):
                self.assertEqual(gate.main([
                    "--bin", str(fake_bin), "--manifest", str(mpath),
                    "--truetok-only", "--truetok-models", "qwen4",
                    "--compare-baseline", str(tt_base),
                ]), 1)
            # Non-truetok-only _baseline_errors still rejects empty cases; empty truetok_models fails closed under --require-truetok
            tt_base_doc = json.loads(tt_base.read_text(encoding="utf-8"))
            self.assertTrue(gate._baseline_errors(tt_base_doc))
            self.assertEqual(gate._baseline_errors(tt_base_doc, allow_empty_cases=True), [])
            empty_tt_base = root / "empty_tt_base.json"
            empty_tt_base.write_text(json.dumps({
                "schema_version": 1,
                "tag": "v0.9.0",
                "hardware": {"gpu_name": "RTX 4090", "cc": "sm_89", "vram_gib": 24.0},
                "ratchet_policy": dict(gate.DEFAULT_RATCHET_POLICY),
                "cases": {"A1_kv_8bit_reuse": {"status": "RUN"}},
                "truetok_models": {},
            }), encoding="utf-8")
            with (
                mock.patch.object(gate.shutil, "which", return_value="/usr/bin/truetok"),
                mock.patch.object(gate, "_build_hardware", return_value={"gpu_name": "RTX 4090", "cc": "sm_89", "vram_gib": 24.0, "gpu_count": 1}),
                mock.patch.object(gate, "_run_quality", side_effect=fake_good_q4),
            ):
                self.assertEqual(gate.main([
                    "--bin", str(fake_bin), "--manifest", str(mpath),
                    "--truetok-only", "--truetok-models", "qwen4", "--require-truetok",
                    "--compare-baseline", str(empty_tt_base),
                ]), 1)

            # Non-E1 case run + --with-truetok against legacy E1 baseline still catches qwen4 regression (no silent skip)
            # Also verify HWM discovery ignores sibling *.truetok.json / *.<family>.truetok.json sidecar receipts
            hwm_dir = root / "hwm_ledger"
            hwm_dir.mkdir()
            legacy_a1 = json.loads(legacy_base.read_text(encoding="utf-8"))
            legacy_a1["cases"]["A1_kv_8bit_reuse"] = dict(SAMPLE_BASELINE["cases"]["A1_kv_8bit_reuse"])
            legacy_a1_path = hwm_dir / "v0.9.0_release_gate_4090_abc1234.json"
            legacy_a1_path.write_text(json.dumps(legacy_a1), encoding="utf-8")
            (hwm_dir / "v0.9.0_release_gate_4090_abc1234.truetok.json").write_text(json.dumps({"receipt_sha256": "x" * 64}), encoding="utf-8")
            (hwm_dir / "v0.9.0_release_gate_4090_abc1234.qwen4.truetok.json").write_text(json.dumps({"receipt_sha256": "y" * 64}), encoding="utf-8")
            self.assertIsNotNone(gate.discover_hwm_baseline(hwm_dir, "4090", "v0.9"))
            mpath_a1 = root / "manifest_a1.json"
            df = root / "Qwen4-DFlash2"
            df.mkdir()
            mpath_a1.write_text(json.dumps({"qwen4_iq4xs": str(q4), "qwen4_dflash2": str(df)}), encoding="utf-8")
            with (
                mock.patch.object(gate.shutil, "which", return_value="/usr/bin/truetok"),
                mock.patch.object(gate, "_build_hardware", return_value={"gpu_name": "RTX 4090", "cc": "sm_89", "vram_gib": 24.0, "gpu_count": 1}),
                mock.patch.object(gate, "_run_case", return_value=dict(SAMPLE_BASELINE["cases"]["A1_kv_8bit_reuse"])),
                mock.patch.object(gate, "_run_quality", side_effect=fake_regressed_q4),
            ):
                self.assertEqual(gate.main([
                    "--bin", str(fake_bin), "--manifest", str(mpath_a1),
                    "--tier", "release", "--cases", "A1_kv_8bit_reuse",
                    "--with-truetok", "--truetok-models", "qwen4",
                    "--baseline-dir", str(hwm_dir),
                    "--compare-baseline", str(legacy_a1_path),
                ]), 1)

            # Whitespace-only receipt drafter/kv_dtype/quant fail closed in _quality_metrics
            for fld, sect in (("drafter", "engine"), ("kv_dtype", "model"), ("quant", "model")):
                ws_rec = self._make_truetok_receipt(model="m", drafter="hybrid", quant="NVFP4", kv_dtype="fp8")
                ws_rec[sect][fld] = "   "
                with self.assertRaises(ValueError):
                    gate._quality_metrics(ws_rec, "m", "abcd1234")

    def test_bidirectional_plan_vs_stats_parity_all_models_and_failure_modes(self) -> None:
        gib = 1024 ** 3
        moe_plan = {
            "is_feasible": True,
            "resolved_kv_format": "fp8",
            "recommended_max_slots": 14,
            "has_spilled_experts": True,
            "elastic_layers": 40,
            "total_layers": 40,
            "spec": {"kind": "dflash2", "drafter_format": "int8", "max_verify_nodes": 16},
            "layout_v1": {
                "shape": {
                    "verify_rows": 48,
                    "expert_slots": [158] * 40,
                    "vram_budget_bytes": 24 * gib,
                }
            },
            "cards": [{
                "device_id": 0,
                "static_weights_bytes": 4 * gib,
                "expert_vram_bytes": 12 * gib,
                "kv_initial_mapped_bytes": 2 * gib,
                "scratch_and_graph_bytes": 1 * gib,
                "expert_slots_total": 158 * 40,
            }],
            "expert_layers": [{"layer": i, "primary_vram_slots": 158, "is_elastic": True} for i in range(40)],
        }
        moe_stats = {
            "kv": {"format": "fp8"},
            "batch": {"current": 0, "max": 14},
            "verify_rows": 48,
            "drafter": {"kind": "dflash2", "format": "int8", "max_verify_nodes": 16},
            "gpu": {"process_vram_bytes": int(19.2 * gib)},
            "moe_cache": {"live_slots": 158, "max_slots": 158},
            "spill": {"active": True, "elastic_layers": 40, "min_layer_live_slots": 158},
            "perf_gates": {
                "decode_graph": "ON(replays=64)",
                "spec_graph": "ON(replays=16)",
                "graph_cache_sealed": 0,
                "fallback_notes": [],
            },
        }
        self.assertEqual(gate.check_plan_vs_stats_parity(moe_plan, moe_stats), [])

        # Slot collapse (plan=14 -> live=2, #726) MUST fail closed
        collapsed = copy.deepcopy(moe_stats)
        collapsed["batch"]["max"] = 2
        errs_col = gate.check_plan_vs_stats_parity(moe_plan, collapsed)
        self.assertTrue(any("collapsed below" in e and "14" in e for e in errs_col), errs_col)

        # Slot overshoot (plan=14 -> live=16) MUST fail closed
        overshoot = copy.deepcopy(moe_stats)
        overshoot["batch"]["max"] = 16
        errs_over = gate.check_plan_vs_stats_parity(moe_plan, overshoot)
        self.assertTrue(any("exceeds" in e and "14" in e for e in errs_over), errs_over)

        # Explicit requested_slots overrides recommended_max_slots symmetrically
        req4 = copy.deepcopy(moe_stats)
        req4["batch"]["max"] = 4
        self.assertEqual(gate.check_plan_vs_stats_parity(moe_plan, req4, expected_slots=4), [])
        self.assertTrue(gate.check_plan_vs_stats_parity(moe_plan, req4, expected_slots=8))

        # MoE live_slots loss (plan=158 -> live=122, #731 -24%) MUST fail closed
        moe_loss = copy.deepcopy(moe_stats)
        moe_loss["moe_cache"]["live_slots"] = 122
        moe_loss["spill"]["min_layer_live_slots"] = 122
        errs_moe = gate.check_plan_vs_stats_parity(moe_plan, moe_loss)
        self.assertTrue(any("MoE live_slots collapsed" in e and "158" in e and "122" in e for e in errs_moe), errs_moe)

        # VRAM drift (observed_owned_bytes / process_vram_bytes) MUST fail closed
        vram_drift = copy.deepcopy(moe_stats)
        vram_drift["observed_owned_bytes"] = int(23.5 * gib)
        errs_vram = gate.check_plan_vs_stats_parity(moe_plan, vram_drift)
        self.assertTrue(any("VRAM parity drift" in e for e in errs_vram), errs_vram)

        # VRAM exceeding vram_budget_bytes MUST fail closed
        vram_over_budget = copy.deepcopy(moe_stats)
        vram_over_budget["gpu"]["process_vram_bytes"] = 25 * gib
        errs_bud = gate.check_plan_vs_stats_parity(moe_plan, vram_over_budget)
        self.assertTrue(any("vram_budget_bytes" in e for e in errs_bud), errs_bud)

        # graph_cache_sealed > 0 and graph_live_capture_blocked note MUST fail closed
        sealed_int = copy.deepcopy(moe_stats)
        sealed_int["perf_gates"]["graph_cache_sealed"] = 1
        self.assertTrue(any("graph_cache_sealed" in e for e in gate.check_plan_vs_stats_parity(moe_plan, sealed_int)))

        sealed_note = copy.deepcopy(moe_stats)
        sealed_note["perf_gates"]["fallback_notes"] = [{"tag": "graph_live_capture_blocked", "count": 2}]
        self.assertTrue(any("graph_live_capture_blocked" in e for e in gate.check_plan_vs_stats_parity(moe_plan, sealed_note)))

        sealed_str = copy.deepcopy(moe_stats)
        sealed_str["perf_gates"]["decode_graph"] = "OFF(graph_cache_sealed)"
        self.assertTrue(any("graph_cache_sealed" in e for e in gate.check_plan_vs_stats_parity(moe_plan, sealed_str)))

        # KV format, drafter kind, and verify_rows mismatches MUST fail closed
        for label, mutate, needle in (
            ("kv", lambda s: s["kv"].__setitem__("format", "int8"), "kv.format"),
            ("drafter", lambda s: s["drafter"].__setitem__("kind", "none"), "drafter.kind"),
            ("verify_rows", lambda s: s.__setitem__("verify_rows", 16), "verify_rows"),
        ):
            mut = copy.deepcopy(moe_stats)
            mutate(mut)
            errs = gate.check_plan_vs_stats_parity(moe_plan, mut)
            self.assertTrue(any(needle in e for e in errs), f"{label}: {errs}")

        # Dense model (Muse-Glimmer): empty expert_layers, 0 moe_cache.live_slots MUST pass cleanly
        dense_plan = {
            "is_feasible": True,
            "resolved_kv_format": "fp8",
            "recommended_max_slots": 16,
            "has_spilled_experts": False,
            "spec": {"kind": "none"},
            "layout_v1": {"shape": {"verify_rows": 16, "expert_slots": []}},
            "cards": [{
                "device_id": 0,
                "static_weights_bytes": 16 * gib,
                "expert_vram_bytes": 0,
                "kv_initial_mapped_bytes": 2 * gib,
                "scratch_and_graph_bytes": 1 * gib,
                "expert_slots_total": 0,
            }],
            "expert_layers": [],
        }
        dense_stats = {
            "kv": {"format": "fp8"},
            "batch": {"current": 0, "max": 16},
            "verify_rows": 16,
            "drafter": {"kind": "none"},
            "gpu": {"process_vram_bytes": int(19.1 * gib)},
            "moe_cache": {"live_slots": 0, "max_slots": 0},
            "spill": {"active": False, "min_layer_live_slots": 0},
            "perf_gates": {"decode_graph": "ON(replays=32)", "graph_cache_sealed": 0, "fallback_notes": []},
        }
        self.assertEqual(gate.check_plan_vs_stats_parity(dense_plan, dense_stats), [])

        dense_bad_moe = copy.deepcopy(dense_stats)
        dense_bad_moe["moe_cache"]["live_slots"] = 4
        self.assertTrue(
            any("dense model reported unexpected MoE live_slots" in e for e in gate.check_plan_vs_stats_parity(dense_plan, dense_bad_moe))
        )

        # _verify_shipped_models_plan_parity checks ALL 5 shipped models and fails closed on any model mismatch
        with tempfile.TemporaryDirectory(prefix="seppia_all5_parity_") as td:
            root = Path(td)
            all5_manifest = {
                "qwen4_iq4xs": root / "qwen4.gguf",
                "qwen36_fp8_or_nvfp4": root / "qwen36",
                "mistral5_mxfp4": root / "nemochonk",
                "muse_glimmer_checkpoint": root / "muse_glimmer",
                "inkling2_q4km": root / "inkling2.gguf",
            }
            for p in all5_manifest.values():
                if p.suffix == ".gguf":
                    p.write_bytes(b"GGUF")
                else:
                    p.mkdir()

            def fake_plan(_bin, mpath, _args=None, **_kw):
                if "muse_glimmer" in str(mpath):
                    return dense_plan
                return moe_plan

            def fake_stats(url, *_a, **_kw):
                return dense_stats if "muse_glimmer" in url else moe_stats

            @contextlib.contextmanager
            def fake_srv(_bin, mpath, _args, _port, **_kw):
                yield f"http://127.0.0.1/{Path(mpath).name}", root / "srv.log"

            with (
                mock.patch.object(gate, "run_seppia_plan_json", side_effect=fake_plan),
                mock.patch.object(gate, "managed_server", fake_srv),
                mock.patch.object(gate, "_http_json", side_effect=fake_stats),
            ):
                pmap, perrs, pwarns = gate._verify_shipped_models_plan_parity(
                    Path("seppia"), all5_manifest, 18080, vram_gib=96.0, cc="sm_120a",
                )
            self.assertEqual(set(pmap.keys()), {"qwen4", "qwen36", "nemochonk", "muse_glimmer", "inkling2"})
            self.assertEqual(perrs, [])
            self.assertEqual(pwarns, [])

            # Inject slot collapse on inkling2 ONLY -> MUST surface in perrs
            def fake_stats_bad_ink(url, *_a, **_kw):
                if "muse_glimmer" in url:
                    return dense_stats
                if "inkling2" in url:
                    return collapsed
                return moe_stats

            with (
                mock.patch.object(gate, "run_seppia_plan_json", side_effect=fake_plan),
                mock.patch.object(gate, "managed_server", fake_srv),
                mock.patch.object(gate, "_http_json", side_effect=fake_stats_bad_ink),
            ):
                _pmap2, perrs2, _pwarns2 = gate._verify_shipped_models_plan_parity(
                    Path("seppia"), all5_manifest, 18080, vram_gib=96.0, cc="sm_120a",
                )
            self.assertTrue(any("[inkling2]" in e and "collapsed below" in e for e in perrs2), perrs2)

    def test_dehardcode_ssot_no_stash4t_no_vram_clamps_gpu_tags_and_sm121(self) -> None:
        import gate_contract
        import gen_golden_logits as ggl

        # CANONICAL_ARCH_FAMILIES and gen_golden_logits.CANONICAL_FAMILIES come from gate_contract SSOT
        expected_fams = gate_contract.parse_runtime_families()
        self.assertEqual(gate.CANONICAL_ARCH_FAMILIES, expected_fams)
        self.assertEqual(ggl.CANONICAL_FAMILIES, expected_fams)

        # Zero /mnt/stash4t hardcoded baseline default anywhere in release_gate_gpu.py
        self.assertIsNone(gate.DEFAULT_BASELINE_DIR)
        src_text = (Path(__file__).resolve().parent / "release_gate_gpu.py").read_text(encoding="utf-8")
        self.assertNotIn("/mnt/stash4t", src_text)
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(gate.resolve_baseline_dir(None))
            self.assertEqual(gate.resolve_baseline_dir("/custom/dir"), Path("/custom/dir"))
        with mock.patch.dict(os.environ, {"SEPPIA_BASELINE_DIR": "/env/ledger"}, clear=True):
            self.assertEqual(gate.resolve_baseline_dir(None), Path("/env/ledger"))

        # Dynamic M5 VRAM ladder never clamps 32/96 GiB Blackwell GPUs down to 24 GiB
        rungs_24 = gate.compute_vram_ladder_budgets(24.0, tier="release")
        rungs_32 = gate.compute_vram_ladder_budgets(32.0, tier="release")
        rungs_96 = gate.compute_vram_ladder_budgets(96.0, tier="release")
        self.assertEqual(rungs_24, gate.M5_RELEASE_BUDGETS_GB)
        self.assertGreater(max(rungs_32), 28.0)
        self.assertLessEqual(max(rungs_32), 32.0)
        self.assertEqual(list(rungs_32), sorted(set(rungs_32)))
        self.assertGreater(max(rungs_96), 80.0)
        self.assertLessEqual(max(rungs_96), 96.0)
        self.assertEqual(list(rungs_96), sorted(set(rungs_96)))

        # Non-aliased GPU tags + sm_121 support
        self.assertEqual(gate.detect_gpu_tag({"gpu_name": "NVIDIA L40S", "cc": "sm_89"}), "l40s")
        self.assertEqual(gate.detect_gpu_tag({"gpu_name": "NVIDIA GeForce RTX 5080", "cc": "sm_120"}), "rtx5080")
        self.assertEqual(gate.detect_gpu_tag({"gpu_name": "NVIDIA GB10", "cc": "sm_121"}), "gb10")
        self.assertEqual(gate.detect_gpu_tag({"gpu_name": "Unknown", "cc": "sm_89"}), "sm89")
        self.assertEqual(gate.detect_gpu_tag({"gpu_name": "Unknown", "cc": "sm_120"}), "sm120")
        self.assertEqual(gate.detect_gpu_tag({"gpu_name": "Unknown", "cc": "sm_121"}), "sm121")
        self.assertEqual(gate.build_sm80_qwen4_gate_args({}, cc="sm_121"), [])
        l0_plan, l0_errs = gate.build_multiarch_l0_plan({"sm_121": "build/sm121"})
        self.assertEqual(l0_errs, [])
        self.assertEqual([item["arch"] for item in l0_plan], ["sm_121"])

        # L40S (sm_89) MUST NOT match a 4090 baseline
        with tempfile.TemporaryDirectory(prefix="seppia_l40s_base_") as td:
            bdir = Path(td)
            b4090 = copy.deepcopy(SAMPLE_BASELINE)
            (bdir / "v0.9.0_release_gate_4090_abc1234.json").write_text(json.dumps(b4090), encoding="utf-8")
            self.assertIsNone(
                gate.discover_latest_baseline(bdir, {"gpu_name": "NVIDIA L40S", "cc": "sm_89"})
            )

    def test_dehardcode_muse_glimmer_perf_c3_optional_slots_d1_geometry_and_z1_v1(self) -> None:
        # Muse-Glimmer is in PERFORMANCE_CASES and --tier pr / release
        self.assertIn("A8_muse_glimmer_reuse", gate.PERFORMANCE_CASES)
        pr_ids = {s["id"] for s in gate.select_cases("pr")}
        self.assertTrue({"A2_kv_fp8_reuse", "A5_kv_int8_seal4", "A8_muse_glimmer_reuse", "C2_batch_matrix_nemochonk", "C3_batch_matrix_qwen"} <= pr_ids)

        # C3 executes optional_slots (Qwen3.6, Muse-Glimmer, Inkling-2) when present in manifest
        c3_spec = next(s for s in gate.CASE_SPECS if s["id"] == "C3_batch_matrix_qwen")
        self.assertTrue({"qwen36_fp8_or_nvfp4", "muse_glimmer_checkpoint", "inkling2_q4km"} <= set(c3_spec["optional_slots"]))
        with tempfile.TemporaryDirectory(prefix="seppia_c3_opts_") as td:
            root = Path(td)
            man = {
                "qwen4_iq4xs": root / "q4.gguf",
                "qwen36_fp8_or_nvfp4": root / "q36",
                "muse_glimmer_checkpoint": root / "mg",
                "inkling2_q4km": root / "ink.gguf",
            }
            for p in man.values():
                if p.suffix == ".gguf":
                    p.write_bytes(b"GGUF")
                else:
                    p.mkdir()
            called_models: list[str] = []

            def fake_bm(_bin, _mpath, _extra, _port, model_id, _cid="", **_kw):
                called_models.append(model_id)
                return {
                    "model_id": model_id,
                    "requested_slots": 4,
                    "actual_slots": 4,
                    "concurrency_levels": [2, 3, 4],
                    "serve_identity_pass": True,
                    "serve_identity_checks": {
                        "repeat": "PASS", "post_batch_solo": "PASS",
                        "long_prompt": "PASS", "tools": "PASS",
                        "long_determinism": "PASS", "long_ctx_math": "PASS",
                        "strict_perf": "PASS", "batch_c2": "PASS",
                        "batch_c3": "PASS", "batch_c4": "PASS",
                    },
                    "serve_identity_failures": [],
                    "require_spec_graph": model_id != "muse_glimmer_checkpoint",
                    "decode_graph": "ON(replays=32)",
                    "spec_graph": "N/A" if model_id == "muse_glimmer_checkpoint" else "ON(replays=16)",
                    "c2_accept_rate": 1.8,
                    "post_c4_c2_accept_rate": 1.8,
                    "plan_stats_parity_errors": [],
                    "perf_warns": [],
                }

            with mock.patch.object(gate, "_run_batch_matrix_case", side_effect=fake_bm):
                c3_res = gate._run_case(
                    c3_spec, seppia_bin=Path("seppia"), manifest=man, port=18080, with_nsys=False,
                )
            self.assertEqual(
                called_models,
                ["qwen4_iq4xs", "qwen36_fp8_or_nvfp4", "muse_glimmer_checkpoint", "inkling2_q4km"],
            )
            self.assertEqual(set(c3_res["sub_cases"].keys()), set(called_models))
            self.assertEqual(gate.evaluate_case_floors("C3_batch_matrix_qwen", c3_res), [])

        # C2 never forces --vision off
        c2_spec = next(s for s in gate.CASE_SPECS if s["id"] == "C2_batch_matrix_nemochonk")
        seen_c2_extra: list[list[str]] = []
        with mock.patch.object(
            gate, "_run_batch_matrix_case",
            side_effect=lambda _b, _m, extra, *_a, **_kw: (seen_c2_extra.append(list(extra)) or {"serve_identity_pass": True}),
        ):
            gate._run_case(
                c2_spec, seppia_bin=Path("seppia"), manifest={"mistral5_mxfp4": Path("nc")}, port=18080, with_nsys=False,
            )
        self.assertEqual(len(seen_c2_extra), 1)
        self.assertNotIn("--vision", seen_c2_extra[0])

        # D1 detect_model_geometry derives (hidden, layers) from config.json and GGUF headers (not hardcoded 2048/40)
        import gen_golden_logits as ggl
        with tempfile.TemporaryDirectory(prefix="seppia_geom_") as td:
            root = Path(td)
            cfg_dir = root / "custom_model"
            cfg_dir.mkdir()
            (cfg_dir / "config.json").write_text(
                json.dumps({"text_config": {"hidden_size": 3072, "num_hidden_layers": 32}}),
                encoding="utf-8",
            )
            self.assertEqual(gate.detect_model_geometry(cfg_dir), (3072, 32))

            gguf_p = ggl.build_tiny_gguf("qwen4", root / "tiny_q4.gguf")
            self.assertEqual(gate.detect_model_geometry(gguf_p), (256, 2))

            empty_dir = root / "empty_model"
            empty_dir.mkdir()
            with self.assertRaises(RuntimeError):
                gate.detect_model_geometry(empty_dir)

        # A8_muse_glimmer_reuse executes dense throughput + reuse + plan==live parity
        a8_spec = next(s for s in gate.CASE_SPECS if s["id"] == "A8_muse_glimmer_reuse")
        with tempfile.TemporaryDirectory(prefix="seppia_a8_") as td:
            root = Path(td)
            mg_dir = root / "Muse-Glimmer-30B"
            mg_dir.mkdir()
            log_p = root / "a8.log"
            log_p.write_text(
                SAMPLE_STDERR.replace("kv_format=int8", "kv_format=fp8")
                .replace("spec_graph=ON(replays=18)", "spec_graph=N/A")
                .replace("spec_graph=ON(replays=16)", "spec_graph=N/A")
                .replace("accept=4.25/rnd", "accept=N/A")
                .replace("accept=4.30/rnd", "accept=N/A"),
                encoding="utf-8",
            )
            dense_plan = {
                "is_feasible": True,
                "resolved_kv_format": "fp8",
                "recommended_max_slots": 16,
                "has_spilled_experts": False,
                "spec": {"kind": "none"},
                "expert_layers": [],
            }
            dense_stats = {
                "kv": {"format": "fp8", "max_tokens": 32768},
                "batch": {"current": 0, "max": 16},
                "drafter": {"kind": "none"},
                "moe_cache": {"live_slots": 0, "max_slots": 0},
                "spill": {"active": False, "min_layer_live_slots": 0},
                "last_request": {"generated_tokens": 64, "decode_s": 0.375, "spec_rounds": 0},
                "perf_gates": {"decode_graph": "ON(replays=64)", "spec_graph": "N/A", "fallback_notes": []},
            }
            with (
                mock.patch.object(gate, "run_seppia_plan_json", return_value=dense_plan),
                mock.patch.object(gate, "managed_server", return_value=contextlib.nullcontext(("http://127.0.0.1:18080", log_p))),
                mock.patch.object(gate, "_chat_completion", return_value="ok"),
                mock.patch.object(gate, "_http_json", return_value=dense_stats),
            ):
                a8_res = gate._run_case(
                    a8_spec, seppia_bin=Path("seppia"), manifest={"muse_glimmer_checkpoint": mg_dir},
                    port=18080, with_nsys=False,
                )
            self.assertEqual(a8_res["model_id"], "muse_glimmer_checkpoint")
            self.assertEqual(a8_res["plan_stats_parity_errors"], [])
            self.assertGreater(a8_res["decode_tok_s"], 0.0)
            self.assertEqual(gate.evaluate_case_floors("A8_muse_glimmer_reuse", a8_res), [])

        # _run_quality fails closed on slot collapse (plan=14 -> live=2) during --truetok-only / release
        with tempfile.TemporaryDirectory(prefix="seppia_tt_parity_") as td:
            root = Path(td)
            q4 = root / "Qwen4-UD-IQ4_XS.gguf"
            q4.write_bytes(b"GGUF")
            out = root / "tt.json"
            bad_plan = {"is_feasible": True, "resolved_kv_format": "fp8", "recommended_max_slots": 14}
            bad_stats = {"model": "qwen4", "kv": {"format": "fp8"}, "batch": {"max": 2}}
            with (
                mock.patch.object(gate, "run_seppia_plan_json", return_value=bad_plan),
                mock.patch.object(gate, "managed_server", return_value=contextlib.nullcontext(("http://127.0.0.1:18080", root))),
                mock.patch.object(gate, "_http_json", return_value=bad_stats),
                self.assertRaisesRegex(RuntimeError, "collapsed below"),
            ):
                gate._run_quality(Path("seppia"), {"qwen4_iq4xs": q4}, 18080, "abcd1234", out, family="qwen4", check_exists=True)

        # main() fails closed (exit 2) when neither --baseline-dir nor $SEPPIA_BASELINE_DIR nor --allow-no-baseline is set
        with tempfile.TemporaryDirectory(prefix="seppia_nobase_") as td:
            root = Path(td)
            fake_bin = root / "seppia"
            fake_bin.write_bytes(b"#!/bin/sh\n")
            q4 = root / "q4.gguf"
            q4.write_bytes(b"GGUF")
            df = root / "df"
            df.mkdir()
            mpath = root / "m.json"
            mpath.write_text(json.dumps({"qwen4_iq4xs": str(q4), "qwen4_dflash2": str(df)}), encoding="utf-8")
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.object(gate, "_build_hardware", return_value={"gpu_name": "NVIDIA GeForce RTX 4090", "cc": "sm_89", "vram_gib": 24.0, "gpu_count": 1}),
            ):
                rc = gate.main(["--bin", str(fake_bin), "--manifest", str(mpath), "--tier", "quick", "--cases", "A1_kv_8bit_reuse"])
            self.assertEqual(rc, 2)

    def test_audit_parity_resident_moe_hybrid_min_vram_v1_c3_m5_m6_and_gpu_tags(self) -> None:
        gib = 1024 ** 3

        # 1) 100% static-resident MoE (Inkling2 / Qwen3.6 / Qwen4 on 32-96 GiB): live moe_cache=0 MUST NOT false-positive
        resident_moe_plan = {
            "is_feasible": True,
            "resolved_kv_format": "k8v4",
            "recommended_max_slots": 16,
            "has_spilled_experts": False,
            "elastic_layers": 0,
            "total_layers": 32,
            "spec": {"kind": "dspark"},
            "cards": [{
                "device_id": 0,
                "static_weights_bytes": 1 * gib,
                "expert_vram_bytes": int(1.5 * gib),
                "kv_initial_mapped_bytes": int(0.25 * gib),
                "kv_reserved_bytes": 2 * gib,
                "scratch_and_graph_bytes": int(0.25 * gib),
                "expert_slots_total": 128 * 32,
            }],
            "expert_layers": [
                {"layer": i, "primary_vram_slots": 128, "ram_slots": 0, "nvme_slots": 0, "is_elastic": False}
                for i in range(32)
            ],
        }
        # Small model + 1.0 GiB CUDA context in NVML process_vram_bytes + KV growth -> zero false positives
        resident_moe_stats = {
            "kv": {"format": "k8v4", "vmm_committed_bytes": int(1.0 * gib)},
            "batch": {"current": 0, "max": 16},
            "drafter": {"kind": "dspark"},
            "gpu": {"process_vram_bytes": int(4.75 * gib), "vram_used_bytes": int(18.0 * gib)},
            "moe_cache": {"live_slots": 0, "max_slots": 0},
            "spill": {"active": False, "elastic_layers": 0, "min_layer_live_slots": 0},
            "perf_gates": {"decode_graph": "ON(replays=32)", "fallback_notes": []},
        }
        self.assertEqual(gate.check_plan_vs_stats_parity(resident_moe_plan, resident_moe_stats), [])

        # Whole-GPU vram_used_bytes (other processes) MUST NOT cause false positive when process_vram_bytes is None
        shared_gpu_stats = copy.deepcopy(resident_moe_stats)
        shared_gpu_stats["gpu"] = {"process_vram_bytes": None, "vram_used_bytes": 23 * gib}
        resident_moe_plan_budget = copy.deepcopy(resident_moe_plan)
        resident_moe_plan_budget["layout_v1"] = {"shape": {"vram_budget_bytes": 12 * gib}}
        self.assertEqual(gate.check_plan_vs_stats_parity(resident_moe_plan_budget, shared_gpu_stats), [])

        # 2) Hybrid spill mode: moe_cache.live_slots is SUM across layers (400 >= 158),
        #    while spill.min_layer_live_slots is per-layer MIN (10 < 158) -> MUST catch collapse!
        hybrid_plan = {
            "is_feasible": True,
            "resolved_kv_format": "fp8",
            "recommended_max_slots": 8,
            "has_spilled_experts": True,
            "spec": {"kind": "mtp"},
            "expert_layers": [
                {"layer": i, "primary_vram_slots": 158, "ram_slots": 98, "nvme_slots": 0, "is_elastic": False}
                for i in range(40)
            ],
        }
        hybrid_collapsed = {
            "kv": {"format": "fp8"},
            "batch": {"max": 8},
            "drafter": {"kind": "mtp"},
            "moe_cache": {"live_slots": 400, "max_slots": 6320},
            "spill": {"active": True, "min_layer_live_slots": 10},
            "perf_gates": {"decode_graph": "ON(replays=32)", "fallback_notes": []},
        }
        errs_hyb = gate.check_plan_vs_stats_parity(hybrid_plan, hybrid_collapsed)
        self.assertTrue(any("MoE live_slots collapsed" in e and "158" in e and "10" in e for e in errs_hyb), errs_hyb)

        # 3) Missing kv.format or drafter.kind when planned MUST fail closed (no silent skip)
        missing_kv = copy.deepcopy(resident_moe_stats)
        missing_kv["kv"] = {}
        self.assertTrue(any("kv.format missing" in e for e in gate.check_plan_vs_stats_parity(resident_moe_plan, missing_kv)))
        missing_dk = copy.deepcopy(resident_moe_stats)
        missing_dk["drafter"] = {}
        self.assertTrue(any("drafter.kind missing" in e for e in gate.check_plan_vs_stats_parity(resident_moe_plan, missing_dk)))

        # 4) V1 probes optional models via seppia plan --json and skips vision_mode="off" without crashing
        v1_spec = next(s for s in gate.CASE_SPECS if s["id"] == "V1_vision_serve_matrix")
        with tempfile.TemporaryDirectory(prefix="seppia_v1_opt_") as td:
            root = Path(td)
            q4 = root / "q4.gguf"
            q4.write_bytes(b"GGUF")
            ink = root / "ink.gguf"
            ink.write_bytes(b"GGUF")
            log_p = root / "v1.log"
            v1_perf = SAMPLE_STDERR.replace("kv_format=int8", "kv_format=fp8")
            log_p.write_text(v1_perf + "\n" + v1_perf + "\n" + v1_perf + "\n", encoding="utf-8")
            booted: list[Path] = []

            @contextlib.contextmanager
            def fake_v1_srv(_bin, mpath, _args, _port, **_kw):
                booted.append(mpath)
                yield "http://127.0.0.1:18080", log_p

            def fake_v1_http(url, payload=None, **_kw):
                if payload is None:
                    return {
                        "has_vision": True,
                        "kv": {"format": "fp8", "max_tokens": 8192},
                        "drafter": {"kind": "none"},
                        "last_request": {"generated_tokens": 64, "spec_rounds": 15, "decode_s": 0.3752},
                    }
                return {"choices": [{"message": {"content": "Red."}}]}

            with (
                mock.patch.object(gate, "run_seppia_plan_json", return_value={"is_feasible": True, "vision_mode": "off"}),
                mock.patch.object(gate, "managed_server", fake_v1_srv),
                mock.patch.object(gate, "_http_json", side_effect=fake_v1_http),
            ):
                v1_res = gate._run_case(
                    v1_spec, seppia_bin=Path("seppia"),
                    manifest={"qwen4_iq4xs": q4, "inkling2_q4km": ink},
                    port=18080, with_nsys=False,
                )
            self.assertEqual(booted, [q4])
            self.assertNotIn("sub_cases", v1_res)
            self.assertTrue(v1_res["vision_repeat_exact"])

        # 5) C3 evaluate_case_floors MUST catch failures inside optional sub_cases (never swallow)
        c3_bad = {
            "model_id": "qwen4_iq4xs",
            "requested_slots": 4,
            "actual_slots": 4,
            "concurrency_levels": [2, 3, 4],
            "serve_identity_pass": True,
            "serve_identity_checks": {
                "repeat": "PASS", "post_batch_solo": "PASS", "long_prompt": "PASS",
                "tools": "PASS", "long_determinism": "PASS", "long_ctx_math": "PASS",
                "strict_perf": "PASS", "batch_c2": "PASS", "batch_c3": "PASS", "batch_c4": "PASS",
            },
            "decode_graph": "ON(replays=32)",
            "spec_graph": "ON(replays=16)",
            "require_spec_graph": True,
            "c2_accept_rate": 1.8,
            "post_c4_c2_accept_rate": 1.8,
            "plan_stats_parity_errors": [],
            "perf_warns": [],
            "sub_cases": {
                "inkling2_q4km": {
                    "requested_slots": 4,
                    "actual_slots": 2,
                    "serve_identity_pass": True,
                    "decode_graph": "ON(replays=32)",
                    "spec_graph": "OFF(broken)",
                    "require_spec_graph": True,
                    "c2_accept_rate": 1.0,
                    "post_c4_c2_accept_rate": 1.0,
                    "plan_stats_parity_errors": [],
                }
            },
        }
        c3_fails = gate.evaluate_case_floors("C3_batch_matrix_qwen", c3_bad)
        self.assertTrue(any("inkling2_q4km" in f and "actual_slots=2 != requested_slots=4" in f for f in c3_fails), c3_fails)
        self.assertTrue(any("inkling2_q4km" in f and "spec_graph" in f for f in c3_fails), c3_fails)
        self.assertTrue(any("inkling2_q4km" in f and "c2_accept_rate" in f for f in c3_fails), c3_fails)

        # 6) M5 high-VRAM static-resident rungs pass monotonic ladder; regressing back to spilled fails
        rung_spilled = {
            "budget_gb": 24.0, "budget_bytes": 24 * gib, "nvml_process_vram_bytes": 22 * gib,
            "kv_format": "fp8", "fitted_ctx_tokens": 65536, "live_moe_slots": 180,
            "decode_tok_s": 120.0, "max_batch_slots": 4, "decode_graph": "ON(replays=32)",
            "floor_collapsed": False, "perf_warns": [],
        }
        rung_static = {
            "budget_gb": 48.0, "budget_bytes": 48 * gib, "nvml_process_vram_bytes": 24 * gib,
            "kv_format": "fp8", "fitted_ctx_tokens": 131072, "live_moe_slots": 0,
            "static_resident": True,
            "decode_tok_s": 160.0, "max_batch_slots": 8, "decode_graph": "ON(replays=32)",
            "floor_collapsed": False, "perf_warns": [],
        }
        self.assertEqual(gate.evaluate_vram_budget_ladder("M5_vram_budget_ladder", [rung_spilled, rung_static]), [])
        rung_regressed = {**rung_spilled, "budget_gb": 72.0, "budget_bytes": 72 * gib, "fitted_ctx_tokens": 131072, "decode_tok_s": 160.0, "max_batch_slots": 8}
        self.assertTrue(
            any("static_resident" in f for f in gate.evaluate_vram_budget_ladder("M5_vram_budget_ladder", [rung_static, rung_regressed]))
        )

        # 7) M6 static-resident (96 GiB) passes with 0==0 when elastic_moe_active=False, fails on drift
        m6_static = {
            "near_1m_http_200": True, "fitted_ctx_tokens": 1000000, "elastic_moe_active": False,
            "baseline_live_slots": 0, "post_live_slots": 0,
            "baseline_direct_experts": 0, "post_direct_experts": 0,
            "baseline_decode_tok_s": 180.0, "post_decode_tok_s": 180.0,
            "baseline_vram_mib": 24000.0, "post_vram_mib": 24000.0,
            "vram_leak_mb": 0.0, "live_graph_inst_count": 0,
            "decode_graph": "ON(replays=32)", "perf_warns": [],
        }
        self.assertEqual(gate.evaluate_case_floors("M6_1m_grow_shrink_direct_recovery", m6_static), [])
        self.assertTrue(
            gate.evaluate_case_floors("M6_1m_grow_shrink_direct_recovery", {**m6_static, "post_live_slots": 4})
        )

        # 8) Non-aliasing GPU tags: RTX 6000 Ada and RTX 4090 Laptop must NOT collide with pro6000 / 4090
        self.assertEqual(gate.detect_gpu_tag({"gpu_name": "NVIDIA RTX 6000 Ada Generation", "cc": "sm_89"}), "rtx6000ada")
        self.assertEqual(gate.detect_gpu_tag({"gpu_name": "NVIDIA GeForce RTX 4090 Laptop GPU", "cc": "sm_89"}), "rtx4090laptop")
        self.assertEqual(gate.detect_gpu_tag({"gpu_name": "NVIDIA GeForce RTX 4090 D", "cc": "sm_89"}), "rtx4090d")
        self.assertEqual(gate.detect_gpu_tag({"gpu_name": "NVIDIA GeForce RTX 4090", "cc": "sm_89"}), "4090")

    def test_golden_validate_extra_args_and_case_wiring(self) -> None:
        with tempfile.TemporaryDirectory(prefix="seppia_golden_args_") as td:
            tmp = Path(td)
            p_bf16 = tmp / "bf16.json"
            p_bf16.write_text(json.dumps({"reference_oracle": "seppia_bf16_eager"}), encoding="utf-8")
            args_bf16 = gate.golden_validate_extra_args(p_bf16)
            self.assertEqual(args_bf16, ["--quant", "dense=bf16,kv=bf16", "--drafter", "none"])
            self.assertNotIn("--no-cuda-graphs", args_bf16)

            p_pt = tmp / "pt.json"
            p_pt.write_text(json.dumps({"reference_oracle": "pytorch_fp32"}), encoding="utf-8")
            args_pt = gate.golden_validate_extra_args(p_pt)
            self.assertEqual(args_pt, ["--quant", "dense=bf16,kv=bf16", "--drafter", "none"])
            self.assertNotIn("--no-cuda-graphs", args_pt)

            p_other = tmp / "other.json"
            p_other.write_text(json.dumps({"reference_oracle": "seppia_fp8_eager"}), encoding="utf-8")
            self.assertEqual(gate.golden_validate_extra_args(p_other), [])

            p_missing_key = tmp / "missing_key.json"
            p_missing_key.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
            self.assertEqual(gate.golden_validate_extra_args(p_missing_key), [])

            with self.assertRaisesRegex(RuntimeError, "not found"):
                gate.golden_validate_extra_args(tmp / "does_not_exist.json")

            p_corrupt = tmp / "corrupt.json"
            p_corrupt.write_text("{not valid json", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "invalid golden logits JSON"):
                gate.golden_validate_extra_args(p_corrupt)

            p_nondict = tmp / "list.json"
            p_nondict.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "expected object"):
                gate.golden_validate_extra_args(p_nondict)

            captured_cmds: list[list[str]] = []

            def fake_subproc_run(cmd, **_kw):
                captured_cmds.append(list(cmd))
                out_idx = cmd.index("--json") + 1
                Path(cmd[out_idx]).write_text(
                    json.dumps(
                        {
                            "pass": True,
                            "max_kl": 0.001,
                            "mean_kl": 0.0005,
                            "top1_rate": 1.0,
                            "non_finite_stages": 0,
                            "prompt_ids_match": True,
                            "reference_oracle": "seppia_bf16_eager",
                            "stages": 9,
                        }
                    ),
                    encoding="utf-8",
                )
                return mock.Mock(returncode=0, stdout="", stderr="")

            model_p = tmp / "model.gguf"
            model_p.write_bytes(b"GGUF")
            with mock.patch.object(gate.subprocess, "run", side_effect=fake_subproc_run):
                gate.run_validate_logits_json(Path("seppia"), model_p, p_bf16)
                gate.run_validate_logits_json(
                    Path("seppia"),
                    model_p,
                    p_bf16,
                    extra_args=["--quant", "dense=bf16,kv=bf16", "--drafter", "none"],
                )
            self.assertEqual(len(captured_cmds), 2)
            for cmd in captured_cmds:
                self.assertEqual(cmd.count("--quant"), 1)
                self.assertEqual(cmd.count("--drafter"), 1)
                self.assertNotIn("--no-cuda-graphs", cmd)

            for cid, fam, slot, ref_slot in (
                ("A6_deepseek_golden", "deepseek", "deepseek_checkpoint", "deepseek_logits_ref"),
                ("A7_muse_glimmer_golden", "muse_glimmer", "muse_glimmer_checkpoint", "muse_glimmer_logits_ref"),
            ):
                spec = next(s for s in gate.CASE_SPECS if s["id"] == cid)
                captured_cmds.clear()
                with (
                    mock.patch.object(gate, "resolve_family_golden_path", return_value=p_bf16),
                    mock.patch.object(gate.subprocess, "run", side_effect=fake_subproc_run),
                ):
                    res = gate._run_case(
                        spec,
                        seppia_bin=Path("seppia"),
                        manifest={slot: model_p, ref_slot: p_bf16},
                        port=19991,
                        with_nsys=False,
                        with_truetok=False,
                        tier="release",
                    )
                self.assertTrue(res["logit_validate_pass"], fam)
                self.assertEqual(len(captured_cmds), 1)
                self.assertIn("--quant", captured_cmds[0])
                self.assertIn("dense=bf16,kv=bf16", captured_cmds[0])
                self.assertIn("--drafter", captured_cmds[0])
                self.assertNotIn("--no-cuda-graphs", captured_cmds[0])

            f1_spec = next(s for s in gate.CASE_SPECS if s["id"] == "F1_tiny_fixtures_golden")
            scripts_dir = str(Path(__file__).resolve().parent)
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            import fetch_hf_fixtures as fh  # noqa: E402
            import gen_golden_logits as ggl  # noqa: E402

            captured_cmds.clear()
            with (
                mock.patch.object(fh, "fetch_fixtures", return_value={}),
                mock.patch.object(ggl, "DYNAMIC_DIM_RUNTIME_FAMILIES", ()),
                mock.patch.object(gate, "CANONICAL_ARCH_FAMILIES", ("inkling2",)),
                mock.patch.object(gate, "resolve_family_golden_path", return_value=p_bf16),
                mock.patch.object(gate.subprocess, "run", side_effect=fake_subproc_run),
            ):
                f1_res = gate._run_case(
                    f1_spec,
                    seppia_bin=Path("seppia"),
                    manifest={"inkling2_q4km": model_p, "inkling2_logits_ref": p_bf16},
                    port=19992,
                    with_nsys=False,
                    with_truetok=False,
                    tier="release",
                )
            self.assertTrue(f1_res["logit_validate_pass"])
            self.assertEqual(len(captured_cmds), 1)
            self.assertIn("--quant", captured_cmds[0])
            self.assertIn("dense=bf16,kv=bf16", captured_cmds[0])
            self.assertIn("--drafter", captured_cmds[0])
            self.assertNotIn("--no-cuda-graphs", captured_cmds[0])

    def test_batch_matrix_reprobes_dense_and_reports_model_id_on_failure(self) -> None:
        with tempfile.TemporaryDirectory(prefix="seppia_bm_reprobe_") as td:
            model_p = Path(td) / "muse_glimmer.gguf"
            model_p.write_bytes(b"GGUF")

            for spilled_payload in ({"has_spilled_experts": False}, {}):
                plan_calls: list[list[str]] = []

                def fake_run(cmd, **_kw):
                    plan_calls.append(list(cmd))
                    if len(plan_calls) == 1:
                        return mock.Mock(
                            returncode=0,
                            stdout=json.dumps(
                                {
                                    "is_feasible": True,
                                    "recommended_max_slots": 2,
                                    **spilled_payload,
                                }
                            ),
                            stderr="",
                        )
                    return mock.Mock(
                        returncode=0,
                        stdout=json.dumps(
                            {
                                "is_feasible": True,
                                "recommended_max_slots": 4,
                                **spilled_payload,
                            }
                        ),
                        stderr="",
                    )

                with (
                    mock.patch.object(gate.subprocess, "run", side_effect=fake_run),
                    mock.patch.object(gate, "managed_server", side_effect=RuntimeError("STOP_AFTER_PLAN")),
                ):
                    with self.assertRaisesRegex(RuntimeError, "STOP_AFTER_PLAN"):
                        gate._run_batch_matrix_case(
                            Path("seppia"),
                            model_p,
                            ["--ctx", "32768"],
                            19995,
                            "muse_glimmer_checkpoint",
                            "C3_batch_matrix_qwen",
                            vram_gib=24.0,
                        )
                self.assertEqual(len(plan_calls), 2)
                self.assertEqual(plan_calls[0][plan_calls[0].index("--max-batch") + 1], "auto")
                self.assertEqual(plan_calls[1][plan_calls[1].index("--max-batch") + 1], "4")

            fail_calls: list[list[str]] = []

            def fake_fail_run(cmd, **_kw):
                fail_calls.append(list(cmd))
                return mock.Mock(
                    returncode=0,
                    stdout=json.dumps({"is_feasible": True, "recommended_max_slots": 2}),
                    stderr="",
                )

            with mock.patch.object(gate.subprocess, "run", side_effect=fake_fail_run):
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"C3_batch_matrix_qwen\[muse_glimmer_checkpoint\]:.*min_floor=4",
                ):
                    gate._run_batch_matrix_case(
                        Path("seppia"),
                        model_p,
                        ["--ctx", "32768"],
                        19996,
                        "muse_glimmer_checkpoint",
                        "C3_batch_matrix_qwen",
                        vram_gib=24.0,
                    )
            self.assertEqual(len(fail_calls), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
