#!/usr/bin/env python3
"""Independent HTTP records for 16-token pages and the 64K serving contract."""

import ast
import copy
import http.server
import io
import json
import tempfile
import threading
import unittest
import urllib.error
from pathlib import Path

import memory_growth as growth


LENGTHS = (128, 4095, 4096, 4097, 8191, 8192, 8193, 8209, 8209, 16383, 16384, 16385,
           32769, 65504, 65535, 65536, 128, 8193, 16385, 128)
INITIAL = {
    "kv": {"format": "int8", "max_tokens": 65536, "reserved_pages": 4096, "mapped_pages": 512,
           "bytes": 91750400, "vmm_committed_bytes": 125829120, "vmm_reserved_bytes": 734003200,
           "used_tokens": 0},
    "moe_cache": {"live_slots": 126, "max_slots": 126},
    "spill": {"min_layer_live_slots": 126},
}


class Records:
    def __init__(self, change=lambda *_: None):
        self.change = change
        self.lengths = []
        self.pending = None
        self.prompts = []

    def __call__(self, url, request, *, timeout_s):
        if request is None:
            if self.pending is None or not url.endswith("/v1/stats"):
                raise AssertionError("each success needs exactly one stats request")
            result, self.pending = self.pending, None
            return result
        if self.pending is not None or not url.endswith("/v1/completions"):
            raise AssertionError("stale stats or wrong endpoint")
        ids = request["prompt"]
        if not isinstance(ids, list) or not request["cache_prompt"] or request["temperature"] != 0:
            raise AssertionError("exact token prompts with greedy reuse required")
        n = len(ids)
        self.lengths.append(n)
        self.prompts.append(ids)
        i = len(self.lengths)
        if n == 65536:
            error = {"status": 400, "error": {"param": "prompt", "message": "context_length_exceeded"}}
            self.change(i, error, None)
            if error["status"] == 200:
                return {}
            raise urllib.error.HTTPError(url, error["status"], "rejected", {},
                                         io.BytesIO(json.dumps(error).encode()))
        count = min(32, 65536 - n)
        cached = 8192 if i in (8, 9) else 0
        sample = copy.deepcopy(INITIAL)
        pages = (n + count + 8191) // 8192 * 512
        logical = pages * 179200
        physical = min(734003200, max(125829120, (logical + 2097151) // 2097152 * 2097152))
        sample["kv"].update(mapped_pages=pages, used_tokens=n + count, bytes=logical,
                            vmm_committed_bytes=physical)
        live = 126 if pages == 512 else 124
        sample["moe_cache"]["live_slots"] = sample["spill"]["min_layer_live_slots"] = live
        sample["last_request"] = dict(prompt_tokens=n, generated_tokens=count,
                                      reused_tokens=cached, finish="length")
        reply = {
            "usage": dict(prompt_tokens=n, completion_tokens=count, total_tokens=n + count,
                          prompt_tokens_details={"cached_tokens": cached}),
            "choices": [{"text": str(n), "finish_reason": "length"}],
        }
        self.change(i, reply, sample)
        self.pending = sample
        return reply


class LiveGrowthTests(unittest.TestCase):
    def test_exact_boundaries_and_two_recoveries(self):
        calls = Records()
        result = growth.exercise("http://test", INITIAL, calls)
        self.assertEqual(tuple(calls.lengths), LENGTHS)
        self.assertIsNone(calls.pending)
        self.assertEqual(calls.prompts[6], calls.prompts[7][:8193])
        self.assertEqual(calls.prompts[7], calls.prompts[8])
        self.assertEqual(calls.prompts[0], calls.prompts[-1])
        self.assertNotEqual(calls.prompts[4], calls.prompts[5][:8191])
        self.assertEqual(result, dict(growth_peak_pages=4096, growth_min_expert_slots=124,
                                      growth_recoveries=2, growth_turns=19))

    def test_refusal_is_specific_to_the_unservable_prompt(self):
        for status in (200, 400, 500):
            def wrong(i, reply, _):
                if i == 16:
                    reply["status"] = status
                    reply["error"]["message"] = "unrelated validation failure"
            with self.subTest(status=status), self.assertRaises((ValueError, urllib.error.HTTPError)):
                growth.exercise("http://test", INITIAL, Records(wrong))

    def test_premature_limit_even_when_response_and_stats_agree(self):
        for turn in (5, 6, 7, 14):
            def shortened(i, reply, stats):
                if i == turn:
                    reply["usage"].update(completion_tokens=1, total_tokens=LENGTHS[i - 1] + 1)
                    stats["last_request"].update(generated_tokens=1, finish="ctx_limit")
            with self.subTest(turn=turn), self.assertRaisesRegex(ValueError, "premature completion"):
                growth.exercise("http://test", INITIAL, Records(shortened))

    def test_no_silent_shrink_or_missing_restoration(self):
        for turn in (17, 20):
            for failure in ("slots", "pages", "physical"):
                def damaged(i, _, stats):
                    if i != turn:
                        return
                    if failure == "slots":
                        stats["moe_cache"]["live_slots"] = stats["spill"]["min_layer_live_slots"] = 125
                    if failure == "pages":
                        stats["kv"]["mapped_pages"] = 513
                        stats["kv"]["bytes"] = 513 * 179200
                    if failure == "physical":
                        stats["kv"]["vmm_committed_bytes"] += 2097152
                with self.subTest(turn=turn, failure=failure), self.assertRaisesRegex(ValueError, "restore"):
                    growth.exercise("http://test", INITIAL, Records(damaged))
        def no_loan(i, _, stats):
            if stats is not None:
                stats["moe_cache"]["live_slots"] = stats["spill"]["min_layer_live_slots"] = 126
        with self.assertRaisesRegex(ValueError, "no expert capacity"):
            growth.exercise("http://test", INITIAL, Records(no_loan))

    def test_bad_initial_backing(self):
        for field, value in (("bytes", 0), ("bytes", 91750399), ("vmm_committed_bytes", 91750399),
                             ("vmm_reserved_bytes", 734003199)):
            initial = copy.deepcopy(INITIAL)
            initial["kv"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "initial page backing"):
                growth.exercise("http://test", initial, Records())

    def test_independent_mutations(self):
        for turn, field, wrong in (
            (2, "kv.used_tokens", 4094), (5, "kv.bytes", 91750400),
            (6, "last_request.finish", "stop"), (8, "kv.vmm_reserved_bytes", 734003201),
            (11, "kv.vmm_committed_bytes", 734003201), (14, "kv.vmm_committed_bytes", 734003199),
            (2, "kv.used_tokens", 8193), (3, "kv.max_tokens", 65535), (4, "kv.format", "fp8"),
            (6, "spill.min_layer_live_slots", 100), (7, "kv.vmm_committed_bytes", 125829120),
            (8, "last_request.reused_tokens", 0), (9, "choices", "wrong reply"),
            (11, "last_request.generated_tokens", 0), (12, "last_request.prompt_tokens", 16384),
            (13, "kv.mapped_pages", 4097), (14, "kv.reserved_pages", 4095),
            (15, "kv.mapped_pages", 4095), (18, "moe_cache.live_slots", 0),
        ):
            def mutate(i, reply, stats):
                if i != turn:
                    return
                if field == "choices":
                    reply["choices"][0]["text"] = wrong
                else:
                    section, key = field.split(".")
                    stats[section][key] = wrong
                    if key == "reused_tokens":
                        reply["usage"]["prompt_tokens_details"]["cached_tokens"] = wrong
            with self.subTest(turn=turn, field=field), self.assertRaises(ValueError):
                growth.exercise("http://test", INITIAL, Records(mutate))

    def test_server_log_rejects_perf_warn_and_allows_info_lru_evict(self):
        perf_line = "[seppia:perf] decode_graph=ON(replays=4) generated=32\n"
        info_line = "[seppia:perf:info] tier_lru_evict(x2: bounded host cache)\n"
        warn_line = "[seppia:perf:warn] pageable_h2d(x1: host pin cap)\n"
        with tempfile.TemporaryDirectory() as raw:
            log = Path(raw) / "server.log"
            prefix = perf_line * 2
            log.write_text(prefix + perf_line * 19 + info_line, encoding="utf-8")
            result = growth.exercise("http://test", INITIAL, Records(),
                                     log_path=log, log_offset=len(prefix))
            self.assertEqual(result["growth_turns"], 19)
            log.write_text(prefix + perf_line * 19 + warn_line, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "performance warning"):
                growth.exercise("http://test", INITIAL, Records(),
                                log_path=log, log_offset=len(prefix))
            log.write_text(prefix + perf_line * 18, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "incomplete growth trace"):
                growth.exercise("http://test", INITIAL, Records(),
                                log_path=log, log_offset=len(prefix))

    def test_dense_muse_glimmer_fp8_seal2_and_vocab_bounded_ids(self):
        def make_dynamic_records(initial_stats, *, page_bytes, commit_gran=2097152, track_moe=False):
            kv0 = initial_stats["kv"]
            max_toks = kv0["max_tokens"]
            init_pages = kv0["mapped_pages"]
            res_pages = kv0["reserved_pages"]
            page_toks = kv0.get("page_tokens", max_toks // res_pages)
            grow_toks = init_pages * page_toks
            vmm_res = kv0["vmm_reserved_bytes"]
            vmm_init = kv0["vmm_committed_bytes"]
            seen_prompts = []

            def _http(url, request, *, timeout_s=10.0):
                if request is None:
                    return state["pending"]
                ids = request["prompt"]
                seen_prompts.append(ids)
                n = len(ids)
                if n == max_toks:
                    err = {"error": {"param": "prompt", "message": "context_length_exceeded"}}
                    raise urllib.error.HTTPError(
                        url, 400, "rejected", {}, io.BytesIO(json.dumps(err).encode("utf-8"))
                    )
                count = min(32, max_toks - n)
                pages = min(res_pages, max(init_pages, ((n + count + grow_toks - 1) // grow_toks) * init_pages))
                logical = pages * page_bytes
                physical = min(vmm_res, max(vmm_init, ((logical + commit_gran - 1) // commit_gran) * commit_gran))
                sample = copy.deepcopy(initial_stats)
                sample["kv"].update(
                    mapped_pages=pages,
                    used_tokens=n + count,
                    bytes=logical,
                    vmm_committed_bytes=physical,
                )
                if track_moe:
                    live = initial_stats["moe_cache"]["live_slots"] if pages == init_pages else (
                        initial_stats["moe_cache"]["live_slots"] - 2
                    )
                    sample["moe_cache"]["live_slots"] = live
                    sample["spill"]["min_layer_live_slots"] = live
                cached = grow_toks if (state["prev_prefix"] is not None and ids[:grow_toks] == state["prev_prefix"]) else 0
                state["prev_prefix"] = ids[:grow_toks] if n > grow_toks else None
                sample["last_request"] = dict(
                    prompt_tokens=n,
                    generated_tokens=count,
                    reused_tokens=cached,
                    finish="length",
                )
                state["pending"] = sample
                return {
                    "usage": dict(
                        prompt_tokens=n,
                        completion_tokens=count,
                        total_tokens=n + count,
                        prompt_tokens_details={"cached_tokens": cached},
                    ),
                    "choices": [{"text": f"out_{n}", "finish_reason": "length"}],
                }

            state = {"pending": None, "prev_prefix": None}
            return _http, seen_prompts

        # 1. Dense Muse-Glimmer: kv=fp8, 32K ctx, no moe_cache, spill.active=False, drafter=none
        muse_page_bytes = 131072
        muse_init = {
            "kv": {
                "format": "fp8",
                "max_tokens": 32768,
                "page_tokens": 16,
                "reserved_pages": 2048,
                "mapped_pages": 256,
                "bytes": 256 * muse_page_bytes,
                "vmm_committed_bytes": 256 * muse_page_bytes,
                "vmm_reserved_bytes": 2048 * muse_page_bytes,
                "used_tokens": 0,
            },
            "prefill_chunk_tokens": 2048,
            "drafter": {"kind": "none"},
            "spill": {"active": False, "min_layer_live_slots": 0},
            "vocab_size": 4096,
        }
        muse_http, muse_prompts = make_dynamic_records(muse_init, page_bytes=muse_page_bytes, track_moe=False)
        muse_res = growth.exercise("http://test", muse_init, muse_http)
        self.assertEqual(muse_res["growth_peak_pages"], 2048)
        self.assertIsNone(muse_res["growth_min_expert_slots"])
        self.assertEqual(muse_res["growth_recoveries"], 2)
        self.assertGreater(muse_res["growth_turns"], 10)
        # All generated token IDs strictly bounded by vocab_size=4096
        for prompt_ids in muse_prompts:
            self.assertTrue(all(0 <= tid < 4096 for tid in prompt_ids))

        # 2. kv=seal2 with drafter=mtp, 16K ctx, elastic MoE spill
        seal_page_bytes = 65536
        seal_init = {
            "kv": {
                "format": "seal2",
                "max_tokens": 16384,
                "page_tokens": 16,
                "reserved_pages": 1024,
                "mapped_pages": 128,
                "bytes": 128 * seal_page_bytes,
                "vmm_committed_bytes": 128 * seal_page_bytes,
                "vmm_reserved_bytes": 1024 * seal_page_bytes,
                "used_tokens": 0,
            },
            "prefill_chunk_tokens": 2048,
            "drafter": {"kind": "mtp"},
            "moe_cache": {"live_slots": 64, "max_slots": 64},
            "spill": {"active": True, "min_layer_live_slots": 64},
        }
        seal_http, _ = make_dynamic_records(seal_init, page_bytes=seal_page_bytes, track_moe=True)
        seal_res = growth.exercise("http://test", seal_init, seal_http)
        self.assertEqual(seal_res["growth_peak_pages"], 1024)
        self.assertEqual(seal_res["growth_min_expert_slots"], 62)
        self.assertEqual(seal_res["growth_recoveries"], 2)

        # 3. Non-recovery probes in build_growth_cases never collide with short_tokens even when chunk_tokens == short + 1
        edge_cases = growth.build_growth_cases(
            max_tokens=4096, page_tokens=16, mapped_pages=32, chunk_tokens=129, short_tokens=128
        )
        short_indices = [idx for idx, (length, _salt) in enumerate(edge_cases) if length == 128]
        self.assertEqual(short_indices, [0, len(edge_cases) - 4, len(edge_cases) - 1])

        # 4. Forcing require_moe_loan=True on a dense model raises ValueError cleanly (no raw KeyError)
        with self.assertRaisesRegex(ValueError, "missing initial moe_cache stats"):
            growth.exercise("http://test", muse_init, muse_http, require_moe_loan=True)


class AutoMaxCtxRecords:
    def __init__(self, max_tokens: int = 4096, mutate=lambda *_: None):
        self.max_tokens = max_tokens
        self.mutate = mutate
        self.lengths: list[int] = []
        self.prompts: list[list[int]] = []
        self.events: list[str] = []
        self.stats_calls = 0
        self.mapped_pages = 32

    def __call__(self, url: str, request, *, timeout_s: float = 10.0):
        if request is None:
            if not url.endswith("/v1/stats"):
                raise AssertionError(f"unexpected GET endpoint: {url}")
            self.stats_calls += 1
            self.events.append(f"stats:{self.stats_calls}:pages={self.mapped_pages}")
            stats = {
                "kv": {
                    "max_tokens": self.max_tokens,
                    "format": "seal3",
                    "mapped_pages": self.mapped_pages,
                    "reserved_pages": max(256, self.max_tokens // 16),
                },
                "gpu": {"vram_used_bytes": 18 * 1024 * 1024 * 1024},
                "open_fds": 24,
                "perf_gates": {
                    "decode_graph": "ON(replays=32)",
                    "spec_graph": "ON(replays=12)",
                    "fallback_notes": [{"tag": "auto_embed_host", "count": 1}],
                },
            }
            self.mutate("stats", self.stats_calls, stats)
            return stats

        if not url.endswith("/v1/completions"):
            raise AssertionError(f"unexpected POST endpoint: {url}")
        ids = request["prompt"]
        if not isinstance(ids, list):
            raise AssertionError("auto_max_ctx must send raw token ID lists")
        n = len(ids)
        self.lengths.append(n)
        self.prompts.append(ids)
        self.events.append(f"comp:{n}")
        if n >= self.max_tokens:
            err = {
                "status": 400,
                "error": {"param": "prompt", "message": "context_length_exceeded"},
            }
            self.mutate("reject", n, err)
            if err["status"] == 200:
                return {
                    "usage": {"prompt_tokens": n, "completion_tokens": 1, "total_tokens": n + 1},
                    "choices": [{"text": "ok", "finish_reason": "length"}],
                }
            raise urllib.error.HTTPError(
                url,
                err["status"],
                "rejected",
                {},
                io.BytesIO(json.dumps(err).encode("utf-8")),
            )

        if n >= self.max_tokens // 2:
            self.mapped_pages = max(256, (n + 15) // 16)
        else:
            self.mapped_pages = 32

        action = {"status": 200, "error_body": ""}
        reply = {
            "usage": {
                "prompt_tokens": n,
                "completion_tokens": request["max_tokens"],
                "total_tokens": n + request["max_tokens"],
            },
            "choices": [{"text": f"tok_{n}", "finish_reason": "length"}],
        }
        self.mutate("completion", n, {"action": action, "reply": reply})
        if action["status"] != 200:
            raise urllib.error.HTTPError(
                url,
                action["status"],
                "error",
                {},
                io.BytesIO(action["error_body"].encode("utf-8")),
            )
        return reply


class AutoMaxCtxTests(unittest.TestCase):
    def test_parse_perf_log_delta_incremental_offsets_and_semicolon_warns(self):
        with tempfile.TemporaryDirectory() as raw:
            log = Path(raw) / "server.log"
            part1 = (
                "[seppia:perf] decode_graph=ON(replays=8) generated=16\n"
                "[seppia:perf:warn] auto_embed_host(x1: tight vram); ctx_reconciled_post_capture(x1)\n"
            )
            log.write_text(part1, encoding="utf-8")
            off_cnt, warns, off1 = growth.parse_perf_log_delta(log, 0)
            self.assertEqual(off_cnt, 0)
            self.assertEqual(warns, ["auto_embed_host", "ctx_reconciled_post_capture"])
            self.assertEqual(off1, len(part1))

            part2 = (
                "[seppia:perf] decode_graph=OFF(eager_fallback) generated=16\n"
                "[seppia:perf:warn] kv_grow_oom_clamped(x1: vmm alloc failed)\n"
            )
            log.write_text(part1 + part2, encoding="utf-8")
            off_cnt2, warns2, off2 = growth.parse_perf_log_delta(log, off1)
            self.assertEqual(off_cnt2, 1)
            self.assertEqual(warns2, ["kv_grow_oom_clamped"])
            self.assertEqual(off2, len(part1) + len(part2))

    def test_strictly_acyclic_imports_no_release_gate_gpu_or_soak_test(self):
        src = (Path(__file__).resolve().parent / "memory_growth.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("release_gate_gpu", imported)
        self.assertNotIn("soak_test", imported)

    def test_auto_max_ctx_green_at_near_and_max_minus_1_and_400_at_max(self):
        rec = AutoMaxCtxRecords(max_tokens=4096)
        initial = {"kv": {"max_tokens": 4096}}
        with tempfile.TemporaryDirectory() as raw:
            log = Path(raw) / "server.log"
            prefix = "[seppia:perf] decode_graph=ON(replays=1) generated=4\n"
            body = (
                "[seppia:perf] decode_graph=ON(replays=12) generated=16\n"
                "[seppia:perf:warn] auto_embed_host(x1); ctx_reconciled_post_capture(x1)\n"
            )
            log.write_text(prefix + body, encoding="utf-8")
            res = growth.exercise_auto_max_ctx(
                "http://test", initial, rec, log_path=log, log_offset=len(prefix), sleep_fn=lambda _s: None
            )
        near = min(4096 - 16, (4096 * 95) // 100)
        self.assertEqual(res["auto_max_ctx_tokens"], 4096)
        self.assertEqual(res["near_max_prompt_tokens"], near)
        self.assertEqual(res["exact_max_minus_1_tokens"], 4095)
        self.assertEqual(res["peak_mapped_pages"], 256)
        self.assertEqual(res["end_mapped_pages"], 32)
        self.assertGreater(res["peak_mapped_pages"], res["end_mapped_pages"])
        self.assertTrue(res["rejected_exact_max_tokens"])
        self.assertEqual(res["decode_graph_off_count"], 0)
        self.assertEqual(rec.lengths, [128, 256, near, 4095, 4096, 128])
        self.assertEqual(rec.prompts[0], rec.prompts[1][:128])
        self.assertEqual(
            rec.events,
            [
                "comp:128",
                "comp:256",
                "stats:1:pages=32",
                f"comp:{near}",
                "comp:4095",
                "stats:2:pages=256",
                "comp:4096",
                "comp:128",
                "stats:3:pages=32",
            ],
        )

    def test_auto_max_ctx_idle_polls_until_active_slots_zero(self):
        def delayed_idle(kind, call_idx, stats):
            if kind == "stats" and call_idx == 3:
                stats["batch"] = {"current": 1, "max": 4}
                stats["kv"]["mapped_pages"] = 256
            elif kind == "stats" and call_idx == 4:
                stats["batch"] = {"current": 0, "max": 4}
                stats["kv"]["mapped_pages"] = 32

        rec = AutoMaxCtxRecords(max_tokens=4096, mutate=delayed_idle)
        res = growth.exercise_auto_max_ctx(
            "http://test", {"kv": {"max_tokens": 4096}}, rec, sleep_fn=lambda _s: None
        )
        self.assertEqual(res["peak_mapped_pages"], 256)
        self.assertEqual(res["end_mapped_pages"], 32)
        self.assertEqual(rec.stats_calls, 4)

    def test_auto_max_ctx_red_on_http_500_or_400_at_max_minus_1(self):
        for status, msg in (
            (500, '{"error":{"message":"after growth refusal"}}'),
            (400, '{"error":{"message":"context_length_exceeded"}}'),
        ):
            def fail_exact(kind, n, obj):
                if kind == "completion" and n == 4095:
                    obj["action"]["status"] = status
                    obj["action"]["error_body"] = msg

            with self.subTest(status=status), self.assertRaisesRegex(ValueError, f"HTTP {status}"):
                growth.exercise_auto_max_ctx(
                    "http://test", {"kv": {"max_tokens": 4096}}, AutoMaxCtxRecords(4096, fail_exact)
                )

    def test_auto_max_ctx_red_on_http_500_or_200_at_exact_max(self):
        for status, body_msg in ((500, "after growth refusal"), (200, "admitted"), (400, "unrelated error")):
            def bad_reject(kind, _n, obj):
                if kind == "reject":
                    obj["status"] = status
                    obj["error"]["message"] = body_msg

            with self.subTest(status=status, msg=body_msg), self.assertRaises(ValueError):
                growth.exercise_auto_max_ctx(
                    "http://test", {"kv": {"max_tokens": 4096}}, AutoMaxCtxRecords(4096, bad_reject)
                )

    def test_auto_max_ctx_red_on_truncated_prompt_tokens(self):
        def truncate(kind, n, obj):
            if kind == "completion" and n == 4095:
                obj["reply"]["usage"]["prompt_tokens"] = 4094

        with self.assertRaisesRegex(ValueError, "prompt_tokens"):
            growth.exercise_auto_max_ctx(
                "http://test", {"kv": {"max_tokens": 4096}}, AutoMaxCtxRecords(4096, truncate)
            )

    def test_auto_max_ctx_red_on_decode_graph_off_and_forbidden_warns(self):
        def stats_graph_off(kind, call_idx, stats):
            if kind == "stats" and call_idx == 3:
                stats["perf_gates"]["decode_graph"] = "OFF(oom)"

        with self.assertRaisesRegex(ValueError, "decode_graph"):
            growth.exercise_auto_max_ctx(
                "http://test", {"kv": {"max_tokens": 4096}}, AutoMaxCtxRecords(4096, stats_graph_off)
            )

        with tempfile.TemporaryDirectory() as raw:
            log = Path(raw) / "server.log"
            log.write_text("[seppia:perf] decode_graph=OFF(fallback) generated=1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "decode_graph=OFF"):
                growth.exercise_auto_max_ctx(
                    "http://test", {"kv": {"max_tokens": 4096}}, AutoMaxCtxRecords(4096), log_path=log
                )

            log.write_text("[seppia:perf:warn] kv_grow_oom_clamped(x1: oom)\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "kv_grow_oom_clamped"):
                growth.exercise_auto_max_ctx(
                    "http://test", {"kv": {"max_tokens": 4096}}, AutoMaxCtxRecords(4096), log_path=log
                )

            log.write_text("[seppia:perf:warn] ple_mmap_fallback(x1: pin cap)\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "ple_mmap_fallback"):
                growth.exercise_auto_max_ctx(
                    "http://test", {"kv": {"max_tokens": 4096}}, AutoMaxCtxRecords(4096), log_path=log
                )

    def test_auto_max_ctx_red_on_vram_or_fd_leak(self):
        def vram_leak(kind, call_idx, stats):
            if kind == "stats" and call_idx == 3:
                stats["gpu"]["vram_used_bytes"] += 64 * 1024 * 1024

        with self.assertRaisesRegex(ValueError, "VRAM grew"):
            growth.exercise_auto_max_ctx(
                "http://test", {"kv": {"max_tokens": 4096}}, AutoMaxCtxRecords(4096, vram_leak)
            )

        def fd_leak(kind, call_idx, stats):
            if kind == "stats" and call_idx == 3:
                stats["open_fds"] += 2

        with self.assertRaisesRegex(ValueError, "FD leak"):
            growth.exercise_auto_max_ctx(
                "http://test", {"kv": {"max_tokens": 4096}}, AutoMaxCtxRecords(4096, fd_leak)
            )

    def test_standalone_cli_probe_auto_max_ctx_over_loopback_http(self):
        rec = AutoMaxCtxRecords(max_tokens=512)

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args):
                return

            def do_GET(self):
                body = json.dumps(rec(self.path, None)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                try:
                    out = rec(self.path, req)
                except urllib.error.HTTPError as err:
                    with err:
                        body = err.read()
                        code = err.code
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                body = json.dumps(out).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            rc = growth.main(["--url", f"http://127.0.0.1:{port}", "--probe-auto-max-ctx"])
            self.assertEqual(rc, 0)
            self.assertIn(511, rec.lengths)
            self.assertIn(512, rec.lengths)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_canonical_active_slots_and_custom_warn_tag_overrides(self):
        self.assertEqual(growth.stats_active_slots("not-a-dict"), -1)
        self.assertEqual(growth.stats_active_slots({"active_slots": True}), 0)
        self.assertEqual(growth.stats_active_slots({"active_slots": 3}), 3)
        self.assertEqual(growth.stats_active_slots({"batch": {"current": 2}}), 2)
        self.assertIn("kv_grow_oom_clamped", growth.FORBIDDEN_ALWAYS_WARN_TAGS)

        def inject_custom_note(kind, call_idx, stats):
            if kind == "stats" and call_idx == 3:
                stats["perf_gates"]["fallback_notes"] = [{"tag": "custom_ok_tag", "count": 1}]

        res = growth.exercise_auto_max_ctx(
            "http://test",
            {"kv": {"max_tokens": 512}},
            AutoMaxCtxRecords(512, inject_custom_note),
            sleep_fn=lambda _s: None,
            allowed_warn_tags=frozenset({"custom_ok_tag"}),
        )
        self.assertEqual(res["fitted_ctx_tokens"], 512)

        with self.assertRaisesRegex(ValueError, "auto_embed_host"):
            growth.exercise_auto_max_ctx(
                "http://test",
                {"kv": {"max_tokens": 512}},
                AutoMaxCtxRecords(512),
                sleep_fn=lambda _s: None,
                allowed_warn_tags=frozenset(),
            )

        with tempfile.TemporaryDirectory() as raw:
            log = Path(raw) / "server.log"
            log.write_text("[seppia:perf:warn] kv_grow_oom_clamped(x1)\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "kv_grow_oom_clamped"):
                growth.exercise_auto_max_ctx(
                    "http://test",
                    {"kv": {"max_tokens": 512}},
                    AutoMaxCtxRecords(512),
                    log_path=log,
                    sleep_fn=lambda _s: None,
                    allowed_warn_tags=frozenset({"auto_embed_host", "kv_grow_oom_clamped"}),
                    forbidden_warn_tags=growth.FORBIDDEN_ALWAYS_WARN_TAGS,
                )

    def test_vram_growth_accounts_only_for_exact_live_kv_vmm_expansion(self):
        kv_delta = 280 * 1024 * 1024

        def exact_kv_growth(kind, call_idx, stats):
            if kind != "stats":
                return
            stats["gpu"] = {"vram_used_bytes": 24_000_000_000 + (kv_delta if call_idx >= 2 else 0)}
            stats["kv"]["mapped_pages"] = 512 if call_idx == 1 else 2064
            stats["kv"]["vmm_committed_bytes"] = 128 * 1024 * 1024 + (kv_delta if call_idx >= 2 else 0)

        res = growth.exercise_auto_max_ctx(
            "http://test",
            {"kv": {"max_tokens": 512}},
            AutoMaxCtxRecords(512, exact_kv_growth),
            sleep_fn=lambda _s: None,
        )
        self.assertEqual(res["end_mapped_pages"], 2064)

        def extra_non_kv_leak(kind, call_idx, stats):
            exact_kv_growth(kind, call_idx, stats)
            if kind == "stats" and call_idx >= 3:
                stats["gpu"]["vram_used_bytes"] += 4096

        with self.assertRaisesRegex(ValueError, "VRAM grew across auto_max_ctx probe"):
            growth.exercise_auto_max_ctx(
                "http://test",
                {"kv": {"max_tokens": 512}},
                AutoMaxCtxRecords(512, extra_non_kv_leak),
                sleep_fn=lambda _s: None,
            )

    def test_vram_probe_prefers_process_vram_over_whole_card_desktop_noise(self):
        def desktop_fluctuation(kind, call_idx, stats):
            if kind != "stats":
                return
            stats["gpu"] = {
                "vram_used_bytes": 24_000_000_000 + (164 * 1024 * 1024 if call_idx >= 3 else 0),
                "process_vram_bytes": 23_390 * 1024 * 1024,
            }

        res = growth.exercise_auto_max_ctx(
            "http://test",
            {"kv": {"max_tokens": 512}},
            AutoMaxCtxRecords(512, desktop_fluctuation),
            sleep_fn=lambda _s: None,
        )
        self.assertEqual(res["fitted_ctx_tokens"], 512)

        def process_leak(kind, call_idx, stats):
            desktop_fluctuation(kind, call_idx, stats)
            if kind == "stats" and call_idx >= 3:
                stats["gpu"]["process_vram_bytes"] += 2 * 1024 * 1024

        with self.assertRaisesRegex(ValueError, "VRAM grew across auto_max_ctx probe"):
            growth.exercise_auto_max_ctx(
                "http://test",
                {"kv": {"max_tokens": 512}},
                AutoMaxCtxRecords(512, process_leak),
                sleep_fn=lambda _s: None,
            )


if __name__ == "__main__":
    unittest.main()
