#!/usr/bin/env python3
"""Independent HTTP records for 16-token pages and the 64K serving contract."""

import copy
import io
import json
import tempfile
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


if __name__ == "__main__":
    unittest.main()
