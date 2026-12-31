#!/usr/bin/env python3
"""Self-tests for scripts/check_serve_identity.py using an in-process mock HTTP server."""

from __future__ import annotations

import base64
import hashlib
import json
import struct
import sys
import tempfile
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_serve_identity as csi  # noqa: E402


class MockState:
    def __init__(self, mode: str = "clean") -> None:
        self.mode = mode
        self.lock = threading.Lock()
        self.serial_exec_lock = threading.Lock()
        self.in_flight = 0
        self.active_flags: list[list[bool]] = []
        self.saw_concurrent = False
        self.prompt_calls: dict[str, int] = {}
        self.post_batch_hit = False
        self.logprobs_requests = 0
        self.concurrent_logprobs_requests = 0
        self.vision_requests = 0
        self.saw_vision = False
        self.post_vision_text_hit = False
        self.vision_multi_requests = 0
        self.vision_concurrent_seen = False
        self.seen_prefixes: list[str] = []
        self.last_reuse: str = "none"


def _start_mock(mode: str = "clean") -> tuple[ThreadingHTTPServer, str, MockState]:
    state = MockState(mode)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                self._send_json(200, {"data": [{"id": "mock-qwen4"}]})
                return
            if self.path == "/v1/stats":
                if state.mode == "serial_slots1":
                    self._send_json(200, {"batch": {"current": 0, "max": 1}, "perf_gates": {"decode_graph": "ON(replays=10)", "spec_graph": "N/A", "mega_graph": "N/A", "l2_persist": "N/A", "fallback_notes": []}})
                    return
                if state.mode == "perf_warn":
                    self._send_json(200, {"batch": {"current": 0, "max": 16}, "perf_gates": {"decode_graph": "ON(replays=10)", "spec_graph": "ON(replays=4)", "mega_graph": "OFF(non_mega_head)", "l2_persist": "OFF(apply_failed)", "fallback_notes": [{"tag": "pageable_h2d", "count": 2}]}})
                    return
                self._send_json(
                    200,
                    {
                        "batch": {"current": 0, "max": 16},
                        "last_request": {"reuse": state.last_reuse},
                        "perf_gates": {
                            "decode_graph": "ON(replays=16)",
                            "spec_graph": "ON(replays=8)",
                            "mega_graph": "ON(replays=8)",
                            "l2_persist": "ON",
                            "fallback_notes": [],
                        },
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            messages = req.get("messages") or []
            raw_content = messages[0]["content"]
            image_urls: list[str] = []
            if isinstance(raw_content, list):
                text_parts: list[str] = []
                for part in raw_content:
                    if not isinstance(part, dict):
                        continue
                    if part.get("type") == "text":
                        text_parts.append(str(part.get("text") or ""))
                    elif part.get("type") == "image_url":
                        img_obj = part.get("image_url") or {}
                        image_urls.append(str(img_obj.get("url") or ""))
                prompt = "\n".join(text_parts)
                digest_input = "|".join([prompt, *image_urls])
            else:
                prompt = "\n".join(str(m.get("content") or "") for m in messages)
                digest_input = prompt
            digest = hashlib.sha1(digest_input.encode("utf-8")).hexdigest()[:12]
            is_vision = len(image_urls) > 0

            req_flag = [False]
            req_released = False
            with state.lock:
                state.in_flight += 1
                state.active_flags.append(req_flag)
                concurrent = state.in_flight > 1
                if concurrent:
                    for active in state.active_flags:
                        active[0] = True
                    state.saw_concurrent = True
                    if is_vision:
                        state.vision_concurrent_seen = True
                if is_vision:
                    state.vision_requests += 1
                    state.saw_vision = True
                    if len(image_urls) >= 2:
                        state.vision_multi_requests += 1
                elif state.saw_vision:
                    state.post_vision_text_hit = True
                call_num = state.prompt_calls.get(digest, 0) + 1
                state.prompt_calls[digest] = call_num
                after_batch = state.saw_concurrent and not concurrent
                if after_batch:
                    state.post_batch_hit = True
                if req.get("logprobs"):
                    state.logprobs_requests += 1
                    if concurrent:
                        state.concurrent_logprobs_requests += 1
            try:
                if state.mode in ("serial_slots1", "serial_slow"):
                    with state.serial_exec_lock:
                        time.sleep(0.025)
                elif state.mode in (
                    "clean",
                    "batch_drift",
                    "post_batch_crash",
                    "stutter_c16",
                    "slot_leak",
                    "bad_json",
                    "perf_warn",
                    "near_tie_ok",
                    "near_tie_large_gap",
                    "near_tie_outside_top2",
                    "near_tie_stutter",
                    "near_tie_bad_json",
                    "near_tie_nan_lp",
                    "near_tie_bool_lp",
                    "near_tie_micro_0001",
                    "repeat_micro_tie",
                    "repeat_cache_shift_tie",
                    "repeat_cache_shift_drift",
                    "post_batch_micro_tie",
                    "logprobs_unsupported",
                    "vision_repeat_drift",
                    "vision_canned_same",
                    "vision_multi_fail",
                    "vision_concurrent_fail",
                    "vision_post_text_drift",
                ) and not (state.mode in ("post_batch_crash", "post_batch_micro_tie") and after_batch):
                    time.sleep(0.05)
                    with state.lock:
                        if state.in_flight > 1 or req_flag[0]:
                            concurrent = True
                            for active in state.active_flags:
                                active[0] = True
                            state.saw_concurrent = True
                            if is_vision:
                                state.vision_concurrent_seen = True
                        after_batch = state.saw_concurrent and not concurrent
                        if after_batch:
                            state.post_batch_hit = True
                if state.mode == "vision_multi_fail" and len(image_urls) >= 2:
                    self._send_json(500, {"error": "multi-image encoder error"})
                    return
                if state.mode == "vision_concurrent_fail" and is_vision and concurrent:
                    self._send_json(500, {"error": "concurrent vision OOM"})
                    return
                if state.mode == "logprobs_unsupported" and req.get("logprobs"):
                    self._send_json(400, {"error": "'logprobs' is not supported by this model"})
                    return
                if state.mode == "long_fail" and len(prompt) > 2000:
                    self._send_json(500, {"error": "invalid_logits on long prefill"})
                    return
                if state.mode == "post_batch_crash" and after_batch:
                    self._send_json(500, {"error": "cudaErrorIllegalAddress"})
                    return

                text = f"reply:{digest}:tokens={req.get('max_tokens')}"
                logprobs_obj: dict[str, Any] | None = None

                def _tok_row(tok: str, lp: float, alts: list[tuple[str, float]]) -> dict[str, Any]:
                    return {
                        "token": tok,
                        "logprob": lp,
                        "bytes": list(tok.encode("utf-8")),
                        "top_logprobs": [
                            {"token": t, "logprob": v, "bytes": list(t.encode("utf-8"))} for t, v in alts
                        ],
                    }

                if state.mode in (
                    "near_tie_ok",
                    "near_tie_large_gap",
                    "near_tie_outside_top2",
                    "near_tie_stutter",
                    "near_tie_bad_json",
                    "near_tie_nan_lp",
                    "near_tie_bool_lp",
                ):
                    is_json_prompt = "SLOT_TAG_01" in prompt
                    gap: Any = 0.25 if state.mode == "near_tie_large_gap" else 0.08
                    alt_tok = "gamma" if state.mode == "near_tie_outside_top2" else "beta"
                    if is_json_prompt:
                        prefix_tok = '{"slot":"SLOT_TAG_01","planet":"Saturn","alt":'
                        solo_tok = "false"
                        batch_tok = "true" if alt_tok == "beta" else "null"
                        tail_tok = "}"
                        if state.mode == "near_tie_outside_top2":
                            solo_tops = [("false", -0.50), ("true", -0.55), ("null", -0.58)]
                        else:
                            solo_tops = [("false", -0.50), ("true", -0.50 - gap), ("null", -0.50 - gap - 0.20)]
                    else:
                        prefix_tok = "ok "
                        solo_tok = "alpha"
                        batch_tok = alt_tok
                        tail_tok = " tail"
                        if state.mode == "near_tie_outside_top2":
                            solo_tops = [("alpha", -0.50), ("beta", -0.55), ("gamma", -0.58)]
                        else:
                            solo_tops = [("alpha", -0.50), ("beta", -0.50 - gap), ("gamma", -0.50 - gap - 0.20)]

                    if state.mode == "near_tie_nan_lp":
                        solo_tops = [(solo_tok, -0.50), (batch_tok, float("nan"))]
                    elif state.mode == "near_tie_bool_lp":
                        solo_tops = [(solo_tok, -0.50), (batch_tok, True)]

                    if concurrent:
                        if state.mode == "near_tie_stutter":
                            text = f"{prefix_tok}{batch_tok} **493**\n\n3**\n\n3**\n\n3**\n\n"
                        elif state.mode == "near_tie_bad_json" and is_json_prompt:
                            text = f"{prefix_tok}{batch_tok}"
                        else:
                            text = f"{prefix_tok}{batch_tok}{tail_tok}"
                        chosen = batch_tok
                    else:
                        text = f"{prefix_tok}{solo_tok}{tail_tok}"
                        chosen = solo_tok
                    if req.get("logprobs"):
                        logprobs_obj = {
                            "content": [
                                _tok_row(prefix_tok, -0.01, [(prefix_tok, -0.01), ("no ", -4.0)]),
                                _tok_row(chosen, -0.50, solo_tops),
                                _tok_row(tail_tok, -0.02, [(tail_tok, -0.02), (" end", -3.0)]),
                            ]
                        }
                elif state.mode == "near_tie_micro_0001":
                    prefix_tok = "ok "
                    solo_tok = "alpha"
                    batch_tok = "beta"
                    tail_tok = " tail"
                    solo_tops = [("alpha", -0.5), ("beta", -0.5001), ("gamma", -1.2)]
                    chosen = batch_tok if concurrent else solo_tok
                    text = f"{prefix_tok}{chosen}{tail_tok}"
                    if req.get("logprobs"):
                        logprobs_obj = {
                            "content": [
                                _tok_row(prefix_tok, -0.01, [(prefix_tok, -0.01), ("no ", -4.0)]),
                                _tok_row(chosen, -0.5, solo_tops),
                                _tok_row(tail_tok, -0.02, [(tail_tok, -0.02), (" end", -3.0)]),
                            ]
                        }
                elif state.mode == "repeat_micro_tie":
                    prefix_tok = "ok "
                    chosen = "beta" if (not concurrent and call_num == 2) else "alpha"
                    text = f"{prefix_tok}{chosen} tail"
                    if req.get("logprobs"):
                        logprobs_obj = {
                            "content": [
                                _tok_row(prefix_tok, -0.01, [(prefix_tok, -0.01)]),
                                _tok_row(chosen, -0.5, [("alpha", -0.5), ("beta", -0.5001)]),
                                _tok_row(" tail", -0.02, [(" tail", -0.02)]),
                            ]
                        }
                elif state.mode in ("repeat_cache_shift_tie", "repeat_cache_shift_drift"):
                    prefix_tok = "ok "
                    if not concurrent and call_num == 2:
                        chosen = "beta"
                    elif state.mode == "repeat_cache_shift_drift" and not concurrent and call_num == 4:
                        chosen = "gamma"
                    else:
                        chosen = "alpha"
                    text = f"{prefix_tok}{chosen} tail"
                    if req.get("logprobs"):
                        logprobs_obj = {
                            "content": [
                                _tok_row(prefix_tok, -0.01, [(prefix_tok, -0.01)]),
                                _tok_row(chosen, -0.5, [("alpha", -0.5), ("beta", -0.52)]),
                                _tok_row(" tail", -0.02, [(" tail", -0.02)]),
                            ]
                        }
                elif state.mode == "post_batch_micro_tie":
                    prefix_tok = "ok "
                    chosen = "beta" if after_batch else "alpha"
                    text = f"{prefix_tok}{chosen} tail"
                    if req.get("logprobs"):
                        logprobs_obj = {
                            "content": [
                                _tok_row(prefix_tok, -0.01, [(prefix_tok, -0.01)]),
                                _tok_row(chosen, -0.5, [("alpha", -0.5), ("beta", -0.5001)]),
                                _tok_row(" tail", -0.02, [(" tail", -0.02)]),
                            ]
                        }
                elif state.mode == "vision_canned_same" and is_vision:
                    text = "This is an image."
                elif state.mode == "vision_repeat_drift" and is_vision and call_num == 2:
                    text += ":VISION_DRIFT"
                elif state.mode == "vision_post_text_drift" and (not is_vision) and state.saw_vision:
                    text += ":KV_CORRUPTED"
                elif state.mode == "repeat_drift" and call_num == 2:
                    text += ":DRIFT"
                elif state.mode == "batch_drift" and concurrent:
                    text += ":BATCH_CORRUPT"
                elif state.mode == "alt_mode":
                    text += ":ALT_DRAFTER"
                elif state.mode == "stutter_c16" and concurrent:
                    text = "**493**\n\n3**\n\n3**\n\n3**\n\n"
                elif state.mode == "slot_leak" and concurrent:
                    text = f"{text} leaked SLOT_TAG_01 from another slot"
                elif state.mode == "bad_json":
                    text = '{"slot":"SLOT_TAG_01","planet":"Saturn"}{"slot":"SLOT_TAG_01'

                choice: dict[str, Any] = {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
                if logprobs_obj is not None:
                    choice["logprobs"] = logprobs_obj
                prompt_toks = max(4, len(prompt) // 4)
                cached_toks = 0
                reuse_mode = "none"
                with state.lock:
                    best_match_chars = 0
                    for prev in state.seen_prefixes:
                        if prompt.startswith(prev) and len(prev) > best_match_chars:
                            best_match_chars = len(prev)
                    if best_match_chars > 0:
                        cached_toks = max(1, best_match_chars // 4)
                        reuse_mode = "parked" if len(state.seen_prefixes) >= 2 else "checkpoint"
                    is_single_followup = "CONV_SINGLE_S1" in prompt and len(messages) > 1
                    is_alt_followup = ("CONV_ALT_A" in prompt or "CONV_ALT_B" in prompt) and len(messages) > 1
                    if state.mode == "kv_reuse_wipe_alt" and is_alt_followup:
                        cached_toks = 0
                        reuse_mode = "none"
                    elif state.mode == "kv_reuse_wipe_single" and is_single_followup:
                        cached_toks = 0
                        reuse_mode = "none"
                    elif state.mode == "kv_reuse_none_stat" and (is_single_followup or is_alt_followup):
                        reuse_mode = "none"
                    if state.mode in ("repeat_cache_shift_tie", "repeat_cache_shift_drift") and not concurrent:
                        cached_toks = {1: 0, 2: 160, 3: 176}.get(call_num, 176)
                    state.seen_prefixes.append(prompt)
                    state.last_reuse = reuse_mode
                with state.lock:
                    if req_flag in state.active_flags:
                        state.active_flags.remove(req_flag)
                    state.in_flight -= 1
                    req_released = True
                self._send_json(
                    200,
                    {
                        "id": "cmpl-mock",
                        "choices": [choice],
                        "usage": {
                            "prompt_tokens": prompt_toks,
                            "completion_tokens": 16,
                            "prompt_tokens_details": {"cached_tokens": cached_toks},
                        },
                    },
                )
            finally:
                if not req_released:
                    with state.lock:
                        if req_flag in state.active_flags:
                            state.active_flags.remove(req_flag)
                        state.in_flight -= 1

    class _LargeBacklogHTTPServer(ThreadingHTTPServer):
        request_queue_size = 64

    srv = _LargeBacklogHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, f"http://127.0.0.1:{port}", state


def test_clean_pass_and_save_compare_ref() -> None:
    srv, url, state = _start_mock("clean")
    try:
        with tempfile.TemporaryDirectory(prefix="serve_id_ok_") as td:
            ref_path = Path(td) / "ref.json"
            out_path = Path(td) / "out.json"
            rc = csi.main(["--url", url, "--concurrency", "4", "--save-ref", str(ref_path)])
            assert rc == 0 and ref_path.is_file()
            assert state.post_batch_hit, "expected post-batch solo request after concurrent burst"
            assert state.logprobs_requests == 0, f"clean run must never send logprobs=True (got {state.logprobs_requests})"
            rc2 = csi.main(["--url", url, "--concurrency", "4", "--compare-ref", str(ref_path), "--json", str(out_path)])
            assert rc2 == 0
            data = json.loads(out_path.read_text(encoding="utf-8"))
            assert data["model"] == "mock-qwen4"
            assert all(v == "PASS" for v in data["checks"].values()), data["checks"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_repeat_determinism_failure() -> None:
    srv, url, _ = _start_mock("repeat_drift")
    try:
        rep = csi.run_identity_suite(url, concurrency=2, run_long_prompt=False)
        assert not rep["passed"] and rep["checks"]["repeat"] == "FAIL"
    finally:
        srv.shutdown()
        srv.server_close()


def test_batch_identity_failure() -> None:
    srv, url, _ = _start_mock("batch_drift")
    try:
        rep = csi.run_identity_suite(url, concurrency=4, run_long_prompt=False)
        assert not rep["passed"] and rep["checks"]["batch"] == "FAIL"
        assert any("BATCH_CORRUPT" in f for f in rep["failures"]), rep["failures"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_post_batch_solo_lifecycle_failure() -> None:
    srv, url, _ = _start_mock("post_batch_crash")
    try:
        rep = csi.run_identity_suite(url, concurrency=4, run_long_prompt=False)
        assert not rep["passed"] and rep["checks"]["post_batch_solo"] == "FAIL"
    finally:
        srv.shutdown()
        srv.server_close()


def test_long_prompt_failure_and_skip() -> None:
    srv, url, _ = _start_mock("long_fail")
    try:
        assert csi.main(["--url", url, "--concurrency", "2", "--long-prompt"]) == 1
        assert csi.main(["--url", url, "--concurrency", "2", "--no-long-prompt"]) == 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_compare_ref_drift_and_empty_ref() -> None:
    srv_ref, url_ref, _ = _start_mock("clean")
    srv_alt, url_alt, _ = _start_mock("alt_mode")
    try:
        with tempfile.TemporaryDirectory(prefix="serve_id_cmp_") as td:
            ref_path = Path(td) / "ref.json"
            empty_ref = Path(td) / "empty.json"
            empty_ref.write_text('{"solo": {}}', encoding="utf-8")
            assert csi.main(["--url", url_ref, "--concurrency", "2", "--save-ref", str(ref_path)]) == 0
            assert csi.main(["--url", url_alt, "--concurrency", "2", "--compare-ref", str(ref_path)]) == 1
            assert csi.main(["--url", url_ref, "--concurrency", "2", "--compare-ref", str(empty_ref)]) == 1
    finally:
        for s in (srv_ref, srv_alt):
            s.shutdown()
            s.server_close()


def test_multi_concurrency_and_corruption_detectors() -> None:
    assert csi.detect_stutter_corruption("**493**\n\n3**\n\n3**\n\n3**\n\n") is not None
    assert csi.detect_stutter_corruption('{"slot":1,"ok":true}') is None

    srv_ok, url_ok, _ = _start_mock("clean")
    srv_st, url_st, _ = _start_mock("stutter_c16")
    srv_lk, url_lk, _ = _start_mock("slot_leak")
    srv_js, url_js, _ = _start_mock("bad_json")
    try:
        rep_ok = csi.run_identity_suite(
            url_ok,
            concurrency_levels=[4, 16],
            run_long_prompt=True,
            prefill_lengths=[1500, 4096],
        )
        assert rep_ok["passed"], rep_ok["failures"]
        assert rep_ok["checks"]["batch_c4"] == "PASS"
        assert rep_ok["checks"]["batch_c16"] == "PASS"
        assert rep_ok["checks"]["long_prompt_4096"] == "PASS"

        rep_st = csi.run_identity_suite(url_st, concurrency_levels=[4, 16], run_long_prompt=False)
        assert not rep_st["passed"] and rep_st["checks"]["batch_c16"] == "FAIL"
        assert any("duplicate-token stutter" in f for f in rep_st["failures"]), rep_st["failures"]

        rep_lk = csi.run_identity_suite(url_lk, concurrency=4, run_long_prompt=False)
        assert not rep_lk["passed"] and any("cross-slot tag leak" in f for f in rep_lk["failures"]), rep_lk["failures"]

        rep_js = csi.run_identity_suite(url_js, concurrency=2, run_long_prompt=False)
        assert not rep_js["passed"] and any("invalid JSON" in f for f in rep_js["failures"]), rep_js["failures"]
    finally:
        for s in (srv_ok, srv_st, srv_lk, srv_js):
            s.shutdown()
            s.server_close()


def test_concurrency_serialization_and_strict_perf() -> None:
    # 1. Server locking batch_spec.max_slots=1 MUST fail C=4 even when outputs match!
    srv_s1, url_s1, _ = _start_mock("serial_slots1")
    srv_slow, url_slow, _ = _start_mock("serial_slow")
    srv_warn, url_warn, _ = _start_mock("perf_warn")
    srv_ok, url_ok, _ = _start_mock("clean")
    try:
        rep_s1 = csi.run_identity_suite(url_s1, concurrency=4, run_long_prompt=False)
        assert not rep_s1["passed"], f"serial slots=1 must FAIL C=4: {rep_s1['checks']}"
        assert rep_s1["checks"]["concurrency"] == "FAIL"
        assert any("batch.max=1" in f for f in rep_s1["failures"]), rep_s1["failures"]
        assert any("ran serially" in f for f in rep_s1["failures"]), rep_s1["failures"]

        # Even if /v1/stats reports batch.max=16, wall-time serialization MUST fail!
        rep_slow = csi.run_identity_suite(url_slow, concurrency=4, run_long_prompt=False)
        assert not rep_slow["passed"], f"serialized wall-time must FAIL C=4: {rep_slow['checks']}"
        assert any("ran serially" in f for f in rep_slow["failures"]), rep_slow["failures"]

        # --strict-perf + --expect-mega-graph + --expect-l2-persist fails on warnings/OFF gates
        rep_warn = csi.run_identity_suite(
            url_warn,
            concurrency=4,
            run_long_prompt=False,
            strict_perf=True,
            expect_mega_graph=True,
            expect_l2_persist=True,
        )
        assert not rep_warn["passed"] and rep_warn["checks"]["strict_perf"] == "FAIL"
        assert any("pageable_h2d" in f for f in rep_warn["failures"]), rep_warn["failures"]
        assert any("mega_graph=" in f for f in rep_warn["failures"]), rep_warn["failures"]
        assert any("l2_persist=" in f for f in rep_warn["failures"]), rep_warn["failures"]

        # Clean server passes --strict-perf --expect-mega-graph --expect-l2-persist
        rc_ok = csi.main([
            "--url", url_ok, "--concurrency", "4", "--no-long-prompt",
            "--strict-perf", "--expect-mega-graph", "--expect-l2-persist",
        ])
        assert rc_ok == 0

        fails_ok: list[str] = []
        assert csi._check_strict_perf(
            {
                "perf_gates": {
                    "decode_graph": "ON(replays=8)",
                    "spec_graph": "ON(replays=16)",
                    "mega_graph": "ON(replays=27,partial=constraint)",
                    "l2_persist": "ON",
                    "fallback_notes": [],
                }
            },
            expect_mega_graph=True,
            expect_l2_persist=True,
            failures=fails_ok,
        ), fails_ok
        fails_bad: list[str] = []
        assert not csi._check_strict_perf(
            {
                "perf_gates": {
                    "decode_graph": "ON(replays=8)",
                    "spec_graph": "ON(replays=16,partial=cudaErrorMemoryAllocation)",
                    "mega_graph": "ON(replays=27,partial=fallback)",
                    "fallback_notes": [],
                }
            },
            expect_mega_graph=True,
            expect_l2_persist=False,
            failures=fails_bad,
        )
        assert len(fails_bad) == 2, fails_bad
    finally:
        for s in (srv_s1, srv_slow, srv_warn, srv_ok):
            s.shutdown()
            s.server_close()


def test_batch_logprob_margin_equivalence() -> None:
    srv_ok, url_ok, st_ok = _start_mock("near_tie_ok")
    srv_gap, url_gap, _ = _start_mock("near_tie_large_gap")
    srv_out, url_out, _ = _start_mock("near_tie_outside_top2")
    srv_st, url_st, _ = _start_mock("near_tie_stutter")
    srv_js, url_js, _ = _start_mock("near_tie_bad_json")
    srv_nan, url_nan, _ = _start_mock("near_tie_nan_lp")
    srv_bool, url_bool, _ = _start_mock("near_tie_bool_lp")
    srv_nolp, url_nolp, _ = _start_mock("logprobs_unsupported")
    try:
        # 0. Default strict exact batch matching MUST reject 0.08-nat near-tie without probing logprobs
        rep_default = csi.run_identity_suite(url_ok, concurrency=4, run_long_prompt=False)
        assert not rep_default["passed"] and rep_default["checks"]["batch"] == "FAIL"
        assert st_ok.logprobs_requests == 0, "default strict exact must never probe logprobs"
        assert csi.main(["--url", url_ok, "--concurrency", "4", "--no-long-prompt"]) == 1
        assert csi.main(["--url", url_ok, "--concurrency", "4", "--no-long-prompt", "--strict-batch-exact"]) == 1
        assert csi.main(["--url", url_ok, "--concurrency", "4", "--no-long-prompt", "--allow-top2-tie"]) == 0
        st_ok.logprobs_requests = 0
        st_ok.concurrent_logprobs_requests = 0

        # 1. Explicit opt-out (--allow-top2-tie / strict_batch_exact=False): 0.08 <= 0.15 PASSES lazily
        rep_ok = csi.run_identity_suite(
            url_ok, concurrency=4, run_long_prompt=False, strict_batch_exact=False
        )
        assert rep_ok["passed"], rep_ok["failures"]
        assert rep_ok["checks"]["batch"] == "PASS"
        assert rep_ok["near_tie_flips"] == 4, rep_ok["near_tie_flips"]
        assert "near_tie_flips=4" in csi.format_summary(rep_ok)
        assert st_ok.concurrent_logprobs_requests == 0, "C=N batch wave must never request logprobs"
        assert st_ok.logprobs_requests == 4, f"expected 4 lazy solo probes, got {st_ok.logprobs_requests}"

        # 2. --strict-batch-exact MUST reject the exact same 0.08-nat near-tie without probing logprobs
        prev_lp = st_ok.logprobs_requests
        rep_strict = csi.run_identity_suite(
            url_ok, concurrency=4, run_long_prompt=False, strict_batch_exact=True
        )
        assert not rep_strict["passed"] and rep_strict["checks"]["batch"] == "FAIL"
        assert st_ok.logprobs_requests == prev_lp

        # 3. Top-2 divergence with gap 0.25 > 0.15 MUST HARD FAIL even under --allow-top2-tie
        rep_gap = csi.run_identity_suite(
            url_gap, concurrency=4, run_long_prompt=False, strict_batch_exact=False
        )
        assert not rep_gap["passed"] and rep_gap["checks"]["batch"] == "FAIL"
        assert any("logprob gap 0.2500 nats > 0.1500" in f for f in rep_gap["failures"]), rep_gap["failures"]

        # 4. Divergence outside Solo top-2 (rank 3, even with 0.08 gap) MUST HARD FAIL
        rep_out = csi.run_identity_suite(
            url_out, concurrency=4, run_long_prompt=False, strict_batch_exact=False
        )
        assert not rep_out["passed"] and rep_out["checks"]["batch"] == "FAIL"
        assert any("outside solo top-2" in f for f in rep_out["failures"]), rep_out["failures"]

        # 5. Valid near-tie flip whose continuation stutters or emits invalid JSON MUST HARD FAIL
        rep_st = csi.run_identity_suite(
            url_st, concurrency=4, run_long_prompt=False, strict_batch_exact=False
        )
        assert not rep_st["passed"] and any("duplicate-token stutter" in f for f in rep_st["failures"]), rep_st["failures"]

        rep_js = csi.run_identity_suite(
            url_js, concurrency=2, run_long_prompt=False, strict_batch_exact=False
        )
        assert not rep_js["passed"] and any("invalid JSON" in f for f in rep_js["failures"]), rep_js["failures"]

        # 6. NaN / bool logprobs MUST fail closed (never bypass gap check)
        rep_nan = csi.run_identity_suite(
            url_nan, concurrency=4, run_long_prompt=False, strict_batch_exact=False
        )
        assert not rep_nan["passed"] and rep_nan["checks"]["batch"] == "FAIL"
        rep_bool = csi.run_identity_suite(
            url_bool, concurrency=4, run_long_prompt=False, strict_batch_exact=False
        )
        assert not rep_bool["passed"] and rep_bool["checks"]["batch"] == "FAIL"

        # 7. Negative or NaN max_logprob_gap MUST be rejected
        assert csi.main(["--url", url_ok, "--concurrency", "2", "--no-long-prompt", "--max-logprob-gap", "-0.1"]) == 2
        assert csi.main(["--url", url_ok, "--concurrency", "2", "--no-long-prompt", "--max-logprob-gap", "nan"]) == 2

        # 8. Server returning HTTP 400 on logprobs still passes exact match (0 logprobs calls)
        rep_nolp = csi.run_identity_suite(url_nolp, concurrency=4, run_long_prompt=False)
        assert rep_nolp["passed"], rep_nolp["failures"]
    finally:
        for s in (srv_ok, srv_gap, srv_out, srv_st, srv_js, srv_nan, srv_bool, srv_nolp):
            s.shutdown()
            s.server_close()


def test_adversarial_logprob_margin_edge_cases() -> None:
    def _row(tok: Any, lp: Any, tops: Any, *, raw_bytes: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {"token": tok, "logprob": lp, "top_logprobs": tops}
        if raw_bytes and isinstance(tok, str):
            d["bytes"] = list(tok.encode("utf-8"))
        return d

    def _cand(tok: Any, lp: Any, *, raw_bytes: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {"token": tok, "logprob": lp}
        if raw_bytes and isinstance(tok, str):
            d["bytes"] = list(tok.encode("utf-8"))
        return d

    def _check(
        ref_text: str,
        got_text: str,
        solo_lp_obj: dict[str, Any] | None,
        *,
        max_gap: float = 0.125,
        strict: bool = False,
        ref_fr: str = "stop",
        got_fr: str = "stop",
    ) -> tuple[bool, dict[str, Any] | None, list[str]]:
        fails: list[str] = []
        ok, flip = csi._check_batch_equal(
            "batch[adv]",
            {"text": ref_text, "finish_reason": ref_fr},
            {"text": got_text, "finish_reason": got_fr},
            strict_batch_exact=strict,
            max_logprob_gap=max_gap,
            fetch_solo_logprobs=lambda: solo_lp_obj,
            failures=fails,
        )
        return ok, flip, fails

    # 1. Exact boundary (gap == max_logprob_gap PASSES vs gap == max_logprob_gap + 1e-6 FAILS)
    exact_lp = {
        "text": "ok alpha end",
        "logprobs": [
            _row("ok ", -0.01, [_cand("ok ", -0.01)]),
            _row("alpha", -0.5, [_cand("alpha", -0.5), _cand("beta", -0.625)]),
            _row(" end", -0.01, [_cand(" end", -0.01)]),
        ],
    }
    ok_eq, flip_eq, f_eq = _check("ok alpha end", "ok beta end", exact_lp, max_gap=0.125)
    assert ok_eq and flip_eq is not None and flip_eq["gap_nats"] == 0.125 and not f_eq

    over_lp = {
        "text": "ok alpha end",
        "logprobs": [
            _row("ok ", -0.01, [_cand("ok ", -0.01)]),
            _row("alpha", -0.5, [_cand("alpha", -0.5), _cand("beta", -0.625001)]),
            _row(" end", -0.01, [_cand(" end", -0.01)]),
        ],
    }
    ok_ov, _, f_ov = _check("ok alpha end", "ok beta end", over_lp, max_gap=0.125)
    assert not ok_ov and any("logprob gap" in x for x in f_ov)

    # 2. Zero logprobs & exact 0.0-nat tie with reversed top_logprobs order MUST PASS
    zero_rev_lp = {
        "text": "ok alpha",
        "logprobs": [
            _row("ok ", 0.0, [_cand("ok ", 0.0)]),
            _row("alpha", 0.0, [_cand("beta", 0.0), _cand("alpha", 0.0)]),
        ],
    }
    ok_z, flip_z, _ = _check("ok alpha", "ok beta", zero_rev_lp, max_gap=0.0)
    assert ok_z and flip_z is not None and flip_z["gap_nats"] == 0.0

    # 3. Negative logprobs (-5.0 vs -5.05 passes, -5.0 vs -5.2 fails)
    neg_ok_lp = {
        "text": "xA",
        "logprobs": [
            _row("x", -0.1, [_cand("x", -0.1)]),
            _row("A", -5.0, [_cand("A", -5.0), _cand("B", -5.05)]),
        ],
    }
    assert _check("xA", "xB", neg_ok_lp, max_gap=0.15)[0]
    neg_bad_lp = {
        "text": "xA",
        "logprobs": [
            _row("x", -0.1, [_cand("x", -0.1)]),
            _row("A", -5.0, [_cand("A", -5.0), _cand("B", -5.2)]),
        ],
    }
    assert not _check("xA", "xB", neg_bad_lp, max_gap=0.15)[0]

    # 4. Malformed / missing / None / bool / NaN / Inf / non-list top_logprobs & non-str tokens
    malformed_cases: list[tuple[str, str, dict[str, Any] | None]] = [
        ("ok alpha", "ok beta", None),
        ("ok alpha", "ok beta", {"text": "ok alpha", "logprobs": []}),
        ("ok alpha", "ok beta", {"text": "ok alpha", "logprobs": None}),
        ("ok alpha", "ok beta", {"text": "ok alpha", "logprobs": "not_a_list"}),
        ("ok alpha", "ok beta", {"text": "ok alpha", "logprobs": ["not_a_dict"]}),
        ("ok alpha", "ok beta", {"text": "ok alpha", "logprobs": [{"token": "ok ", "logprob": -0.01}, {"token": "alpha", "logprob": -0.5}]}),
        ("ok alpha", "ok beta", {"text": "ok alpha", "logprobs": [_row("ok ", -0.01, [_cand("ok ", -0.01)]), _row("alpha", -0.5, [])]}),
        ("ok alpha", "ok beta", {"text": "ok alpha", "logprobs": [_row("ok ", -0.01, [_cand("ok ", -0.01)]), _row("alpha", -0.5, None)]}),
        ("ok alpha", "ok beta", {"text": "ok alpha", "logprobs": [_row("ok ", -0.01, [_cand("ok ", -0.01)]), _row("alpha", -0.5, {"beta": -0.51})]}),
        ("ok alpha", "ok beta", {"text": "ok alpha", "logprobs": [_row("ok ", -0.01, [_cand("ok ", -0.01)]), _row("alpha", -0.5, ["bad_item"])]}),
        ("ok alpha", "ok beta", {"text": "ok alpha", "logprobs": [_row("ok ", -0.01, [_cand("ok ", -0.01)]), _row("alpha", float("nan"), [_cand("alpha", -0.5), _cand("beta", -0.51)])]}),
        ("ok alpha", "ok beta", {"text": "ok alpha", "logprobs": [_row("ok ", -0.01, [_cand("ok ", -0.01)]), _row("alpha", -0.5, [_cand("alpha", -0.5), _cand("beta", float("inf"))])]}),
        ("ok alpha", "ok beta", {"text": "ok alpha", "logprobs": [_row("ok ", -0.01, [_cand("ok ", -0.01)]), _row("alpha", -0.5, [_cand("alpha", -0.5), _cand("beta", float("-inf"))])]}),
        ("ok alpha", "ok beta", {"text": "ok alpha", "logprobs": [_row("ok ", -0.01, [_cand("ok ", -0.01)]), _row("alpha", True, [_cand("alpha", -0.5), _cand("beta", -0.51)])]}),
        ("ok alpha", "ok beta", {"text": "ok alpha", "logprobs": [_row("ok ", -0.01, [_cand("ok ", -0.01)]), _row("alpha", -0.5, [_cand("alpha", -0.5), _cand("beta", False)])]}),
        ("ok alpha", "ok None", {"text": "ok alpha", "logprobs": [_row("ok ", -0.01, [_cand("ok ", -0.01)]), _row("alpha", -0.5, [_cand("alpha", -0.5), _cand(None, -0.51, raw_bytes=False)])]}),
        ("ok alpha", "ok 123", {"text": "ok alpha", "logprobs": [_row("ok ", -0.01, [_cand("ok ", -0.01)]), _row("alpha", -0.5, [_cand("alpha", -0.5), _cand(123, -0.51, raw_bytes=False)])]}),
        ("ok alpha", "ok ", {"text": "ok alpha", "logprobs": [_row("ok ", -0.01, [_cand("ok ", -0.01)]), _row("", -0.5, [_cand("", -0.5), _cand("beta", -0.51)])]}),
        ("ok alpha", "ok beta", {"text": "DIFFERENT_SOLO", "logprobs": [_row("ok ", -0.01, [_cand("ok ", -0.01)]), _row("alpha", -0.5, [_cand("alpha", -0.5), _cand("beta", -0.51)])]}),
    ]
    for r_txt, g_txt, lp_obj in malformed_cases:
        ok_m, _, _ = _check(r_txt, g_txt, lp_obj, max_gap=0.15)
        assert not ok_m, f"malformed case must fail closed: {r_txt!r} vs {g_txt!r} ({lp_obj!r})"

    # 5. Multi-token post-tie divergence + Unicode/CJK/emoji tokens + truncation/finish_reason fail
    uni_lp = {
        "text": "前缀中文结束",
        "logprobs": [
            _row("前缀", -0.01, [_cand("前缀", -0.01), _cand("其他", -5.0)]),
            _row("中文", -0.40, [_cand("中文", -0.40), _cand("🚀日本", -0.45)]),
            _row("结束", -0.02, [_cand("结束", -0.02)]),
        ],
    }
    ok_u, flip_u, _ = _check("前缀中文结束", "前缀🚀日本后面完全不同的多词续写", uni_lp, max_gap=0.15)
    assert ok_u and flip_u is not None and flip_u["batch_token"] == "🚀日本"

    # Truncated batch output and finish_reason-only mismatch MUST fail closed
    assert not _check("前缀中文结束", "前缀", uni_lp, max_gap=0.15)[0]
    assert not _check("前缀中文结束", "前缀中文结束", uni_lp, max_gap=0.15, ref_fr="stop", got_fr="length")[0]
    assert not _check("前缀中文结束", "前缀中文结束EXTRA", uni_lp, max_gap=0.15)[0]

    # 5b. Prefix-verified solo_lp: later-token mismatch past div_idx accepted; earlier-token mismatch rejected
    later_mismatch_lp = {
        "text": "<think>ok alpha tail_dense</think>done",
        "logprobs": [
            _row("ok ", -0.01, [_cand("ok ", -0.01)]),
            _row("alpha", -0.50, [_cand("alpha", -0.50), _cand("beta", -0.50)]),
            _row(" tail_dense", -0.02, [_cand(" tail_dense", -0.02)]),
        ],
    }
    ok_lat, flip_lat, f_lat = _check(
        "<think>ok alpha tail_pruned</think>done",
        "<think>ok beta tail_batch</think>done",
        later_mismatch_lp,
        max_gap=0.05,
    )
    assert ok_lat and flip_lat is not None and flip_lat["token_index"] == 1 and flip_lat["gap_nats"] == 0.0 and not f_lat

    earlier_mismatch_lp = {
        "text": "<think>no alpha tail</think>done",
        "logprobs": [
            _row("no ", -0.01, [_cand("no ", -0.01)]),
            _row("alpha", -0.50, [_cand("alpha", -0.50), _cand("beta", -0.50)]),
            _row(" tail", -0.02, [_cand(" tail", -0.02)]),
        ],
    }
    ok_ear, flip_ear, f_ear = _check(
        "<think>ok alpha tail</think>done",
        "<think>ok beta tail</think>done",
        earlier_mismatch_lp,
        max_gap=0.05,
    )
    assert not ok_ear and flip_ear is None and f_ear

    # 6. HTTP integration: repeat, post_batch_solo, and --strict-batch-exact MUST hard-fail even on 0.0001-nat tie
    srv_rep, url_rep, st_rep = _start_mock("repeat_micro_tie")
    srv_post, url_post, st_post = _start_mock("post_batch_micro_tie")
    srv_mic, url_mic, st_mic = _start_mock("near_tie_micro_0001")
    srv_clean, url_clean, st_clean = _start_mock("clean")
    try:
        rep_r = csi.run_identity_suite(url_rep, concurrency=2, run_long_prompt=False)
        assert not rep_r["passed"] and rep_r["checks"]["repeat"] == "FAIL"
        assert st_rep.logprobs_requests == 0, "repeat drift must never probe logprobs"

        rep_p = csi.run_identity_suite(url_post, concurrency=4, run_long_prompt=False)
        assert not rep_p["passed"] and rep_p["checks"]["post_batch_solo"] == "FAIL"
        assert st_post.logprobs_requests == 0, "post_batch_solo drift must never probe logprobs"

        rep_ms = csi.run_identity_suite(url_mic, concurrency=4, run_long_prompt=False, strict_batch_exact=True)
        assert not rep_ms["passed"] and rep_ms["checks"]["batch"] == "FAIL"
        assert st_mic.logprobs_requests == 0, "--strict-batch-exact must never probe logprobs"

        st_mic.saw_concurrent = False
        rep_m = csi.run_identity_suite(
            url_mic,
            concurrency=4,
            run_long_prompt=False,
            strict_batch_exact=False,
            max_logprob_gap=0.001,
        )
        assert rep_m["passed"] and rep_m["near_tie_flips"] == 4
        assert st_mic.concurrent_logprobs_requests == 0

        rep_cl = csi.run_identity_suite(url_clean, concurrency_levels=[4, 8], run_long_prompt=False)
        assert rep_cl["passed"] and st_clean.logprobs_requests == 0
    finally:
        for s in (srv_rep, srv_post, srv_mic, srv_clean):
            s.shutdown()
            s.server_close()


def test_vision_png_and_suite() -> None:
    for label, width_px, height_px, pattern, _prompt in csi.DEFAULT_VISION_CASES:
        uri = csi.make_test_png_data_uri(width_px, height_px, pattern)
        assert uri.startswith("data:image/png;base64,"), label
        raw = base64.b64decode(uri.split(",", 1)[1])
        assert raw[:8] == b"\x89PNG\r\n\x1a\n", label
        ihdr_len = struct.unpack(">I", raw[8:12])[0]
        assert ihdr_len == 13 and raw[12:16] == b"IHDR", label
        got_w, got_h, depth, color_type = struct.unpack(">IIBB", raw[16:26])
        assert (got_w, got_h, depth, color_type) == (width_px, height_px, 8, 2), label
        idat_off = 8 + 4 + 4 + 13 + 4
        idat_len = struct.unpack(">I", raw[idat_off : idat_off + 4])[0]
        assert raw[idat_off + 4 : idat_off + 8] == b"IDAT", label
        scanlines = zlib.decompress(raw[idat_off + 8 : idat_off + 8 + idat_len])
        assert len(scanlines) == (1 + width_px * 3) * height_px, label

    srv_ok, url_ok, st_ok = _start_mock("clean")
    srv_rep, url_rep, _ = _start_mock("vision_repeat_drift")
    srv_same, url_same, _ = _start_mock("vision_canned_same")
    srv_multi, url_multi, _ = _start_mock("vision_multi_fail")
    srv_conc, url_conc, _ = _start_mock("vision_concurrent_fail")
    srv_post, url_post, _ = _start_mock("vision_post_text_drift")
    try:
        assert csi.main(["--url", url_ok, "--concurrency", "4", "--no-long-prompt", "--vision"]) == 0
        assert st_ok.vision_requests >= 12, st_ok.vision_requests
        assert st_ok.vision_multi_requests == 1, st_ok.vision_multi_requests
        assert st_ok.vision_concurrent_seen
        assert st_ok.post_vision_text_hit

        rep_ok = csi.run_identity_suite(url_ok, concurrency=4, run_long_prompt=False, run_vision=True)
        assert rep_ok["passed"], rep_ok["failures"]
        for key in (
            "vision_sizes",
            "vision_repeat",
            "vision_multi_image",
            "vision_concurrent",
            "vision_post_text",
            "vision",
        ):
            assert rep_ok["checks"][key] == "PASS", (key, rep_ok["checks"])
        assert "Vision: sizes=6/6, C=4" in csi.format_summary(rep_ok)

        rep_drift = csi.run_identity_suite(url_rep, concurrency=2, run_long_prompt=False, run_vision=True)
        assert not rep_drift["passed"] and rep_drift["checks"]["vision_repeat"] == "FAIL"
        assert rep_drift["checks"]["vision"] == "FAIL"

        rep_same = csi.run_identity_suite(url_same, concurrency=2, run_long_prompt=False, run_vision=True)
        assert not rep_same["passed"] and rep_same["checks"]["vision_sizes"] == "FAIL"

        rep_multi = csi.run_identity_suite(url_multi, concurrency=2, run_long_prompt=False, run_vision=True)
        assert not rep_multi["passed"] and rep_multi["checks"]["vision_multi_image"] == "FAIL"

        rep_conc = csi.run_identity_suite(url_conc, concurrency=2, run_long_prompt=False, run_vision=True)
        assert not rep_conc["passed"] and rep_conc["checks"]["vision_concurrent"] == "FAIL"

        rep_post = csi.run_identity_suite(url_post, concurrency=2, run_long_prompt=False, run_vision=True)
        assert not rep_post["passed"] and rep_post["checks"]["vision_post_text"] == "FAIL"
        assert rep_post["checks"]["vision"] == "FAIL"
    finally:
        for s in (srv_ok, srv_rep, srv_same, srv_multi, srv_conc, srv_post):
            s.shutdown()
            s.server_close()


def test_kv_reuse_single_and_alternating() -> None:
    srv_ok, url_ok, _ = _start_mock("clean")
    srv_alt, url_alt, _ = _start_mock("kv_reuse_wipe_alt")
    srv_sgl, url_sgl, _ = _start_mock("kv_reuse_wipe_single")
    srv_stat, url_stat, _ = _start_mock("kv_reuse_none_stat")
    try:
        assert csi.main(["--url", url_ok, "--concurrency", "1", "--no-long-prompt", "--kv-reuse", "--kv-reuse-tokens", "3072"]) == 0
        rep_ok = csi.run_identity_suite(
            url_ok, concurrency=1, run_long_prompt=False, run_kv_reuse=True, kv_reuse_tokens=3072
        )
        assert rep_ok["passed"], rep_ok["failures"]
        for key in ("kv_reuse_single", "kv_reuse_alt_a2", "kv_reuse_alt_b2", "kv_reuse"):
            assert rep_ok["checks"][key] == "PASS", (key, rep_ok["checks"])
        assert "KV Reuse (>3072 tok):" in csi.format_summary(rep_ok)

        rep_alt = csi.run_identity_suite(
            url_alt, concurrency=1, run_long_prompt=False, run_kv_reuse=True, kv_reuse_tokens=3072
        )
        assert not rep_alt["passed"]
        assert rep_alt["checks"]["kv_reuse_single"] == "PASS"
        assert rep_alt["checks"]["kv_reuse_alt_a2"] == "FAIL"
        assert rep_alt["checks"]["kv_reuse_alt_b2"] == "FAIL"
        assert rep_alt["checks"]["kv_reuse"] == "FAIL"

        rep_sgl = csi.run_identity_suite(
            url_sgl, concurrency=1, run_long_prompt=False, run_kv_reuse=True, kv_reuse_tokens=3072
        )
        assert not rep_sgl["passed"]
        assert rep_sgl["checks"]["kv_reuse_single"] == "FAIL"
        assert rep_sgl["checks"]["kv_reuse_alt_a2"] == "PASS"
        assert rep_sgl["checks"]["kv_reuse"] == "FAIL"

        rep_stat = csi.run_identity_suite(
            url_stat, concurrency=1, run_long_prompt=False, run_kv_reuse=True, kv_reuse_tokens=3072
        )
        assert not rep_stat["passed"]
        assert rep_stat["checks"]["kv_reuse"] == "FAIL"
    finally:
        for s in (srv_ok, srv_alt, srv_sgl, srv_stat):
            s.shutdown()
            s.server_close()


def test_strict_perf_spec_covers_decode_na_and_allow_fallback_note() -> None:
    def run_check(gates: dict, allowed: set[str] | None = None) -> tuple[bool, list[str]]:
        failures: list[str] = []
        kwargs = {
            "expect_mega_graph": False,
            "expect_l2_persist": False,
            "failures": failures,
        }
        if allowed is not None:
            kwargs["allowed_fallback_notes"] = allowed
        ok = csi._check_strict_perf({"perf_gates": gates}, **kwargs)
        return ok, failures

    ok, fails = run_check(
        {"decode_graph": "N/A", "spec_graph": "ON(replays=12)", "fallback_notes": []}
    )
    assert ok and not fails, (ok, fails)

    ok, fails = run_check(
        {"decode_graph": "N/A", "spec_graph": "OFF(eager)", "fallback_notes": []}
    )
    assert not ok and any("decode_graph" in f for f in fails), (ok, fails)

    ok, fails = run_check(
        {"decode_graph": "N/A", "spec_graph": "N/A", "fallback_notes": []}
    )
    assert not ok and any("decode_graph" in f for f in fails), (ok, fails)

    ok, fails = run_check(
        {"decode_graph": "OFF(eager)", "spec_graph": "ON(replays=12)", "fallback_notes": []}
    )
    assert not ok and any("decode_graph" in f for f in fails), (ok, fails)

    notes_allowed = {
        "decode_graph": "ON(replays=4)",
        "spec_graph": "ON(replays=8)",
        "fallback_notes": [{"tag": "auto_embed_host", "count": 1}],
    }
    ok, fails = run_check(notes_allowed, allowed={"auto_embed_host"})
    assert ok and not fails, (ok, fails)

    notes_unlisted = {
        "decode_graph": "ON(replays=4)",
        "spec_graph": "ON(replays=8)",
        "fallback_notes": [
            {"tag": "auto_embed_host", "count": 1},
            {"tag": "batch_graph_bypass", "count": 2},
        ],
    }
    ok, fails = run_check(notes_unlisted, allowed={"auto_embed_host"})
    assert not ok and any("batch_graph_bypass" in f for f in fails), (ok, fails)


def test_symmetric_bf16_zero_nat_tie_when_lp_matches_batch() -> None:
    def _row(tok: str, lp: float, alts: list[tuple[str, float]]) -> dict:
        return {
            "token": tok,
            "logprob": lp,
            "top_logprobs": [{"token": t, "logprob": v} for t, v in alts],
        }

    lp_payload = {
        "text": "ok alpha tail",
        "logprobs": [
            _row("ok ", -0.01, [("ok ", -0.01), ("no ", -5.0)]),
            _row("alpha", -0.50, [("alpha", -0.50), ("beta", -0.50)]),
            _row(" tail", -0.01, [(" tail", -0.01), (" end", -5.0)]),
        ],
    }

    failures: list[str] = []
    ok, info = csi._check_batch_equal(
        "slot0",
        {"text": "ok beta tail", "finish_reason": "stop"},
        {"text": "ok alpha tail", "finish_reason": "stop"},
        strict_batch_exact=False,
        max_logprob_gap=0.15,
        fetch_solo_logprobs=lambda: lp_payload,
        failures=failures,
    )
    assert ok and not failures and info is not None, (ok, failures, info)
    assert info["gap_nats"] == 0.0, info

    bad_lp = {
        "text": "ok alpha tail",
        "logprobs": [
            _row("ok ", -0.01, [("ok ", -0.01), ("no ", -5.0)]),
            _row("alpha", -0.50, [("alpha", -0.50), ("beta", -0.90)]),
            _row(" tail", -0.01, [(" tail", -0.01), (" end", -5.0)]),
        ],
    }
    failures_gap: list[str] = []
    ok_gap, _ = csi._check_batch_equal(
        "slot0",
        {"text": "ok beta tail", "finish_reason": "stop"},
        {"text": "ok alpha tail", "finish_reason": "stop"},
        strict_batch_exact=False,
        max_logprob_gap=0.15,
        fetch_solo_logprobs=lambda: bad_lp,
        failures=failures_gap,
    )
    assert not ok_gap and failures_gap, (ok_gap, failures_gap)

    failures_out: list[str] = []
    ok_out, _ = csi._check_batch_equal(
        "slot0",
        {"text": "ok gamma tail", "finish_reason": "stop"},
        {"text": "ok alpha tail", "finish_reason": "stop"},
        strict_batch_exact=False,
        max_logprob_gap=0.15,
        fetch_solo_logprobs=lambda: lp_payload,
        failures=failures_out,
    )
    assert not ok_out and failures_out, (ok_out, failures_out)

    failures_same: list[str] = []
    ok_same, _ = csi._check_batch_equal(
        "slot0",
        {"text": "ok beta foo", "finish_reason": "stop"},
        {"text": "ok beta bar", "finish_reason": "stop"},
        strict_batch_exact=False,
        max_logprob_gap=0.15,
        fetch_solo_logprobs=lambda: lp_payload,
        failures=failures_same,
    )
    assert not ok_same and failures_same, (ok_same, failures_same)


def test_tekken_think_tag_logprob_tie_alignment() -> None:
    def _row(tok: str, lp: float, alts: list[tuple[str, float]]) -> dict:
        return {
            "token": tok,
            "logprob": lp,
            "top_logprobs": [{"token": t, "logprob": v} for t, v in alts],
        }

    lp_payload = {
        "text": "<think> decide</think>42",
        "logprobs": [
            _row("[THINK]", -0.001, [("[THINK]", -0.001), (" ", -7.0)]),
            _row(" decide", -1.2131, [(" decide", -1.2131), (" think", -1.3381)]),
            _row("[/THINK]", -0.001, [("[/THINK]", -0.001), (" ", -7.0)]),
            _row("42", -0.001, [("42", -0.001), ("43", -7.0)]),
        ],
    }

    failures: list[str] = []
    ok, info = csi._check_batch_equal(
        "slot_math",
        {"text": "<think> decide</think>42", "finish_reason": "stop"},
        {"text": "<think> think</think>42", "finish_reason": "stop"},
        strict_batch_exact=False,
        max_logprob_gap=0.15,
        fetch_solo_logprobs=lambda: lp_payload,
        failures=failures,
    )
    assert ok and not failures and info is not None, (ok, failures, info)
    assert abs(info["gap_nats"] - 0.125) < 1e-4, info


def test_think_end_stripped_whitespace_logprob_alignment() -> None:
    def _row(tok: str, lp: float, alts: list[tuple[str, float]]) -> dict:
        return {
            "token": tok,
            "logprob": lp,
            "top_logprobs": [{"token": t, "logprob": v} for t, v in alts],
        }

    lp_payload = {
        "text": "<think>ok</think>{\"k\":1}",
        "logprobs": [
            _row("ok", -0.001, [("ok", -0.001), ("no", -7.0)]),
            _row("\n", -0.001, [("\n", -0.001), (" ", -7.0)]),
            _row("</think>", -0.001, [("</think>", -0.001), (" ", -7.0)]),
            _row("\n\n", -0.001, [("\n\n", -0.001), ("\n", -7.0)]),
            _row("{\"k\":", -0.001, [("{\"k\":", -0.001), ("{\"x\":", -7.0)]),
            _row("1}", -0.68, [("1}", -0.68), ("2}", -0.71)]),
        ],
    }
    failures: list[str] = []
    ok, info = csi._check_batch_equal(
        "slot_json",
        {"text": "<think>ok</think>{\"k\":1}", "finish_reason": "stop"},
        {"text": "<think>ok</think>{\"k\":2}", "finish_reason": "stop"},
        strict_batch_exact=False,
        max_logprob_gap=0.15,
        fetch_solo_logprobs=lambda: lp_payload,
        failures=failures,
    )
    assert ok and not failures and info is not None, (ok, failures, info)
    assert abs(info["gap_nats"] - 0.03) < 1e-4, info


def test_repeat_cache_shift_tie_and_drift() -> None:
    srv, url, _ = _start_mock("repeat_cache_shift_tie")
    try:
        rep_strict = csi.run_identity_suite(url, concurrency=2, run_long_prompt=False)
        assert not rep_strict["passed"] and rep_strict["checks"]["repeat"] == "FAIL", rep_strict
        rep = csi.run_identity_suite(url, concurrency=2, run_long_prompt=False, strict_batch_exact=False)
        assert rep["passed"] and rep["checks"]["repeat"] == "PASS", rep
    finally:
        srv.shutdown()
        srv.server_close()

    srv2, url2, _ = _start_mock("repeat_cache_shift_drift")
    try:
        rep2 = csi.run_identity_suite(url2, concurrency=2, run_long_prompt=False, strict_batch_exact=False)
        assert not rep2["passed"] and rep2["checks"]["repeat"] == "FAIL", rep2
    finally:
        srv2.shutdown()
        srv2.server_close()


def test_recipient_header_think_logprob_alignment() -> None:
    def _row(tok: str, lp: float, tops: list[tuple[str, float]]) -> dict[str, Any]:
        return {
            "token": tok,
            "logprob": lp,
            "top_logprobs": [{"token": t, "logprob": p} for t, p in tops],
        }

    lp_payload = {
        "text": "<think>We need to define convention:</think>",
        "logprobs": [
            _row("<|channel>", -0.001, [("<|channel>", -0.001)]),
            _row("thought", -0.001, [("thought", -0.001)]),
            _row("\n", -0.001, [("\n", -0.001)]),
            _row("We need to define ", -0.01, [("We need to define ", -0.01)]),
            _row("convention:", -0.50, [("convention:", -0.50), ("what", -0.51)]),
        ],
    }
    failures: list[str] = []
    ok, info = csi._check_batch_equal(
        "repeat[code]",
        {"text": "<think>We need to define convention:</think>", "finish_reason": "length"},
        {"text": "<think>We need to define what</think>", "finish_reason": "length"},
        strict_batch_exact=False,
        max_logprob_gap=0.15,
        fetch_solo_logprobs=lambda: lp_payload,
        failures=failures,
    )
    assert ok and not failures and info is not None, (ok, failures, info)
    assert abs(info["gap_nats"] - 0.01) < 1e-4, info

    # Muse-Glimmer style recipient_header with content="" (all tokens inside <think>...</think>),
    # including a header token ("to") that would falsely prefix-match body ("to define ...").
    mg_lp = {
        "text": "<think>to define convention: fib(0)=</think>",
        "logprobs": [
            _row("", -0.001, [("", -0.001)]),
            _row(" ", -0.001, [(" ", -0.001)]),
            _row("to", -0.001, [("to", -0.001)]),
            _row("=", -0.001, [("=", -0.001)]),
            _row("self", -0.001, [("self", -0.001)]),
            _row(" constrain", -0.001, [(" constrain", -0.001)]),
            _row("=", -0.001, [("=", -0.001)]),
            _row("none", -0.001, [("none", -0.001)]),
            _row("<|message|>", -0.001, [("<|message|>", -0.001)]),
            _row("to", -0.01, [("to", -0.01)]),
            _row(" define", -0.01, [(" define", -0.01)]),
            _row(" convention", -0.52, [(" convention", -0.52), (" what", -0.56)]),
            _row(": fib(0)=", -0.01, [(": fib(0)=", -0.01)]),
        ],
    }
    failures_mg: list[str] = []
    ok_mg, info_mg = csi._check_batch_equal(
        "repeat[code]",
        {"text": "<think>to define convention: fib(0)=</think>", "finish_reason": "length"},
        {"text": "<think>to define what is n-th?</think>", "finish_reason": "length"},
        strict_batch_exact=False,
        max_logprob_gap=0.15,
        fetch_solo_logprobs=lambda: mg_lp,
        failures=failures_mg,
    )
    assert ok_mg and not failures_mg and info_mg is not None, (ok_mg, failures_mg, info_mg)
    assert abs(info_mg["gap_nats"] - 0.04) < 1e-4, info_mg

    # Real divergence (> max_logprob_gap) under the same recipient_header must still fail with logprob gap (not text mismatch).
    mg_lp_wide = {
        "text": mg_lp["text"],
        "logprobs": [
            (
                _row(" convention", -0.52, [(" convention", -0.52), (" what", -0.95)])
                if r["token"] == " convention"
                else r
            )
            for r in mg_lp["logprobs"]
        ],
    }
    failures_wide: list[str] = []
    ok_wide, info_wide = csi._check_batch_equal(
        "repeat[code]",
        {"text": "<think>to define convention: fib(0)=</think>", "finish_reason": "length"},
        {"text": "<think>to define what is n-th?</think>", "finish_reason": "length"},
        strict_batch_exact=False,
        max_logprob_gap=0.15,
        fetch_solo_logprobs=lambda: mg_lp_wide,
        failures=failures_wide,
    )
    assert not ok_wide and info_wide is None and failures_wide, (ok_wide, info_wide, failures_wide)
    assert "logprob gap 0.4300 nats" in failures_wide[0], failures_wide


def test_solo_lp_earlier_tie_branch_verified_via_batch_logprobs() -> None:
    def _row(tok: str, lp: float, tops: list[tuple[str, float]]) -> dict[str, Any]:
        return {
            "token": tok,
            "logprob": lp,
            "top_logprobs": [{"token": t, "logprob": v} for t, v in tops],
        }

    # solo and batch agree at tok[1] (' /') while solo_lp flipped an exact 0.0-nat tie to ').'
    solo_lp = {
        "text": "GEMV). Later",
        "finish_reason": "length",
        "logprobs": [
            _row("GEMV", -0.01, [("GEMV", -0.01)]),
            _row(").", -0.90, [(").", -0.90), (" /", -0.90)]),
            _row(" Later", -0.05, [(" Later", -0.05), (" Other", -1.50)]),
        ],
    }
    ref = {"text": "GEMV / SpMV products", "finish_reason": "length"}
    got = {"text": "GEMV / SpMV multiplication", "finish_reason": "length"}

    # Pass when concurrent batch_lp matches solo_lp cleanly
    fails_ok: list[str] = []
    ok_res, info_res = csi._check_batch_equal(
        "batch[prose]",
        ref,
        got,
        strict_batch_exact=False,
        max_logprob_gap=0.15,
        fetch_solo_logprobs=lambda: solo_lp,
        failures=fails_ok,
        fetch_batch_logprobs=lambda: {"text": "GEMV). Later", "finish_reason": "length"},
    )
    assert ok_res and not fails_ok and info_res is not None, (ok_res, fails_ok, info_res)
    assert info_res.get("verified_via_batch_logprobs") is True, info_res

    # Fail closed when batch_lp diverges from solo_lp by > max_logprob_gap
    fails_bad: list[str] = []
    bad_res, _ = csi._check_batch_equal(
        "batch[prose]",
        ref,
        got,
        strict_batch_exact=False,
        max_logprob_gap=0.15,
        fetch_solo_logprobs=lambda: solo_lp,
        failures=fails_bad,
        fetch_batch_logprobs=lambda: {"text": "GEMV). Other", "finish_reason": "length"},
    )
    assert not bad_res and fails_bad and "logprob gap 1.4500 nats" in fails_bad[0], (bad_res, fails_bad)

    # Fail closed when solo_lp itself branched by > max_logprob_gap
    solo_lp_wide = {
        "text": "GEMV). Later",
        "finish_reason": "length",
        "logprobs": [
            _row("GEMV", -0.01, [("GEMV", -0.01)]),
            _row(").", -0.50, [(").", -0.50), (" /", -1.10)]),
        ],
    }
    fails_wide: list[str] = []
    wide_res, _ = csi._check_batch_equal(
        "batch[prose]",
        ref,
        got,
        strict_batch_exact=False,
        max_logprob_gap=0.15,
        fetch_solo_logprobs=lambda: solo_lp_wide,
        failures=fails_wide,
        fetch_batch_logprobs=lambda: {"text": "GEMV). Later", "finish_reason": "length"},
    )
    assert not wide_res and fails_wide, (wide_res, fails_wide)


def _start_wave5_mock(mode: str) -> tuple[ThreadingHTTPServer, str, dict[str, Any]]:
    state: dict[str, Any] = {
        "namespaces": [],
        "all_namespaces": [],
        "tool_max_tokens": [],
        "math_max_tokens": [],
        "tool_calls_seen": 0,
        "det_calls": 0,
        "logprobs_requests": 0,
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                self._send_json(200, {"data": [{"id": "mock-w5"}]})
                return
            if self.path == "/v1/stats":
                self._send_json(200, {"batch": {"current": 0, "max": 8}, "perf_gates": {"decode_graph": "ON(replays=8)", "fallback_notes": []}})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            ns = self.headers.get("X-Seppia-Cache-Namespace")
            state["all_namespaces"].append(ns)
            if ns:
                state["namespaces"].append(ns)
            if req.get("logprobs"):
                state["logprobs_requests"] += 1
            messages = req.get("messages") or []
            last_text = str(messages[-1].get("content") or "") if messages else ""

            # Tool-calling checks
            if req.get("tools"):
                state["tool_calls_seen"] += 1
                state["tool_max_tokens"].append(int(req.get("max_tokens") or 0))
                if "src/main.cpp" in last_text:
                    calls = [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "src/main.cpp"}'}}]
                elif "grep_files" in last_text:
                    calls = [{"id": "c2", "type": "function", "function": {"name": "grep_files", "arguments": '{"path": "src/", "pattern": "max_batch"}'}}]
                else:
                    old_str = "int max_batch = 4;"
                    if mode == "tools_repeat_near_tie" and state["tool_calls_seen"] >= 4:
                        old_str = "        int max_batch = 4;"
                    edit_call = {
                        "id": "c3",
                        "type": "function",
                        "function": {
                            "name": "edit_file",
                            "arguments": json.dumps(
                                {
                                    "path": "src/config.h",
                                    "old_string": old_str,
                                    "new_string": "int max_batch = 8;" if mode != "tools_drift_ref" else "int max_batch = 16;",
                                }
                            ),
                        },
                    }
                    if mode == "tools_dup_591":
                        calls = [edit_call, dict(edit_call, id="c3_dup")]
                    elif mode == "tools_bad_json":
                        calls = [{"id": "c3", "type": "function", "function": {"name": "edit_file", "arguments": "{not-json"}}]
                    else:
                        calls = [edit_call]
                choice: dict[str, Any] = {
                    "index": 0,
                    "message": {"role": "assistant", "content": None, "tool_calls": calls},
                    "finish_reason": "tool_calls",
                }
                if req.get("logprobs"):
                    choice["logprobs"] = {
                        "content": [
                            {"token": '{"path": "src/config.h", "old_string": "', "logprob": -0.01, "top_logprobs": [{"token": '{"path": "src/config.h", "old_string": "', "logprob": -0.01}]},
                            {"token": "int", "logprob": -0.69, "top_logprobs": [{"token": "int", "logprob": -0.69}, {"token": "        ", "logprob": -0.70}]},
                        ]
                    }
                self._send_json(
                    200,
                    {
                        "choices": [choice],
                        "usage": {"prompt_tokens": 64, "completion_tokens": 24},
                    },
                )
                return

            # Long-determinism train-speed check
            if "Two trains start 360 kilometers apart" in last_text:
                state["det_calls"] += 1
                idx = state["det_calls"]
                reason = "Train A travels 37.5 km in 30 min; remaining 322.5 km at 180 km/h -> 107.5 min; total 137.5 min."
                content = "They meet 137.5 minutes after Train A departs, at 171.875 km from Station X."
                if mode == "det_reason_drift" and idx == 2:
                    reason += " DRIFT"
                elif mode == "det_cached_drift" and idx == 5:
                    content += " CACHED_DRIFT"
                elif mode == "det_cold_near_tie" and idx == 2:
                    content = "They arrive 137.5 minutes after Train A departs, at 171.875 km from Station X."
                elif mode == "det_cold_large_gap" and idx == 2:
                    content = "They arrive 137.5 minutes after Train A departs, at 171.875 km from Station X."
                elif mode == "det_cached_near_tie" and idx == 5:
                    content = "They arrive 137.5 minutes after Train A departs, at 171.875 km from Station X."
                det_choice: dict[str, Any] = {
                    "index": 0,
                    "message": {"role": "assistant", "reasoning_content": reason, "content": content},
                    "finish_reason": "stop",
                }
                if req.get("logprobs"):
                    alt_lp = -1.50 if mode == "det_cold_large_gap" else -0.70
                    det_choice["logprobs"] = {
                        "content": [
                            {"token": reason, "logprob": -0.01, "top_logprobs": [{"token": reason, "logprob": -0.01}]},
                            {"token": "</think>", "logprob": -0.01, "top_logprobs": [{"token": "</think>", "logprob": -0.01}]},
                            {"token": "They", "logprob": -0.01, "top_logprobs": [{"token": "They", "logprob": -0.01}]},
                            {"token": " meet", "logprob": -0.69, "top_logprobs": [{"token": " meet", "logprob": -0.69}, {"token": " arrive", "logprob": alt_lp}]},
                            {"token": " 137.5 minutes after Train A departs, at 171.875 km from Station X.", "logprob": -0.01, "top_logprobs": [{"token": " 137.5 minutes after Train A departs, at 171.875 km from Station X.", "logprob": -0.01}]},
                        ]
                    }
                self._send_json(
                    200,
                    {
                        "choices": [det_choice],
                        "usage": {"prompt_tokens": 90, "completion_tokens": 64},
                    },
                )
                return

            # Long-ctx-math check
            if "Capital Equipment Pricing Schedule" in last_text:
                state["math_max_tokens"].append(int(req.get("max_tokens") or 0))
                if mode == "math_225k_bug":
                    content = "Microscope $45,000 + Spectrometer $90,000 + Ultracentrifuge $90,000 = $225,000."
                elif mode == "math_missing":
                    content = "The ledger lists three laboratory instruments."
                else:
                    content = "Microscope $45,000 + Spectrometer $90,000 + Ultracentrifuge $75,000 = $210,000."
                self._send_json(
                    200,
                    {
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 4050, "completion_tokens": 32},
                    },
                )
                return

            # Default echo for solo/batch checks
            self._send_json(
                200,
                {
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": f"ok:{hashlib.sha1(last_text.encode()).hexdigest()[:8]}"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 16, "completion_tokens": 8},
                },
            )

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}", state


def test_wave5f2_tools_determinism_and_long_ctx_math() -> None:
    # 1. Long-ctx-math prompt helper embeds facts mid-document and scales to ~4000 tokens
    math_prompt = csi.make_long_ctx_math_prompt(4000)
    idx_facts = math_prompt.index("Confocal Microscope")
    assert 0.30 < idx_facts / len(math_prompt) < 0.70, "facts must be embedded mid-document"
    assert len(math_prompt.split()) >= 1400, f"expected ~4000-tok doc, got {len(math_prompt.split())} words"
    assert csi.check_long_ctx_math_answer("Total is $210,000.")[0]
    assert csi.check_long_ctx_math_answer("Total is 210000 dollars.")[0]
    assert not csi.check_long_ctx_math_answer("Total is $225,000.")[0]
    assert not csi.check_long_ctx_math_answer("Total is 210,000 or maybe 225,000.")[0]
    assert not csi.check_long_ctx_math_answer("No numbers here.")[0]

    # 2. Clean pass across --tools + --long-determinism + --long-ctx-math + --save-ref/--compare-ref
    srv_ok, url_ok, st_ok = _start_wave5_mock("clean")
    srv_dup, url_dup, _ = _start_wave5_mock("tools_dup_591")
    srv_badj, url_badj, _ = _start_wave5_mock("tools_bad_json")
    srv_drift, url_drift, _ = _start_wave5_mock("tools_drift_ref")
    srv_rdrift, url_rdrift, _ = _start_wave5_mock("det_reason_drift")
    srv_cdrift, url_cdrift, _ = _start_wave5_mock("det_cached_drift")
    srv_225, url_225, _ = _start_wave5_mock("math_225k_bug")
    srv_miss, url_miss, _ = _start_wave5_mock("math_missing")
    try:
        with tempfile.TemporaryDirectory(prefix="csi_w5_") as td:
            ref_path = Path(td) / "ref.json"
            rc = csi.main([
                "--url", url_ok,
                "--concurrency", "2",
                "--no-long-prompt",
                "--no-require-concurrency",
                "--tools",
                "--long-determinism",
                "--long-ctx-math",
                "--save-ref", str(ref_path),
            ])
            assert rc == 0, "clean wave5 checks must pass"
            rep = json.loads(ref_path.read_text(encoding="utf-8"))
            assert rep["checks"]["tools"] == "PASS"
            assert rep["checks"]["tools_ag_nested"] == "PASS"
            assert rep["checks"]["long_determinism"] == "PASS"
            assert rep["checks"]["long_ctx_math"] == "PASS"
            # Verify 3 distinct cold namespaces + 2 identical cached namespaces = 5 runs
            nss = st_ok["namespaces"]
            assert len(nss) == 5, nss
            assert len(set(nss[:3])) == 3 and nss[3] == nss[4] and nss[3] not in set(nss[:3]), nss

            # --compare-ref passes on identical server and fails on drifted tool args
            rc_cmp_ok = csi.main([
                "--url", url_ok,
                "--concurrency", "2",
                "--no-long-prompt",
                "--no-require-concurrency",
                "--tools",
                "--compare-ref", str(ref_path),
            ])
            assert rc_cmp_ok == 0
            rc_cmp_bad = csi.main([
                "--url", url_drift,
                "--concurrency", "2",
                "--no-long-prompt",
                "--no-require-concurrency",
                "--tools",
                "--compare-ref", str(ref_path),
            ])
            assert rc_cmp_bad == 1

        # #591 duplicate tool call MUST fail
        rep_dup = csi.run_identity_suite(
            url_dup, concurrency=2, run_long_prompt=False, require_concurrency=False, run_tools=True
        )
        assert not rep_dup["passed"] and rep_dup["checks"]["tools_ag_nested"] == "FAIL", rep_dup
        assert any("len(tool_calls) == 1" in f for f in rep_dup["failures"]), rep_dup["failures"]

        # Invalid tool JSON MUST fail
        rep_badj = csi.run_identity_suite(
            url_badj, concurrency=2, run_long_prompt=False, require_concurrency=False, run_tools=True
        )
        assert not rep_badj["passed"] and rep_badj["checks"]["tools_ag_nested"] == "FAIL", rep_badj

        # #549 reasoning_content cold drift & cached drift MUST fail
        rep_rd = csi.run_identity_suite(
            url_rdrift, concurrency=2, run_long_prompt=False, require_concurrency=False, run_long_determinism=True
        )
        assert not rep_rd["passed"] and rep_rd["checks"]["long_determinism"] == "FAIL", rep_rd
        assert any("reasoning_content drift" in f for f in rep_rd["failures"]), rep_rd["failures"]

        rep_cd = csi.run_identity_suite(
            url_cdrift, concurrency=2, run_long_prompt=False, require_concurrency=False, run_long_determinism=True
        )
        assert not rep_cd["passed"] and rep_cd["checks"]["long_determinism"] == "FAIL", rep_cd
        assert any("cached[1]" in f for f in rep_cd["failures"]), rep_cd["failures"]

        # #572/#569 225,000 bug and missing answer MUST fail
        rep_225 = csi.run_identity_suite(
            url_225, concurrency=2, run_long_prompt=False, require_concurrency=False, run_long_ctx_math=True
        )
        assert not rep_225["passed"] and rep_225["checks"]["long_ctx_math"] == "FAIL", rep_225
        assert any("225,000" in f for f in rep_225["failures"]), rep_225["failures"]

        rep_miss = csi.run_identity_suite(
            url_miss, concurrency=2, run_long_prompt=False, require_concurrency=False, run_long_ctx_math=True
        )
        assert not rep_miss["passed"] and rep_miss["checks"]["long_ctx_math"] == "FAIL", rep_miss
    finally:
        for s in (srv_ok, srv_dup, srv_badj, srv_drift, srv_rdrift, srv_cdrift, srv_225, srv_miss):
            s.shutdown()
            s.server_close()


def test_multi_wave_namespace_isolation_and_1024_floors() -> None:
    srv, url, st = _start_wave5_mock("clean")
    try:
        rep = csi.run_identity_suite(
            url,
            concurrency_levels=[2, 3],
            max_tokens=64,
            run_long_prompt=False,
            require_concurrency=False,
            run_tools=True,
            run_long_ctx_math=True,
        )
        assert rep["passed"], rep["failures"]
        assert rep["checks"]["batch_c2"] == "PASS"
        assert rep["checks"]["batch_c3"] == "PASS"
        assert st["tool_max_tokens"] and all(m >= 1024 for m in st["tool_max_tokens"]), st["tool_max_tokens"]
        assert st["math_max_tokens"] and all(m >= 1024 for m in st["math_max_tokens"]), st["math_max_tokens"]
        # 3 solo + 1 repeat = 4 default-namespace calls, then 2 batch_c2 + 3 batch_c3 with distinct per-wave namespaces,
        # then 1 post_batch_solo on default namespace (None).
        all_ns = st["all_namespaces"]
        assert all_ns[:4] == [None, None, None, None], all_ns[:10]
        c2_ns = all_ns[4:6]
        c3_ns = all_ns[6:9]
        assert len(set(c2_ns)) == 1 and c2_ns[0] and c2_ns[0].startswith("batch-c2-"), c2_ns
        assert len(set(c3_ns)) == 1 and c3_ns[0] and c3_ns[0].startswith("batch-c3-"), c3_ns
        assert c2_ns[0] != c3_ns[0]
        assert all_ns[9] is None, all_ns[:11]
    finally:
        srv.shutdown()
        srv.server_close()


def test_strict_batch_exact_mutually_exclusive_with_allow_top2_tie() -> None:
    try:
        csi.main(["--url", "http://127.0.0.1:1", "--strict-batch-exact", "--allow-top2-tie"])
    except SystemExit as exc:
        assert exc.code == 2, f"expected argparse exit code 2, got {exc.code}"
    else:
        raise AssertionError("expected SystemExit(2) when both --strict-batch-exact and --allow-top2-tie are passed")


def test_tools_repeat_hard_fails_and_long_determinism_respects_top2_tie() -> None:
    srv_t, url_t, st_t = _start_wave5_mock("tools_repeat_near_tie")
    srv_cs, url_cs, st_cs = _start_wave5_mock("det_cold_near_tie")
    srv_c, url_c, st_c = _start_wave5_mock("det_cold_near_tie")
    srv_k, url_k, st_k = _start_wave5_mock("det_cached_near_tie")
    srv_lg, url_lg, st_lg = _start_wave5_mock("det_cold_large_gap")
    try:
        rep_t = csi.run_identity_suite(
            url_t,
            concurrency=2,
            run_long_prompt=False,
            require_concurrency=False,
            run_tools=True,
            strict_batch_exact=False,
        )
        assert not rep_t["passed"] and rep_t["checks"]["tools_ag_nested"] == "FAIL", rep_t
        assert any("tools_ag_nested[repeat]" in f for f in rep_t["failures"]), rep_t["failures"]
        assert st_t["logprobs_requests"] == 0, st_t

        rep_cs = csi.run_identity_suite(
            url_cs,
            concurrency=2,
            run_long_prompt=False,
            require_concurrency=False,
            run_long_determinism=True,
            strict_batch_exact=True,
        )
        assert not rep_cs["passed"] and rep_cs["checks"]["long_determinism"] == "FAIL", rep_cs
        assert any("long_determinism[cold[1]]" in f for f in rep_cs["failures"]), rep_cs["failures"]
        assert st_cs["logprobs_requests"] == 0, st_cs

        rep_c = csi.run_identity_suite(
            url_c,
            concurrency=2,
            run_long_prompt=False,
            require_concurrency=False,
            run_long_determinism=True,
            strict_batch_exact=False,
        )
        assert rep_c["passed"] and rep_c["checks"]["long_determinism"] == "PASS", rep_c
        assert st_c["logprobs_requests"] >= 1, st_c

        rep_k = csi.run_identity_suite(
            url_k,
            concurrency=2,
            run_long_prompt=False,
            require_concurrency=False,
            run_long_determinism=True,
            strict_batch_exact=False,
        )
        assert rep_k["passed"] and rep_k["checks"]["long_determinism"] == "PASS", rep_k
        assert st_k["logprobs_requests"] >= 1, st_k

        rep_lg = csi.run_identity_suite(
            url_lg,
            concurrency=2,
            run_long_prompt=False,
            require_concurrency=False,
            run_long_determinism=True,
            strict_batch_exact=False,
        )
        assert not rep_lg["passed"] and rep_lg["checks"]["long_determinism"] == "FAIL", rep_lg
        assert any("long_determinism[cold[1]]" in f for f in rep_lg["failures"]), rep_lg["failures"]
        assert st_lg["logprobs_requests"] >= 1, st_lg
    finally:
        for s in (srv_t, srv_cs, srv_c, srv_k, srv_lg):
            s.shutdown()
            s.server_close()


def test_generalized_think_markers_vision_cap_and_live_kv_floor() -> None:
    def _row(tok: str, lp: float, tops: list[tuple[str, float]]) -> dict[str, Any]:
        return {
            "token": tok,
            "logprob": lp,
            "top_logprobs": [{"token": t, "logprob": p} for t, p in tops],
        }

    # 1. Generalized Inkling-2 <|content_thinking|> / <|content_text|> marker alignment
    ink_lp = {
        "text": "<think>plan alpha</think>42",
        "logprobs": [
            _row("<|content_thinking|>", -0.001, [("<|content_thinking|>", -0.001)]),
            _row("plan ", -0.01, [("plan ", -0.01)]),
            _row("alpha", -0.50, [("alpha", -0.50), ("beta", -0.53)]),
            _row("<|content_text|>", -0.001, [("<|content_text|>", -0.001)]),
            _row("42", -0.40, [("42", -0.40), ("43", -0.44)]),
        ],
    }
    fails_in: list[str] = []
    ok_in, info_in = csi._check_batch_equal(
        "slot_ink_in",
        {"text": "<think>plan alpha</think>42", "finish_reason": "stop"},
        {"text": "<think>plan beta</think>42", "finish_reason": "stop"},
        strict_batch_exact=False,
        max_logprob_gap=0.15,
        fetch_solo_logprobs=lambda: ink_lp,
        failures=fails_in,
    )
    assert ok_in and not fails_in and info_in is not None, (ok_in, fails_in, info_in)
    assert abs(info_in["gap_nats"] - 0.03) < 1e-4

    fails_post: list[str] = []
    ok_post, info_post = csi._check_batch_equal(
        "slot_ink_post",
        {"text": "<think>plan alpha</think>42", "finish_reason": "stop"},
        {"text": "<think>plan alpha</think>43", "finish_reason": "stop"},
        strict_batch_exact=False,
        max_logprob_gap=0.15,
        fetch_solo_logprobs=lambda: ink_lp,
        failures=fails_post,
    )
    assert ok_post and not fails_post and info_post is not None, (ok_post, fails_post, info_post)
    assert abs(info_post["gap_nats"] - 0.04) < 1e-4

    # 2. Vision concurrent burst capped to min(4, concurrency)
    srv, url, _ = _start_mock("clean")
    try:
        rep_c1 = csi.run_identity_suite(url, concurrency=1, run_long_prompt=False, run_vision=True)
        assert rep_c1["passed"], rep_c1["failures"]
        assert rep_c1["vision"]["concurrent"]["concurrency"] == 1

        rep_c2 = csi.run_identity_suite(url, concurrency=2, run_long_prompt=False, run_vision=True)
        assert rep_c2["passed"], rep_c2["failures"]
        assert rep_c2["vision"]["concurrent"]["concurrency"] == 2
    finally:
        srv.shutdown()
        srv.server_close()

    # 3. Live /v1/stats KV floor derivation (mapped_pages * page_tokens) + fully pre-mapped KV (mapped == reserved)
    assert csi._kv_reuse_floor_from_stats(None) == (2048, None)
    assert csi._kv_reuse_floor_from_stats({"kv": {"mapped_pages": 64, "page_tokens": 16, "max_tokens": 8192}}) == (1024, 8192)
    assert csi._kv_reuse_floor_from_stats({"kv": {"mapped_pages": 128, "reserved_pages": 512, "max_tokens": 32768}}) == (8192, 32768)
    assert csi._kv_reuse_floor_from_stats({"kv": {"mapped_pages": 256, "reserved_pages": 2048, "max_tokens": 32768}}) == (4096, 32768)
    assert csi._kv_reuse_floor_from_stats({"kv": {"mapped_pages": 2048, "reserved_pages": 2048, "max_tokens": 32768}}) == (0, 32768)
    assert csi._kv_reuse_floor_from_stats({"kv": {"mapped_pages": 256, "page_tokens": 16, "max_tokens": 4096}}) == (0, 4096)

    srv_pre, url_pre, _ = _start_mock("clean")
    orig_stats = csi.fetch_server_stats
    try:
        csi.fetch_server_stats = lambda *_a, **_kw: {
            "kv": {"mapped_pages": 256, "reserved_pages": 256, "page_tokens": 16, "max_tokens": 4096},
            "last_request": {"reuse": "extend"},
        }
        checks_pre: dict[str, str] = {}
        fails_pre: list[str] = []
        res_pre = csi._run_kv_reuse_checks(
            url_pre,
            "mock-model",
            target_tokens=3072,
            max_tokens=48,
            seed=42,
            api_key="",
            timeout_s=30.0,
            checks=checks_pre,
            failures=fails_pre,
        )
        assert res_pre["passed"] and not fails_pre, (res_pre, fails_pre)
        assert res_pre["kv_floor_tokens"] == 0
        assert res_pre["target_tokens"] < 4096
    finally:
        csi.fetch_server_stats = orig_stats
        srv_pre.shutdown()
        srv_pre.server_close()


def main() -> int:
    test_clean_pass_and_save_compare_ref()
    test_repeat_determinism_failure()
    test_batch_identity_failure()
    test_post_batch_solo_lifecycle_failure()
    test_long_prompt_failure_and_skip()
    test_compare_ref_drift_and_empty_ref()
    test_multi_concurrency_and_corruption_detectors()
    test_concurrency_serialization_and_strict_perf()
    test_batch_logprob_margin_equivalence()
    test_adversarial_logprob_margin_edge_cases()
    test_vision_png_and_suite()
    test_kv_reuse_single_and_alternating()
    test_strict_perf_spec_covers_decode_na_and_allow_fallback_note()
    test_symmetric_bf16_zero_nat_tie_when_lp_matches_batch()
    test_tekken_think_tag_logprob_tie_alignment()
    test_think_end_stripped_whitespace_logprob_alignment()
    test_repeat_cache_shift_tie_and_drift()
    test_recipient_header_think_logprob_alignment()
    test_solo_lp_earlier_tie_branch_verified_via_batch_logprobs()
    test_wave5f2_tools_determinism_and_long_ctx_math()
    test_multi_wave_namespace_isolation_and_1024_floors()
    test_strict_batch_exact_mutually_exclusive_with_allow_top2_tie()
    test_tools_repeat_hard_fails_and_long_determinism_respects_top2_tie()
    test_generalized_think_markers_vision_cap_and_live_kv_floor()
    print("PASS test_check_serve_identity (24/24)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
