#!/usr/bin/env python3
"""Self-tests for scripts/check_serve_identity.py using an in-process mock HTTP server."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import threading
import time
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
        self.saw_concurrent = False
        self.prompt_calls: dict[str, int] = {}
        self.post_batch_hit = False
        self.logprobs_requests = 0
        self.concurrent_logprobs_requests = 0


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
                self._send_json(200, {"batch": {"current": 0, "max": 16}, "perf_gates": {"decode_graph": "ON(replays=16)", "spec_graph": "ON(replays=8)", "mega_graph": "ON(replays=8)", "l2_persist": "ON", "fallback_notes": []}})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            prompt = str(req["messages"][0]["content"])
            digest = hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:12]

            with state.lock:
                state.in_flight += 1
                concurrent = state.in_flight > 1
                if concurrent:
                    state.saw_concurrent = True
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
                    "logprobs_unsupported",
                ) and not after_batch:
                    time.sleep(0.015)
                    with state.lock:
                        if state.in_flight > 1:
                            concurrent = True
                            state.saw_concurrent = True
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
                self._send_json(
                    200,
                    {
                        "id": "cmpl-mock",
                        "choices": [choice],
                        "usage": {"prompt_tokens": max(4, len(prompt) // 4), "completion_tokens": 16},
                    },
                )
            finally:
                with state.lock:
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
        # 1. Top-2 near-tie with gap 0.08 <= 0.15 PASSES lazily (0 concurrent logprobs requests)
        rep_ok = csi.run_identity_suite(url_ok, concurrency=4, run_long_prompt=False)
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
        assert csi.main(["--url", url_ok, "--concurrency", "4", "--no-long-prompt", "--strict-batch-exact"]) == 1

        # 3. Top-2 divergence with gap 0.25 > 0.15 MUST HARD FAIL
        rep_gap = csi.run_identity_suite(url_gap, concurrency=4, run_long_prompt=False)
        assert not rep_gap["passed"] and rep_gap["checks"]["batch"] == "FAIL"
        assert any("logprob gap 0.2500 nats > 0.1500" in f for f in rep_gap["failures"]), rep_gap["failures"]

        # 4. Divergence outside Solo top-2 (rank 3, even with 0.08 gap) MUST HARD FAIL
        rep_out = csi.run_identity_suite(url_out, concurrency=4, run_long_prompt=False)
        assert not rep_out["passed"] and rep_out["checks"]["batch"] == "FAIL"
        assert any("outside solo top-2" in f for f in rep_out["failures"]), rep_out["failures"]

        # 5. Valid near-tie flip whose continuation stutters or emits invalid JSON MUST HARD FAIL
        rep_st = csi.run_identity_suite(url_st, concurrency=4, run_long_prompt=False)
        assert not rep_st["passed"] and any("duplicate-token stutter" in f for f in rep_st["failures"]), rep_st["failures"]

        rep_js = csi.run_identity_suite(url_js, concurrency=2, run_long_prompt=False)
        assert not rep_js["passed"] and any("invalid JSON" in f for f in rep_js["failures"]), rep_js["failures"]

        # 6. NaN / bool logprobs MUST fail closed (never bypass gap check)
        rep_nan = csi.run_identity_suite(url_nan, concurrency=4, run_long_prompt=False)
        assert not rep_nan["passed"] and rep_nan["checks"]["batch"] == "FAIL"
        rep_bool = csi.run_identity_suite(url_bool, concurrency=4, run_long_prompt=False)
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
    print("PASS test_check_serve_identity (9/9)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
