#!/usr/bin/env python3
"""Unit tests for scripts/soak_test.py (pure stdlib, mock HTTP/sampler, zero GPU, zero sleep)."""

from __future__ import annotations

import ast
import contextlib
import http.server
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import release_gate_gpu as gate  # noqa: E402
import profile_mem  # noqa: E402
import soak_test  # noqa: E402

REQUIRED_RECEIPT_KEYS = (
    "duration_s",
    "cycles",
    "requests_total",
    "aborts_total",
    "kv_grow_active",
    "vmm_grow_shrink_cycles",
    "tiering_enabled",
    "tier_park_restore_cycles",
    "admin_control_cycles",
    "vision_requests_total",
    "disk_tmp_files_remaining",
    "vram_start_mib",
    "vram_end_mib",
    "vram_delta_mib",
    "rss_start_mib",
    "rss_end_mib",
    "rss_slope_mib_per_hr",
    "rss_slope_kib_per_cycle",
    "fd_start",
    "fd_end",
    "fd_delta",
    "solo_accuracy_mismatches",
    "batch_identity_mismatches",
    "strict_batch_exact",
    "require_concurrency",
    "validate_max_kl",
    "tok_s_start",
    "tok_s_end",
    "throughput_retention_ratio",
    "decode_graph_off_count",
    "forbidden_warns",
    "failures",
    "passed",
)


class _FakeClock:
    def __init__(self, step_s: float = 10.0) -> None:
        self.t = 1000.0
        self.step_s = step_s

    def __call__(self) -> float:
        val = self.t
        self.t += self.step_s
        return val


class _FakeSoakServer:
    """In-process loopback HTTP mock implementing /v1/models, /v1/stats, /v1/completions, /v1/chat/completions."""

    def __init__(
        self,
        *,
        max_ctx: int = 512,
        wedged_slots_after_abort: int = 0,
        drift_solo_on_call: int | None = None,
        drift_batch_on_call: int | None = None,
        enable_kv_grow: bool = False,
        disable_vmm_shrink: bool = False,
        enable_tiering: bool = False,
        disable_tier_park: bool = False,
        disable_tier_restore: bool = False,
        restore_via_metrics_only: bool = False,
        enable_admin_listener: bool = False,
        admin_api_key: str = "",
        sleep_unsupported: bool = False,
        vram_used_bytes: int | None = None,
        log_path: Path | None = None,
    ) -> None:
        self.max_ctx = max_ctx
        self.log_path = log_path
        self.wedged_slots_after_abort = wedged_slots_after_abort
        self.drift_solo_on_call = drift_solo_on_call
        self.drift_batch_on_call = drift_batch_on_call
        self.enable_kv_grow = enable_kv_grow
        self.disable_vmm_shrink = disable_vmm_shrink
        self.enable_tiering = enable_tiering
        self.disable_tier_park = disable_tier_park
        self.disable_tier_restore = disable_tier_restore
        self.restore_via_metrics_only = restore_via_metrics_only
        self.enable_admin_listener = enable_admin_listener
        self.admin_api_key = admin_api_key
        self.sleep_unsupported = sleep_unsupported
        self.vram_used_bytes = vram_used_bytes
        self._lock = threading.Lock()
        self.chat_calls = 0
        self.stream_aborts = 0
        self.active_slots = 0
        self.in_flight_chat = 0
        self.mapped_pages = 8
        self.reserved_pages = max(32, max_ctx // 16)
        self.l1_prompts: set[str] = set()
        self.parked_prompts: set[str] = set()
        self.l2_hit_tokens = 0
        self.last_reuse = "none"
        self.last_reused_tokens = 0
        self.admin_calls: list[tuple[str, dict[str, Any], str]] = []
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._admin_server: http.server.ThreadingHTTPServer | None = None
        self._admin_thread: threading.Thread | None = None
        self.url = ""
        self.admin_url = ""

    def __enter__(self) -> _FakeSoakServer:
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: Any) -> None:
                return

            def _send_json(self, code: int, obj: dict[str, Any]) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_text(self, code: int, txt: str) -> None:
                body = txt.encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    self._send_json(200, {"data": [{"id": "mock-qwen4"}]})
                    return
                if self.path == "/metrics":
                    with parent._lock:
                        l2_hits = parent.l2_hit_tokens
                    self._send_text(
                        200,
                        f'seppia_prefix_cache_hits_tokens_total{{model="mock-qwen4",tier="l1_vram"}} 0\n'
                        f'seppia_prefix_cache_hits_tokens_total{{model="mock-qwen4",tier="l2_ram"}} {l2_hits}\n'
                        f'seppia_prefix_cache_hits_tokens_total{{model="mock-qwen4",tier="l3_disk"}} 0\n',
                    )
                    return
                if self.path == "/v1/stats":
                    with parent._lock:
                        active = parent.active_slots
                        mapped = parent.mapped_pages
                        reserved = parent.reserved_pages
                        parked_n = len(parent.parked_prompts)
                        last_reuse = parent.last_reuse
                        last_reused = parent.last_reused_tokens
                    kv_obj: dict[str, Any] = {"format": "seal3", "max_tokens": parent.max_ctx}
                    if parent.enable_kv_grow:
                        kv_obj.update(
                            mapped_pages=mapped,
                            reserved_pages=reserved,
                            vmm_reserved_bytes=reserved * 65536,
                        )
                    payload: dict[str, Any] = {
                        "kv": kv_obj,
                        "batch": {"current": active, "max": 4},
                        "active_slots": active,
                        "last_request": {"reuse": last_reuse, "reused_tokens": last_reused},
                        "perf_gates": {
                            "decode_graph": "ON(replays=32)",
                            "spec_graph": "ON(replays=16)",
                            "fallback_notes": [],
                        },
                    }
                    if parent.vram_used_bytes is not None:
                        payload["gpu"] = {"vram_used_bytes": parent.vram_used_bytes}
                    if parent.enable_tiering:
                        payload["parking"] = {
                            "host": {
                                "slots_used": parked_n,
                                "used_bytes": parked_n * 4 * 1024 * 1024,
                                "budget_bytes": 256 * 1024 * 1024,
                            },
                            "disk": None,
                        }
                    self._send_json(200, payload)
                    return
                self._send_json(404, {"error": {"message": "not found"}})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/v1/completions":
                    ids = req["prompt"]
                    n = len(ids)
                    if n >= parent.max_ctx:
                        self._send_json(
                            400,
                            {"error": {"param": "prompt", "message": "context_length_exceeded"}},
                        )
                        return
                    with parent._lock:
                        if parent.enable_kv_grow:
                            if n >= parent.max_ctx // 2:
                                parent.mapped_pages = parent.reserved_pages
                            elif not parent.disable_vmm_shrink:
                                parent.mapped_pages = 8
                        if parent.enable_tiering and not parent.disable_tier_park and n >= parent.max_ctx // 2:
                            if parent.l1_prompts:
                                parent.parked_prompts.update(parent.l1_prompts)
                                parent.l1_prompts.clear()
                    gen = int(req.get("max_tokens", 1))
                    self._send_json(
                        200,
                        {
                            "usage": {
                                "prompt_tokens": n,
                                "completion_tokens": gen,
                                "total_tokens": n + gen,
                            },
                            "choices": [{"text": f"tok_{n}", "finish_reason": "length"}],
                        },
                    )
                    return

                if self.path == "/v1/chat/completions":
                    if req.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Transfer-Encoding", "chunked")
                        self.end_headers()
                        try:
                            for idx in range(6):
                                chunk = (
                                    f"data: {json.dumps({'choices': [{'delta': {'content': f't{idx} '}}]})}\n\n"
                                ).encode("utf-8")
                                self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                                self.wfile.flush()
                        except OSError:
                            pass
                        with parent._lock:
                            parent.stream_aborts += 1
                            if parent.wedged_slots_after_abort > 0:
                                parent.active_slots = parent.wedged_slots_after_abort
                        return

                    raw_content = (req.get("messages") or [{}])[0].get("content") or ""
                    if isinstance(raw_content, list):
                        msg_txt = " ".join(
                            str(item.get("text") or "img") for item in raw_content if isinstance(item, dict)
                        )
                    else:
                        msg_txt = str(raw_content)
                    with parent._lock:
                        parent.chat_calls += 1
                        call_no = parent.chat_calls
                        parent.in_flight_chat += 1
                        concurrent_now = parent.in_flight_chat
                        if parent.enable_tiering:
                            if msg_txt in parent.parked_prompts and not parent.disable_tier_restore:
                                parent.l2_hit_tokens += 128
                                if parent.restore_via_metrics_only:
                                    parent.last_reuse = "none"
                                    parent.last_reused_tokens = 0
                                else:
                                    parent.last_reuse = "parked"
                                    parent.last_reused_tokens = 128
                            else:
                                parent.last_reuse = "none"
                                parent.last_reused_tokens = 0
                                parent.l1_prompts.add(msg_txt)
                    try:
                        reply = f"deterministic answer for {msg_txt[:24]}"
                        if "SLOT_TAG_01" in msg_txt:
                            reply = '{"slot":"SLOT_TAG_01","planet":"Saturn","moons":146,"rings":true}'
                        if parent.drift_solo_on_call is not None and call_no == parent.drift_solo_on_call:
                            reply = "CORRUPTED SOLO OUTPUT DRIFT"
                        if parent.drift_batch_on_call is not None and call_no >= parent.drift_batch_on_call and concurrent_now >= 2:
                            reply = "CORRUPTED BATCH OUTPUT DRIFT"
                        comp_toks = 16
                        if parent.log_path is not None:
                            with parent._lock, parent.log_path.open("a", encoding="utf-8") as lf:
                                lf.write("[seppia:perf] decode_graph=ON(replays=12) generated=16\n")
                        self._send_json(
                            200,
                            {
                                "usage": {
                                    "prompt_tokens": 24,
                                    "completion_tokens": comp_toks,
                                    "total_tokens": 24 + comp_toks,
                                },
                                "choices": [{"message": {"content": reply}, "finish_reason": "stop"}],
                            },
                        )
                    finally:
                        with parent._lock:
                            parent.in_flight_chat -= 1
                    return
                self._send_json(404, {"error": {"message": "not found"}})

        class AdminHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: Any) -> None:
                return

            def _send_json(self, code: int, obj: dict[str, Any]) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/metrics":
                    with parent._lock:
                        l2_hits = parent.l2_hit_tokens
                    body = (
                        f'seppia_prefix_cache_hits_tokens_total{{model="mock-qwen4",tier="l2_ram"}} {l2_hits}\n'
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self._send_json(404, {"error": {"message": "not found"}})

            def do_POST(self) -> None:
                got_key = self.headers.get("X-API-Key", "")
                if parent.admin_api_key and got_key != parent.admin_api_key:
                    self._send_json(401, {"error": {"message": "unauthorized"}})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                req = json.loads(raw) if raw.strip() else {}
                with parent._lock:
                    parent.admin_calls.append((self.path, req, got_key))
                    if self.path == "/admin/cache/park":
                        parked = 0
                        if not parent.disable_tier_park:
                            parked = max(1, len(parent.l1_prompts))
                            parent.parked_prompts.update(parent.l1_prompts)
                        self._send_json(200, {"status": "ok", "model": req.get("model", "all"), "parked": parked})
                        return
                    if self.path == "/admin/cache/flush":
                        tier = str(req.get("tier", "all"))
                        if tier in ("l1", "all"):
                            parent.l1_prompts.clear()
                        if tier == "all":
                            parent.parked_prompts.clear()
                        self._send_json(200, {"status": "ok", "model": req.get("model", "all"), "tier": tier})
                        return
                    if self.path == "/admin/models/sleep":
                        if parent.sleep_unsupported:
                            self._send_json(400, {"error": {"message": "model runtime does not support RAM parking"}})
                            return
                        self._send_json(200, {"status": "ok", "model": req.get("model", "mock-qwen4"), "state": "sleeping"})
                        return
                    if self.path == "/admin/models/wake":
                        self._send_json(200, {"status": "ok", "model": req.get("model", "mock-qwen4"), "state": "ready"})
                        return
                self._send_json(404, {"error": {"message": "unknown admin route"}})

        class QuietThreadingHTTPServer(http.server.ThreadingHTTPServer):
            def handle_error(self, request: Any, client_address: Any) -> None:
                return

        self._server = QuietThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        if self.enable_admin_listener:
            self._admin_server = QuietThreadingHTTPServer(("127.0.0.1", 0), AdminHandler)
            aport = self._admin_server.server_address[1]
            self.admin_url = f"http://127.0.0.1:{aport}"
            self._admin_thread = threading.Thread(target=self._admin_server.serve_forever, daemon=True)
            self._admin_thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._admin_server is not None:
            self._admin_server.shutdown()
            self._admin_server.server_close()


class _SequenceSampler:
    def __init__(self, samples: list[soak_test.ProcessSample]) -> None:
        self._samples = list(samples)
        self._idx = 0

    def sample(self, _pid: int) -> soak_test.ProcessSample:
        item = self._samples[min(self._idx, len(self._samples) - 1)]
        self._idx += 1
        return item


class SoakTestSuite(unittest.TestCase):
    def setUp(self) -> None:
        self._tok_s_patcher = mock.patch.object(soak_test, "_extract_cycle_tok_s", return_value=100.0)
        self._tok_s_patcher.start()
        self.addCleanup(self._tok_s_patcher.stop)

    def test_extract_cycle_tok_s_batch_and_solo_calculation(self) -> None:
        self._tok_s_patcher.stop()
        self.assertAlmostEqual(
            soak_test._extract_cycle_tok_s({"batch_agg_tok_s": 142.5, "solo": {"p0": {"completion_tokens": 10, "elapsed_s": 1.0}}}),
            142.5,
            places=6,
        )
        self.assertAlmostEqual(
            soak_test._extract_cycle_tok_s({"batch_agg_tok_s": 80}),
            80.0,
            places=6,
        )
        solo_rep = {
            "solo": {
                "p0": {"completion_tokens": 30, "elapsed_s": 0.5},
                "p1": {"completion_tokens": 90, "elapsed_s": 1.5},
            }
        }
        self.assertAlmostEqual(soak_test._extract_cycle_tok_s(solo_rep), 60.0, places=6)
        for bad_batch in (None, False, True, 0.0, -10.0, float("nan"), float("inf"), "100"):
            with self.subTest(bad_batch=bad_batch):
                self.assertAlmostEqual(
                    soak_test._extract_cycle_tok_s({"batch_agg_tok_s": bad_batch, **solo_rep}),
                    60.0,
                    places=6,
                )
        self.assertEqual(soak_test._extract_cycle_tok_s({}), 0.0)
        self.assertEqual(
            soak_test._extract_cycle_tok_s({"solo": {"p0": {"completion_tokens": 16, "elapsed_s": 0.0}}}),
            0.0,
        )
        self.assertEqual(
            soak_test._extract_cycle_tok_s({"solo": {"p0": {"completion_tokens": 0, "elapsed_s": 1.0}}}),
            0.0,
        )

    def test_strictly_acyclic_imports_no_release_gate_gpu(self) -> None:
        src = (SCRIPTS_DIR / "soak_test.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("release_gate_gpu", imported)
        self.assertIn("profile_mem", imported)
        self.assertIn("check_serve_identity", imported)
        self.assertIn("memory_growth", imported)

    def test_ols_slope_exact_math_and_degenerate_guards(self) -> None:
        self.assertIsNone(soak_test.ols_slope([0.0], [100.0]))
        self.assertIsNone(soak_test.ols_slope([1.0, 1.0, 1.0], [100.0, 101.0, 102.0]))
        slope = soak_test.ols_slope([0.0, 1.0, 2.0, 3.0], [100.0, 102.5, 105.0, 107.5])
        assert slope is not None
        self.assertAlmostEqual(slope, 2.5, places=6)

    def test_clean_multi_cycle_soak_green_and_exact_schema(self) -> None:
        with tempfile.TemporaryDirectory(prefix="seppia_soak_ok_") as td:
            log = Path(td) / "server.log"
            log.write_text("", encoding="utf-8")
            with _FakeSoakServer(log_path=log) as srv:
                samples = [
                    soak_test.ProcessSample(vram_mib=18432.0, rss_mib=2048.0, fd_count=32),
                    soak_test.ProcessSample(vram_mib=18432.0, rss_mib=2048.0, fd_count=32),
                    soak_test.ProcessSample(vram_mib=18432.0, rss_mib=2048.0, fd_count=32),
                    soak_test.ProcessSample(vram_mib=18432.0, rss_mib=2048.0, fd_count=32),
                ]
                rep = soak_test.run_soak(
                    srv.url,
                    server_pid=12345,
                    log_path=log,
                    max_cycles=3,
                    concurrency=2,
                    cancel_burst_size=2,
                    allowed_warn_tags=frozenset({"auto_embed_host", "ctx_reconciled_post_capture"}),
                    validate_fn=lambda: 0.0,
                    sampler=_SequenceSampler(samples),
                    clock=_FakeClock(step_s=60.0),
                    sleep_fn=lambda _s: None,
                )
                self.assertTrue(rep["passed"], rep["failures"])
                for key in REQUIRED_RECEIPT_KEYS:
                    self.assertIn(key, rep)
                self.assertEqual(rep["cycles"], 3)
                self.assertEqual(rep["vram_delta_mib"], 0.0)
                self.assertEqual(rep["fd_delta"], 0)
                self.assertEqual(rep["rss_slope_kib_per_cycle"], 0.0)
                self.assertEqual(rep["rss_slope_mib_per_hr"], 0.0)
                self.assertEqual(rep["solo_accuracy_mismatches"], 0)
                self.assertEqual(rep["batch_identity_mismatches"], 0)
                self.assertEqual(rep["validate_max_kl"], 0.0)
                self.assertEqual(rep["decode_graph_off_count"], 0)
                self.assertGreater(rep["perf_lines_seen"], 0)
                self.assertGreater(rep["decode_graph_on_count"], 0)
                self.assertEqual(rep["forbidden_warns"], [])
                self.assertGreaterEqual(rep["aborts_total"], 8)

            # Silent log emitting 0 [seppia:perf] lines during soak MUST fail closed.
            silent_log = Path(td) / "silent.log"
            silent_log.write_text("[seppia:perf] decode_graph=ON(replays=12) generated=16\n", encoding="utf-8")
            with _FakeSoakServer() as silent_srv:
                rep_silent = soak_test.run_soak(
                    silent_srv.url,
                    server_pid=12345,
                    log_path=silent_log,
                    max_cycles=2,
                    concurrency=2,
                    cancel_burst_size=1,
                    sampler=_SequenceSampler([soak_test.ProcessSample(18432.0, 2048.0, 32)]),
                    clock=_FakeClock(step_s=60.0),
                    sleep_fn=lambda _s: None,
                )
                self.assertFalse(rep_silent["passed"])
                self.assertTrue(any("perf_lines_seen=0" in f for f in rep_silent["failures"]), rep_silent["failures"])

    def test_red_vram_rss_fd_leaks_and_zero_sampler_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="seppia_soak_leaks_") as td, _FakeSoakServer() as srv:
            log = Path(td) / "server.log"
            log.write_text("", encoding="utf-8")

            rep_vram = soak_test.run_soak(
                srv.url,
                server_pid=12345,
                log_path=log,
                max_cycles=2,
                concurrency=2,
                cancel_burst_size=1,
                sampler=_SequenceSampler([
                    soak_test.ProcessSample(18000.0, 2048.0, 32),
                    soak_test.ProcessSample(18008.0, 2048.0, 32),
                    soak_test.ProcessSample(18016.0, 2048.0, 32),
                ]),
                clock=_FakeClock(step_s=60.0),
                sleep_fn=lambda _s: None,
            )
            self.assertFalse(rep_vram["passed"])
            self.assertTrue(any("vram_delta_mib" in f for f in rep_vram["failures"]), rep_vram["failures"])

            rep_rss_cyc = soak_test.run_soak(
                srv.url,
                server_pid=12345,
                log_path=log,
                max_cycles=3,
                concurrency=2,
                cancel_burst_size=1,
                sampler=_SequenceSampler([
                    soak_test.ProcessSample(18000.0, 2048.0, 32),
                    soak_test.ProcessSample(18000.0, 2049.0, 32),
                    soak_test.ProcessSample(18000.0, 2050.0, 32),
                    soak_test.ProcessSample(18000.0, 2051.0, 32),
                ]),
                clock=_FakeClock(step_s=600.0),
                sleep_fn=lambda _s: None,
                max_rss_slope_kib_per_cycle=64.0,
            )
            self.assertFalse(rep_rss_cyc["passed"])
            self.assertAlmostEqual(rep_rss_cyc["rss_slope_kib_per_cycle"], 1024.0, places=2)
            self.assertTrue(any("rss_slope_kib_per_cycle" in f for f in rep_rss_cyc["failures"]), rep_rss_cyc["failures"])

            rep_rss_hr = soak_test.run_soak(
                srv.url,
                server_pid=12345,
                log_path=log,
                duration_s=180.0,
                concurrency=2,
                cancel_burst_size=1,
                sampler=_SequenceSampler([
                    soak_test.ProcessSample(18000.0, 2048.0, 32),
                    soak_test.ProcessSample(18000.0, 2058.0, 32),
                    soak_test.ProcessSample(18000.0, 2068.0, 32),
                    soak_test.ProcessSample(18000.0, 2078.0, 32),
                ]),
                clock=_FakeClock(step_s=30.0),
                sleep_fn=lambda _s: None,
                max_rss_slope_mib_per_hr=5.0,
            )
            self.assertFalse(rep_rss_hr["passed"])
            self.assertTrue(any("rss_slope_mib_per_hr" in f for f in rep_rss_hr["failures"]), rep_rss_hr["failures"])

            rep_fd = soak_test.run_soak(
                srv.url,
                server_pid=12345,
                log_path=log,
                max_cycles=2,
                concurrency=2,
                cancel_burst_size=1,
                sampler=_SequenceSampler([
                    soak_test.ProcessSample(18000.0, 2048.0, 32),
                    soak_test.ProcessSample(18000.0, 2048.0, 33),
                    soak_test.ProcessSample(18000.0, 2048.0, 34),
                ]),
                clock=_FakeClock(step_s=60.0),
                sleep_fn=lambda _s: None,
            )
            self.assertFalse(rep_fd["passed"])
            self.assertTrue(any("fd_delta" in f for f in rep_fd["failures"]), rep_fd["failures"])

            for label, bad_sample, expected in (
                ("zero_vram", soak_test.ProcessSample(0.0, 2048.0, 32), "vram_start_mib"),
                ("zero_rss", soak_test.ProcessSample(18000.0, 0.0, 32), "rss_start_mib"),
                ("zero_fd", soak_test.ProcessSample(18000.0, 2048.0, 0), "fd_start"),
            ):
                with self.subTest(label=label):
                    rep_zero = soak_test.run_soak(
                        srv.url,
                        server_pid=12345,
                        log_path=log,
                        max_cycles=2,
                        concurrency=2,
                        cancel_burst_size=1,
                        sampler=_SequenceSampler([bad_sample, bad_sample, bad_sample]),
                        clock=_FakeClock(step_s=60.0),
                        sleep_fn=lambda _s: None,
                    )
                    self.assertFalse(rep_zero["passed"])
                    self.assertTrue(any(expected in f for f in rep_zero["failures"]), rep_zero["failures"])

            def broken_sampler(_pid: int) -> soak_test.ProcessSample:
                raise RuntimeError("NVML init failed")

            rep_err = soak_test.run_soak(
                srv.url,
                server_pid=12345,
                log_path=log,
                max_cycles=2,
                concurrency=2,
                cancel_burst_size=1,
                sampler=broken_sampler,
                clock=_FakeClock(step_s=60.0),
                sleep_fn=lambda _s: None,
            )
            self.assertFalse(rep_err["passed"])
            self.assertTrue(any("process sampler failed" in f for f in rep_err["failures"]), rep_err["failures"])

    def test_red_accuracy_batch_validate_retention_log_wedged_and_min_cycles(self) -> None:
        steady_sampler = _SequenceSampler([soak_test.ProcessSample(18000.0, 2048.0, 32)])

        with _FakeSoakServer(drift_solo_on_call=8) as srv:
            rep = soak_test.run_soak(
                srv.url,
                server_pid=1,
                log_path=None,
                max_cycles=2,
                concurrency=2,
                cancel_burst_size=1,
                sampler=steady_sampler,
                clock=_FakeClock(step_s=60.0),
                sleep_fn=lambda _s: None,
            )
            self.assertFalse(rep["passed"])
            self.assertGreater(rep["solo_accuracy_mismatches"], 0)

        with _FakeSoakServer() as srv:
            call_n = {"n": 0}
            real_id = soak_test.serve_id.run_identity_suite

            def bad_batch_identity(*args: Any, **kwargs: Any) -> dict[str, Any]:
                call_n["n"] += 1
                res = real_id(*args, **kwargs)
                if call_n["n"] == 2:
                    first_k = next(iter(res["batch"]))
                    res["batch"][first_k]["text"] = "MISMATCHED BATCH OUTPUT"
                    res["passed"] = False
                    res["failures"].append("batch mismatch")
                return res

            with mock.patch.object(soak_test.serve_id, "run_identity_suite", side_effect=bad_batch_identity):
                rep = soak_test.run_soak(
                    srv.url,
                    server_pid=1,
                    log_path=None,
                    max_cycles=2,
                    concurrency=2,
                    cancel_burst_size=1,
                    sampler=steady_sampler,
                    clock=_FakeClock(step_s=60.0),
                    sleep_fn=lambda _s: None,
                )
            self.assertFalse(rep["passed"])
            self.assertGreater(rep["batch_identity_mismatches"], 0)

        with _FakeSoakServer() as srv:
            kl_vals = iter([0.0, 0.0025])
            rep = soak_test.run_soak(
                srv.url,
                server_pid=1,
                log_path=None,
                max_cycles=2,
                concurrency=2,
                cancel_burst_size=1,
                validate_fn=lambda: next(kl_vals),
                sampler=steady_sampler,
                clock=_FakeClock(step_s=60.0),
                sleep_fn=lambda _s: None,
            )
            self.assertFalse(rep["passed"])
            self.assertTrue(any("validate_max_kl" in f for f in rep["failures"]), rep["failures"])

        with _FakeSoakServer() as srv:
            tps_vals = iter([100.0, 96.0, 88.0])
            with mock.patch.object(soak_test, "_extract_cycle_tok_s", side_effect=lambda _r: next(tps_vals)):
                rep = soak_test.run_soak(
                    srv.url,
                    server_pid=1,
                    log_path=None,
                    max_cycles=2,
                    concurrency=2,
                    cancel_burst_size=1,
                    sampler=steady_sampler,
                    clock=_FakeClock(step_s=60.0),
                    sleep_fn=lambda _s: None,
                )
            self.assertFalse(rep["passed"])
            self.assertLess(rep["throughput_retention_ratio"], 0.95)
            self.assertTrue(any("throughput_retention_ratio" in f for f in rep["failures"]), rep["failures"])

        with tempfile.TemporaryDirectory(prefix="seppia_soak_log_") as td, _FakeSoakServer() as srv:
            log = Path(td) / "server.log"
            log.write_text("", encoding="utf-8")

            def inject_log_line(line: str):
                orig = soak_test.memory_growth.exercise_auto_max_ctx

                def _wrapped(*args: Any, **kwargs: Any) -> dict[str, Any]:
                    with log.open("a", encoding="utf-8") as fh:
                        fh.write(line)
                    return orig(*args, **kwargs)

                return _wrapped

            with mock.patch.object(
                soak_test.memory_growth,
                "exercise_auto_max_ctx",
                side_effect=inject_log_line("[seppia:perf] decode_graph=OFF(eager) generated=8\n"),
            ):
                rep_off = soak_test.run_soak(
                    srv.url,
                    server_pid=1,
                    log_path=log,
                    max_cycles=2,
                    concurrency=2,
                    cancel_burst_size=1,
                    sampler=steady_sampler,
                    clock=_FakeClock(step_s=60.0),
                    sleep_fn=lambda _s: None,
                )
            self.assertFalse(rep_off["passed"])
            self.assertGreater(rep_off["decode_graph_off_count"], 0)

            log.write_text("", encoding="utf-8")
            with mock.patch.object(
                soak_test.memory_growth,
                "exercise_auto_max_ctx",
                side_effect=inject_log_line("[seppia:perf:warn] kv_grow_oom_clamped(x1: oom)\n"),
            ):
                rep_warn = soak_test.run_soak(
                    srv.url,
                    server_pid=1,
                    log_path=log,
                    max_cycles=2,
                    concurrency=2,
                    cancel_burst_size=1,
                    allowed_warn_tags=frozenset({"auto_embed_host"}),
                    sampler=steady_sampler,
                    clock=_FakeClock(step_s=60.0),
                    sleep_fn=lambda _s: None,
                )
            self.assertFalse(rep_warn["passed"])
            self.assertIn("kv_grow_oom_clamped", rep_warn["forbidden_warns"])

        with _FakeSoakServer(wedged_slots_after_abort=2) as srv:
            rep_wedged = soak_test.run_soak(
                srv.url,
                server_pid=1,
                log_path=None,
                max_cycles=2,
                concurrency=2,
                cancel_burst_size=2,
                sampler=steady_sampler,
                clock=_FakeClock(step_s=5.0),
                sleep_fn=lambda _s: None,
                idle_poll_timeout_s=10.0,
            )
            self.assertFalse(rep_wedged["passed"])
            self.assertTrue(any("active_slots=2" in f for f in rep_wedged["failures"]), rep_wedged["failures"])

        with _FakeSoakServer() as srv:
            rep_short = soak_test.run_soak(
                srv.url,
                server_pid=1,
                log_path=None,
                duration_s=5.0,
                concurrency=2,
                cancel_burst_size=1,
                sampler=steady_sampler,
                clock=_FakeClock(step_s=10.0),
                sleep_fn=lambda _s: None,
            )
            self.assertFalse(rep_short["passed"])
            self.assertLess(rep_short["cycles"], 2)
            self.assertTrue(any("insufficient post-warmup cycles" in f for f in rep_short["failures"]))

            rep_frozen = soak_test.run_soak(
                srv.url,
                server_pid=1,
                log_path=None,
                max_cycles=2,
                concurrency=2,
                cancel_burst_size=1,
                sampler=steady_sampler,
                clock=lambda: 100.0,
                sleep_fn=lambda _s: None,
            )
            self.assertFalse(rep_frozen["passed"])
            self.assertTrue(any("zero elapsed time span" in f for f in rep_frozen["failures"]), rep_frozen["failures"])

    def test_cli_mutual_exclusion_json_out_and_m4_soak_smoke_embedding(self) -> None:
        for bad_argv in (
            ["--url", "http://127.0.0.1:8080"],
            ["--url", "http://127.0.0.1:8080", "--cycles", "5", "--hours", "1"],
            ["--url", "http://127.0.0.1:8080", "--duration-s", "60", "--hours", "1"],
        ):
            with self.subTest(argv=bad_argv), self.assertRaises(SystemExit) as cm:
                soak_test.build_parser().parse_args(bad_argv)
            self.assertEqual(cm.exception.code, 2)

        self.assertEqual(soak_test.main(["--url", "http://127.0.0.1:8080", "--cycles", "1"]), 2)

        with tempfile.TemporaryDirectory(prefix="seppia_soak_cli_") as td, _FakeSoakServer() as srv:
            out_json = Path(td) / "soak.json"
            rc = soak_test.main([
                "--url", srv.url,
                "--cycles", "2",
                "--concurrency", "2",
                "--cancel-burst-size", "1",
                "--json-out", str(out_json),
            ])
            self.assertEqual(rc, 0)
            doc = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(doc["passed"])
            self.assertEqual(doc["cycles"], 2)

        self.assertEqual(
            gate.CASE_ALLOWED_WARN_TAGS["M4_soak_smoke"],
            frozenset({"auto_embed_host", "ctx_reconciled_post_capture"}),
        )
        m4_spec = next(s for s in gate.CASE_SPECS if s["id"] == "M4_soak_smoke")
        fake_soak = {
            "duration_s": 12.3,
            "cycles": 25,
            "requests_total": 300,
            "aborts_total": 100,
            "vram_start_mib": 18000.0,
            "vram_end_mib": 18000.0,
            "vram_delta_mib": 0.0,
            "rss_start_mib": 2048.0,
            "rss_end_mib": 2048.0,
            "rss_slope_mib_per_hr": 0.0,
            "rss_slope_kib_per_cycle": 0.0,
            "fd_start": 32,
            "fd_end": 32,
            "fd_delta": 0,
            "solo_accuracy_mismatches": 0,
            "batch_identity_mismatches": 0,
            "validate_max_kl": None,
            "tok_s_start": 120.0,
            "tok_s_end": 119.5,
            "throughput_retention_ratio": 0.9958,
            "decode_graph_off_count": 0,
            "decode_graph_on_count": 12,
            "perf_lines_seen": 12,
            "forbidden_warns": [],
            "failures": [],
            "passed": True,
        }

        @contextlib.contextmanager
        def fake_server(_bin: Path, _model: Path, _extra: list[str], _port: int, *, pid_out=None):
            if pid_out is not None:
                pid_out.append(4242)
            yield "http://127.0.0.1:19991", Path("/dev/null")

        with (
            mock.patch.object(gate, "managed_server", fake_server),
            mock.patch.object(soak_test, "run_soak", return_value=fake_soak) as run_mock,
        ):
            m4_res = gate._run_case(
                m4_spec,
                seppia_bin=Path("seppia"),
                manifest={"qwen4_iq4xs": Path("q4.gguf"), "qwen4_dflash2": Path("df")},
                port=19991,
                with_nsys=False,
                with_truetok=False,
            )
        self.assertEqual(m4_res["soak"], fake_soak)
        self.assertEqual(run_mock.call_args.kwargs["server_pid"], 4242)
        self.assertEqual(run_mock.call_args.kwargs["allowed_warn_tags"], gate.CASE_ALLOWED_WARN_TAGS["M4_soak_smoke"])
        self.assertEqual(gate.evaluate_case_floors("M4_soak_smoke", m4_res), [])

        bad_m4 = dict(m4_res, soak=dict(fake_soak, passed=False, failures=["vram_delta_mib=16.0 > 0.0"]))
        self.assertTrue(any("soak failed" in f for f in gate.evaluate_case_floors("M4_soak_smoke", bad_m4)))

        # Never fabricate ON(soak) when perf_lines_seen == 0.
        silent_soak = dict(fake_soak, perf_lines_seen=0, decode_graph_on_count=0)
        self.assertEqual(gate._soak_decode_graph(silent_soak), "N/A")

    def test_vmm_shrink_and_tier_park_restore_transitions_green_and_red(self) -> None:
        steady = _SequenceSampler([soak_test.ProcessSample(18000.0, 2048.0, 32)])

        # Mode A (no --admin-url): VMM grow->shrink + natural L1 eviction park->restore GREEN
        with _FakeSoakServer(enable_kv_grow=True, enable_tiering=True) as srv:
            rep = soak_test.run_soak(
                srv.url,
                server_pid=1,
                log_path=None,
                max_cycles=2,
                concurrency=2,
                cancel_burst_size=1,
                sampler=steady,
                clock=_FakeClock(step_s=60.0),
                sleep_fn=lambda _s: None,
            )
            self.assertTrue(rep["passed"], rep["failures"])
            self.assertTrue(rep["kv_grow_active"])
            self.assertEqual(rep["vmm_grow_shrink_cycles"], 2)
            self.assertTrue(rep["tiering_enabled"])
            self.assertEqual(rep["tier_park_restore_cycles"], 2)

        # Mode A restore verified via Prometheus /metrics l2_ram delta alone
        with _FakeSoakServer(enable_kv_grow=True, enable_tiering=True, restore_via_metrics_only=True) as srv:
            rep = soak_test.run_soak(
                srv.url,
                server_pid=1,
                log_path=None,
                max_cycles=2,
                concurrency=2,
                cancel_burst_size=1,
                sampler=steady,
                clock=_FakeClock(step_s=60.0),
                sleep_fn=lambda _s: None,
            )
            self.assertTrue(rep["passed"], rep["failures"])
            self.assertEqual(rep["tier_park_restore_cycles"], 2)

        # RED: kv_grow active but VMM never shrinks -> vmm_grow_shrink_cycles == 0 fail-closed
        with _FakeSoakServer(enable_kv_grow=True, disable_vmm_shrink=True) as srv:
            rep_no_shrink = soak_test.run_soak(
                srv.url,
                server_pid=1,
                log_path=None,
                max_cycles=2,
                concurrency=2,
                cancel_burst_size=1,
                sampler=steady,
                clock=_FakeClock(step_s=60.0),
                sleep_fn=lambda _s: None,
            )
            self.assertFalse(rep_no_shrink["passed"])
            self.assertEqual(rep_no_shrink["vmm_grow_shrink_cycles"], 0)
            self.assertTrue(any("vmm_grow_shrink_cycles=0" in f for f in rep_no_shrink["failures"]))

        # RED: tiering enabled but park never happens -> tier_park_restore_cycles == 0 fail-closed
        with _FakeSoakServer(enable_tiering=True, disable_tier_park=True) as srv:
            rep_no_park = soak_test.run_soak(
                srv.url,
                server_pid=1,
                log_path=None,
                max_cycles=2,
                concurrency=2,
                cancel_burst_size=1,
                sampler=steady,
                clock=_FakeClock(step_s=60.0),
                sleep_fn=lambda _s: None,
            )
            self.assertFalse(rep_no_park["passed"])
            self.assertEqual(rep_no_park["tier_park_restore_cycles"], 0)
            self.assertTrue(any("tier_park_restore_cycles=0" in f for f in rep_no_park["failures"]))

        # RED: tiering enabled, parked OK, but restore never hits L2/L3 -> fail-closed
        with _FakeSoakServer(enable_tiering=True, disable_tier_restore=True) as srv:
            rep_no_restore = soak_test.run_soak(
                srv.url,
                server_pid=1,
                log_path=None,
                max_cycles=2,
                concurrency=2,
                cancel_burst_size=1,
                sampler=steady,
                clock=_FakeClock(step_s=60.0),
                sleep_fn=lambda _s: None,
            )
            self.assertFalse(rep_no_restore["passed"])
            self.assertEqual(rep_no_restore["tier_park_restore_cycles"], 0)
            self.assertTrue(any("tier_park_restore_cycles=0" in f for f in rep_no_restore["failures"]))

    def test_admin_controls_mode_b_missing_admin_url_vision_and_disk_tmp_red(self) -> None:
        # RED: --exercise-admin-controls without --admin-url fails closed in CLI and run_soak
        rc_missing = soak_test.main([
            "--url", "http://127.0.0.1:8080",
            "--cycles", "2",
            "--exercise-admin-controls",
        ])
        self.assertEqual(rc_missing, 2)
        with self.assertRaisesRegex(ValueError, "--admin-url"):
            soak_test.run_soak(
                "http://127.0.0.1:8080",
                server_pid=None,
                log_path=None,
                max_cycles=2,
                exercise_admin_controls=True,
            )

        steady = _SequenceSampler([soak_test.ProcessSample(18000.0, 2048.0, 32)])
        with tempfile.TemporaryDirectory(prefix="seppia_soak_m7_") as td:
            tmp = Path(td)
            img = tmp / "red.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\nstub")
            disk_dir = tmp / "disk"
            disk_dir.mkdir()

            with _FakeSoakServer(
                enable_kv_grow=True,
                enable_tiering=True,
                enable_admin_listener=True,
                admin_api_key="secret-admin",
            ) as srv:
                rep = soak_test.run_soak(
                    srv.url,
                    server_pid=1,
                    log_path=None,
                    max_cycles=2,
                    concurrency=2,
                    cancel_burst_size=1,
                    admin_url=srv.admin_url,
                    admin_api_key="secret-admin",
                    exercise_admin_controls=True,
                    vision_fixture=img,
                    disk_dir=disk_dir,
                    disk_quota_mib=256,
                    sampler=steady,
                    clock=_FakeClock(step_s=60.0),
                    sleep_fn=lambda _s: None,
                )
                self.assertTrue(rep["passed"], rep["failures"])
                self.assertEqual(rep["admin_control_cycles"], 2)
                self.assertEqual(rep["vmm_grow_shrink_cycles"], 2)
                self.assertEqual(rep["tier_park_restore_cycles"], 2)
                self.assertEqual(rep["vision_requests_total"], 3)
                self.assertEqual(rep["disk_tmp_files_remaining"], 0)
                paths = [p for p, _, _ in srv.admin_calls]
                for route in ("/admin/cache/park", "/admin/cache/flush", "/admin/models/sleep", "/admin/models/wake"):
                    self.assertIn(route, paths)
                self.assertTrue(all(k == "secret-admin" for _, _, k in srv.admin_calls))

                # RED: leftover .kv.tmp.* file in --disk-dir fails closed
                (disk_dir / "slot0.kv.tmp.1234").write_bytes(b"partial")
                rep_tmp = soak_test.run_soak(
                    srv.url,
                    server_pid=1,
                    log_path=None,
                    max_cycles=2,
                    concurrency=2,
                    cancel_burst_size=1,
                    admin_url=srv.admin_url,
                    admin_api_key="secret-admin",
                    exercise_admin_controls=True,
                    disk_dir=disk_dir,
                    sampler=steady,
                    clock=_FakeClock(step_s=60.0),
                    sleep_fn=lambda _s: None,
                )
                self.assertFalse(rep_tmp["passed"])
                self.assertEqual(rep_tmp["disk_tmp_files_remaining"], 1)
                self.assertTrue(any("disk_tmp_files_remaining" in f for f in rep_tmp["failures"]))

            with _FakeSoakServer(
                enable_kv_grow=True,
                enable_tiering=True,
                enable_admin_listener=True,
                sleep_unsupported=True,
            ) as srv_nosleep:
                rep_ns = soak_test.run_soak(
                    srv_nosleep.url,
                    server_pid=1,
                    log_path=None,
                    max_cycles=2,
                    concurrency=2,
                    cancel_burst_size=1,
                    admin_url=srv_nosleep.admin_url,
                    exercise_admin_controls=True,
                    sampler=steady,
                    clock=_FakeClock(step_s=60.0),
                    sleep_fn=lambda _s: None,
                )
                self.assertTrue(rep_ns["passed"], rep_ns["failures"])
                self.assertFalse(rep_ns["model_sleep_supported"])
                self.assertEqual(rep_ns["admin_control_cycles"], 2)
                ns_paths = [p for p, _, _ in srv_nosleep.admin_calls]
                self.assertEqual(ns_paths.count("/admin/models/sleep"), 1)
                self.assertEqual(ns_paths.count("/admin/models/wake"), 0)
                self.assertIn("/admin/cache/park", ns_paths)
                self.assertIn("/admin/cache/flush", ns_paths)

    def test_windows_process_sampler_and_profile_mem_nvml_dll_graphics_v2_fallback(self) -> None:
        import ctypes

        class FakeKernel32:
            def __init__(self) -> None:
                self.closed: list[int] = []

            def OpenProcess(self, _access: Any, _inherit: Any, pid: Any) -> int:
                return 0xBEEF if int(pid.value) == 777 else 0

            def K32GetProcessMemoryInfo(self, _handle: Any, counters_ptr: Any, _size: Any) -> int:
                counters = counters_ptr._obj
                counters.WorkingSetSize = 512 * 1024 * 1024
                return 1

            def GetProcessHandleCount(self, _handle: Any, out_ptr: Any) -> int:
                out_ptr._obj.value = 88
                return 1

            def CloseHandle(self, handle: Any) -> int:
                val = handle.value if isinstance(handle, ctypes.c_void_p) else int(handle)
                self.closed.append(int(val))
                return 1

        fk = FakeKernel32()
        rss_mib, handles = soak_test._sample_windows_host(777, kernel32=fk, psapi=fk)
        self.assertAlmostEqual(rss_mib, 512.0, places=3)
        self.assertEqual(handles, 88)
        self.assertEqual(fk.closed, [0xBEEF])

        # Verify profile_mem.GpuMonitor loads nvml.dll and binds nvmlDeviceGetGraphicsRunningProcesses_v2
        tried_libs: list[str] = []

        class FakeWinNvml:
            def nvmlInit_v2(self) -> int:
                return 0

            def nvmlDeviceGetHandleByIndex_v2(self, _idx: Any, h_ptr: Any) -> int:
                h_ptr._obj.value = 1
                return 0

            def nvmlDeviceGetMemoryInfo(self, _h: Any, mem_ptr: Any) -> int:
                mem_ptr._obj.total = 24 * 1024 * 1024 * 1024
                mem_ptr._obj.used = 8 * 1024 * 1024 * 1024
                return 0

            def nvmlDeviceGetComputeRunningProcesses_v2(self, _h: Any, cnt_ptr: Any, _arr: Any) -> int:
                cnt_ptr._obj.value = 0
                return 0

            def nvmlDeviceGetGraphicsRunningProcesses_v2(self, _h: Any, cnt_ptr: Any, arr: Any) -> int:
                cnt_ptr._obj.value = 1
                arr[0].pid = 777
                arr[0].usedGpuMemory = 1024 * 1024 * 1024
                return 0

            def nvmlShutdown(self) -> int:
                return 0

        def fake_cdll(name: str) -> Any:
            tried_libs.append(name)
            if name == "nvml.dll":
                return FakeWinNvml()
            raise OSError(f"not found: {name}")

        with mock.patch.object(profile_mem.ctypes, "CDLL", side_effect=fake_cdll):
            mon = profile_mem.GpuMonitor(0)
            try:
                self.assertTrue(mon.available)
                self.assertIn("nvml.dll", tried_libs)
                self.assertEqual(len(mon._proc_fns), 2)
                tot_mib, procs = mon.sample()
                self.assertAlmostEqual(tot_mib, 8192.0, places=1)
                self.assertAlmostEqual(procs.get(777, 0.0), 1024.0, places=1)
            finally:
                mon.close()

    def test_windows_64bit_handle_argtypes_and_restype_no_truncation(self) -> None:
        import ctypes

        high_handle = 0x1_0000_8000_BEEF

        class _StubFn:
            def __init__(self, impl: Any) -> None:
                self._impl = impl
                self.argtypes: Any = None
                self.restype: Any = None
                self.calls: list[tuple[Any, ...]] = []

            def __call__(self, *args: Any) -> Any:
                self.calls.append(args)
                return self._impl(*args)

        seen_handles: list[int] = []

        def open_impl(_access: Any, _inherit: Any, pid: Any) -> int:
            return high_handle if int(pid.value) == 999 else 0

        def mem_impl(handle: Any, counters_ptr: Any, _size: Any) -> int:
            self.assertIsInstance(handle, ctypes.c_void_p)
            seen_handles.append(int(handle.value))
            counters_ptr._obj.WorkingSetSize = 256 * 1024 * 1024
            return 1

        def hcnt_impl(handle: Any, out_ptr: Any) -> int:
            self.assertIsInstance(handle, ctypes.c_void_p)
            seen_handles.append(int(handle.value))
            out_ptr._obj.value = 42
            return 1

        def close_impl(handle: Any) -> int:
            self.assertIsInstance(handle, ctypes.c_void_p)
            seen_handles.append(int(handle.value))
            return 1

        class FakeWin64:
            def __init__(self) -> None:
                self.OpenProcess = _StubFn(open_impl)
                self.K32GetProcessMemoryInfo = _StubFn(mem_impl)
                self.GetProcessHandleCount = _StubFn(hcnt_impl)
                self.CloseHandle = _StubFn(close_impl)

        w64 = FakeWin64()
        rss_mib, fd_count = soak_test._sample_windows_host(999, kernel32=w64, psapi=w64)
        self.assertAlmostEqual(rss_mib, 256.0, places=3)
        self.assertEqual(fd_count, 42)
        self.assertIs(w64.OpenProcess.restype, ctypes.c_void_p)
        self.assertEqual(w64.OpenProcess.argtypes, [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32])
        self.assertEqual(w64.CloseHandle.argtypes, [ctypes.c_void_p])
        self.assertIs(w64.CloseHandle.restype, ctypes.c_int)
        self.assertEqual(w64.GetProcessHandleCount.argtypes[0], ctypes.c_void_p)
        self.assertEqual(w64.K32GetProcessMemoryInfo.argtypes[0], ctypes.c_void_p)
        self.assertEqual(seen_handles, [high_handle, high_handle, high_handle])

    def test_validate_cmd_fail_closed_cancel_storm_empty_golden_and_gpu_index(self) -> None:
        # BUG 5: _run_validate_cmd must NEVER silently return 0.0 on bad/empty/pass=False output
        for label, stdout in (
            ("empty", ""),
            ("non_json", "not json at all"),
            ("json_list", "[1, 2, 3]"),
            ("missing_max_kl", '{"pass": true}'),
            ("bool_max_kl", '{"pass": true, "max_kl": false}'),
            ("str_max_kl", '{"pass": true, "max_kl": "0.0"}'),
            ("nan_max_kl", '{"pass": true, "max_kl": NaN}'),
            ("pass_false", '{"pass": false, "max_kl": 0.0}'),
        ):
            with (
                self.subTest(validate=label),
                mock.patch.object(
                    soak_test.subprocess,
                    "run",
                    return_value=mock.Mock(returncode=0, stdout=stdout, stderr=""),
                ),
                self.assertRaises(RuntimeError),
            ):
                soak_test._run_validate_cmd("seppia validate")

        with mock.patch.object(
            soak_test.subprocess,
            "run",
            return_value=mock.Mock(returncode=0, stdout='{"pass": true, "max_kl": 0.0002}', stderr=""),
        ):
            self.assertAlmostEqual(soak_test._run_validate_cmd("seppia validate"), 0.0002, places=6)

        # BUG 6a: _run_cancel_storm fails closed if any abort stream returns False (0 SSE chunks)
        with (
            mock.patch.object(soak_test, "_abort_one_sse_stream", side_effect=[True, False]),
            self.assertRaisesRegex(RuntimeError, "0 data chunks"),
        ):
            soak_test._run_cancel_storm("http://127.0.0.1:8080", "mock", 2, timeout_s=5.0)

        # BUG 6b: empty golden_solo from warmup identity suite fails closed
        steady = _SequenceSampler([soak_test.ProcessSample(18000.0, 2048.0, 32)])
        with _FakeSoakServer() as srv:
            real_id = soak_test.serve_id.run_identity_suite
            calls = {"n": 0}

            def empty_warm_solo(*args: Any, **kwargs: Any) -> dict[str, Any]:
                calls["n"] += 1
                res = real_id(*args, **kwargs)
                if calls["n"] == 1:
                    res["solo"] = {}
                return res

            with mock.patch.object(soak_test.serve_id, "run_identity_suite", side_effect=empty_warm_solo):
                rep_empty = soak_test.run_soak(
                    srv.url,
                    server_pid=1,
                    log_path=None,
                    max_cycles=2,
                    concurrency=2,
                    cancel_burst_size=1,
                    sampler=steady,
                    clock=_FakeClock(step_s=60.0),
                    sleep_fn=lambda _s: None,
                )
            self.assertFalse(rep_empty["passed"])
            self.assertTrue(any("empty golden_solo" in f for f in rep_empty["failures"]), rep_empty["failures"])

        # BUG 3: gpu_index forwarded from CLI and run_soak -> ProcessSampler -> profile_mem.GpuMonitor
        seen_gpu_indices: list[int | None] = []

        class _RecordingSampler:
            def __init__(self, gpu_index: int | None = None) -> None:
                seen_gpu_indices.append(gpu_index)

            def sample(self, _pid: int) -> soak_test.ProcessSample:
                return soak_test.ProcessSample(18000.0, 2048.0, 32)

            def close(self) -> None:
                return

        with (
            _FakeSoakServer() as srv,
            mock.patch.object(soak_test, "ProcessSampler", _RecordingSampler),
        ):
            rc = soak_test.main([
                "--url", srv.url,
                "--cycles", "2",
                "--concurrency", "2",
                "--cancel-burst-size", "1",
                "--server-pid", "4242",
                "--gpu-index", "1",
            ])
            self.assertEqual(rc, 0)
        self.assertEqual(seen_gpu_indices, [1])

        # CUT 1 & 2 & 3: single source of truth imports + warn tag forwarding into exercise_auto_max_ctx
        self.assertIs(soak_test.DEFAULT_FORBIDDEN_WARN_TAGS, soak_test.memory_growth.FORBIDDEN_ALWAYS_WARN_TAGS)
        self.assertIs(soak_test._extract_active_slots, soak_test.memory_growth.stats_active_slots)

        with _FakeSoakServer() as srv:
            seen_kwargs: list[dict[str, Any]] = []
            orig_probe = soak_test.memory_growth.exercise_auto_max_ctx

            def wrap_probe(*args: Any, **kwargs: Any) -> dict[str, Any]:
                seen_kwargs.append(dict(kwargs))
                return orig_probe(*args, **kwargs)

            with mock.patch.object(soak_test.memory_growth, "exercise_auto_max_ctx", side_effect=wrap_probe):
                rep = soak_test.run_soak(
                    srv.url,
                    server_pid=1,
                    log_path=None,
                    max_cycles=2,
                    concurrency=2,
                    cancel_burst_size=1,
                    allowed_warn_tags=frozenset({"auto_embed_host"}),
                    sampler=steady,
                    clock=_FakeClock(step_s=60.0),
                    sleep_fn=lambda _s: None,
                )
            self.assertTrue(rep["passed"], rep["failures"])
            self.assertGreaterEqual(len(seen_kwargs), 3)
            for kw in seen_kwargs:
                self.assertEqual(kw.get("allowed_warn_tags"), frozenset({"auto_embed_host"}))
                self.assertEqual(kw.get("forbidden_warn_tags"), soak_test.DEFAULT_FORBIDDEN_WARN_TAGS)

        # intermediate_probe_tokens caps middle cycles while keeping full max_ctx on cycle 0 and final cycle
        with _FakeSoakServer(max_ctx=2048, enable_kv_grow=True) as srv:
            seen_max_probes: list[int | None] = []
            orig_probe = soak_test.memory_growth.exercise_auto_max_ctx

            def record_probe(*args: Any, **kwargs: Any) -> dict[str, Any]:
                seen_max_probes.append(kwargs.get("max_probe_tokens"))
                return orig_probe(*args, **kwargs)

            with mock.patch.object(soak_test.memory_growth, "exercise_auto_max_ctx", side_effect=record_probe):
                rep_mid = soak_test.run_soak(
                    srv.url,
                    server_pid=1,
                    log_path=None,
                    max_cycles=4,
                    concurrency=2,
                    cancel_burst_size=1,
                    intermediate_probe_tokens=512,
                    sampler=steady,
                    clock=_FakeClock(step_s=60.0),
                    sleep_fn=lambda _s: None,
                )
            self.assertTrue(rep_mid["passed"], rep_mid["failures"])
            self.assertEqual(seen_max_probes, [None, 512, 512, None, 512, 512, None])

    def test_pid_namespace_vram_stats_fallback(self) -> None:
        zero_vram = _SequenceSampler([soak_test.ProcessSample(0.0, 2048.0, 32)] * 8)
        with _FakeSoakServer(vram_used_bytes=20 * 1024 * 1024 * 1024) as srv:
            rep = soak_test.run_soak(
                srv.url,
                server_pid=1,
                log_path=None,
                max_cycles=2,
                concurrency=2,
                cancel_burst_size=1,
                sampler=zero_vram,
                clock=_FakeClock(step_s=60.0),
                sleep_fn=lambda _s: None,
            )
        self.assertTrue(rep["passed"], rep["failures"])
        self.assertEqual(rep["vram_start_mib"], 20480.0)
        self.assertEqual(rep["vram_delta_mib"], 0.0)

    def test_bounded_host_park_allocated_bytes_accounting(self) -> None:
        # Bounded L2 chunk commits inside budget_bytes must not trip rss_slope,
        # while exceeding budget_bytes or leaking outside allocated_bytes MUST fail closed.
        mib = 1024 * 1024
        alloc_seq = iter([64 * mib, 128 * mib, 192 * mib])
        cur_alloc = [64 * mib]
        budget = 256 * mib

        def make_http(orig_http: Any, seq: Any, budget_bytes: int) -> Any:
            def wrapped(url: str, payload: Any = None, timeout_s: float = 10.0) -> dict[str, Any]:
                res = orig_http(url, payload, timeout_s=timeout_s)
                if url.endswith("/v1/stats") and isinstance(res, dict):
                    res["parking"] = {
                        "host": {
                            "slots_used": 2,
                            "used_bytes": cur_alloc[0],
                            "budget_bytes": budget_bytes,
                            "allocated_bytes": cur_alloc[0],
                        },
                        "disk": None,
                    }
                return res

            return wrapped

        class _StepSampler:
            def __init__(self, samples: list[tuple[float, int]]) -> None:
                self._samples = samples
                self._idx = 0

            def sample(self, _pid: int) -> soak_test.ProcessSample:
                rss_mib, next_alloc = self._samples[min(self._idx, len(self._samples) - 1)]
                self._idx += 1
                cur_alloc[0] = next_alloc
                return soak_test.ProcessSample(18000.0, rss_mib, 32)

        with _FakeSoakServer(enable_tiering=True) as srv:
            # 1) Exact match: raw RSS grows +64 MiB/cycle solely due to bounded ChunkedSlab chunks
            rep_ok = soak_test.run_soak(
                srv.url,
                server_pid=1,
                log_path=None,
                max_cycles=2,
                concurrency=2,
                cancel_burst_size=1,
                sampler=_StepSampler([(2064.0, 64 * mib), (2128.0, 128 * mib), (2192.0, 192 * mib)]),
                http=make_http(soak_test.memory_growth.http_json, alloc_seq, budget),
                clock=_FakeClock(step_s=60.0),
                sleep_fn=lambda _s: None,
            )
            self.assertTrue(rep_ok["passed"], rep_ok["failures"])
            self.assertEqual(rep_ok["rss_slope_kib_per_cycle"], 0.0)

            # 2) Real leak outside allocated_bytes MUST still fail closed
            rep_leak = soak_test.run_soak(
                srv.url,
                server_pid=1,
                log_path=None,
                max_cycles=2,
                concurrency=2,
                cancel_burst_size=1,
                sampler=_StepSampler([(2064.0, 64 * mib), (2138.0, 128 * mib), (2212.0, 192 * mib)]),
                http=make_http(soak_test.memory_growth.http_json, alloc_seq, budget),
                clock=_FakeClock(step_s=60.0),
                sleep_fn=lambda _s: None,
            )
            self.assertFalse(rep_leak["passed"])
            self.assertTrue(any("rss_slope_kib_per_cycle" in f for f in rep_leak["failures"]), rep_leak["failures"])

            # 3) allocated_bytes > budget_bytes MUST fail closed
            rep_over = soak_test.run_soak(
                srv.url,
                server_pid=1,
                log_path=None,
                max_cycles=2,
                concurrency=2,
                cancel_burst_size=1,
                sampler=_StepSampler([(2064.0, 64 * mib), (2320.0, 320 * mib), (2320.0, 320 * mib)]),
                http=make_http(soak_test.memory_growth.http_json, alloc_seq, budget),
                clock=_FakeClock(step_s=60.0),
                sleep_fn=lambda _s: None,
            )
            self.assertFalse(rep_over["passed"])
            self.assertTrue(any("allocated_bytes" in f for f in rep_over["failures"]), rep_over["failures"])

    def test_identity_defaults_strict_and_cli_opt_out_flags(self) -> None:
        steady = _SequenceSampler([soak_test.ProcessSample(18000.0, 2048.0, 32)])
        seen_kwargs: list[dict[str, Any]] = []
        real_id = soak_test.serve_id.run_identity_suite

        def spy_identity(*args: Any, **kwargs: Any) -> dict[str, Any]:
            seen_kwargs.append(dict(kwargs))
            return real_id(*args, **kwargs)

        with _FakeSoakServer() as srv, mock.patch.object(
            soak_test.serve_id, "run_identity_suite", side_effect=spy_identity
        ):
            # Default C=2: strict_batch_exact=True, require_concurrency=True
            rep_c2 = soak_test.run_soak(
                srv.url,
                server_pid=1,
                log_path=None,
                max_cycles=2,
                concurrency=2,
                cancel_burst_size=1,
                sampler=steady,
                clock=_FakeClock(step_s=60.0),
                sleep_fn=lambda _s: None,
            )
            self.assertTrue(rep_c2["passed"], rep_c2["failures"])
            self.assertTrue(rep_c2["strict_batch_exact"])
            self.assertTrue(rep_c2["require_concurrency"])
            self.assertEqual(len(seen_kwargs), 3)
            for kw in seen_kwargs:
                self.assertIs(kw.get("strict_batch_exact"), True)
                self.assertIs(kw.get("require_concurrency"), True)

            # Default C=1: strict_batch_exact=True, require_concurrency=False
            seen_kwargs.clear()
            rep_c1 = soak_test.run_soak(
                srv.url,
                server_pid=1,
                log_path=None,
                max_cycles=2,
                concurrency=1,
                cancel_burst_size=1,
                sampler=steady,
                clock=_FakeClock(step_s=60.0),
                sleep_fn=lambda _s: None,
            )
            self.assertTrue(rep_c1["passed"], rep_c1["failures"])
            self.assertTrue(rep_c1["strict_batch_exact"])
            self.assertFalse(rep_c1["require_concurrency"])
            for kw in seen_kwargs:
                self.assertIs(kw.get("strict_batch_exact"), True)
                self.assertIs(kw.get("require_concurrency"), False)

            # Explicit CLI opt-out flags disable strict/concurrency and record in JSON receipt
            seen_kwargs.clear()
            with tempfile.TemporaryDirectory(prefix="seppia_soak_optout_") as td:
                out_json = Path(td) / "optout.json"
                rc = soak_test.main([
                    "--url", srv.url,
                    "--cycles", "2",
                    "--concurrency", "2",
                    "--cancel-burst-size", "1",
                    "--allow-relaxed-batch-exact",
                    "--allow-serialized-concurrency",
                    "--json-out", str(out_json),
                ])
                self.assertEqual(rc, 0)
                doc = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertFalse(doc["strict_batch_exact"])
                self.assertFalse(doc["require_concurrency"])
                for kw in seen_kwargs:
                    self.assertIs(kw.get("strict_batch_exact"), False)
                    self.assertIs(kw.get("require_concurrency"), False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
