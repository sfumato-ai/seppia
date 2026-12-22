#!/usr/bin/env python3
"""Self-tests for scripts/fetch_hf_fixtures.py using a local 127.0.0.1:0 ThreadingHTTPServer."""

from __future__ import annotations

import hashlib
import http.server
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_hf_fixtures as fh  # noqa: E402

VALID_SHA40 = "0123456789abcdef0123456789abcdef01234567"


class _FixtureHandler(http.server.BaseHTTPRequestHandler):
    routes: dict[str, tuple[int, bytes]] = {}
    fail_once: dict[str, int] = {}

    def do_GET(self) -> None:  # noqa: N802
        if self.path in self.fail_once and self.fail_once[self.path] > 0:
            self.fail_once[self.path] -= 1
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"transient error")
            return
        if self.path not in self.routes:
            self.send_response(404)
            self.end_headers()
            return
        status, payload = self.routes[self.path]
        self.send_response(status)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, _format: str, *_args: object) -> None:
        return


def _start_local_server(
    routes: dict[str, tuple[int, bytes]],
    fail_once: dict[str, int] | None = None,
) -> tuple[http.server.ThreadingHTTPServer, threading.Thread, str]:
    class Handler(_FixtureHandler):
        pass

    Handler.routes = dict(routes)
    Handler.fail_once = dict(fail_once or {})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, thread, f"http://{host}:{port}"


def _write_manifest(path: Path, *, revision: str, relpath: str, payload: bytes, sha_override: str | None = None, size_override: int | None = None) -> None:
    doc = {
        "schema_version": 1,
        "repo": "sfumato-ai/seppia-test-fixtures",
        "revision": revision,
        "files": [
            {
                "id": "tiny_dense",
                "family": "muse_glimmer",
                "traits": ["dense", "swa"],
                "relpath": relpath,
                "size_bytes": size_override if size_override is not None else len(payload),
                "sha256": sha_override if sha_override is not None else hashlib.sha256(payload).hexdigest(),
            }
        ],
    }
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


class FetchHfFixturesTests(unittest.TestCase):
    def test_happy_download_retry_cache_and_offline(self) -> None:
        payload = b"GGUF" + b"\x03\x00\x00\x00" + b"fixture-bytes" * 64
        relpath = "tiny/muse_glimmer_2l.gguf"
        route = f"/sfumato-ai/seppia-test-fixtures/resolve/{VALID_SHA40}/{relpath}"
        server, thread, base_url = _start_local_server(
            {route: (200, payload)},
            fail_once={route: 1},
        )
        try:
            with tempfile.TemporaryDirectory(prefix="seppia_hf_ok_") as td:
                tmp = Path(td)
                manifest = tmp / "hf_fixtures.json"
                cache = tmp / "cache"
                _write_manifest(manifest, revision=VALID_SHA40, relpath=relpath, payload=payload)

                resolved = fh.fetch_fixtures(
                    manifest,
                    cache_dir=cache,
                    base_url=base_url,
                    backoff_base_s=0.01,
                )
                dest = resolved["tiny_dense"]
                self.assertTrue(dest.is_file())
                self.assertEqual(dest.read_bytes(), payload)
                self.assertEqual(list(dest.parent.glob("*.tmp.*")), [])

                # Offline verification passes when cached file is valid
                rc_off_ok = fh.main(
                    ["--manifest", str(manifest), "--cache-dir", str(cache), "--offline"]
                )
                self.assertEqual(rc_off_ok, 0)

                # Corrupt cached file -> offline mode fails closed with exit 2
                dest.write_bytes(b"corrupt" + payload[7:])
                rc_off_corrupt = fh.main(
                    ["--manifest", str(manifest), "--cache-dir", str(cache), "--offline"]
                )
                self.assertEqual(rc_off_corrupt, 2)

                # Missing file -> offline mode via SEPPIA_OFFLINE=1 fails closed with exit 2
                dest.unlink()
                prev = os.environ.get("SEPPIA_OFFLINE")
                os.environ["SEPPIA_OFFLINE"] = "1"
                try:
                    rc_env_off = fh.main(["--manifest", str(manifest), "--cache-dir", str(cache)])
                    self.assertEqual(rc_env_off, 2)
                finally:
                    if prev is None:
                        os.environ.pop("SEPPIA_OFFLINE", None)
                    else:
                        os.environ["SEPPIA_OFFLINE"] = prev
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5.0)

    def test_sha256_mismatch_http_500_and_truncation_cleanup_atomic_tmp(self) -> None:
        payload = b"GGUF-real-payload-1234567890"
        relpath = "tiny/qwen35_2l.gguf"
        route = f"/sfumato-ai/seppia-test-fixtures/resolve/{VALID_SHA40}/{relpath}"
        server, thread, base_url = _start_local_server(
            {
                route: (200, payload),
                f"/sfumato-ai/seppia-test-fixtures/resolve/{VALID_SHA40}/tiny/err500.gguf": (500, b"boom"),
                f"/sfumato-ai/seppia-test-fixtures/resolve/{VALID_SHA40}/tiny/trunc.gguf": (200, payload[:8]),
            }
        )
        try:
            with tempfile.TemporaryDirectory(prefix="seppia_hf_bad_") as td:
                tmp = Path(td)
                cache = tmp / "cache"

                # 1. SHA256 mismatch -> fails and cleans up .tmp.<pid>
                m_sha = tmp / "bad_sha.json"
                _write_manifest(
                    m_sha,
                    revision=VALID_SHA40,
                    relpath=relpath,
                    payload=payload,
                    sha_override="f" * 64,
                )
                with self.assertRaises(fh.FixtureError):
                    fh.fetch_fixtures(m_sha, cache_dir=cache, base_url=base_url, max_retries=1, backoff_base_s=0.01)
                self.assertEqual(list(cache.rglob("*.tmp.*")), [])
                self.assertFalse((cache / VALID_SHA40 / relpath).exists())

                # 2. HTTP 500 -> fails and leaves no tmp file
                m_500 = tmp / "err500.json"
                _write_manifest(m_500, revision=VALID_SHA40, relpath="tiny/err500.gguf", payload=payload)
                with self.assertRaises(fh.FixtureError):
                    fh.fetch_fixtures(m_500, cache_dir=cache, base_url=base_url, max_retries=2, backoff_base_s=0.01)
                self.assertEqual(list(cache.rglob("*.tmp.*")), [])

                # 3. Truncated body -> size mismatch, cleans up tmp file
                m_trunc = tmp / "trunc.json"
                _write_manifest(m_trunc, revision=VALID_SHA40, relpath="tiny/trunc.gguf", payload=payload)
                with self.assertRaises(fh.FixtureError):
                    fh.fetch_fixtures(m_trunc, cache_dir=cache, base_url=base_url, max_retries=1, backoff_base_s=0.01)
                self.assertEqual(list(cache.rglob("*.tmp.*")), [])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5.0)

    def test_rejects_mutable_revision_and_path_traversal(self) -> None:
        payload = b"hello"
        with tempfile.TemporaryDirectory(prefix="seppia_hf_sec_") as td:
            tmp = Path(td)
            for bad_rev in ("main", "HEAD", "v0.8.4", VALID_SHA40.upper(), VALID_SHA40[:-1]):
                m = tmp / "bad_rev.json"
                _write_manifest(m, revision=bad_rev, relpath="a/b.gguf", payload=payload)
                self.assertEqual(fh.main(["--manifest", str(m), "--verify-manifest-only"]), 2)

            for bad_rel in ("../escape.gguf", "a/../b.gguf", "/etc/passwd", "a\\b.gguf", "./a.gguf"):
                m = tmp / "bad_rel.json"
                _write_manifest(m, revision=VALID_SHA40, relpath=bad_rel, payload=payload)
                self.assertEqual(fh.main(["--manifest", str(m), "--verify-manifest-only"]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
