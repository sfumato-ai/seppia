#!/usr/bin/env python3
"""CPU checks for the vision workload driver and its evidence rejection paths."""

import base64
import copy
import io
import json
import struct
import tempfile
import threading
import unittest
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import check_vision_workloads as runner
import gate_contract
from vision_workloads import (
    GRIDS,
    Case,
    Grid,
    Image,
    Resize,
    check_identity,
    expected,
    grid_from_dict,
    load_grids,
    matrix,
    verify_wave,
    witness,
)


class Inputs(unittest.TestCase):
    def test_independent_encoder_vectors(self):
        # Decoded width, height, grid columns, rows, visual tokens. The Muse
        # 1440p case catches the old float result of 47 rows at a 48-row edge.
        vectors = (
            ("qwen4", 1920, 1080, (1920, 1080, 60, 34, 2040)),
            ("qwen35", 3840, 2160, (2720, 1530, 85, 48, 4080)),
            ("inkling2", 3840, 2160, (3400, 1913, 85, 48, 4080)),
            ("deepseek", 1920, 1080, (1722, 969, 41, 24, 1010)),
            ("nemochonk", 2560, 1440, (2560, 1440, 55, 31, 1736)),
            ("muse_glimmer", 2560, 1440, (2560, 1440, 85, 48, 4080)),
            ("muse_glimmer", 1440, 2560, (1440, 2560, 48, 85, 4080)),
        )
        for family, w, h, reference in vectors:
            with self.subTest(family=family, w=w):
                result = expected(GRIDS[family], Image(w, h, "red"), 4096)
                self.assertEqual(tuple(result[k] for k in ("width", "height", "cols", "rows", "tokens")),
                                 reference)

    def test_identity_binds_pixels_and_orientation_in_every_family(self):
        for grid in GRIDS.values():
            for n in range(1, 10):
                for delta in (-1, 0, 1):
                    edge = grid.tile * n + delta
                    for chunk in (32, 127, 128, 129, 4096):
                        a, b, c = [expected(grid, image, chunk) for image in (
                            Image(edge, 17, "red"), Image(17, edge, "red"), Image(edge, 17, "blue"))]
                        self.assertEqual((a["cols"], a["rows"]), (b["rows"], b["cols"]))
                        self.assertEqual(len({a["digest"], b["digest"], c["digest"]}), 3)
                        self.assertLessEqual(a["tokens"], grid.cap if grid.policy else chunk)

    def test_wire_fixture(self):
        part = Image(1919, 257, "yellow").part()
        png = base64.b64decode(part["source"]["data"], validate=True)
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(struct.unpack_from(">II", png, 16), (1919, 257))
        self.assertEqual(zlib.decompress(png[41:-16]), (b"\0" + b"\xff\xff\0" * 1919) * 257)

    def test_required_cases(self):
        for chunk in (128, 257, 2048, 4096):
            waves = list(matrix(chunk, 4))
            concurrent = [w for w in waves if w[0].reply_long]
            self.assertEqual([len(w) for w in concurrent], [1, 2, 4, 2, 3, 2])
            self.assertEqual([c.images[0][:2] for c in concurrent[2]],
                             [(40, 40), (1920, 1080), (2560, 1440), (3840, 2160)])
            self.assertEqual([c.images[0][:2] for c in concurrent[4]], [(1919, 257), (257, 1919), (513, 517)])
            self.assertEqual([c.cancel for c in concurrent[-1]], [True, False])
            self.assertEqual([c[:2] for c in waves[2][0].images], [(40, 40), (3840, 2160), (40, 40)])
            self.assertEqual(waves[0], waves[-1])
            self.assertTrue({500, 2048, 16385} <= {w[0].text_tokens for w in waves})
            middle = next(t for t in range(500, 500 + chunk) if t % chunk == 0)
            self.assertEqual([w[0].prompt_tokens for w in waves if w[0].prompt_tokens],
                             [middle - 1, middle, middle + 1])
            self.assertTrue(any(len(w[0].images) > 1 and not w[0].history for w in waves))
            for clients in range(1, 4):
                self.assertEqual(set(map(len, matrix(chunk, clients))), set(range(1, clients + 1)))

    def test_calibration_keeps_real_history_and_fails_closed(self):
        prior = [{"role": "user", "content": [Image(40, 40, "red").part()]},
                 {"role": "assistant", "content": "Red."}]
        case = Case((Image(40, 40, "red"), Image(40, 40, "green")), 500, history=True)
        seen = []

        def count(messages):
            seen.append(len(messages[-1]["content"][-1]["text"].split()))
            return seen[-1] + 35

        item, messages = runner.prepare(case, GRIDS["qwen4"], 512, prior, count)
        self.assertEqual(item["target"], 508)
        self.assertEqual(seen[-1] + 35, 508)
        self.assertEqual(messages[:-1], prior)
        self.assertEqual(len(messages[-1]["content"]), 2)
        for invalid in (False, 0, -1, 42, 100000):
            with self.assertRaises(ValueError):
                runner.prepare(case, GRIDS["qwen4"], 512, prior, lambda _: invalid)

    def test_dynamic_grids_match_runtime_families_and_scale(self):
        shipped = set(gate_contract.parse_runtime_families())
        self.assertEqual(set(GRIDS), shipped)
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "CMakeLists.txt").write_text(
                "set(SEPPIA_RUNTIME_FAMILIES zebra)\n", encoding="utf-8"
            )
            (root / "include" / "seppia").mkdir(parents=True)
            (root / "include" / "seppia" / "vision.h").write_text(
                "struct GridSpec {\n"
                "    int tile_px = 40;\n"
                "    int row_extra_tokens = 0;\n"
                "    int image_extra_tokens = 0;\n"
                "    int max_tokens = 4096;\n"
                "    int max_side_px = 0;\n"
                "    ResizePolicy resize_policy = ResizePolicy::area_u8;\n"
                "};\n",
                encoding="utf-8",
            )
            (root / "src" / "vision").mkdir(parents=True)
            (root / "src" / "vision" / "config.h").write_text(
                "struct Config { static constexpr Config standard_27l() { cfg.patch_px = 16; cfg.merge_size = 2; } };\n",
                encoding="utf-8",
            )
            zdir = root / "src" / "models" / "zebra"
            zdir.mkdir(parents=True)
            (zdir / "arch.h").write_text(
                "inline constexpr int k_vit_patch = 16;\n"
                "inline constexpr int k_vit_merge = 3;\n"
                "inline constexpr vision::GridSpec k_vision_grid{\n"
                "    .tile_px = k_vit_patch * k_vit_merge,\n"
                "    .row_extra_tokens = 2,\n"
                "    .image_extra_tokens = 1,\n"
                "    .max_tokens = 2048,\n"
                "    .max_side_px = 1920,\n"
                "    .resize_policy = vision::ResizePolicy::max_side_deferred_f32,\n"
                "};\n",
                encoding="utf-8",
            )
            loaded = load_grids(root)
            self.assertEqual(loaded, {"zebra": Grid(48, 2048, 2, 1, 1920, Resize.MAX_SIDE)})

            # Missing family vision spec fails closed.
            (zdir / "arch.h").write_text("inline constexpr int k_unrelated = 1;\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_grids(root)

    def test_grid_from_dict_and_unhappy_paths(self):
        self.assertEqual(
            grid_from_dict({
                "tile_px": 28,
                "max_tokens": 3080,
                "row_extra_tokens": 1,
                "image_extra_tokens": 0,
                "max_side_px": 1540,
                "resize_policy": "max_side_deferred_f32",
            }),
            Grid(28, 3080, 1, 0, 1540, Resize.MAX_SIDE),
        )
        self.assertEqual(
            grid_from_dict({"tile": 28, "cap": 4096, "policy": "smart"}),
            Grid(28, 4096, 0, 0, 0, Resize.SMART),
        )
        for bad in (
            "not-a-dict",
            {"tile": 0, "cap": 4096},
            {"tile": 32, "cap": 0},
            {"tile": True, "cap": 4096},
            {"tile": 32, "cap": 4096, "row_extra": -1},
            {"tile": 32, "cap": 4096, "policy": "unknown"},
            {"tile": 32, "cap": 4096, "policy": 99},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                grid_from_dict(bad)  # type: ignore[arg-type]


def sample(width, cancel=False):
    items, trace, finishes = [], [], []
    for i, color in enumerate(("red", "green", "blue", "yellow")[:width]):
        cancelled = cancel and i == 0
        key = str(i) * 64
        case = Case((Image(40, 40, color),), 500, reply_long=True, cancel=cancelled)
        items.append(dict(id=key[:32], case=case, target=504, sent=1, received=35 if cancelled else 80,
                          answer=color if cancelled else color + " 1 2 3 4 5 6 7 8", limit=16,
                          finish="length", usage=dict(prompt_tokens=504, completion_tokens=16),
                          kv=dict(mapped_pages=20), expected=[dict(tokens=4, digest=key)]))
        for start, end in ((0, 256), (256, 504)):
            trace.append(dict(kind="prefill", ns=10 + i + start // 256, epoch=10 + i, key=key,
                              slot=i, images=[[10, 4, key]], start=start, end=end))
        finishes.append(dict(kind="finish", id=key[:32], ns=40 if cancelled else 60 + i, prompt=504, reused=0,
                             generated=8 if cancelled else 16, finish="cancelled" if cancelled else "length",
                             key=key))
    trace.append(dict(kind="decode", slots=list(range(width)), epoch_ids=list(range(10, 10 + width)),
                      start_ns=20, ns=30))
    if cancel:
        trace.extend([finishes.pop(0), dict(kind="decode", slots=[1], epoch_ids=[11], start_ns=45, ns=50)])
    return items, trace + finishes


class Evidence(unittest.TestCase):
    def verify(self, items, events):
        return verify_wave(items, events, 256, dict(mapped_pages=10, reserved_pages=40))

    def test_reject_corrupt_or_unrelated_evidence(self):
        for width in range(1, 5):
            items, events = sample(width)
            self.verify(items, events)
            for i in range(width):
                edits = [
                    ("item", i, dict(answer="purple 1 2 3 4 5 6 7 8")),
                    ("item", i, dict(answer=items[i]["answer"] + " OOPS")),
                    ("item", i, dict(target=503)), ("item", i, dict(received=30)),
                    ("item", i, dict(sent=12 + i)), ("item", i, dict(finish="stop")),
                    ("item", i, dict(expected=[dict(tokens=4, digest="missing")])),
                    ("event", 2 * i, dict(end=250)), ("event", 2 * i, dict(epoch=121)),
                    ("event", 2 * i, dict(slot=131)), ("event", 2 * i, dict(start=1)),
                    ("event", 2 * i + 1, dict(images=[])), ("event", 2 * i + 1, dict(ns=29)),
                    ("event", 2 * width, dict(slots=[s for s in range(width) if s != i])),
                    ("event", 2 * width, dict(start_ns=1)), ("event", 2 * width, dict(ns=75)),
                    ("event", i - width, dict(id="unknown")), ("event", i - width, dict(generated=12)),
                    ("event", i - width, dict(prompt=505)),
                ]
                if width > 1:
                    edits.append(("item", i, dict(id=items[i - 1]["id"])))
                for where, index, change in edits:
                    with self.subTest(width=width, i=i, where=where, change=change):
                        bad_items, bad_events = copy.deepcopy((items, events))
                        (bad_items if where == "item" else bad_events)[index].update(change)
                        with self.assertRaises(ValueError):
                            self.verify(bad_items, bad_events)

    def test_overlap_requires_common_active_slots(self):
        valid = [dict(slot=i, epoch=5+i, begin_ns=1, end_ns=5) for i in range(3)]
        batch = dict(kind="decode", slots=[1, 0, 2], epoch_ids=[6, 5, 7], start_ns=2, ns=4)
        self.assertEqual(witness(valid, [batch]), batch)
        for edit in (dict(epoch=5), dict(slot=0), dict(begin_ns=7, end_ns=11)):
            with self.assertRaises(ValueError):
                witness([*valid[:-1], dict(valid[-1], **edit)], [batch])
        for edit in (dict(slots=[0, 1, 1]), dict(slots=[0, 1, 2, 3]), dict(epoch_ids=[5, 6, 7]),
                     dict(start_ns=4), dict(kind="queued")):
            with self.assertRaises(ValueError):
                witness(valid, [dict(batch, **edit)])

    def test_cancellation_requires_growth_and_survival(self):
        items, events = sample(2, cancel=True)
        self.verify(items, events)
        fixed = dict(mapped_pages=20, reserved_pages=20)
        verify_wave(items, events, 256, fixed, require_growth=False)
        with self.assertRaises(ValueError):
            verify_wave(items, events, 256, fixed, require_growth=True)
        for change in (dict(kv=dict(mapped_pages=10)), dict(kv=dict(mapped_pages=41)),
                       dict(answer=""), dict(received=41)):
            with self.assertRaises(ValueError):
                self.verify([dict(items[0], **change), items[1]], events)
        for change in (dict(finish="stop"), dict(generated=16)):
            with self.assertRaises(ValueError):
                self.verify(items, [*events[:-3], dict(events[-3], **change), *events[-2:]])
        with self.assertRaises(ValueError):
            self.verify(items, [*events[:-2], events[-1]])
        for change in (dict(start_ns=39), dict(ns=66), dict(epoch_ids=[12])):
            with self.assertRaises(ValueError):
                self.verify(items, [*events[:-2], dict(events[-2], **change), events[-1]])

    def test_history_changed_pixels_and_exact_repeats(self):
        items, events = sample(1)
        rows, _ = self.verify(items, events)
        seen = {}
        original = dict(items[0], body_sha256="original")
        check_identity(original, rows[0], seen, [])
        check_identity(original, rows[0], seen, [])
        for change in (dict(answer="orange"), dict(body_sha256="different")):
            with self.assertRaises(ValueError):
                check_identity(dict(original, **change), dict(rows[0], reused=11), seen, [])
        extension = dict(original, case=original["case"]._replace(history=True), body_sha256="next")
        followup = dict(rows[0], images=rows[0]["images"] + [[30, 4, "blue"]])
        check_identity(extension, followup, seen, rows[0]["images"])
        for earlier in ([], [[11, 4, "red"]], [[10, 4, "blue"]]):
            with self.assertRaises(ValueError):
                check_identity(extension, followup, seen, earlier)

    def test_local_http_request_identity_and_refusals(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if "X-Request-Id" in self.headers:
                    self.send_response(200)
                    self.send_header("X-Request-Id", self.headers["X-Request-Id"] if echo else "stale")
                    result = {"usage": {}, "choices": [{"message": {"content": "Red"}, "finish_reason": "stop"}]}
                else:
                    self.send_response(400)
                    part = body["messages"][0]["content"][0]
                    png = base64.b64decode(part["source"]["data"])
                    w, h = struct.unpack_from(">II", png, 16)
                    if off:
                        message = "vision is disabled"
                    elif max(w, h) > 16384:
                        message = "image is not a supported PNG, JPEG, WebP, GIF or BMP file"
                    elif w * h > 1 << 25:
                        message = f"image of {w}x{h} pixels is too large"
                    else:
                        message = "unexpected image"
                    result = {"error": {"message": message}}
                self.end_headers()
                self.wfile.write(json.dumps(result).encode())
                received.append(body)

        received = []
        items, _ = sample(1)
        messages = [{"role": "user", "content": [Image(40, 40, "red").part()]}]
        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            url = f"http://127.0.0.1:{server.server_port}"
            thread = threading.Thread(target=server.serve_forever, args=(0.01,))
            thread.start()
            try:
                for off in (False, True):
                    errors = runner.refusal(url, "model", off)
                    self.assertEqual(len(errors), 1 if off else 2)
                echo = True
                runner.send(url, "model", items[0], messages, "tenant", threading.Barrier(1), None)
                self.assertEqual(items[0]["answer"], "Red")
                echo = False
                with self.assertRaisesRegex(ValueError, "identity"):
                    runner.send(url, "model", items[0], messages, "tenant", threading.Barrier(1), None)
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(received[-2]["messages"], messages)

    def test_terminal_sse_is_never_a_cancellation(self):
        def frame(answer, finish):
            payload = dict(choices=[dict(delta=dict(content=answer), finish_reason=finish)])
            return b"data: " + json.dumps(payload).encode() + b"\n\n"

        first, end = frame("Red", None), b"data: [DONE]\n"
        self.assertEqual(runner.partial(io.BytesIO(first + end), lambda: True), "Red")
        for data in (end, frame("Red", "stop"), frame("", None) + end):
            with self.assertRaises(ValueError):
                runner.partial(io.BytesIO(data), lambda: True)
        with self.assertRaises(ValueError):
            runner.partial(io.BytesIO(first + end), lambda: False)


if __name__ == "__main__":
    unittest.main()
