#!/usr/bin/env python3
"""Replay and corrupt an anonymized CUDA allocation trace without requiring a GPU."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate_contract
from check_allocation_trace import (
    StateGeometry,
    Trace,
    default_other_family_count,
    parse_fallback_slab_bytes,
    parse_inkling2_state_geometry,
    read_events,
)

FIXTURE = Path(__file__).resolve().parents[1] / "tests/golden/allocations.trace"
EVENTS = read_events(FIXTURE.read_text(encoding="utf-8"))


def verify(events):
    return Trace(events).verify(4096, (8, 1))


def change(events, index, field, value):
    name, args = events[index]
    events[index] = (name, args[:field] + (value,) + args[field + 1:])


class TestTrace(unittest.TestCase):
    def reject(self, events):
        with self.assertRaises(ValueError):
            verify(events)

    def test_device_capture(self):
        peaks = verify(EVENTS)
        self.assertEqual(len(EVENTS), 566)
        self.assertEqual(peaks["device"]["bytes"], 583008256)
        self.assertEqual(peaks["pinned"]["bytes"], 565248)
        self.assertEqual(peaks["transfer"], {
            "bytes": 29360128, "event": 503,
            "backing_events": [487, 489, 491, 495, 503],
        })

    def test_dynamic_ssot_parsing_and_scaling(self):
        geom = parse_inkling2_state_geometry()
        self.assertEqual(geom.visits, 48)
        self.assertEqual(geom.sliding_visits, 40)
        self.assertEqual(geom.kv_dim, 1024)
        self.assertEqual(geom.hidden, 2304)
        self.assertEqual(default_other_family_count(), len(gate_contract.parse_runtime_families()) - 1)
        self.assertEqual(parse_fallback_slab_bytes(), 16 << 20)

        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "CMakeLists.txt").write_text(
                "set(SEPPIA_RUNTIME_FAMILIES a b c d e f g h)\n", encoding="utf-8"
            )
            self.assertEqual(default_other_family_count(root), 7)

            arch_dir = root / "src" / "models" / "inkling2"
            arch_dir.mkdir(parents=True)
            (arch_dir / "arch.h").write_text(
                "\n".join([
                    "inline constexpr int k_visits = 16;",
                    "inline constexpr int k_sliding_visits = 12;",
                    "inline constexpr int k_kv_heads = 4;",
                    "inline constexpr int k_head_dim = 64;",
                    "inline constexpr int k_hidden = 1024;",
                    "inline constexpr int k_window = 512;",
                    "inline constexpr int k_conv_k = 4;",
                    "inline constexpr int k_page_tokens = 16;",
                ]) + "\n",
                encoding="utf-8",
            )
            custom = parse_inkling2_state_geometry(root)
            self.assertEqual(custom, StateGeometry(16, 12, 4, 64, 1024, 512, 4, 16))
            self.assertEqual(custom.full_visits, 4)
            self.assertEqual(custom.kv_dim, 256)

            heap_dir = root / "src" / "cuda"
            heap_dir.mkdir(parents=True)
            (heap_dir / "heap.cpp").write_text(
                "constexpr std::size_t k_fallback_slab_bytes = std::size_t{32} << 20;\n",
                encoding="utf-8",
            )
            self.assertEqual(parse_fallback_slab_bytes(root), 32 << 20)

    def test_invalid_ssot_or_overrides_fail_closed(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            with self.assertRaises(ValueError):
                parse_inkling2_state_geometry(root)
            with self.assertRaises(ValueError):
                parse_fallback_slab_bytes(root)
            (root / "CMakeLists.txt").write_text("set(SEPPIA_RUNTIME_FAMILIES solo)\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                default_other_family_count(root)
            arch_dir = root / "src" / "models" / "inkling2"
            arch_dir.mkdir(parents=True)
            (arch_dir / "arch.h").write_text("inline constexpr int k_visits = 48;\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_inkling2_state_geometry(root)
        with self.assertRaises(ValueError):
            Trace([], other_family_count=-1)
        with self.assertRaises(ValueError):
            Trace([], fallback_slab_bytes=0)

    def test_missing_repeated_or_failed_calls(self):
        for index, (name, args) in enumerate(EVENTS):
            with self.subTest(event=index + 1, operation=name):
                self.reject(EVENTS[:index] + EVENTS[index + 1:])
                self.reject(EVENTS[:index])
                self.reject(EVENTS[:index + 1] + EVENTS[index:])
                if args:
                    corrupted = EVENTS.copy()
                    change(corrupted, index, 0, 1)
                    self.reject(corrupted)

    def test_order_and_lifetimes(self):
        for index, (left, right) in enumerate(zip(EVENTS, EVENTS[1:])):
            if left != right:
                with self.subTest(event=index + 1):
                    self.reject(EVENTS[:index] + [right, left] + EVENTS[index + 2:])

    def test_each_extent_off_by_one(self):
        fields = {
            "fill": 3, "copy": 3, "pin": 2, "create": 2, "map": 2, "access": 2,
            "reserve": 2, "unreserve": 2, "unmap": 2, "host": 2, "malloc": 2,
            "mmap": 2, "munmap": 2, "truncate": 3, "write": 5,
        }
        for index, (name, args) in enumerate(EVENTS):
            if name in fields:
                field = fields[name]
                for delta in (-1, 1):
                    with self.subTest(event=index + 1, delta=delta):
                        corrupted = EVENTS.copy()
                        change(corrupted, index, field, args[field] + delta)
                        self.reject(corrupted)

    def test_binding_and_access(self):
        fields = {
            "map": (1, 3, 4, 5), "access": (1, 3, 4, 5, 6), "unmap": (1,), "release": (1,),
            "create": (3, 4, 5, 6), "unreserve": (1,), "reserve": (3, 4, 5),
            "fill": (1, 2, 4), "copy": (1, 2, 4, 5), "alias": (2, 3),
            "pin": (1, 3), "unpin": (1,), "unhost": (1,), "free": (1,),
            "write": (1, 2, 3, 4, 6), "mmap": (3, 4, 5), "munmap": (1,),
        }
        for index, (name, args) in enumerate(EVENTS):
            for field in fields.get(name, ()):
                with self.subTest(event=index + 1, field=field):
                    corrupted = EVENTS.copy()
                    change(corrupted, index, field, args[field] + 1)
                    self.reject(corrupted)

    def test_equal_totals(self):
        indexes = {
            name: [i for i, (op, _) in enumerate(EVENTS) if op == name]
            for name in ("fill", "map", "reserve", "mmap", "alias", "copy", "write")
        }
        fills = indexes["fill"]
        reserves = indexes["reserve"]
        maps = indexes["map"]
        for label, first, second, field in (
            ("aliased rings", fills[0], fills[1], 1),
            ("shifted checkpoint", fills[2], fills[7], 1),
            ("wrong retained handle", maps[-1], maps[-2], 4),
            ("different KV split", reserves[0], reserves[1], 2),
            ("wrong upload source", indexes["copy"][-2], indexes["copy"][-1], 2),
            ("different host mapping", indexes["alias"][1], indexes["alias"][0], 1),
        ):
            with self.subTest(case=label):
                corrupted = EVENTS.copy()
                change(corrupted, second, field, EVENTS[first][1][field])
                if label != "aliased rings":
                    change(corrupted, first, field, EVENTS[second][1][field])
                self.reject(corrupted)
        for index, field in ((indexes["mmap"][1], 5), (indexes["write"][0], 2)):
            corrupted = EVENTS.copy()
            change(corrupted, index, field, 2)
            self.reject(corrupted)

    def test_duplicate_live_handle(self):
        corrupted = EVENTS.copy()
        handles = [i for i, (op, _) in enumerate(EVENTS) if op == "create"]
        old = EVENTS[handles[0]][1][1]
        change(corrupted, handles[1], 1, old)
        change(corrupted, handles[1] + 1, 4, old)
        with self.assertRaisesRegex(ValueError, "overlapping handles"):
            verify(corrupted)

    def test_no_evidence(self):
        for events in ([], EVENTS[:1], EVENTS[-1:], [("begin", ()), ("end", ())]):
            self.reject(events)
        for text in ("trace create 0 1 -1", "trace malloc 0 1 18446744073709551616"):
            with self.assertRaises(ValueError):
                read_events(text)


if __name__ == "__main__":
    unittest.main()
