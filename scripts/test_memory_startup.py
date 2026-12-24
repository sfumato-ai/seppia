#!/usr/bin/env python3
"""Parser mutation tests. The release verdict additionally needs the complete production captures."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import check_memory_startup as runner
import memory_layout as layout
import memory_startup as proof

# v0.8.3 4090, both Nemo token streams. Only the repeated padding token is compressed.
IDS = ([1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3,
        9758, 1327, 12281, 10337, 1413, 3351, 5873, 1327, 5830, 1452] + [1263] * 8256 +
       [1010, 16237, 1327, 2715, 1398, 1327, 9056, 1398, 36096, 1320, 12938, 1046, 110870,
        1724, 3827, 1327, 11205, 2715, 1046, 4])
# Shortened observations with addresses and thread IDs normalized.
PREFILL = [{"event": "input", "start": 0, "rows": 8300, "digest": proof.TOKEN_SHA256},
           {"event": "chunk", "dim": 3072, "rows": 8192},
           {"event": "chunk", "dim": 3072, "rows": 108}]
CAPTURE = [{"event": "capture", "thread": 2, "stream": 5},
           {"event": "end", "thread": 2, "stream": 5, "topology": 7},
           {"event": "instantiate", "thread": 2, "topology": 7, "handle": 11}]
UPLOAD = {"event": "upload", "thread": 2, "handle": 11}
DECODE = {"event": "launch", "thread": 2, "handle": 11, "decode": True}
EAGER = {"event": "eager", "thread": 2, "rows": 1}


class MemoryStartupTest(unittest.TestCase):
    def test_exact_cold_dispatch(self):
        self.assertEqual(proof.chunks(PREFILL, IDS), [8192, 108])
        for damaged in (PREFILL[:1], PREFILL[:-1], PREFILL[1:], PREFILL + PREFILL,
                        [dict(PREFILL[0], start=1), *PREFILL[1:]], [dict(PREFILL[0], digest=""), *PREFILL[1:]],
                        [PREFILL[0], dict(PREFILL[1], rows=32), PREFILL[2]],
                        [PREFILL[0], dict(PREFILL[1], dim=3071), PREFILL[2]],
                        [PREFILL[0], dict(PREFILL[1], rows=4096), dict(PREFILL[1], rows=4096), PREFILL[2]]):
            with self.subTest(damaged=damaged), self.assertRaises(ValueError):
                proof.chunks(damaged, IDS)

    def test_decode_capture_does_not_count_as_eager_or_repeated_execution(self):
        captured = [CAPTURE[0], EAGER, *CAPTURE[1:], DECODE]
        self.assertEqual(proof.cold_ops(PREFILL + captured + [DECODE], {}, True, IDS)["replays"], 2)
        self.assertEqual(proof.cold_ops(PREFILL + [EAGER], {}, False, IDS)["eager"], 1)
        for trace, mode in ((captured, False), (captured, True), ([EAGER], True),
                            (captured + [{"event": "destroy", "handle": 11}] + captured, True),
                            (captured + [dict(DECODE, decode=False)], True)):
            with self.subTest(trace=trace, mode=mode), self.assertRaises(ValueError):
                proof.cold_ops(PREFILL + trace, {}, mode, IDS)

    def test_cold_geometry_tied_to_explicit_invocation(self):
        case = runner.cases(runner.COLD)[0]
        flags = dict(zip(case.flags[::2], case.flags[1::2]))
        shape = dict(ctx_tokens=16384, kv_format="fp8", prefill_chunk_tokens=8192, pool_slots=2,
                     checkpoint_slots=0, verify_rows=0, neural_slots=0, suffix_slots=0, mapped_pages=512,
                     reserved_pages=1024, expert_slots=[100] * 28, fetch_slots=[0] * 28,
                     layer_ids=list(layout.NEMO_LAYERS), vram_budget_bytes=None)
        row = dict(stage="committed", generation=1, source_id="8c346400774dec86", snapshot_id=3,
                   shape=shape, completion="acquired")
        layout.shape(row, "nemochonk", flags, "fp8")
        for damaged in (dict(shape, prefill_chunk_tokens=32), dict(shape, prefill_chunk_tokens=8191),
                        dict(shape, checkpoint_slots=1), dict(shape, mapped_pages=511), dict(shape, ctx_tokens=8192)):
            with self.assertRaises(ValueError):
                layout.shape(dict(row, shape=damaged), "nemochonk", flags, "fp8")

    def test_prepared_handle_must_replay_on_actual_worker(self):
        ready = CAPTURE + [UPLOAD, DECODE]
        handles = proof.prepared(ready, 2)
        served = proof.dispatch([DECODE], True, 2, handles, "request")
        self.assertEqual(served["handles"], [11])
        solo = [*CAPTURE[:2], dict(CAPTURE[2], handle=12), dict(UPLOAD, handle=12),
                dict(DECODE, handle=12, decode=False)]
        handles = proof.prepared(ready + solo, 2)
        self.assertEqual(handles, {11})
        for removed in range(len(ready)):
            with self.subTest(removed=removed), self.assertRaises(ValueError):
                proof.prepared(ready[:removed] + ready[removed + 1:], 2)
        cold = proof.prepared(CAPTURE + [UPLOAD], 2, require_replay=False)
        with self.assertRaises(ValueError):
            proof.cold_ops(PREFILL + [DECODE], dict.fromkeys(cold, 0), True, IDS)
        proof.cold_ops(PREFILL + [DECODE, DECODE], dict.fromkeys(cold, 0), True, IDS)
        for stale in ([], [dict(DECODE, thread=1)], [dict(DECODE, handle=12)],
                      [dict(DECODE, decode=False)], [EAGER], [UPLOAD, DECODE], ready):
            with self.subTest(stale=stale), self.assertRaises(ValueError):
                proof.dispatch(stale, True, 2, handles, "request")

    def test_actual_disk_to_dma_ranges(self):
        lookup = {"event": "lookup", "layer": 1, "unique": 6}
        miss = {"event": "miss", "layer": 1, "count": 4}
        read = {"event": "read", "ranges": [(139359414124544, 2310144)]}
        copy = {"event": "dma", "ranges": [(139366064349184, 4608000), (139359414128192, 2304000)]}
        self.assertEqual(proof.expert_paths([lookup, miss, read, copy]),
                         {"gpu_hits": 2, "host_bytes": 4608000, "disk_bytes": 2304000})
        for failure in ([lookup, miss, copy], [lookup, miss, read], [lookup, miss, copy, read],
                        [lookup, dict(miss, layer=2), read, copy], [lookup, dict(miss, count=6), read, copy],
                        [lookup, miss, read, dict(copy, ranges=copy["ranges"][1:])],
                        [lookup, miss, read, dict(copy, ranges=copy["ranges"][:1])]):
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                proof.expert_paths(failure)

    def test_corrupt_observations_and_failed_children(self):
        capture = (
            'memory_probe {"event":"attached","thread":1830853,"pid":1830853}\n'
            'memory_probe {"event":"launch","thread":1832980,"status":0,"decode":true,"handle":11}\n'
            '[Inferior 1 (process 1830853) exited normally]\n'
        )
        self.assertEqual(len(proof.observer(capture)), 2)
        for damaged in (capture.replace('"status":0', '"status":2'), capture.replace("launch", "error"),
                        capture.replace("normally", "abnormally"), capture + capture):
            with self.subTest(damaged=damaged), self.assertRaises(ValueError):
                proof.observer(damaged)

    def test_layout_boundaries_and_retained_ranges(self):
        # Shape from the Qwen4 target header, no native next-token layer in this operation.
        case = next(c for c in runner.cases(runner.STARTUP)
                    if c.slot == runner.SLOTS["qwen4"] and c.variant == "pool-2-1")
        shape = dict(ctx_tokens=4096, kv_format="fp8", prefill_chunk_tokens=4096, pool_slots=2,
                     checkpoint_slots=1, verify_rows=0, neural_slots=0, suffix_slots=0, mapped_pages=256,
                     reserved_pages=256, expert_slots=[8] * 40, fetch_slots=[0] * 40,
                     layer_ids=list(range(40)), vram_budget_bytes=None)
        preview = dict(stage="preview", generation=0, source_id="c001cafe00000001", snapshot_id=3, shape=shape,
                       adjustment="", completion="preview")
        bound = dict(preview, stage="bound", generation=1, completion="acquired", arenas=[dict(id=11, bytes=8192)],
                     observed_owned_bytes=8192, observed_pending_bytes=0)
        base = dict(bound, stage="protected")
        final = dict(bound, stage="committed", shape=dict(shape, expert_slots=[9] * 40))
        observation = dict(worker=2, chunk=4096, active=2, checkpoints=1)
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            runner.write(root / "plan.json", {"layout_v1": preview})
            runner.write(root / "stats0.json", {"kv": dict(format="fp8", mapped_pages=256)})

            def check(first, second, third):
                lines = ["engine: layout_v1 " + json.dumps(row) for row in (first, second, third)]
                lines.insert(1, "memory_probe " + json.dumps(CAPTURE[0]))
                lines.insert(1, "memory_probe " + json.dumps(dict(event="blas", thread=2, device=0)))
                lines.append("seppia serve: ready model=qwen4")
                (root / "server.log").write_text("\n".join(lines))
                return layout.boundaries(root, case, "qwen4", observation)[2]

            actual = check(bound, base, final)
            self.assertEqual((actual["protected_experts"], actual["committed_experts"]), (320, 360))
            for bad in (dict(final, generation=2), dict(final, source_id="other"), dict(final, arenas=[]),
                        dict(final, completion="unresolved"), dict(final, snapshot_id=4),
                        dict(final, arenas=[dict(id=12, bytes=8192)]), dict(final, observed_owned_bytes=8191),
                        dict(final, observed_pending_bytes=1), dict(final, shape=dict(shape, expert_slots=[8] * 39)),
                        dict(final, shape=dict(shape, layer_ids=[0] * 40)),
                        dict(final, shape=dict(shape, expert_slots=[257] * 40))):
                with self.subTest(damaged=bad), self.assertRaises(ValueError):
                    check(bound, base, bad)
            with self.assertRaises(ValueError):
                check(base, bound, final)
            with self.assertRaises(ValueError):
                check(bound, dict(base, shape=final["shape"]), final)

            check(bound, base, final)
            transcript = (root / "server.log").read_text()

            def backed(size):
                alloc = dict(event="alloc", base=11, size=size, thread=1)
                return "memory_backing " + json.dumps(alloc) + "\n" + transcript

            self.assertEqual(layout.check_backing(backed(8192), 2)["arena_bytes"], 8192)
            allocation = backed(8192).splitlines()[0]
            free = "memory_backing " + json.dumps(dict(event="free", base=11, thread=2))
            recycled = backed(8192).splitlines()
            recycled[4:4] = [free, allocation]
            for damaged in (transcript, backed(8191), backed(8193), backed(8192).replace('"base": 11', '"base": 12'),
                            "\n".join(recycled)):
                with self.assertRaises(ValueError):
                    layout.check_backing(damaged, 2)

    def test_seed_ranges_and_published_gauges(self):
        # First Qwen4 base table under --vram-budget 12gb. Plane starts, strides and mapped bytes are observed.
        first = dict(event="map", device=0, handle=1, base=38184943616, size=10485760)
        second = dict(event="map", device=0, handle=2, base=38352715776, size=6291456)
        seed = dict(event="seed", table=11, experts=256, slots=138, live=8, fetch=0,
                    planes=[[38184943616, 1114112], [38352715776, 589824]])
        base = dict(event="base", bank=7, thread=2, layers=[dict(seed, layer=0, floor=8, maximum=138)])
        fill = dict(base, event="fill", layers=[dict(base["layers"][0], maximum=8)])

        def check(*rows):
            log = "\n".join("memory_backing " + json.dumps(row) for row in rows)
            return layout.check_backing(log, 2)

        valid = check(first, second, seed, base, fill)
        self.assertEqual(valid["filled"], {0: (8, 0)})
        for damaged in ((first, seed), (first, second, dict(seed, live=10)), (first, second, seed, base),
                        (first, second, seed, base, dict(fill, bank=8)),
                        (first, second, seed, base, dict(fill, layers=base["layers"])),
                        (first, second, seed, base, dict(first, event="unmap"), fill)):
            with self.subTest(damaged=damaged), self.assertRaises(ValueError):
                check(*damaged)
        with self.assertRaises(ValueError):
            layout.check_gauges({"moe_cache": {"live_slots": 8}, "spill": {"min_layer_live_slots": 137}},
                                {"filled": {0: (137, 0), 1: (138, 0)}})
        hybrid = {"moe_cache": {"live_slots": 239}, "spill": {"min_layer_live_slots": 106}}
        layout.check_gauges(hybrid, {"spill": {0: 133, 1: 106}})
        with self.assertRaises(ValueError):
            layout.check_gauges(hybrid, {"spill": {0: 132, 1: 107}})

    def test_driver_unmap_and_tier_tables(self):
        # DeepSeek layer 0 raw IQ1_S axes and actual resident and fetch backing on the 4090.
        first = dict(event="map", device=0, handle=1, base=12918456320, size=213909504)
        second = dict(event="map", device=0, handle=2, base=13153337344, size=106954752)
        plane = dict(event="plane", owner=7, layer=0, index=0, base=first["base"])
        other = dict(plane, index=1, base=second["base"])
        tier = dict(event="tier", owner=7, layer=0, table=11, experts=384, slots=34, live=34, fetch=12)
        unmap = dict(event="unmap", base=first["base"], size=first["size"], status=0)

        def check(*rows):
            log = "\n".join("memory_backing " + json.dumps(row) for row in rows)
            return layout.check_backing(log, 2)["tier"]

        raw = [first, second, plane, other, tier]
        self.assertEqual(check(*raw), {0: (34, 12)})
        self.assertEqual(check(first, unmap, *raw), {0: (34, 12)})
        self.assertEqual(layout.deepseek_strides(30), (6082560, 3041280))
        for damaged in ([first, dict(unmap, status=1), *raw], [first, dict(unmap, size=1), *raw],
                        [*raw, unmap], [dict(first, size=4608000 * 46 - 1), *raw[1:]],
                        [*raw[:-1], dict(tier, fetch=13)], [*raw[:3], dict(other, base=first["base"]), tier]):
            with self.assertRaises(ValueError):
                check(*damaged)

    def test_archive_cannot_change_identity_or_overwrite_evidence(self):
        cases = runner.cases(runner.STARTUP)
        self.assertEqual(sum(c.variant == "none" for c in cases), 7)
        self.assertEqual(len({c.path for c in cases}), 21)
        self.assertEqual(len({c.path for c in runner.cases(runner.COLD)}), 4)
        with tempfile.TemporaryDirectory() as raw:
            root, build, key = Path(raw) / "archive", {"sha256": "a" * 64}, str(cases[0].path)
            self.assertEqual(runner.remaining(root, build, cases, [key], False), cases[:1])
            (root / key).mkdir(parents=True)
            runner.write(root / key / "result.json", {"case": key, "error": None})
            self.assertEqual(runner.remaining(root, build, cases, [], True), cases[1:])
            for modified, keys in (({}, []), (build, [key]), (build, ["bogus"]), (build, [key, key])):
                with self.subTest(keys=keys), self.assertRaises(ValueError):
                    runner.remaining(root, modified, cases, keys, True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
