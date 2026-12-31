#!/usr/bin/env python3
"""Unit and regression tests for memory startup, layout, and GDB probe scripts."""

from __future__ import annotations

import array
import json
import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import check_memory_startup as runner
import gate_contract
import memory_backing_probe as backing_probe
import memory_layout as layout
import memory_probe as probe
import memory_startup as proof

REPO_ROOT = _SCRIPT_DIR.parent

# Deterministic synthetic continuation token stream (len = 8300 > 8192 + 64).
IDS = (
    [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3,
     9758, 1327, 12281, 10337, 1413, 3351, 5873, 1327, 5830, 1452]
    + [1263] * 8256
    + [1010, 16237, 1327, 2715, 1398, 1327, 9056, 1398, 36096, 1320, 12938, 1046, 110870,
       1724, 3827, 1327, 11205, 2715, 1046, 4]
)
IDS_SHA256 = proof.digest(IDS)
PREFILL = [
    {"event": "input", "start": 0, "rows": len(IDS), "digest": IDS_SHA256},
    {"event": "chunk", "dim": 3072, "rows": 8192},
    {"event": "chunk", "dim": 3072, "rows": 108},
]
CAPTURE = [
    {"event": "capture", "thread": 2, "stream": 5},
    {"event": "end", "thread": 2, "stream": 5, "topology": 7},
    {"event": "instantiate", "thread": 2, "topology": 7, "handle": 11},
]
UPLOAD = {"event": "upload", "thread": 2, "handle": 11}
DECODE = {"event": "launch", "thread": 2, "handle": 11, "decode": True}
EAGER = {"event": "eager", "thread": 2, "rows": 1}


def _make_plan(
    *,
    ctx: int = 4096,
    kv_format: str = "fp8",
    chunk: int = 4096,
    pool_slots: int = 2,
    checkpoint_slots: int = 1,
    mapped_pages: int = 256,
    expert_layers: list[dict] | None = None,
    vram_budget_bytes: int | None = None,
    has_spilled: bool = False,
    expert_backing: str = "vram",
    drafter_kind: str = "none",
) -> dict:
    layers = expert_layers if expert_layers is not None else []
    reserved_pages = (ctx + 15) // 16
    shape = {
        "ctx_tokens": ctx,
        "kv_format": kv_format,
        "prefill_chunk_tokens": chunk,
        "pool_slots": pool_slots,
        "checkpoint_slots": checkpoint_slots,
        "verify_rows": 0,
        "neural_slots": 0,
        "suffix_slots": 0,
        "mapped_pages": mapped_pages,
        "reserved_pages": reserved_pages,
        "expert_slots": [entry["primary_vram_slots"] for entry in layers],
        "fetch_slots": [entry.get("fetch_scratch_slots", 0) for entry in layers],
        "layer_ids": [entry["layer"] for entry in layers],
        "vram_budget_bytes": vram_budget_bytes,
    }
    return {
        "is_feasible": True,
        "reject_reason": "",
        "fitted_ctx_tokens": ctx,
        "kv_reserved_pages": reserved_pages,
        "resolved_kv_format": kv_format,
        "checkpoint_slots": checkpoint_slots,
        "has_spilled_experts": has_spilled,
        "expert_backing": expert_backing,
        "spec": {"kind": drafter_kind},
        "expert_layers": layers,
        "layout_v1": {
            "stage": "preview",
            "generation": 0,
            "source_id": "c001cafe00000001",
            "snapshot_id": 3,
            "shape": shape,
            "adjustment": "",
            "completion": "preview",
        },
    }


def _make_stats(
    *,
    model: str = "test-model",
    gpu_name: str = "NVIDIA GeForce RTX 5090",
    cc: int = 120,
    sms: int = 170,
    vram_gib: int = 32,
    ram_gib: int = 128,
    ctx: int = 4096,
    kv_format: str = "fp8",
    mapped_pages: int = 256,
    chunk: int = 4096,
    max_batch: int = 2,
    drafter_kind: str = "none",
) -> dict:
    reserved_pages = (ctx + 15) // 16
    return {
        "model": model,
        "precision": "fp8",
        "kv": {
            "format": kv_format,
            "max_tokens": ctx,
            "used_tokens": 0,
            "mapped_pages": mapped_pages,
            "reserved_pages": reserved_pages,
        },
        "gpu": {
            "name": gpu_name,
            "cc": cc,
            "sms": sms,
            "vram_total_bytes": vram_gib << 30,
        },
        "system": {
            "cpu_name": "AMD EPYC",
            "ram_total_bytes": ram_gib << 30,
            "swap_total_bytes": 0,
        },
        "drafter": {"kind": drafter_kind},
        "active_loras": [],
        "edit": "none",
        "last_request": {"prompt_tokens": 0},
        "batch": {"current": 0, "max": max_batch},
        "prefill_chunk_tokens": chunk,
    }


def _write_logits(path: Path, vocab: int, prompt_ids: list[int], decode_tokens: list[int]) -> None:
    header = json.dumps({
        "vocab_size": vocab,
        "cases": [{"name": "continuation", "prompt_ids": prompt_ids, "decode_tokens": decode_tokens}],
    }).encode("utf-8")
    buf = bytearray(b"SEPLOG1\0")
    buf += struct.pack("<Q", len(header))
    buf += header
    steps = len(decode_tokens)
    for step in range(steps + 1):
        row = array.array("f", [-1.0] * vocab)
        winner = decode_tokens[step] if step < steps else 0
        row[winner] = 5.0
        if sys.byteorder != "little":
            row.byteswap()
        buf += row.tobytes()
    (path / "logits.bin").write_bytes(bytes(buf))


class MemoryStartupTest(unittest.TestCase):
    def test_exact_cold_dispatch_and_dynamic_dims(self):
        self.assertEqual(proof.chunks(PREFILL, IDS), [8192, 108])
        # Works with any positive hidden dim and any chunk size (not locked to 3072 or 8192).
        short_tokens = list(range(1, 601))
        short_trace = [
            {"event": "input", "start": 0, "rows": 600, "digest": proof.digest(short_tokens)},
            {"event": "chunk", "dim": 2048, "rows": 256},
            {"event": "chunk", "dim": 2048, "rows": 256},
            {"event": "chunk", "dim": 2048, "rows": 88},
        ]
        self.assertEqual(proof.chunks(short_trace, short_tokens, chunk=256), [256, 256, 88])
        self.assertEqual(proof.chunks(short_trace, short_tokens, chunk=256, expected_dim=2048), [256, 256, 88])
        with self.assertRaises(ValueError):
            proof.chunks(short_trace, short_tokens, chunk=256, expected_dim=4096)
        # Reject mid-stream hidden dim drift or invalid dim.
        for bad_chunk in (
            [short_trace[0], short_trace[1], dict(short_trace[2], dim=2049), short_trace[3]],
            [short_trace[0], dict(short_trace[1], dim=0), short_trace[2], short_trace[3]],
            [short_trace[0], dict(short_trace[1], dim=-1), short_trace[2], short_trace[3]],
        ):
            with self.assertRaises(ValueError):
                proof.chunks(bad_chunk, short_tokens, chunk=256)
        for damaged in (PREFILL[:1], PREFILL[:-1], PREFILL[1:], PREFILL + PREFILL,
                        [dict(PREFILL[0], start=1), *PREFILL[1:]], [dict(PREFILL[0], digest=""), *PREFILL[1:]],
                        [PREFILL[0], dict(PREFILL[1], rows=32), PREFILL[2]],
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

    def test_logits_dynamic_vocab_and_unhappy_paths(self):
        # Verify multiple model vocab sizes (dense & MoE) without hardcoded VOCAB=262144.
        for vocab, chunk, steps in ((32000, 256, 4), (129280, 512, 6), (200058, 256, 3), (262144, 256, 2)):
            prompt_ids = list(range(10, 10 + chunk + 70))
            decode_tokens = [100 + i for i in range(steps)]
            with tempfile.TemporaryDirectory() as raw:
                cand, ref = Path(raw) / "cand", Path(raw) / "ref"
                cand.mkdir()
                ref.mkdir()
                _write_logits(cand, vocab, prompt_ids, decode_tokens)
                _write_logits(ref, vocab, prompt_ids, decode_tokens)
                got = proof.logits(cand, ref, chunk=chunk, steps=steps)
                self.assertEqual(got, prompt_ids)
                self.assertEqual(proof.read_logits_header(cand)["vocab_size"], vocab)
                with self.assertRaises(ValueError):
                    proof.logits(cand, ref, chunk=chunk, steps=steps, vocab=vocab + 1)
                with self.assertRaises(ValueError):
                    proof.logits(cand, ref, chunk=chunk, steps=steps + 1)
                # Mutate one byte in candidate logits -> fail closed.
                blob = bytearray((cand / "logits.bin").read_bytes())
                blob[-1] ^= 0x01
                (cand / "logits.bin").write_bytes(bytes(blob))
                with self.assertRaises(ValueError):
                    proof.logits(cand, ref, chunk=chunk, steps=steps)

    def test_multi_vram_and_multi_gpu_startup_tiers(self):
        tiers = (
            ("NVIDIA GeForce RTX 4060 Ti", 89, 34, 16, 32, "16gb", None),
            ("NVIDIA GeForce RTX 3090", 86, 82, 24, 64, "24gb", None),
            ("NVIDIA GeForce RTX 5090", 120, 170, 32, 128, None, None),
            ("NVIDIA RTX PRO 6000 Blackwell", 120, 188, 96, 256, None, None),
            ("NVIDIA GeForce RTX 4090", 89, 128, 24, 34, None, 34.0),
        )
        for gpu_name, cc, sms, vram_gib, ram_gib, vram_budget, ram_cap in tiers:
            with self.subTest(gpu=gpu_name, vram_gib=vram_gib):
                flags = ("--drafter", "none", "--ctx", "4096", "--max-batch", "2", "--checkpoint-slots", "1")
                if vram_budget:
                    flags = (*flags, "--vram-budget", vram_budget)
                case = runner.Case("test_slot", "pool-2-1", flags, family="muse_glimmer")
                plan = _make_plan(
                    ctx=4096,
                    pool_slots=2,
                    checkpoint_slots=1,
                    vram_budget_bytes=proof.parse_vram_budget_bytes(vram_budget),
                )
                stats = _make_stats(
                    model="muse_glimmer",
                    gpu_name=gpu_name,
                    cc=cc,
                    sms=sms,
                    vram_gib=vram_gib,
                    ram_gib=ram_gib,
                    max_batch=2,
                )
                log = (
                    "engine: batch pool slots=2 ckpt=1 verify_rows=0 neural=0 suffix=0\n"
                    "seppia serve: ready model=muse_glimmer ok\n"
                )
                hw = {"gpu_name": gpu_name, "cc": f"{cc // 10}.{cc % 10}", "vram_gib": vram_gib}
                with tempfile.TemporaryDirectory() as raw:
                    root = Path(raw)
                    runner.write(root / "plan.json", plan)
                    runner.write(root / "stats0.json", stats)
                    out = proof.startup(
                        root, case, log, candidate=True, hardware=hw, expected_ram_cap_gib=ram_cap
                    )
                    self.assertEqual((out["active"], out["checkpoints"]), (2, 1))
                    # Explicit wrong RAM cap fails closed.
                    with self.assertRaises(ValueError):
                        proof.startup(
                            root, case, log, candidate=True, hardware=hw, expected_ram_cap_gib=ram_gib + 8
                        )
                    # Mismatched GPU CC or name fails closed.
                    with self.assertRaises(ValueError):
                        proof.startup(
                            root, case, log, candidate=True, hardware={**hw, "cc": cc + 1}
                        )
                    with self.assertRaises(ValueError):
                        proof.startup(
                            root, case, log, candidate=True, hardware={**hw, "gpu_name": "Wrong GPU"}
                        )

    def test_dense_and_moe_geometry_from_plan_and_unhappy_paths(self):
        # 1. Dense model (0 expert layers)
        dense_plan = _make_plan(ctx=4096, expert_layers=[])
        dense_geom = layout.geometry_from_plan(dense_plan)
        self.assertFalse(dense_geom.is_moe)
        self.assertEqual(dense_geom.layer_ids, ())
        layout.shape(dense_plan["layout_v1"], dense_geom, {"--ctx": "4096"}, "fp8")

        # 2. Sparse non-contiguous MoE (e.g. arbitrary layer IDs + spilled + explicit VRAM budget)
        sparse_layers = [
            {"layer": lid, "primary_vram_slots": 96, "peer_vram_slots": 0, "ram_slots": 416,
             "nvme_slots": 0, "fetch_scratch_slots": 0, "is_elastic": True}
            for lid in (2, 5, 9, 14)
        ]
        sparse_plan = _make_plan(
            ctx=16384, chunk=8192, mapped_pages=512, checkpoint_slots=0,
            expert_layers=sparse_layers, vram_budget_bytes=16 << 30, has_spilled=True,
        )
        sparse_geom = layout.geometry_from_plan(sparse_plan, checkpoint_meta={"num_experts_per_tok": 10})
        self.assertTrue(sparse_geom.is_moe)
        self.assertEqual(sparse_geom.layer_ids, (2, 5, 9, 14))
        self.assertEqual(sparse_geom.experts_per_layer[5], 512)
        self.assertEqual(sparse_geom.min_active_experts, 10)
        flags = {"--ctx": "16384", "--prefill-chunk": "8192", "--checkpoint-slots": "0", "--vram-budget": "16gb"}
        layout.shape(sparse_plan["layout_v1"], sparse_geom, flags, "fp8")
        # Mismatched VRAM budget fails closed.
        with self.assertRaises(ValueError):
            layout.shape(sparse_plan["layout_v1"], sparse_geom, {**flags, "--vram-budget": "24gb"}, "fp8")

        # 3. Fully resident MoE (e.g. inkling2-style) enforces full residency on resident_only_layers.
        res_layers = [
            {"layer": i, "primary_vram_slots": 128, "peer_vram_slots": 0, "ram_slots": 0,
             "nvme_slots": 0, "fetch_scratch_slots": 0, "is_elastic": False}
            for i in range(6)
        ]
        res_plan = _make_plan(ctx=4096, expert_layers=res_layers)
        res_geom = layout.geometry_from_plan(res_plan)
        self.assertEqual(res_geom.resident_only_layers, frozenset(range(6)))
        partial_record = dict(
            res_plan["layout_v1"],
            shape=dict(res_plan["layout_v1"]["shape"], expert_slots=[127] + [128] * 5),
        )
        with self.assertRaises(ValueError):
            layout.shape(partial_record, res_geom, {"--ctx": "4096"}, "fp8")

        # 4. NVMe tiered MoE (generic, arbitrary layer/expert counts, NOT hardcoded to 40/384).
        nvme_layers = [
            {"layer": i, "primary_vram_slots": 20, "peer_vram_slots": 0, "ram_slots": 40,
             "nvme_slots": 100, "fetch_scratch_slots": 8, "is_elastic": False}
            for i in range(12)
        ]
        nvme_plan = _make_plan(ctx=4096, expert_layers=nvme_layers, expert_backing="nvme")
        nvme_geom = layout.geometry_from_plan(nvme_plan)
        self.assertEqual(nvme_geom.nvme_layers, frozenset(range(12)))
        self.assertTrue(proof.uses_nvme_tier(nvme_plan))
        self.assertFalse(proof.uses_nvme_tier(dense_plan))

        # 5. Unhappy plan geometries fail closed.
        for bad_plan in (
            {"expert_layers": [{"layer": 0, "primary_vram_slots": 0}]},
            {"expert_layers": [{"layer": 0, "primary_vram_slots": 8}, {"layer": 0, "primary_vram_slots": 8}]},
            {"expert_layers": [{"layer": -1, "primary_vram_slots": 8}]},
            {"layout_v1": {"shape": {"layer_ids": [0, 1], "vram_budget_bytes": 0}},
             "expert_layers": [{"layer": 0, "primary_vram_slots": 8}]},
            {"layout_v1": {"shape": {"layer_ids": [99]}},
             "expert_layers": [{"layer": 0, "primary_vram_slots": 8}]},
        ):
            with self.subTest(bad_plan=bad_plan), self.assertRaises(ValueError):
                layout.geometry_from_plan(bad_plan)

    def test_geometry_from_checkpoint_dense_moe_and_invalid(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            dense_dir = root / "dense"
            dense_dir.mkdir()
            (dense_dir / "config.json").write_text(json.dumps({
                "num_hidden_layers": 52, "vocab_size": 202048, "hidden_size": 6656,
            }), encoding="utf-8")
            self.assertEqual(layout.geometry_from_checkpoint(dense_dir), {
                "num_layers": 52, "vocab_size": 202048, "hidden_size": 6656,
                "num_experts": 0, "num_experts_per_tok": 0,
            })

            moe_cfg = root / "moe_config.json"
            moe_cfg.write_text(json.dumps({
                "text_config": {
                    "num_hidden_layers": 40, "vocab_size": 151936, "hidden_size": 2048,
                    "num_experts": 256, "num_experts_per_tok": 8,
                },
            }), encoding="utf-8")
            self.assertEqual(layout.geometry_from_checkpoint(moe_cfg), {
                "num_layers": 40, "vocab_size": 151936, "hidden_size": 2048,
                "num_experts": 256, "num_experts_per_tok": 8,
            })

            for bad in (
                {"num_hidden_layers": 0, "vocab_size": 100, "hidden_size": 64},
                {"num_hidden_layers": 4, "vocab_size": 100, "hidden_size": 64,
                 "num_experts": 4, "num_experts_per_tok": 8},
            ):
                bad_path = root / "bad.json"
                bad_path.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    layout.geometry_from_checkpoint(bad_path)
            with self.assertRaises(ValueError):
                layout.geometry_from_checkpoint(root / "nonexistent")

    def test_cold_geometry_tied_to_explicit_invocation(self):
        case = runner.cases(runner.COLD, families=["nemochonk"])[0]
        flags = dict(zip(case.flags[::2], case.flags[1::2]))
        layer_ids = (3, 4, 5, 7, 8)
        geom = layout.ModelGeometry(
            layer_ids=layer_ids,
            experts_per_layer={lid: 512 for lid in layer_ids},
            min_active_experts=10,
        )
        shape = dict(ctx_tokens=16384, kv_format="fp8", prefill_chunk_tokens=8192, pool_slots=2,
                     checkpoint_slots=0, verify_rows=0, neural_slots=0, suffix_slots=0, mapped_pages=512,
                     reserved_pages=1024, expert_slots=[100] * len(layer_ids),
                     fetch_slots=[0] * len(layer_ids), layer_ids=list(layer_ids), vram_budget_bytes=None)
        row = dict(stage="committed", generation=1, source_id="8c346400774dec86", snapshot_id=3,
                   shape=shape, completion="acquired")
        layout.shape(row, geom, flags, "fp8")
        for damaged in (dict(shape, prefill_chunk_tokens=32), dict(shape, prefill_chunk_tokens=8191),
                        dict(shape, checkpoint_slots=1), dict(shape, mapped_pages=511), dict(shape, ctx_tokens=8192)):
            with self.assertRaises(ValueError):
                layout.shape(dict(row, shape=damaged), geom, flags, "fp8")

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
        case = next(c for c in runner.cases(runner.STARTUP)
                    if c.family == "qwen4" and c.variant == "pool-2-1")
        layers = [
            {"layer": i, "primary_vram_slots": 8, "peer_vram_slots": 0, "ram_slots": 248,
             "nvme_slots": 0, "fetch_scratch_slots": 0, "is_elastic": True}
            for i in range(40)
        ]
        plan = _make_plan(ctx=4096, chunk=4096, pool_slots=2, checkpoint_slots=1,
                          mapped_pages=256, expert_layers=layers)
        preview = plan["layout_v1"]
        shape = preview["shape"]
        bound = dict(preview, stage="bound", generation=1, completion="acquired",
                     arenas=[dict(id=11, bytes=8192)], observed_owned_bytes=8192, observed_pending_bytes=0)
        base = dict(bound, stage="protected")
        final = dict(bound, stage="committed", shape=dict(shape, expert_slots=[9] * 40))
        observation = dict(worker=2, chunk=4096, active=2, checkpoints=1)
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            runner.write(root / "plan.json", plan)
            runner.write(root / "stats0.json", {"kv": dict(format="fp8", mapped_pages=256)})

            def check(first, second, third):
                lines = ["engine: layout_v1 " + json.dumps(row) for row in (first, second, third)]
                lines.insert(1, "memory_probe " + json.dumps(CAPTURE[0]))
                lines.insert(1, "memory_probe " + json.dumps(dict(event="blas", thread=2, device=0)))
                lines.append("seppia serve: ready model=qwen4")
                (root / "server.log").write_text("\n".join(lines))
                return layout.boundaries(root, case, None, observation)[2]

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

    def test_driver_unmap_and_dynamic_tier_tables(self):
        # Dynamic tier table with arbitrary layer index (55 >= 40), arbitrary expert count (160 != 384),
        # and observed live strides (no hardcoded deepseek_strides).
        strides = [4608000, 2304000]
        first = dict(event="map", device=0, handle=1, base=12918456320, size=strides[0] * 46)
        second = dict(event="map", device=0, handle=2, base=13153337344, size=strides[1] * 46)
        plane = dict(event="plane", owner=7, layer=55, index=0, base=first["base"])
        other = dict(plane, index=1, base=second["base"])
        tier = dict(event="tier", owner=7, layer=55, table=11, experts=160, slots=34, live=34, fetch=12,
                    strides=strides)
        unmap = dict(event="unmap", base=first["base"], size=first["size"], status=0)
        geom = layout.ModelGeometry(layer_ids=(55,), experts_per_layer={55: 160}, nvme_layers=frozenset({55}))

        def check(*rows, geometry=geom):
            log = "\n".join("memory_backing " + json.dumps(row) for row in rows)
            return layout.check_backing(log, 2, geometry=geometry)["tier"]

        raw = [first, second, plane, other, tier]
        self.assertEqual(check(*raw), {55: (34, 12)})
        self.assertEqual(check(first, unmap, *raw), {55: (34, 12)})
        # Reject missing strides, wrong expert geometry, insufficient mapped bytes, or aliased planes.
        for damaged in (
            [first, dict(unmap, status=1), *raw],
            [first, dict(unmap, size=1), *raw],
            [*raw, unmap],
            [dict(first, size=strides[0] * 46 - 1), *raw[1:]],
            [*raw[:-1], dict(tier, fetch=13)],
            [*raw[:-1], {k: v for k, v in tier.items() if k != "strides"}],
            [*raw[:-1], dict(tier, experts=384)],
            [*raw[:3], dict(other, base=first["base"]), tier],
        ):
            with self.assertRaises(ValueError):
                check(*damaged)

    def test_all_shipped_families_covered_in_startup_pool_and_cold(self):
        shipped = gate_contract.parse_runtime_families()
        startup_cases = runner.cases(runner.STARTUP)
        cold_cases = runner.cases(runner.COLD)
        for family in shipped:
            fam_startup = {c.variant for c in startup_cases if c.family == family}
            self.assertEqual(
                fam_startup,
                {"none", "eager", "two", "pool-1-1", "pool-2-1", "pool-2-0"},
                f"family {family} missing startup/pool variants: {fam_startup}",
            )
            fam_cold = {c.variant for c in cold_cases if c.family == family}
            self.assertEqual(fam_cold, {"off", "on"}, f"family {family} missing cold variants: {fam_cold}")
        self.assertEqual(len({c.path for c in startup_cases}), 6 * len(shipped))
        self.assertEqual(len({c.path for c in cold_cases}), 2 * len(shipped))
        # Subset filtering + explicit VRAM budget + configurable drafter forwarding.
        subset = runner.cases(
            runner.STARTUP, families=["inkling2", "muse_glimmer"], vram_budget="16gb", drafter="auto"
        )
        self.assertEqual({c.family for c in subset}, {"inkling2", "muse_glimmer"})
        self.assertTrue(all("--vram-budget" in c.flags and "16gb" in c.flags for c in subset))
        self.assertTrue(all("--drafter" in c.flags and "auto" in c.flags for c in subset))

        with tempfile.TemporaryDirectory() as raw:
            root, build, key = Path(raw) / "archive", {"sha256": "a" * 64}, str(startup_cases[0].path)
            self.assertEqual(runner.remaining(root, build, startup_cases, [key], False), startup_cases[:1])
            (root / key).mkdir(parents=True)
            runner.write(root / key / "result.json", {"case": key, "error": None})
            self.assertEqual(runner.remaining(root, build, startup_cases, [], True), startup_cases[1:])
            for modified, keys in (({}, []), (build, [key]), (build, ["bogus"]), (build, [key, key])):
                with self.subTest(keys=keys), self.assertRaises(ValueError):
                    runner.remaining(root, modified, startup_cases, keys, True)

    def test_probe_symbols_match_live_src_and_ban_retired_symbols(self):
        retired = (
            "seppia::model::MoeCache::fill",
            "seppia::models::ExpertTier::",
            "seppia::models::SpillMoe::",
            "seppia::models::nemochonk::kernels_nc::",
            "seppia::cuda::VmmChunk::map\"",
            "seppia::engine::Loop::worker_main",
        )
        for script_name in (
            "memory_probe.py",
            "memory_backing_probe.py",
            "memory_startup.py",
            "memory_layout.py",
            "check_memory_startup.py",
        ):
            text = (_SCRIPT_DIR / script_name).read_text(encoding="utf-8")
            for sym in retired:
                self.assertNotIn(sym, text, f"retired symbol {sym!r} found in {script_name}")

        # Every C++ symbol probed by memory_probe.py and memory_backing_probe.py must exist in live src/.
        src_dir = REPO_ROOT / "src"
        src_corpus = "\n".join(
            p.read_text(encoding="utf-8", errors="replace")
            for p in src_dir.rglob("*")
            if p.suffix in (".h", ".hpp", ".cpp", ".cu", ".cuh")
        )
        all_syms = probe.all_probe_symbols() + backing_probe.all_backing_symbols()
        for sym in all_syms:
            if not sym.startswith("seppia::"):
                continue
            base = sym.split("(", 1)[0]
            parts = base.split("::")
            method = parts[-1]
            owner = parts[-2]
            ns_tail = "::".join(parts[1:-1])
            with self.subTest(symbol=sym):
                # Verify method/function definition exists AND owning class/namespace exists in src/.
                self.assertRegex(
                    src_corpus,
                    rf"\b{re.escape(method)}\s*\(",
                    f"probed method {method!r} for {sym!r} not found in src/",
                )
                self.assertTrue(
                    owner in src_corpus or ns_tail in src_corpus,
                    f"owning scope {owner!r} for {sym!r} not found in src/",
                )

        # Exact typed overload signatures must match live C++ typedefs (Bf16, float*, CUstream_st*, const).
        types_h = (REPO_ROOT / "include" / "seppia" / "types.h").read_text(encoding="utf-8")
        self.assertIn("using Stream = CUstream_st*;", types_h)
        self.assertRegex(types_h, r"\bstruct\s+(?:alignas\(\d+\)\s+)?Bf16\b")
        probe_syms = set(probe.all_probe_symbols())
        self.assertIn(
            "seppia::nn::Embedding::forward(seppia::nn::Ctx&, int const*, int, seppia::nn::Tensor<seppia::Bf16>) const",
            probe_syms,
        )
        self.assertIn(
            "seppia::nn::Embedding::forward_host(seppia::nn::Ctx&, std::span<int const, 18446744073709551615ul>, seppia::nn::Tensor<seppia::Bf16>) const",
            probe_syms,
        )
        self.assertIn(
            "seppia::kernels::dense::embed(long const*, int, seppia::weights::Dense const&, float const*, float*, seppia::gpu::Paths const&, CUstream_st*)",
            probe_syms,
        )
        self.assertFalse(any("Tensor<__nv_bfloat16>" in s for s in probe_syms))

        # Prefill symbols must cover every runtime family dynamically.
        shipped = gate_contract.parse_runtime_families()
        self.assertEqual(
            probe.family_prefill_symbols(),
            tuple(f"seppia::models::{f}::Model::prefill" for f in shipped),
        )

        # Decode stack detection must recognize every model family's step wrapper and exclude samplers.
        for frame in (
            "seppia::models::muse_glimmer::Model::run_or_replay_step(...)",
            "seppia::models::qwen4::Model::run_step_graph(...)",
            "seppia::models::nemochonk::Model::run_step_graphed(...)",
            "seppia::models::deepseek::Model::run_step_impl(int, bool, bool)",
            "seppia::models::inkling2::Model::run_step(int)",
        ):
            self.assertTrue(probe.is_decode_stack([frame]), f"missed decode frame {frame}")
            self.assertFalse(probe.is_decode_stack(["seppia::nn::SlotSampler::sample()", frame]))
            self.assertFalse(probe.is_decode_stack(["seppia::nn::Sampler::sample()", frame]))

    def test_generic_embed_probe_routing(self):
        emitted: list[tuple[str, dict]] = []
        orig_log, orig_frames = probe.log, probe.frames
        try:
            probe.log = lambda ev, **kw: emitted.append((ev, kw))

            # DeepSeek prefill emits chunk; DeepSeek decode is skipped (handled by deepseek_forward).
            probe.frames = lambda: iter(["seppia::models::deepseek::Model::prefill_one()"])
            probe._emit_generic_embed(8192, 4096, None)
            self.assertEqual(emitted, [("chunk", {"rows": 8192, "dim": 4096})])

            emitted.clear()
            probe.frames = lambda: iter(["seppia::models::deepseek::Model::run_step_impl()"])
            probe._emit_generic_embed(1, 4096, None)
            self.assertEqual(emitted, [])

            # Nemochonk is skipped (handled by wide_res_init).
            probe.frames = lambda: iter(["seppia::models::nemochonk::Model::prefill()"])
            probe._emit_generic_embed(8192, 3072, None)
            self.assertEqual(emitted, [])

            # forward_host (allow_eager=False) emits chunk on prefill, never eager on graphed decode.
            probe.frames = lambda: iter(["seppia::models::muse_glimmer::Model::prefill()"])
            probe._emit_generic_embed(4096, 6656, None, allow_eager=False)
            self.assertEqual(emitted, [("chunk", {"rows": 4096, "dim": 6656})])

            emitted.clear()
            probe.frames = lambda: iter(["seppia::models::muse_glimmer::Model::step_batch()"])
            probe._emit_generic_embed(1, 6656, None, allow_eager=False)
            self.assertEqual(emitted, [])

            # Generic device Embedding::forward emits eager on 1-row decode.
            probe._emit_generic_embed(1, 6656, None, allow_eager=True)
            self.assertEqual(emitted, [("eager", {"rows": 1})])
        finally:
            probe.log, probe.frames = orig_log, orig_frames

    def test_vram_budget_and_cc_parsers_unhappy_paths(self):
        self.assertEqual(proof.parse_vram_budget_bytes("16gb"), 16 << 30)
        self.assertEqual(proof.parse_vram_budget_bytes("24G"), 24 << 30)
        self.assertEqual(proof.parse_vram_budget_bytes("512mb"), 512 << 20)
        self.assertEqual(proof.parse_vram_budget_bytes(None), None)
        for bad in ("0gb", "-16gb", "bogus", "", 0, -1, True):
            with self.assertRaises(ValueError):
                proof.parse_vram_budget_bytes(bad)  # type: ignore[arg-type]

        self.assertEqual(proof.parse_cc("8.9"), 89)
        self.assertEqual(proof.parse_cc("sm_120a"), 120)
        self.assertEqual(proof.parse_cc(86), 86)
        self.assertIsNone(proof.parse_cc("unknown"))
        self.assertIsNone(proof.parse_cc(True))


if __name__ == "__main__":
    unittest.main(verbosity=2)
