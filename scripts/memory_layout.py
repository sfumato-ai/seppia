"""Reconcile versioned startup boundaries with observed worker operations and source geometry."""

from __future__ import annotations

import bisect
import json
import re
from pathlib import Path

from memory_startup import events, read, require

# Target expert axes from the seven raw source headers. Draft tensors are excluded by --drafter none.
NEMO_LAYERS = (3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37)
EXPERTS = {
    "nemochonk": (NEMO_LAYERS, 512, 10),
    "inkling2": (range(24), 128, 8),
    "qwen35": (range(40), 256, 8),
    "qwen4": (range(40), 256, 8),
    "deepseek": (range(40), 384, 6),
    "muse_glimmer": ((), 0, 0),
}


def valid_count(value, low=0, high=2**64 - 1) -> bool:
    return type(value) is int and low <= value <= high


def shape(record: dict, family: str, flags: dict, kv_format: str) -> dict:
    stage, result = record["stage"], record["shape"]
    ctx = int(flags["--ctx"])
    ids, experts, routed = EXPERTS[family]
    require(re.fullmatch(r"[a-f0-9]{16}", record["source_id"]) and int(record["source_id"], 16) and
            valid_count(record["snapshot_id"], 1), f"{stage}: missing source or snapshot")
    require(record["completion"] == ("preview" if stage == "preview" else "acquired"),
            f"{stage}: unresolved acquisition")
    require(result["ctx_tokens"] == ctx and result["kv_format"] == kv_format and
            result["reserved_pages"] == ctx // 16 and valid_count(result["mapped_pages"], 1, ctx // 16) and
            result["verify_rows"] == result["neural_slots"] == result["suffix_slots"] == 0 and
            result["vram_budget_bytes"] is None, f"{stage}: wrong fixed layout")
    for option, field, minimum in (("--max-batch", "pool_slots", 1), ("--checkpoint-slots", "checkpoint_slots", 0),
                                   ("--prefill-chunk", "prefill_chunk_tokens", 1)):
        require(valid_count(result[field], minimum) and
                (option not in flags or result[field] == int(flags[option])), f"{stage}: wrong {field}")
    require(result["prefill_chunk_tokens"] <= 16 * result["mapped_pages"],
            f"{stage}: first chunk exceeds the initial KV mapping")
    slots, fetch = result["expert_slots"], result["fetch_slots"]
    require(result["layer_ids"] == list(ids) and all(valid_count(i) for i in result["layer_ids"])
            and len(ids) == len(slots) == len(fetch),
            f"{stage}: wrong source layer IDs or count")
    for layer, resident, scratch in zip(ids, slots, fetch):
        require(valid_count(resident) and valid_count(scratch) and routed <= resident + scratch <= experts,
                f"{stage}: invalid expert backing for layer {layer}")
        if family == "inkling2":
            require(resident == experts and not scratch, f"{stage}: incomplete resident layer {layer}")
    return result


def arenas(record: dict) -> dict[int, int]:
    raw = record["arenas"]
    sizes = {a["id"]: a["bytes"] for a in raw}
    require(len(sizes) == len(raw) and all(valid_count(i, 1) and valid_count(n, 1) for i, n in sizes.items()),
            f"{record['stage']}: invalid or duplicated arena")
    require(valid_count(record["observed_owned_bytes"], max(sum(sizes.values()), 1))
            and record["observed_pending_bytes"] == 0, f"{record['stage']}: unbacked arena or pending work")
    return sizes


def boundaries(path: Path, case, family: str, report: dict) -> tuple[dict, dict, dict]:
    flags = dict(zip(case.flags[::2], case.flags[1::2]))
    preview = read(path, "plan")["layout_v1"]
    require(preview["stage"] == "preview" and preview["generation"] == 0, "missing dry-run preview")
    kv = read(path, "stats0")["kv"]
    dry = shape(preview, family, flags, kv["format"])
    log = (path / "server.log").read_text()
    before = log.partition("seppia serve: ready model=")[0]
    marker = "engine: layout_v1 "
    records = [json.loads(line.partition(marker)[2]) for line in before.splitlines() if marker in line]
    require([e["stage"] for e in records] == ["bound", "protected", "committed"] and log.count(marker) == 3,
            "missing or misordered startup boundaries")
    generation = records[0]["generation"]
    require(valid_count(generation, 1) and all(e["generation"] == generation and
            e["source_id"] == preview["source_id"] and e["snapshot_id"] == records[0]["snapshot_id"]
            for e in records), "unstable source, snapshot or generation")
    bound, base, final = [shape(e, family, flags, kv["format"]) for e in records]
    bound_arenas, protected, committed = map(arenas, records)
    require(protected and bound_arenas.items() <= protected.items() and protected == committed,
            "protected arena was absent, moved or resized during fill")
    for key in ("prefill_chunk_tokens", "pool_slots", "checkpoint_slots", "mapped_pages", "fetch_slots"):
        if dry[key] != bound[key]:
            require(preview["snapshot_id"] != records[0]["snapshot_id"] and
                    (records[0].get("adjustment") or preview["adjustment"]), f"unexplained {key} change")
    require(bound["expert_slots"] == base["expert_slots"] and
            bound["fetch_slots"] == base["fetch_slots"] == final["fetch_slots"] and
            all(a <= b for a, b in zip(base["expert_slots"], final["expert_slots"])),
            "expert counts changed before fill or shrank below the protected count")
    for key in ("pool_slots", "checkpoint_slots", "mapped_pages"):
        require(bound[key] == base[key] == final[key], f"{key} changed before publication")
    require(bound["prefill_chunk_tokens"] == base["prefill_chunk_tokens"] == final["prefill_chunk_tokens"]
            == report["chunk"] and final["pool_slots"] == report["active"] and
            final["checkpoint_slots"] == report["checkpoints"] and final["mapped_pages"] == kv["mapped_pages"],
            "published shape differs from serving state")
    opening, preparation, fill, publication = before.split(marker)
    operations = {"blas", "capture", "instantiate", "upload", "launch", "input", "eager", "lookup"}

    def activity(text):
        return [e for e in events(text) if e["thread"] == report["worker"] and e["event"] in operations]

    prepared = activity(preparation)
    require(any(e["event"] != "blas" for e in prepared) and
            sum(e["event"] == "blas" for e in prepared) == 1 and not activity(opening) and not activity(publication),
            "worker activity outside startup boundaries")
    if activity(fill):
        require(final["expert_slots"] and all(n == EXPERTS[family][1] for n in final["expert_slots"])
                and not any(final["fetch_slots"]), "second worker preparation without full residency")
    return base, final, {"generation": generation, "arenas": len(protected),
                         "protected_bytes": sum(protected.values()), "protected_experts": sum(base["expert_slots"]),
                         "committed_experts": sum(final["expert_slots"])}


def check_layout(path: Path, case, family: str, report: dict) -> dict:
    base, final, summary = boundaries(path, case, family, report)
    trace = check_backing((path / "server.log").read_text(), report["worker"])
    require(trace.pop("complete"), "incomplete startup backing observation")
    require(all(stage == "protected" for stage in trace.pop("fill_stages")), "fill outside protected interval")
    check_gauges(read(path, "stats0"), trace)
    require(trace["arena_bytes"] == summary["protected_bytes"], "missing protected arena backing")
    # The CLI presents the cache upper bound. Only actual layer tables can justify a smaller live floor.
    dry = read(path, "plan")["layout_v1"]["shape"]
    capacities = trace.pop("capacities")
    require([capacities.get(layer, n) for layer, n in zip(base["layer_ids"], base["expert_slots"])]
            == dry["expert_slots"], "CLI cache bound disagrees with acquired capacity")
    for key, actual in (("base", base), ("filled", final)):
        counts = trace.pop(key)
        for layer, count, fetch in zip(actual["layer_ids"], actual["expert_slots"], actual["fetch_slots"]):
            if layer in counts or (family in ("qwen4", "qwen35") and count < EXPERTS[family][1]):
                require(counts.get(layer) == (count, fetch), f"{key}: wrong live slots for layer {layer}")
        require(counts.keys() <= set(actual["layer_ids"]), "unknown source layer in fill")
    spill = trace.pop("spill")
    if family == "nemochonk" and not capacities and any(n < EXPERTS[family][1] for n in base["expert_slots"]):
        require([spill[i] for i in range(len(spill))] == base["expert_slots"] == final["expert_slots"],
                "wrong spill residency")
    tier = trace.pop("tier")
    if family == "deepseek":
        for record in base, final:
            expected = dict(zip(record["layer_ids"], zip(record["expert_slots"], record["fetch_slots"])))
            require(tier == expected, "tier tables disagree with published residency and fetch counts")
        trace["tier_layers"] = len(tier)
    return {**summary, **trace}


def deepseek_strides(layer: int) -> tuple[int, int]:
    # Raw IQ1_S (50 bytes/block) and IQ2_XXS (66) axes from all five GGUF shards.
    blocks = 5120 * 2304 // 256
    gate_up = 66 if 30 <= layer <= 34 or layer == 39 else 50
    return 2 * blocks * gate_up, blocks * (66 if layer >= 20 else 50)


def check_gauges(stats: dict, trace: dict) -> None:
    spill = trace.get("spill", {})
    counts = list(spill.values()) or [count for count, _ in trace["filled"].values()]
    if counts:
        require(stats["moe_cache"]["live_slots"] == (sum(counts) if spill else min(counts)) and
                stats["spill"]["min_layer_live_slots"] == min(counts),
                "published expert gauge differs from actual live slots")


def check_backing(log: str, worker: int) -> dict:
    """Check every cache seed against live ordinary allocations or successfully mapped VMM chunks."""
    addresses, live, seeded, pinned = [], {}, {}, set()
    stage = ""
    base, filled, spill, scratch = {}, {}, {}, {}
    tables, storage = {}, {}
    tier, tier_planes, tier_tables = {}, {}, {}
    fill_stages = []
    filling = complete = False
    captures = mapped = 0
    captured_tables = None
    protected_backings = 0

    def cover(start: int, size: int, keep: bool) -> None:
        i = bisect.bisect_right(addresses, start) - 1
        limit = start + size
        while start < limit:
            require(0 <= i < len(addresses), f"no backing for {start:#x}")
            ptr = addresses[i]
            end = ptr + live[ptr]["size"]
            require(ptr <= start < end, f"unmapped seed range at {start:#x}")
            if keep:
                pinned.add(ptr)
            start, i = end, i + 1

    def planes(table: dict, keep: bool) -> None:
        require(table["planes"] and table["live"] + table["fetch"] > 0, "missing expert planes or slots")
        for addr, stride in table["planes"]:
            require(addr > 0 and stride > 0, "empty expert plane")
            cover(addr, stride * (table["live"] + table["fetch"]), keep)

    def verify_bank(row: dict) -> dict:
        counts = {}
        handles = {t["table"] for t in row["layers"]}
        require(len(handles) == len(row["layers"]), "multiple layers alias the same expert table")
        require(captured_tables is None or handles <= captured_tables, "table seeded after capture")
        for table in row["layers"]:
            layer = table["layer"]
            identity = table["table"], table["slots"], table["floor"], table["experts"], table["fetch"]
            require(tables.setdefault(layer, identity) == identity, "table replaced during fill")
            require(layer not in counts and
                    table["maximum"] == table["slots" if row["event"] == "base" else "live"] and
                    table["floor"] <= table["live"] <= table["maximum"] <= table["slots"] <= table["experts"],
                    f"wrong expert table capacity for layer {layer}")
            require(table["table"] in seeded and all(table[key] == seeded[table["table"]][key]
                    for key in ("experts", "slots", "live", "fetch", "planes")),
                    f"layer {layer} table changed without seeding")
            planes(table, True)
            counts[layer] = table["live"], table["fetch"]
        return counts

    def protect_scratch():
        for ptr, entry in live.items():
            if "scratch" in entry.get("owner", "").lower():
                pinned.add(ptr)
                scratch[ptr] = entry["size"]

    for line in log.partition("start id=")[0].splitlines():
        if "engine: layout_v1 " in line:
            record = json.loads(line.partition("engine: layout_v1 ")[2])
            stage = record["stage"]
            current = arenas(record)
            for ptr, size in current.items():
                require(ptr in live and live[ptr]["event"] == "alloc" and live[ptr]["size"] == size,
                        f"{stage}: arena {ptr:#x} lacks an exact live allocation")
            # Matching addresses at both boundaries cannot detect reuse of a freed capture binding.
            pinned.update(current)
            if stage == "protected":
                storage = current
                protect_scratch()
                protected_backings = len(pinned)
        if line.startswith("memory_probe "):
            event = json.loads(line.removeprefix("memory_probe "))
            if event["thread"] == worker and stage == "protected" and event["event"] in ("blas", "capture"):
                require(filling and seeded and all(t["live"] == t["experts"] and not t["fetch"]
                        for t in seeded.values()), "second preparation before full expert backing")
            if event["thread"] == worker and event["event"] == "capture":
                captures += 1
                if captured_tables is None:
                    captured_tables = set(seeded)
                else:
                    captured_tables.intersection_update(seeded)
                protect_scratch()
                for table in seeded.values():
                    planes(table, True)
        if not line.startswith("memory_backing "):
            continue
        row = json.loads(line.removeprefix("memory_backing "))
        op = row["event"]
        require(not complete, "backing changed after worker handoff")
        if op in ("alloc", "map"):
            ptr, size = row["base"], row["size"]
            index = bisect.bisect_left(addresses, ptr)
            require(ptr > 0 and size > 0 and (not index or
                    addresses[index - 1] + live[addresses[index - 1]]["size"] <= ptr)
                    and (index == len(addresses) or ptr + size <= addresses[index]), "overlapping backing")
            if op == "map":
                require(row["handle"] > 0 and row["device"] == 0, "invalid physical map")
                mapped += 1
            addresses.insert(index, ptr)
            live[ptr] = row
        elif op in ("unmap", "free"):
            ptr = row["base"]
            require(ptr not in pinned, "lost protected backing")
            old = live.pop(ptr)
            require((op == "free" and old["event"] == "alloc") or
                    (op == "unmap" and old["event"] == "map" and row["status"] == 0 and
                     row["size"] == old["size"]), "wrong backing release")
            addresses.remove(ptr)
        elif op == "seed":
            planes(row, False)
            previous = seeded.get(row["table"])
            require(not previous or previous["planes"] == row["planes"], "rebound expert table")
            seeded[row["table"]] = row
        elif op in ("base", "fill"):
            require(row["thread"] == worker, "fill not on serving worker")
            fill_stages.append(stage)
            if op == "base":
                require(len(fill_stages) == 1, "duplicate fill attempt")
                filling = True
                owner = row["bank"]
                protect_scratch()
                base = verify_bank(row)
                protected_backings = len(pinned)
            else:
                require(filling and row["bank"] == owner, "orphan or replaced fill")
                filled = verify_bank(row)
                require(filled.keys() == base.keys(), "fill shifted expert layer identities")
                filling = False
        elif op == "complete":
            require(row["thread"] == worker and stage == "committed", "wrong backing handoff")
            complete = True
        elif op == "spill":
            spill[row["layer"]] = row["live"]
        elif op == "plane":
            key = row["owner"], row["layer"], row["index"]
            require(row["index"] in (0, 1) and row["base"] > 0 and
                    tier_planes.setdefault(key, row["base"]) == row["base"], "unbound or moved tier plane")
        elif op == "tier":
            layer = row["layer"]
            counts = row["live"], row["fetch"]
            require(0 <= layer < 40 and row["table"] > 0 and row["experts"] == 384 and 0 <= row["live"] <= row["slots"]
                    and 0 < row["fetch"] <= 384 - row["slots"] and tier.setdefault(layer, counts) == counts
                    and tier_tables.setdefault(layer, row["table"]) == row["table"], "invalid tier table")
            for i, stride in enumerate(deepseek_strides(layer)):
                ptr = tier_planes[row["owner"], layer, i]
                cover(ptr, sum(counts) * stride, True)
        else:
            raise ValueError(f"unknown backing operation {op}")
    require(len(set(tier_tables.values())) == len(tier) and
            len(set(tier_planes.values())) == len(tier_planes) == 2 * len(tier), "aliased or missing tier storage")
    require((mapped or storage) and live and not filling, "missing backing or incomplete fill trace")
    return {"mapped_chunks": mapped, "seeded_tables": len(seeded), "backed_capture_count": captures,
            "base_backings": protected_backings, "retained_backings": len(pinned),
            "arena_bytes": sum(storage.values()), "capacities": {k: v[1] for k, v in tables.items()},
            "scratch_bytes": sum(scratch.values()), "fill_layers": len(filled),
            "complete": complete, "fill_stages": fill_stages, "base": base, "filled": filled, "spill": spill,
            "tier": tier}
