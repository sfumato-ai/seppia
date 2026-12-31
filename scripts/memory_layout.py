"""Reconcile versioned startup boundaries with observed worker operations and dynamic plan geometry."""

from __future__ import annotations

import bisect
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from memory_startup import PAGE_TOKENS, events, parse_vram_budget_bytes, read, require


@dataclass(frozen=True)
class ModelGeometry:
    """Dynamic model/plan geometry derived from `seppia plan --json`, checkpoint metadata, or CLI."""

    layer_ids: tuple[int, ...] = ()
    experts_per_layer: dict[int, int] = field(default_factory=dict)
    min_active_experts: int = 0
    resident_only_layers: frozenset[int] = frozenset()
    nvme_layers: frozenset[int] = frozenset()
    is_spilled: bool = False
    vram_budget_bytes: int | None = None

    @property
    def is_moe(self) -> bool:
        return bool(self.layer_ids)


def valid_count(value: Any, low: int = 0, high: int = 2**64 - 1) -> bool:
    return type(value) is int and low <= value <= high


def geometry_from_checkpoint(path: Path) -> dict[str, int]:
    """Read basic model geometry from a HuggingFace config.json file or checkpoint directory."""
    cfg_path = path / "config.json" if path.is_dir() else path
    require(cfg_path.is_file(), f"checkpoint config not found at {cfg_path}")
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    require(isinstance(raw, dict), f"invalid checkpoint config JSON at {cfg_path}")
    text_cfg = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else raw
    num_layers = text_cfg.get("num_hidden_layers", raw.get("num_hidden_layers", 0))
    vocab_size = text_cfg.get("vocab_size", raw.get("vocab_size", 0))
    hidden_size = text_cfg.get("hidden_size", raw.get("hidden_size", 0))
    num_experts = (
        text_cfg.get("num_experts")
        or text_cfg.get("n_routed_experts")
        or text_cfg.get("num_local_experts")
        or raw.get("num_experts")
        or raw.get("n_routed_experts")
        or 0
    )
    top_k = (
        text_cfg.get("num_experts_per_tok")
        or text_cfg.get("top_k")
        or raw.get("num_experts_per_tok")
        or 0
    )
    require(valid_count(num_layers, 1) and valid_count(vocab_size, 1) and valid_count(hidden_size, 1),
            f"missing or invalid core dims in {cfg_path}")
    require(valid_count(num_experts, 0) and valid_count(top_k, 0) and top_k <= num_experts,
            f"invalid expert metadata in {cfg_path}")
    return {
        "num_layers": num_layers,
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
    }


def geometry_from_plan(plan: dict, *, checkpoint_meta: dict | None = None) -> ModelGeometry:
    """Derive exact layer IDs, per-layer expert totals, and tiering dynamically from `seppia plan --json`."""
    require(isinstance(plan, dict), "plan must be a JSON object")
    layout_v1 = plan.get("layout_v1")
    shape_dict = layout_v1.get("shape") if isinstance(layout_v1, dict) else None
    vram_budget = shape_dict.get("vram_budget_bytes") if isinstance(shape_dict, dict) else None
    if vram_budget is not None:
        require(valid_count(vram_budget, 1), f"invalid vram_budget_bytes {vram_budget!r}")

    raw_layers = plan.get("expert_layers")
    layer_ids: list[int] = []
    experts_per_layer: dict[int, int] = {}
    resident_only: set[int] = set()
    nvme_layers: set[int] = set()

    if isinstance(raw_layers, list) and raw_layers:
        for entry in raw_layers:
            require(isinstance(entry, dict), "expert_layers entry must be an object")
            layer_id = entry.get("layer")
            primary = entry.get("primary_vram_slots", 0)
            peer = entry.get("peer_vram_slots", 0)
            ram = entry.get("ram_slots", 0)
            nvme = entry.get("nvme_slots", 0)
            fetch = entry.get("fetch_scratch_slots", 0)
            require(
                valid_count(layer_id) and layer_id not in experts_per_layer
                and valid_count(primary) and valid_count(peer)
                and valid_count(ram) and valid_count(nvme) and valid_count(fetch),
                f"invalid expert_layers entry {entry!r}",
            )
            total = primary + peer + ram + nvme
            require(total > 0, f"expert layer {layer_id} has zero total experts")
            layer_ids.append(layer_id)
            experts_per_layer[layer_id] = total
            if nvme > 0:
                nvme_layers.add(layer_id)
            if not entry.get("is_elastic", False) and peer == 0 and ram == 0 and nvme == 0 and fetch == 0:
                resident_only.add(layer_id)
        if isinstance(shape_dict, dict) and "layer_ids" in shape_dict:
            require(shape_dict["layer_ids"] == layer_ids,
                    "plan layout_v1.shape.layer_ids disagrees with expert_layers")
    elif isinstance(shape_dict, dict) and shape_dict.get("layer_ids"):
        shape_layer_ids = shape_dict["layer_ids"]
        shape_slots = shape_dict.get("expert_slots", [])
        shape_fetch = shape_dict.get("fetch_slots", [])
        require(
            isinstance(shape_layer_ids, list)
            and len(shape_layer_ids) == len(shape_slots) == len(shape_fetch),
            "inconsistent layout_v1.shape expert arrays",
        )
        meta_experts = (checkpoint_meta or {}).get("num_experts", 0)
        for layer_id, slot_count, fetch_count in zip(shape_layer_ids, shape_slots, shape_fetch):
            require(
                valid_count(layer_id) and layer_id not in experts_per_layer
                and valid_count(slot_count) and valid_count(fetch_count),
                f"invalid layout_v1 expert layer {layer_id!r}",
            )
            total = meta_experts if meta_experts > 0 else (slot_count + fetch_count)
            require(total > 0 and slot_count + fetch_count <= total,
                    f"invalid total experts for layer {layer_id}")
            layer_ids.append(layer_id)
            experts_per_layer[layer_id] = total

    min_active = 0
    if checkpoint_meta and "num_experts_per_tok" in checkpoint_meta:
        top_k = checkpoint_meta["num_experts_per_tok"]
        require(valid_count(top_k, 0), f"invalid num_experts_per_tok {top_k!r}")
        min_active = top_k
    if layer_ids:
        require(all(min_active <= experts_per_layer[lid] for lid in layer_ids),
                "min_active_experts exceeds layer expert count")

    return ModelGeometry(
        layer_ids=tuple(layer_ids),
        experts_per_layer=experts_per_layer,
        min_active_experts=min_active,
        resident_only_layers=frozenset(resident_only),
        nvme_layers=frozenset(nvme_layers),
        is_spilled=bool(plan.get("has_spilled_experts", False)),
        vram_budget_bytes=vram_budget,
    )


def shape(record: dict, geometry: ModelGeometry, flags: dict, kv_format: str) -> dict:
    stage, result = record["stage"], record["shape"]
    ctx = int(flags["--ctx"])
    expected_reserved = (ctx + PAGE_TOKENS - 1) // PAGE_TOKENS
    require(re.fullmatch(r"[a-f0-9]{16}", record["source_id"]) and int(record["source_id"], 16) and
            valid_count(record["snapshot_id"], 1), f"{stage}: missing source or snapshot")
    require(record["completion"] == ("preview" if stage == "preview" else "acquired"),
            f"{stage}: unresolved acquisition")
    if "--vram-budget" in flags:
        expected_budget = parse_vram_budget_bytes(flags["--vram-budget"])
    else:
        expected_budget = geometry.vram_budget_bytes
    spec_disabled = flags.get("--drafter", "none") == "none"
    require(result["ctx_tokens"] == ctx and result["kv_format"] == kv_format and
            result["reserved_pages"] == expected_reserved and
            valid_count(result["mapped_pages"], 1, expected_reserved) and
            (not spec_disabled or result["verify_rows"] == result["neural_slots"] == result["suffix_slots"] == 0) and
            result["vram_budget_bytes"] == expected_budget, f"{stage}: wrong fixed layout")
    for option, field_name, minimum in (("--max-batch", "pool_slots", 1),
                                        ("--checkpoint-slots", "checkpoint_slots", 0),
                                        ("--prefill-chunk", "prefill_chunk_tokens", 1)):
        require(valid_count(result[field_name], minimum) and
                (option not in flags or result[field_name] == int(flags[option])),
                f"{stage}: wrong {field_name}")
    require(result["prefill_chunk_tokens"] <= PAGE_TOKENS * result["mapped_pages"],
            f"{stage}: first chunk exceeds the initial KV mapping")
    slots, fetch = result["expert_slots"], result["fetch_slots"]
    require(result["layer_ids"] == list(geometry.layer_ids) and
            all(valid_count(i) for i in result["layer_ids"]) and
            len(geometry.layer_ids) == len(slots) == len(fetch),
            f"{stage}: wrong source layer IDs or count")
    for layer, resident, scratch in zip(geometry.layer_ids, slots, fetch):
        total_experts = geometry.experts_per_layer[layer]
        require(valid_count(resident) and valid_count(scratch) and
                geometry.min_active_experts <= resident + scratch <= total_experts,
                f"{stage}: invalid expert backing for layer {layer}")
        if layer in geometry.resident_only_layers:
            require(resident == total_experts and not scratch,
                    f"{stage}: incomplete resident layer {layer}")
    return result


def arenas(record: dict) -> dict[int, int]:
    raw = record["arenas"]
    sizes = {a["id"]: a["bytes"] for a in raw}
    require(len(sizes) == len(raw) and all(valid_count(i, 1) and valid_count(n, 1) for i, n in sizes.items()),
            f"{record['stage']}: invalid or duplicated arena")
    require(valid_count(record["observed_owned_bytes"], max(sum(sizes.values()), 1))
            and record["observed_pending_bytes"] == 0, f"{record['stage']}: unbacked arena or pending work")
    return sizes


def boundaries(
    path: Path,
    case,
    geometry: ModelGeometry | None,
    report: dict,
) -> tuple[dict, dict, dict]:
    flags = dict(zip(case.flags[::2], case.flags[1::2]))
    plan = read(path, "plan")
    geom = geometry if geometry is not None else geometry_from_plan(plan)
    preview = plan["layout_v1"]
    require(preview["stage"] == "preview" and preview["generation"] == 0, "missing dry-run preview")
    kv = read(path, "stats0")["kv"]
    dry = shape(preview, geom, flags, kv["format"])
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
    bound, base, final = [shape(e, geom, flags, kv["format"]) for e in records]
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

    def activity(text: str) -> list[dict]:
        return [e for e in events(text) if e["thread"] == report["worker"] and e["event"] in operations]

    prepared_ops = activity(preparation)
    require(any(e["event"] != "blas" for e in prepared_ops) and
            sum(e["event"] == "blas" for e in prepared_ops) == 1 and
            not activity(opening) and not activity(publication),
            "worker activity outside startup boundaries")
    if activity(fill):
        require(
            bool(final["expert_slots"])
            and all(n == geom.experts_per_layer[lid]
                    for lid, n in zip(final["layer_ids"], final["expert_slots"]))
            and not any(final["fetch_slots"]),
            "second worker preparation without full residency",
        )
    return base, final, {"generation": generation, "arenas": len(protected),
                         "protected_bytes": sum(protected.values()),
                         "protected_experts": sum(base["expert_slots"]),
                         "committed_experts": sum(final["expert_slots"])}


def check_layout(
    path: Path,
    case,
    geometry: ModelGeometry | None,
    report: dict,
    *,
    tier_strides: dict[int, tuple[int, ...] | list[int]] | None = None,
) -> dict:
    plan = read(path, "plan")
    geom = geometry if geometry is not None else geometry_from_plan(plan)
    base, final, summary = boundaries(path, case, geom, report)
    trace = check_backing((path / "server.log").read_text(), report["worker"],
                          geometry=geom, tier_strides=tier_strides)
    require(trace.pop("complete"), "incomplete startup backing observation")
    require(all(stage == "protected" for stage in trace.pop("fill_stages")), "fill outside protected interval")
    check_gauges(read(path, "stats0"), trace)
    require(trace["arena_bytes"] == summary["protected_bytes"], "missing protected arena backing")
    # The CLI presents the cache upper bound. Only actual layer tables can justify a smaller live floor.
    dry = plan["layout_v1"]["shape"]
    capacities = trace.pop("capacities")
    require([capacities.get(layer, n) for layer, n in zip(base["layer_ids"], base["expert_slots"])]
            == dry["expert_slots"], "CLI cache bound disagrees with acquired capacity")
    for key, actual in (("base", base), ("filled", final)):
        counts = trace.pop(key)
        for layer, count, fetch in zip(actual["layer_ids"], actual["expert_slots"], actual["fetch_slots"]):
            if layer in counts or (capacities and count < geom.experts_per_layer[layer]):
                require(counts.get(layer) == (count, fetch), f"{key}: wrong live slots for layer {layer}")
        require(counts.keys() <= set(actual["layer_ids"]), "unknown source layer in fill")
    spill = trace.pop("spill")
    has_partial_non_nvme = any(
        lid not in geom.nvme_layers and n < geom.experts_per_layer[lid]
        for lid, n in zip(base["layer_ids"], base["expert_slots"])
    )
    if spill or (geom.is_spilled and not capacities and not geom.nvme_layers and has_partial_non_nvme):
        require(len(spill) == len(base["expert_slots"]) and
                [spill[i] for i in range(len(spill))] == base["expert_slots"] == final["expert_slots"],
                "wrong spill residency")
    tier = trace.pop("tier")
    if geom.nvme_layers or tier:
        for record in base, final:
            expected = {
                lid: (slots, fetch)
                for lid, slots, fetch in zip(record["layer_ids"], record["expert_slots"], record["fetch_slots"])
                if lid in geom.nvme_layers
            }
            require(tier == expected, "tier tables disagree with published residency and fetch counts")
        trace["tier_layers"] = len(tier)
    return {**summary, **trace}


def check_gauges(stats: dict, trace: dict) -> None:
    spill = trace.get("spill", {})
    counts = list(spill.values()) or [count for count, _ in trace["filled"].values()]
    if counts:
        require(stats["moe_cache"]["live_slots"] == (sum(counts) if spill else min(counts)) and
                stats["spill"]["min_layer_live_slots"] == min(counts),
                "published expert gauge differs from actual live slots")


def check_backing(
    log: str,
    worker: int,
    *,
    geometry: ModelGeometry | None = None,
    tier_strides: dict[int, tuple[int, ...] | list[int]] | None = None,
) -> dict:
    """Check every cache seed against live ordinary allocations or successfully mapped VMM chunks."""
    addresses, live, seeded, pinned = [], {}, {}, set()
    stage = ""
    base, filled, spill, scratch = {}, {}, {}, {}
    tables, storage = {}, {}
    tier, tier_planes, tier_tables = {}, {}, {}
    expected_tier_planes = 0
    fill_stages = []
    filling = complete = False
    captures = mapped = 0
    captured_tables = None
    protected_backings = 0
    owner = 0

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
                require(row["handle"] > 0 and row["device"] >= 0, "invalid physical map")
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
            require(valid_count(row["index"], 0, 5) and row["base"] > 0 and
                    tier_planes.setdefault(key, row["base"]) == row["base"], "unbound or moved tier plane")
        elif op == "tier":
            layer = row["layer"]
            experts = row["experts"]
            counts = row["live"], row["fetch"]
            require(
                valid_count(layer) and row["table"] > 0 and valid_count(experts, 1)
                and 0 <= row["live"] <= row["slots"] <= experts
                and 0 < row["fetch"] <= experts - row["slots"]
                and tier.setdefault(layer, counts) == counts
                and tier_tables.setdefault(layer, row["table"]) == row["table"],
                "invalid tier table",
            )
            if geometry is not None and geometry.experts_per_layer:
                require(layer in geometry.experts_per_layer and experts == geometry.experts_per_layer[layer],
                        f"tier layer {layer} disagrees with plan expert geometry")
            strides = row.get("strides")
            if strides is None and tier_strides is not None:
                strides = tier_strides.get(layer)
            require(isinstance(strides, (list, tuple)) and len(strides) > 0 and
                    all(valid_count(s, 1) for s in strides),
                    f"missing or invalid tier plane strides for layer {layer}")
            for i, stride in enumerate(strides):
                key = row["owner"], layer, i
                require(key in tier_planes, f"missing tier plane {i} for layer {layer}")
                cover(tier_planes[key], sum(counts) * stride, True)
            expected_tier_planes += len(strides)
        else:
            raise ValueError(f"unknown backing operation {op}")
    require(len(set(tier_tables.values())) == len(tier) and
            len(set(tier_planes.values())) == len(tier_planes) == expected_tier_planes,
            "aliased or missing tier storage")
    require((mapped or storage) and live and not filling, "missing backing or incomplete fill trace")
    return {"mapped_chunks": mapped, "seeded_tables": len(seeded), "backed_capture_count": captures,
            "base_backings": protected_backings, "retained_backings": len(pinned),
            "arena_bytes": sum(storage.values()), "capacities": {k: v[1] for k, v in tables.items()},
            "scratch_bytes": sum(scratch.values()), "fill_layers": len(filled),
            "complete": complete, "fill_stages": fill_stages, "base": base, "filled": filled, "spill": spill,
            "tier": tier}
