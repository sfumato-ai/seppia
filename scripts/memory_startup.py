"""Offline checks for recorded production processes, with no CUDA dependency."""

from __future__ import annotations

import array
import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path
from typing import Any

import release_gate_gpu as gate

DEFAULT_CHUNK = 8192
DEFAULT_STEPS = 8
PAGE_TOKENS = 16

_VRAM_BUDGET_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(b|kb|k|mb|m|gb|g|tb|t|kib|mib|gib|tib)?\s*$", re.IGNORECASE)
_VOCAB_LOG_RE = re.compile(r"recorded (\d+) stages \((\d+) vocab\)")


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise ValueError(detail)


def read(path: Path, stem: str) -> Any:
    return json.loads((path / (stem + ".json")).read_bytes())


def digest(tokens: list[int]) -> str:
    return hashlib.sha256(struct.pack(f"<{len(tokens)}i", *tokens)).hexdigest()


def parse_cc(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if raw > 0 else None
    text = str(raw).strip().lower()
    if not text or text == "unknown":
        return None
    if text.startswith("sm_"):
        text = text[3:].rstrip("af")
    if "." in text:
        major_s, minor_s = text.split(".", 1)
        if major_s.isdigit() and minor_s.isdigit():
            return int(major_s) * 10 + int(minor_s)
        return None
    if text.isdigit():
        return int(text)
    return None


def parse_vram_budget_bytes(raw: str | int | None) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, int) and not isinstance(raw, bool):
        require(raw > 0, f"invalid vram budget bytes: {raw}")
        return raw
    match = _VRAM_BUDGET_RE.fullmatch(str(raw))
    require(match is not None, f"invalid vram budget spec: {raw!r}")
    value = float(match.group(1))
    unit = (match.group(2) or "b").lower()
    scale = {
        "b": 1,
        "k": 1 << 10,
        "kb": 1 << 10,
        "kib": 1 << 10,
        "m": 1 << 20,
        "mb": 1 << 20,
        "mib": 1 << 20,
        "g": 1 << 30,
        "gb": 1 << 30,
        "gib": 1 << 30,
        "t": 1 << 40,
        "tb": 1 << 40,
        "tib": 1 << 40,
    }[unit]
    result = int(round(value * scale))
    require(result > 0, f"non-positive vram budget: {raw!r}")
    return result


def uses_nvme_tier(plan: dict) -> bool:
    backing = str(plan.get("expert_backing", "")).lower()
    if backing in ("nvme", "nvme_mmap"):
        return True
    for layer in plan.get("expert_layers", ()):
        if isinstance(layer, dict) and layer.get("nvme_slots", 0) > 0:
            return True
    return False


def read_logits_header(path: Path) -> dict[str, Any]:
    data = (path / "logits.bin").read_bytes()
    require(data[:8] == b"SEPLOG1\0" and len(data) >= 16, "bad logit file")
    header_len = struct.unpack_from("<Q", data, 8)[0]
    start = 16 + header_len
    require(start <= len(data), "truncated logit header")
    header = json.loads(data[16:start])
    cases_list = header.get("cases")
    require(isinstance(cases_list, list) and len(cases_list) == 1, "expected single validation case")
    case = cases_list[0]
    vocab_size = header.get("vocab_size")
    require(type(vocab_size) is int and vocab_size > 0, f"invalid vocab_size {vocab_size!r}")
    decode_tokens = case.get("decode_tokens")
    prompt_ids = case.get("prompt_ids")
    require(isinstance(decode_tokens, list) and len(decode_tokens) > 0, "missing decode_tokens")
    require(isinstance(prompt_ids, list) and len(prompt_ids) > 0, "missing prompt_ids")
    return {
        "vocab_size": vocab_size,
        "steps": len(decode_tokens),
        "prompt_ids": prompt_ids,
        "decode_tokens": decode_tokens,
        "case_name": case.get("name"),
        "start": start,
        "data": data,
    }


def logits(
    path: Path,
    reference: Path,
    *,
    chunk: int = DEFAULT_CHUNK,
    steps: int | None = None,
    vocab: int | None = None,
    token_sha256: str | None = None,
) -> list[int]:
    info = read_logits_header(path)
    data = info["data"]
    start = info["start"]
    vocab_size = info["vocab_size"]
    decode_steps = info["steps"]
    tokens = info["prompt_ids"]
    decode_tokens = info["decode_tokens"]
    require(vocab is None or vocab_size == vocab, f"vocab mismatch: got {vocab_size}, expected {vocab}")
    require(steps is None or decode_steps == steps, f"step mismatch: got {decode_steps}, expected {steps}")
    require(len(data) == start + (decode_steps + 1) * vocab_size * 4, "incomplete full-vocabulary logits")
    require(info["case_name"] == "continuation" and len(tokens) >= chunk + 64,
            "wrong validation prompt or shape")
    if token_sha256 is not None:
        require(digest(tokens) == token_sha256, "validation prompt digest mismatch")
    for step in range(decode_steps + 1):
        offset = start + step * vocab_size * 4
        row = array.array("f", data[offset:offset + vocab_size * 4])
        if sys.byteorder != "little":
            row.byteswap()
        require(all(map(math.isfinite, row)), f"nonfinite stage {step}")
        if step < decode_steps:
            require(row.index(max(row)) == decode_tokens[step], f"wrong greedy token at {step}")
    expected = (reference / "logits.bin").read_bytes()
    if data != expected:
        first = next((i for i, (a, b) in enumerate(zip(data, expected)) if a != b), min(len(data), len(expected)))
        where = "header" if first < start else "stage %d token %d" % divmod((first - start) // 4, vocab_size)
        raise ValueError(f"logit mismatch at byte {first}, {where}")
    return tokens


def chunks(
    events_list: list[dict],
    tokens: list[int],
    *,
    chunk: int = DEFAULT_CHUNK,
    expected_dim: int | None = None,
) -> list[int]:
    # Compare each span with the independently rendered CLI tokens, and each dispatched kernel with its span.
    require(type(chunk) is int and chunk > 0, f"invalid chunk size {chunk!r}")
    consumed = end = 0
    observed_dim: int | None = expected_dim
    rows = []
    for event in events_list:
        if event["event"] == "input":
            end = event["start"] + event["rows"]
            require(event["start"] == consumed == sum(rows) and consumed < end <= len(tokens)
                    and event["digest"] == digest(tokens[consumed:end]), "wrong input tokens or position")
            consumed = end
        elif event["event"] == "chunk":
            dim = event.get("dim")
            require(type(dim) is int and dim > 0, f"invalid chunk hidden dim {dim!r}")
            if observed_dim is None:
                observed_dim = dim
            require(dim == observed_dim and 0 < event["rows"] <= chunk and
                    sum(rows) + event["rows"] <= end, "chunk outside its input span or mismatched dim")
            rows.append(event["rows"])
    full, rem = divmod(len(tokens), chunk)
    want = [chunk] * full + ([rem] if rem else [])
    require(len(tokens) >= chunk + 64 and rows == want,
            f"missing cold {chunk}-row dispatch and continuation, observed {rows}, expected {want}")
    return rows


def events(text: str) -> list[dict]:
    result = []
    for line in text.splitlines():
        if line.startswith("memory_probe "):
            entry = json.loads(line.removeprefix("memory_probe "))
            require(entry["event"] != "error" and entry["thread"] > 0, f"observer failure {entry}")
            result.append(entry)
    return result


def expert_paths(trace: list[dict]) -> dict:
    """Only direct reads consumed by DMA during actual one-row decoding count as disk."""
    totals = {"gpu_hits": 0, "host_bytes": 0, "disk_bytes": 0}
    layer = -1
    unique = 0
    pending = False
    reads = []
    for row in trace:
        op = row["event"]
        if op == "lookup":
            require(not pending and row["unique"] > 0, "incomplete expert fetch")
            layer, unique = row["layer"], row["unique"]
            totals["gpu_hits"] += unique
        elif op == "miss":
            require(layer >= 0 and not pending and row["layer"] == layer and
                    0 < row["count"] <= unique, "expert miss outside lookup")
            totals["gpu_hits"] -= row["count"]
            pending = True
        elif op in ("read", "dma"):
            require(pending and row["ranges"] and all(p > 0 and n > 0 for p, n in row["ranges"]),
                    "unmatched expert transfer")
            if op == "read":
                reads.extend(row["ranges"])
                continue
            for src, size in row["ranges"]:
                disk = any(ptr <= src and src + size <= ptr + length for ptr, length in reads)
                totals["disk_bytes" if disk else "host_bytes"] += size
            require(all(any(ptr <= src and src + size <= ptr + length for src, size in row["ranges"])
                        for ptr, length in reads), "disk read without matching DMA")
            reads.clear()
            pending = False
            layer = -1
    require(not pending and min(totals.values()) > 0, f"missing expert tier dispatch {totals}")
    return totals


def prepared(trace: list[dict], worker: int, *, require_replay: bool = True) -> set[int]:
    """Track actual capture -> topology -> executable, then upload and first launch on the serving worker."""
    streams, topologies = set(), set()
    states, decode = {}, set()
    for entry in trace:
        if entry["thread"] != worker:
            continue
        op = entry["event"]
        if op == "capture":
            require(entry["stream"] not in streams, "nested graph capture")
            streams.add(entry["stream"])
        elif op == "end":
            require(entry["stream"] in streams and entry["topology"], "missing graph capture")
            streams.remove(entry["stream"])
            topologies.add(entry["topology"])
        elif op == "instantiate":
            handle = entry["handle"]
            require(handle and handle not in states and entry["topology"] in topologies,
                    "executable without matching captured graph")
            topologies.remove(entry["topology"])
            states[handle] = op
        elif op in ("upload", "launch", "destroy"):
            handle = entry["handle"]
            if op == "destroy":
                states.pop(handle, None)
                decode.discard(handle)
                continue
            allowed = ("instantiate",) if op == "upload" else ("upload", "launch")
            require(states.get(handle) in allowed, f"out of order {op} for {handle}")
            states[handle] = op
            if op == "launch" and entry["decode"]:
                decode.add(handle)
    required = ("launch",) if require_replay else ("upload", "launch")
    require(not streams and not topologies and all(state in required for state in states.values()),
            "incomplete graph capture, upload or first replay")
    # A solo or sampler preparation cannot authorize an ordinary batch decode.
    return decode if require_replay else set(states)


def observer(log: str) -> list[dict]:
    trace = events(log)
    require(trace and trace[0]["event"] == "attached" and trace[0]["pid"] == trace[0]["thread"] and
            sum(e["event"] == "attached" for e in trace) == 1 and
            f"(process {trace[0]['pid']}) exited normally]" in log, "incomplete observer or child")
    for entry in trace:
        if entry["event"] in ("capture", "end", "instantiate", "upload", "launch", "destroy"):
            require(entry["status"] == 0, f"failed CUDA graph call {entry}")
    return trace


def worker_setup(log: str) -> tuple[int, set[int]]:
    startup_log, ready, rest = log.partition("seppia serve: ready model=")
    require(ready and ready not in rest, "missing or duplicate publication")
    before = events(startup_log)
    workers = [e["thread"] for e in events(log.partition("start id=")[0]) if e["event"] == "worker"]
    require(len(workers) == 1 and before and workers[0] != before[0]["thread"], "serving worker missing")
    worker = workers[0]
    blas = [i for i, e in enumerate(before) if e["event"] == "blas" and
            e["thread"] == worker and e["device"] == 0]
    require(1 <= len(blas) <= 2, "worker-local BLAS not initialized before publication")
    require(all(e["event"] == "worker" for e in events(rest.partition("start id=")[0])),
            "unaccounted operation after publication")
    return worker, prepared(before[blas[0] + 1:], worker)


def dispatch(trace: list[dict], graph: bool, worker: int, handles: set[int], name: str) -> dict:
    require(trace and all(e["thread"] == worker for e in trace), f"{name}: wrong worker or no live operation")
    require(not any(e["event"] in ("capture", "end", "instantiate", "upload", "destroy") for e in trace),
            f"{name}: late graph preparation or eviction")
    launches = [e["handle"] for e in trace if e["event"] == "launch" and e["decode"]]
    eager = [i for i, e in enumerate(trace) if e["event"] == "eager" and e["rows"] == 1]
    if graph:
        require(launches and not eager and set(launches) <= handles, f"{name}: missing prepared decode replay")
        return {"replays": len(launches), "handles": sorted(set(launches))}
    require(eager and not launches, f"{name}: missing eager decode")
    return {"eager": len(eager)}


def cold_ops(
    trace: list[dict],
    live: dict[int, int],
    graph: bool,
    tokens: list[int],
    *,
    chunk: int = DEFAULT_CHUNK,
    expected_dim: int | None = None,
) -> dict:
    # Validate genuine second use of an executable. CUDA may recycle the same address after destroy.
    rows = chunks(trace, tokens, chunk=chunk, expected_dim=expected_dim)
    captured = set()
    capturing = False
    launches = replays = eager = 0
    for event in trace:
        op = event["event"]
        if op == "capture":
            require(not capturing, "nested capture")
            capturing = True
        elif op == "end":
            require(capturing and event["topology"], "unmatched capture")
            captured.add(event["topology"])
            capturing = False
        elif op == "instantiate":
            handle = event["handle"]
            require(handle and handle not in live and event["topology"] in captured, "wrong executable lifetime")
            captured.remove(event["topology"])
            live[handle] = 0
        elif op == "destroy":
            live.pop(event["handle"], None)
        elif op == "launch" and event["decode"]:
            handle = event["handle"]
            require(handle in live and not capturing, "decode used a stale executable")
            replays += int(live[handle] > 0)
            live[handle] += 1
            launches += 1
        elif op == "eager" and not capturing and event["rows"] == 1:
            eager += 1
    require(not capturing, "unfinished capture")
    if graph:
        require(replays > 0 and not eager, "missing actual decode replay")
        return {"rows": rows, "replays": launches}
    require(eager and not launches, "missing actual eager decode")
    return {"rows": rows, "eager": eager}


def validation(
    log: str,
    tokens: list[int],
    graph: bool,
    *,
    chunk: int = DEFAULT_CHUNK,
    steps: int = DEFAULT_STEPS,
    vocab: int | None = None,
    expected_dim: int | None = None,
) -> dict:
    trace = observer(log)
    require(f"recorded {len(tokens)} prompt tok + {steps} decode steps" in log, "wrong validation step summary")
    match = _VOCAB_LOG_RE.search(log)
    require(match is not None, "missing validation stage/vocab summary")
    logged_stages, logged_vocab = int(match.group(1)), int(match.group(2))
    require(logged_stages == steps + 1 and logged_vocab > 0, "invalid validation stage or vocab count")
    if vocab is not None:
        require(logged_vocab == vocab, f"validation vocab mismatch: logged {logged_vocab}, expected {vocab}")
    first = next((i for i, e in enumerate(trace) if e["event"] == "input" and e["start"] == 0
                  and chunk <= e["rows"] <= len(tokens) and e["digest"] == digest(tokens[:e["rows"]])), -1)
    require(first >= 0, "missing validation dispatch")
    live = {k: 0 for k in prepared(trace[:first], trace[first]["thread"], require_replay=False)}
    result = cold_ops(trace[first:], live, graph, tokens, chunk=chunk, expected_dim=expected_dim)
    require(result.get("replays", result.get("eager")) == steps, "missing validation decode steps")
    result["vocab_size"] = logged_vocab
    return result


def identity(stats: dict) -> tuple:
    gpu, host = stats["gpu"], stats["system"]
    return (stats["model"], stats["precision"], stats["kv"]["format"], gpu["name"], gpu["cc"],
            gpu["sms"], gpu["vram_total_bytes"], host["cpu_name"], host["ram_total_bytes"],
            host["swap_total_bytes"])


def validate_hardware(stats: dict, *, hardware: dict | None = None,
                      expected_ram_cap_gib: float | None = None) -> None:
    gpu, host = stats["gpu"], stats["system"]
    require(isinstance(gpu.get("name"), str) and bool(gpu["name"].strip()), "missing GPU name")
    require(type(gpu.get("cc")) is int and gpu["cc"] > 0, f"invalid GPU cc {gpu.get('cc')!r}")
    require(type(gpu.get("sms")) is int and gpu["sms"] > 0, f"invalid GPU SM count {gpu.get('sms')!r}")
    require(type(gpu.get("vram_total_bytes")) is int and gpu["vram_total_bytes"] > 0,
            f"invalid GPU VRAM {gpu.get('vram_total_bytes')!r}")
    require(type(host.get("ram_total_bytes")) is int and host["ram_total_bytes"] > 0,
            f"invalid host RAM {host.get('ram_total_bytes')!r}")
    if hardware:
        hw_name = hardware.get("gpu_name")
        if isinstance(hw_name, str) and hw_name and hw_name != "unknown":
            require(gpu["name"] == hw_name, f"GPU name mismatch: stats={gpu['name']!r}, expected={hw_name!r}")
        hw_cc = parse_cc(hardware.get("cc"))
        if hw_cc is not None:
            require(gpu["cc"] == hw_cc, f"GPU cc mismatch: stats={gpu['cc']}, expected={hw_cc}")
        hw_vram = hardware.get("vram_gib")
        if isinstance(hw_vram, (int, float)) and not isinstance(hw_vram, bool) and hw_vram > 0:
            stats_gib = gpu["vram_total_bytes"] / (1 << 30)
            require(abs(stats_gib - float(hw_vram)) <= 1.0,
                    f"GPU VRAM mismatch: stats={stats_gib:.2f} GiB, expected={hw_vram} GiB")
    if expected_ram_cap_gib is not None:
        require(expected_ram_cap_gib > 0, f"invalid expected RAM cap {expected_ram_cap_gib!r}")
        expected_bytes = int(round(expected_ram_cap_gib * (1 << 30)))
        require(host["ram_total_bytes"] == expected_bytes,
                f"RAM cap mismatch: stats={host['ram_total_bytes']}, expected={expected_bytes}")


def startup(
    path: Path,
    case,
    log: str,
    *,
    candidate: bool,
    hardware: dict | None = None,
    expected_ram_cap_gib: float | None = None,
) -> dict:
    plan, stats = read(path, "plan"), read(path, "stats0")
    flags = dict(zip(case.flags[::2], case.flags[1::2]))
    ctx = int(flags["--ctx"])
    expected_drafter = flags.get("--drafter", "none")
    expected_reserved = (ctx + PAGE_TOKENS - 1) // PAGE_TOKENS
    kv = stats["kv"]
    plan_drafter = (plan.get("spec") or {}).get("kind", "none")
    drafter_ok = (plan_drafter == stats["drafter"]["kind"]
                  and (expected_drafter == "auto" or plan_drafter == expected_drafter))
    require(plan["is_feasible"] is True and not plan["reject_reason"] and
            plan["fitted_ctx_tokens"] == ctx == kv["max_tokens"] and
            plan["kv_reserved_pages"] == expected_reserved == kv["reserved_pages"] and
            plan["resolved_kv_format"] == kv["format"] and
            drafter_ok,
            "plan or runtime intent mismatch")
    validate_hardware(stats, hardware=hardware, expected_ram_cap_gib=expected_ram_cap_gib)
    require(not stats["active_loras"] and stats["edit"] == "none" and stats["last_request"]["prompt_tokens"] == 0
            and kv["used_tokens"] == 0 and 0 < kv["mapped_pages"] <= kv["reserved_pages"]
            and log.count(f"seppia serve: ready model={stats['model']} ") == 1, "wrong initial runtime or readiness")
    pool = gate.parse_engine_telemetry(log)
    require(all(k in pool for k in gate.POOL_FIELDS), "missing engine batch pool telemetry in server log")
    active, checkpoints, verify, neural, suffix = (pool[k] for k in gate.POOL_FIELDS)
    spec_disabled = (plan_drafter == "none")
    require(active == stats["batch"]["max"] > 0 and (not spec_disabled or verify == neural == suffix == 0),
            "pool disagrees with runtime or disabled speculation")
    if "--max-batch" in flags:
        require(active == int(flags["--max-batch"]), "active neighbor was not exercised")
    if "--checkpoint-slots" in flags:
        require(checkpoints == int(flags["--checkpoint-slots"]), "checkpoint neighbor was not exercised")
        if candidate:
            require(plan["checkpoint_slots"] == checkpoints, "CLI did not honor explicit checkpoint count")
    if "--prefill-chunk" in flags:
        require(stats["prefill_chunk_tokens"] == int(flags["--prefill-chunk"]), "configured chunk shrank")
    return {"identity": identity(stats), "active": active, "checkpoints": checkpoints,
            "chunk": stats["prefill_chunk_tokens"]}


def wire(
    path: Path,
    turn: int,
    segment: str,
    initial: tuple,
    *,
    cold: bool,
    chunk: int = DEFAULT_CHUNK,
    spec_disabled: bool = True,
) -> tuple[dict, str]:
    reply, stats = read(path, f"reply{turn}"), read(path, f"stats{turn}")
    last, usage, rid = stats["last_request"], reply["usage"], reply["id"]
    choice, = reply["choices"]
    message, finish = choice["message"], choice["finish_reason"]
    prompt, output, cached = last["prompt_tokens"], last["generated_tokens"], last["reused_tokens"]
    require(identity(stats) == initial and stats["model"] == reply["model"] and
            (not spec_disabled or last["spec_rounds"] == 0) and message["role"] == "assistant" and
            (message["content"] or message.get("reasoning_content")) and
            finish == last["finish"] and finish in ("length", "stop"), f"turn {turn}: invalid completion")
    require(usage["prompt_tokens"] == prompt > 0 and usage["completion_tokens"] == output > 1 and
            usage["total_tokens"] == prompt + output and usage["prompt_tokens_details"]["cached_tokens"] == cached
            and 0 <= cached <= prompt and (not (turn == 1 or cold) or cached == 0), f"turn {turn}: usage mismatch")
    if cold:
        require(message["content"] == "Rome" and finish == "stop" and last["reuse"] == "none" and
                prompt >= chunk + 64 and stats["prefill_chunk_tokens"] == chunk, f"turn {turn}: cold path changed")
    perf, = gate.parse_perf_lines(segment)["records"]
    require((perf["reused"], perf["prefilled"], perf["generated"]) == (cached, prompt - cached, output)
            and segment.startswith(f"{rid} prompt={prompt}\n") and
            f"request id={rid} reuse={last['reuse']} reused={cached} prefilled={prompt - cached} generated={output} "
            in segment and f"chat id={rid} prompt={prompt} completion={output} finish={finish} " in segment,
            f"turn {turn}: stale or mismatched HTTP, stats and server transcript")
    return {"choices": reply["choices"], "prompt_tokens": prompt, "output_tokens": output}, perf["decode_graph"]


def inspect_case(
    path: Path,
    case,
    *,
    candidate: bool,
    nvme_tier: bool | None = None,
    hardware: dict | None = None,
    expected_ram_cap_gib: float | None = None,
    tokens: list[int] | None = None,
    vocab: int | None = None,
    expected_dim: int | None = None,
    steps: int = DEFAULT_STEPS,
) -> dict:
    log = (path / "server.log").read_text()
    flags = dict(zip(case.flags[::2], case.flags[1::2]))
    chunk = int(flags.get("--prefill-chunk", DEFAULT_CHUNK))
    plan_doc = read(path, "plan")
    uses_nvme = uses_nvme_tier(plan_doc) if nvme_tier is None else nvme_tier
    spec_disabled = (plan_doc.get("spec") or {}).get("kind", "none") == "none"
    report = startup(path, case, log, candidate=candidate, hardware=hardware,
                     expected_ram_cap_gib=expected_ram_cap_gib)
    prefix, *segments = log.split("start id=")
    require(len(segments) == len(case.inputs()) and "seppia serve: ready model=" in prefix and
            len({part.split()[0] for part in segments}) == len(segments), "wrong or repeated request sequence")
    graph = case.variant not in ("eager", "off") and not uses_nvme
    if candidate:
        observer(log)
        if case.cold:
            require(tokens is not None, "cold case requires validation tokens")
            worker, = [e["thread"] for e in events(prefix) if e["event"] == "worker"]
            # Cold continuation requires actual repeated live use. Prepublication replay has its own gate.
            handles = prepared(events(prefix), worker, require_replay=False)
            live_graphs = {k: 0 for k in handles}
            report["validation"] = validation(
                (path / "validate.log").read_text(), tokens, graph,
                chunk=chunk, steps=steps, vocab=vocab, expected_dim=expected_dim,
            )
        else:
            worker, handles = worker_setup(log)
        report.update(worker=worker, prepared=len(handles))
    report["turns"] = []
    for i, segment in enumerate(segments, 1):
        output, perf = wire(path, i, segment, report["identity"], cold=case.cold, chunk=chunk,
                            spec_disabled=spec_disabled)
        evidence = {"wire": output}
        if candidate:
            live, _, after = segment.partition("request id=")
            trace = events(live)
            if case.cold:
                require(tokens is not None and output["prompt_tokens"] == len(tokens)
                        and all(e["thread"] == worker for e in trace),
                        f"turn {i}: different rendered input or worker")
                evidence.update(cold_ops(trace, live_graphs, graph, tokens, chunk=chunk, expected_dim=expected_dim))
            else:
                evidence.update(dispatch(trace, graph, worker, handles, f"turn {i}"))
            if graph:
                expected = (f"ON(replays={evidence['replays']})",)
            elif uses_nvme:
                expected = ("OFF(tier3_nvme_experts)",)
            else:
                expected = ("OFF(graphs_disabled)", "OFF(disabled by config)")
            require(perf in expected, f"turn {i}: observed operations disagree with {perf}")
            if uses_nvme:
                first = next(j for j, e in enumerate(trace) if e["event"] == "eager")
                evidence["tiers"] = expert_paths(trace[first:])
            if i != len(segments):
                require(not events(after), f"turn {i}: unaccounted operations between requests")
        report["turns"].append(evidence)
    require(report["turns"][-1]["wire"] == report["turns"][-2]["wire"], "repeat mismatch")
    return report
