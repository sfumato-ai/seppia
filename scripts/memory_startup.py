"""Offline checks for recorded production processes, with no CUDA dependency."""

from __future__ import annotations

import array
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import release_gate_gpu as gate

CHUNK = 8192
STEPS = 8
VOCAB = 262144
# v0.8.3, both source formats, fixed chat template and seed. The digest covers int32 token IDs.
TOKEN_SHA256 = "70eae482caad3fbbea28bdd40f9ada7f91284c3cd1c5626801a8e60d0fab3580"


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise ValueError(detail)


def read(path: Path, stem: str) -> Any:
    return json.loads((path / (stem + ".json")).read_bytes())


def digest(tokens: list[int]) -> str:
    return hashlib.sha256(struct.pack(f"<{len(tokens)}i", *tokens)).hexdigest()


def logits(path: Path, reference: Path) -> list[int]:
    data = (path / "logits.bin").read_bytes()
    require(data[:8] == b"SEPLOG1\0" and len(data) >= 16, "bad logit file")
    start = 16 + struct.unpack_from("<Q", data, 8)[0]
    require(len(data) == start + (STEPS + 1) * VOCAB * 4, "incomplete full-vocabulary logits")
    header = json.loads(data[16:start])
    case, = header["cases"]
    tokens = case["prompt_ids"]
    require(header["vocab_size"] == VOCAB and case["name"] == "continuation" and
            len(tokens) >= CHUNK + 64 and digest(tokens) == TOKEN_SHA256 and
            len(case["decode_tokens"]) == STEPS, "wrong validation prompt or shape")
    for step in range(STEPS + 1):
        offset = start + step * VOCAB * 4
        row = array.array("f", data[offset:offset + VOCAB * 4])
        if sys.byteorder != "little":
            row.byteswap()
        require(all(map(math.isfinite, row)), f"nonfinite stage {step}")
        if step < STEPS:
            require(row.index(max(row)) == case["decode_tokens"][step], f"wrong greedy token at {step}")
    expected = (reference / "logits.bin").read_bytes()
    if data != expected:
        first = next((i for i, (a, b) in enumerate(zip(data, expected)) if a != b), min(len(data), len(expected)))
        where = "header" if first < start else "stage %d token %d" % divmod((first - start) // 4, VOCAB)
        raise ValueError(f"logit mismatch at byte {first}, {where}")
    return tokens


def chunks(events: list[dict], tokens: list[int]) -> list[int]:
    # Compare each span with the independently rendered CLI tokens, and each dispatched kernel with its span.
    consumed = end = 0
    rows = []
    for event in events:
        if event["event"] == "input":
            end = event["start"] + event["rows"]
            require(event["start"] == consumed == sum(rows) and consumed < end <= len(tokens)
                    and event["digest"] == digest(tokens[consumed:end]), "wrong input tokens or position")
            consumed = end
        elif event["event"] == "chunk":
            require(event["dim"] == 3072 and 0 < event["rows"] <= CHUNK and
                    sum(rows) + event["rows"] <= end, "chunk outside its input span")
            rows.append(event["rows"])
    require(len(tokens) >= CHUNK + 64 and rows == [CHUNK, len(tokens) - CHUNK],
            f"missing cold {CHUNK}-row dispatch and continuation, observed {rows}")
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
    startup, ready, rest = log.partition("seppia serve: ready model=")
    require(ready and ready not in rest, "missing or duplicate publication")
    before = events(startup)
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


def cold_ops(trace: list[dict], live: dict[int, int], graph: bool, tokens: list[int]) -> dict:
    # Validate genuine second use of an executable. CUDA may recycle the same address after destroy.
    rows = chunks(trace, tokens)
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


def validation(log: str, tokens: list[int], graph: bool) -> dict:
    trace = observer(log)
    require(f"recorded {len(tokens)} prompt tok + {STEPS} decode steps" in log and
            f"recorded {STEPS + 1} stages ({VOCAB} vocab)" in log, "wrong validation output")
    first = next((i for i, e in enumerate(trace) if e["event"] == "input" and e["start"] == 0
                  and CHUNK <= e["rows"] <= len(tokens) and e["digest"] == digest(tokens[:e["rows"]])), -1)
    require(first >= 0, "missing validation dispatch")
    live = {k: 0 for k in prepared(trace[:first], trace[first]["thread"], require_replay=False)}
    result = cold_ops(trace[first:], live, graph, tokens)
    require(result.get("replays", result.get("eager")) == STEPS, "missing validation decode steps")
    return result


def identity(stats: dict) -> tuple:
    gpu, host = stats["gpu"], stats["system"]
    return (stats["model"], stats["precision"], stats["kv"]["format"], gpu["name"], gpu["cc"],
            gpu["sms"], gpu["vram_total_bytes"], host["cpu_name"], host["ram_total_bytes"],
            host["swap_total_bytes"])


def startup(path: Path, case, log: str, *, candidate: bool) -> dict:
    plan, stats = read(path, "plan"), read(path, "stats0")
    flags = dict(zip(case.flags[::2], case.flags[1::2]))
    ctx = int(flags["--ctx"])
    kv, gpu = stats["kv"], stats["gpu"]
    require(plan["is_feasible"] is True and not plan["reject_reason"] and
            plan["fitted_ctx_tokens"] == ctx == kv["max_tokens"] and
            plan["kv_reserved_pages"] == ctx // 16 == kv["reserved_pages"] and
            plan["resolved_kv_format"] == kv["format"] and
            plan["spec"]["kind"] == stats["drafter"]["kind"] == "none", "plan or runtime intent mismatch")
    require("4090" in gpu["name"] and gpu["cc"] == 89 and stats["system"]["ram_total_bytes"] == 34 << 30,
            "wrong GPU or scoped RAM cap")
    require(not stats["active_loras"] and stats["edit"] == "none" and stats["last_request"]["prompt_tokens"] == 0
            and kv["used_tokens"] == 0 and 0 < kv["mapped_pages"] <= kv["reserved_pages"]
            and log.count(f"seppia serve: ready model={stats['model']} ") == 1, "wrong initial runtime or readiness")
    pool = gate.parse_engine_telemetry(log)
    active, checkpoints, verify, neural, suffix = (pool[k] for k in gate.POOL_FIELDS)
    require(active == stats["batch"]["max"] > 0 and verify == neural == suffix == 0,
            "pool disagrees with runtime or disabled speculation")
    if "--max-batch" in flags:
        require(active == int(flags["--max-batch"]), "active neighbor was not exercised")
    if "--checkpoint-slots" in flags:
        require(checkpoints == int(flags["--checkpoint-slots"]), "checkpoint neighbor was not exercised")
        if candidate:
            require(plan["checkpoint_slots"] == checkpoints, "CLI did not honor explicit checkpoint count")
    if case.cold:
        require(stats["prefill_chunk_tokens"] == CHUNK, "configured chunk shrank")
    return {"identity": identity(stats), "active": active, "checkpoints": checkpoints,
            "chunk": stats["prefill_chunk_tokens"]}


def wire(path: Path, turn: int, segment: str, initial: tuple, *, cold: bool) -> tuple[dict, str]:
    reply, stats = read(path, f"reply{turn}"), read(path, f"stats{turn}")
    last, usage, rid = stats["last_request"], reply["usage"], reply["id"]
    choice, = reply["choices"]
    message, finish = choice["message"], choice["finish_reason"]
    prompt, output, cached = last["prompt_tokens"], last["generated_tokens"], last["reused_tokens"]
    require(identity(stats) == initial and stats["model"] == reply["model"] and
            last["spec_rounds"] == 0 and message["role"] == "assistant" and
            (message["content"] or message.get("reasoning_content")) and
            finish == last["finish"] and finish in ("length", "stop"), f"turn {turn}: invalid completion")
    require(usage["prompt_tokens"] == prompt > 0 and usage["completion_tokens"] == output > 1 and
            usage["total_tokens"] == prompt + output and usage["prompt_tokens_details"]["cached_tokens"] == cached
            and 0 <= cached <= prompt and (not (turn == 1 or cold) or cached == 0), f"turn {turn}: usage mismatch")
    if cold:
        require(message["content"] == "Rome" and finish == "stop" and last["reuse"] == "none" and
                prompt >= CHUNK + 64 and stats["prefill_chunk_tokens"] == CHUNK, f"turn {turn}: cold path changed")
    perf, = gate.parse_perf_lines(segment)["records"]
    require((perf["reused"], perf["prefilled"], perf["generated"]) == (cached, prompt - cached, output)
            and segment.startswith(f"{rid} prompt={prompt}\n") and
            f"request id={rid} reuse={last['reuse']} reused={cached} prefilled={prompt - cached} generated={output} "
            in segment and f"chat id={rid} prompt={prompt} completion={output} finish={finish} " in segment,
            f"turn {turn}: stale or mismatched HTTP, stats and server transcript")
    return {"choices": reply["choices"], "prompt_tokens": prompt, "output_tokens": output}, perf["decode_graph"]


def inspect_case(path: Path, case, *, candidate: bool, deepseek: bool, tokens: list[int] | None = None) -> dict:
    log = (path / "server.log").read_text()
    report = startup(path, case, log, candidate=candidate)
    prefix, *segments = log.split("start id=")
    require(len(segments) == len(case.inputs()) and "seppia serve: ready model=" in prefix and
            len({part.split()[0] for part in segments}) == len(segments), "wrong or repeated request sequence")
    graph = case.variant not in ("eager", "off") and not deepseek
    if candidate:
        observer(log)
        if case.cold:
            worker, = [e["thread"] for e in events(prefix) if e["event"] == "worker"]
            # Cold continuation requires actual repeated live use. Prepublication replay has its own gate.
            handles = prepared(events(prefix), worker, require_replay=False)
            live_graphs = {k: 0 for k in handles}
            report["validation"] = validation((path / "validate.log").read_text(), tokens, graph)
        else:
            worker, handles = worker_setup(log)
        report.update(worker=worker, prepared=len(handles))
    report["turns"] = []
    for i, segment in enumerate(segments, 1):
        output, perf = wire(path, i, segment, report["identity"], cold=case.cold)
        evidence = {"wire": output}
        if candidate:
            live, _, after = segment.partition("request id=")
            trace = events(live)
            if case.cold:
                require(output["prompt_tokens"] == len(tokens) and all(e["thread"] == worker for e in trace),
                        f"turn {i}: different rendered input or worker")
                evidence.update(cold_ops(trace, live_graphs, graph, tokens))
            else:
                evidence.update(dispatch(trace, graph, worker, handles, f"turn {i}"))
            if graph:
                expected = (f"ON(replays={evidence['replays']})",)
            elif deepseek:
                expected = ("OFF(tier3_nvme_experts)",)
            else:
                expected = ("OFF(graphs_disabled)", "OFF(disabled by config)")
            require(perf in expected, f"turn {i}: observed operations disagree with {perf}")
            if deepseek:
                first = next(j for j, e in enumerate(trace) if e["event"] == "eager")
                evidence["tiers"] = expert_paths(trace[first:])
            if i != len(segments):
                require(not events(after), f"turn {i}: unaccounted operations between requests")
        report["turns"].append(evidence)
    require(report["turns"][-1]["wire"] == report["turns"][-2]["wire"], "repeat mismatch")
    return report
