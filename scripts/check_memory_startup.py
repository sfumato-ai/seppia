#!/usr/bin/env python3
"""Capture or verify GPU startup, pool, and cold-prefill regressions across all shipped model families."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import gate_contract
import release_gate_gpu as gate
from memory_layout import boundaries, check_layout, geometry_from_plan
from memory_startup import (
    DEFAULT_CHUNK,
    DEFAULT_STEPS,
    inspect_case,
    logits,
    read,
    read_logits_header,
    require,
    uses_nvme_tier,
)

STARTUP = "startup_order"
COLD = "cold_chunk_continuation"
CITY = "Return the name of the capital of Italy in English. Reply with just the city name."
CONFIRM = CITY + "\nPlease confirm."
SLOTS = {family: slot for family, (slot, _) in gate.FAMILY_MANIFEST_SLOTS.items()}


def long_prompt(chunk: int = DEFAULT_CHUNK) -> str:
    return "Read the padding below and then answer the question.\n" + " a" * (chunk + 64) + "\n" + CITY


def slot_for_family(family: str) -> str:
    if family in SLOTS:
        return SLOTS[family]
    return f"{family}_checkpoint"


@dataclass(frozen=True)
class Case:
    slot: str
    variant: str
    flags: tuple[str, ...]
    family: str = ""
    chunk: int = DEFAULT_CHUNK

    @property
    def cold(self) -> bool:
        return self.variant in ("off", "on")

    @property
    def path(self) -> Path:
        return Path(self.slot, self.variant)

    def inputs(self) -> list[dict]:
        prompt_long = long_prompt(self.chunk)
        prompts = [prompt_long, prompt_long] if self.cold else [CITY, CONFIRM, CONFIRM]
        return [{"model": "default", "messages": [{"role": "user", "content": prompt}],
                 "temperature": 0.0, "seed": 42, "max_tokens": 128 if self.cold else 32, "stream": False}
                for prompt in prompts]


def cases(
    group: str,
    *,
    families: tuple[str, ...] | list[str] | None = None,
    chunk: int = DEFAULT_CHUNK,
    ctx_startup: int = 4096,
    ctx_cold: int = 16384,
    vram_budget: str | None = None,
    drafter: str = "none",
) -> list[Case]:
    selected_families = tuple(families) if families else gate_contract.parse_runtime_families()
    require(bool(selected_families), "at least one model family is required")
    extra_flags: tuple[str, ...] = ("--vram-budget", vram_budget) if vram_budget else ()
    drafter_flags: tuple[str, ...] = ("--drafter", drafter) if drafter else ()
    if group == COLD:
        cold_flags = (*drafter_flags, "--ctx", str(ctx_cold), "--prefill-chunk", str(chunk),
                      "--checkpoint-slots", "0", *extra_flags)
        return [
            Case(slot_for_family(family), mode, (*cold_flags, "--cuda-graphs", mode),
                 family=family, chunk=chunk)
            for family in selected_families
            for mode in ("off", "on")
        ]
    base_flags = (*drafter_flags, "--ctx", str(ctx_startup), *extra_flags)
    result: list[Case] = []
    for family in selected_families:
        slot = slot_for_family(family)
        result.append(Case(slot, "none", base_flags, family=family, chunk=chunk))
        result.append(Case(slot, "eager", (*base_flags, "--cuda-graphs", "off"), family=family, chunk=chunk))
        result.append(Case(slot, "two", (*base_flags, "--max-batch", "2"), family=family, chunk=chunk))
        for active, checkpoints in ((1, 1), (2, 1), (2, 0)):
            result.append(Case(
                slot,
                f"pool-{active}-{checkpoints}",
                (*base_flags, "--max-batch", str(active), "--checkpoint-slots", str(checkpoints)),
                family=family,
                chunk=chunk,
            ))
    return result


def write(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sources(model: Path) -> dict:
    match = gate.SPLIT_GGUF_RE.fullmatch(model.name)
    if match:
        stem, _, total = match.groups()
        files = [model.with_name(f"{stem}-{i:05d}-of-{total}.gguf") for i in range(1, int(total) + 1)]
    elif model.is_dir():
        files = sorted(p for p in model.iterdir() if p.suffix in (".safetensors", ".json", ".jinja"))
    else:
        files = [model]
    result = {}
    for file in files:
        stat = file.stat()
        result[str(file.resolve())] = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    return result


PROBE_PATH = Path(__file__).with_name("memory_probe.py").resolve()
BACKING_PATH = PROBE_PATH.with_name("memory_backing_probe.py")
PROBE = ("gdb", "-nx", "-q", "-batch", "--return-child-result", "-iex", "set auto-load off",
         "-iex", "set debuginfod enabled off", "-ex", "set startup-with-shell off",
         "-ex", "set print thread-events off", "-ex", "set disable-randomization off",
         "-ex", "handle SIGTERM nostop print pass", "-ex", "start",
         "-x", str(PROBE_PATH), "-ex", "continue", "--args")


def observer_command(case: Case) -> tuple[str, ...]:
    return PROBE if case.cold else (*PROBE[:-3], "-x", str(BACKING_PATH), *PROBE[-3:])


def observer_digests(group: str) -> dict:
    result = {"probe_sha256": gate.binary_digest(PROBE_PATH)}
    if group == STARTUP:
        result["backing_sha256"] = gate.binary_digest(BACKING_PATH)
    return result


def collect(
    case: Case,
    binary: Path,
    model: Path,
    out: Path,
    port: int,
    *,
    instrument: bool = False,
    steps: int = DEFAULT_STEPS,
) -> None:
    out.mkdir(parents=True)
    inputs = case.inputs()
    write(out / "inputs.json", inputs)
    flags = list(case.flags)
    prefix = observer_command(case) if instrument else ()
    plan = [str(binary), "plan", str(model), *flags, "--json"]
    write(out / "command.json", {"argv": gate._server_command(binary, model, flags, port), "plan": plan,
                                 "prefix": prefix, "backing": gate.detect_backing_tier(model)})
    with (out / "plan.json").open("wb") as result, (out / "plan.log").open("wb") as log:
        subprocess.run(plan, stdout=result, stderr=log, check=True, timeout=300)
    with gate.managed_server(binary, model, flags, port, startup_timeout_s=600, prefix=prefix,
                             log_path=out / "server.log") as (url, _):
        write(out / "stats0.json", gate._http_json(url + "/v1/stats"))
        for i, body in enumerate(inputs, 1):
            reply = gate._http_json(url + "/v1/chat/completions", body, timeout_s=900)
            write(out / f"reply{i}.json", reply)
            write(out / f"stats{i}.json", gate._http_json(url + "/v1/stats"))
            print(case.path, i, reply["usage"], repr(reply["choices"][0]["message"]["content"][:80]), flush=True)
    if case.cold:
        write(out / "prompts.json", [{"name": "continuation", "prompt": long_prompt(case.chunk)}])
        cmd = [binary, "validate", model, *flags, "--prompts", out / "prompts.json",
               "--record-logits", out / "logits.bin", "--decode-steps", str(steps)]
        with gate.logged_process(list(map(str, cmd)), out / "validate.log", prefix=prefix) as proc:
            if proc.wait(timeout=900):
                raise subprocess.CalledProcessError(proc.returncode, cmd)


def remaining(out: Path, build: dict, selected: list[Case], requested: list[str], resume: bool) -> list[Case]:
    keys = [str(c.path) for c in selected]
    unknown = set(requested).difference(keys)
    if unknown or len(requested) != len(set(requested)):
        raise ValueError(f"unknown or duplicate --case, choose from {keys}")
    if resume:
        if json.loads((out / "build.json").read_bytes()) != build:
            raise ValueError("resume requires the same hardware, sources, binary, gate and instrumentation")
    else:
        out.mkdir(parents=True)
        write(out / "build.json", build)
    pending = []
    for case in selected:
        key = str(case.path)
        if requested and key not in requested:
            continue
        path = out / case.path
        if not path.exists():
            pending.append(case)
        elif requested or json.loads((path / "result.json").read_bytes()) != {"case": key, "error": None}:
            raise ValueError(f"refusing to overwrite {path}")
    if not pending:
        raise ValueError("no uncaptured cases")
    return pending


def _cases_from_build(group: str, build: dict) -> list[Case]:
    return cases(
        group,
        families=build.get("families"),
        chunk=int(build.get("chunk", DEFAULT_CHUNK)),
        ctx_startup=int(build.get("ctx_startup", 4096)),
        ctx_cold=int(build.get("ctx_cold", 16384)),
        vram_budget=build.get("vram_budget"),
        drafter=build.get("drafter", "none"),
    )


def capture(args: argparse.Namespace) -> int:
    binary = args.bin.resolve(strict=True)
    models = gate.load_and_resolve_manifest(args.manifest)
    selected_families = tuple(args.family) if args.family else gate_contract.parse_runtime_families()
    selected = cases(
        args.gate,
        families=selected_families,
        chunk=args.chunk,
        ctx_startup=args.ctx_startup,
        ctx_cold=args.ctx_cold,
        vram_budget=args.vram_budget,
        drafter=args.drafter,
    )
    slots = sorted({case.slot for case in selected})
    missing_slots = [slot for slot in slots if slot not in models]
    if missing_slots:
        raise ValueError(f"manifest missing required slots for selected families: {missing_slots}")
    sources_by_slot = {slot: sources(models[slot]) for slot in slots}
    digest = gate.binary_digest(binary)
    build = {
        "binary": str(binary),
        "sha256": digest,
        "hardware": gate._build_hardware(binary),
        "sources": sources_by_slot,
        "gate": args.gate,
        "port": args.port,
        "families": list(selected_families),
        "chunk": args.chunk,
        "steps": args.steps,
        "ctx_startup": args.ctx_startup,
        "ctx_cold": args.ctx_cold,
        "ram_cap_gib": args.ram_cap_gib,
        "vram_budget": args.vram_budget,
        "drafter": args.drafter,
        "models": {slot: str(models[slot]) for slot in slots},
        "instrument": args.instrument,
    }
    if args.instrument:
        build.update(observer_digests(args.gate))
    pending = remaining(args.out, build, selected, args.case, args.resume)
    failed = False
    for case in pending:
        out = args.out / case.path
        print("Capturing", case.path, flush=True)
        error = None
        try:
            collect(case, binary, models[case.slot], out, args.port,
                    instrument=args.instrument, steps=args.steps)
            if args.instrument and not observer_digests(args.gate).items() <= build.items():
                raise ValueError("observer changed during capture")
            if gate.binary_digest(binary) != digest or sources(models[case.slot]) != sources_by_slot[case.slot]:
                raise ValueError("binary or source changed during capture")
        except FileExistsError:
            raise
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, IndexError, subprocess.SubprocessError) as exc:
            failed = True
            error = repr(exc)
            print("Capture failed", case.path, str(exc), file=sys.stderr, flush=True)
        write(out / "result.json", {"case": str(case.path), "error": error})
    complete = [args.out / c.path / "result.json" for c in selected]
    if all(path.is_file() for path in complete):
        rows = [json.loads(path.read_bytes()) for path in complete]
        failures = {r["case"]: r["error"] for r in rows if r["error"] is not None}
        write(args.out / "capture.json", {"cases": [r["case"] for r in rows], "failures": failures})
        failed |= bool(failures)
    print("Capture only. Verification is separate.", flush=True)
    return int(failed)


def observed_args(path: Path) -> list[str]:
    with path.open() as stream:
        for line in stream:
            if line.startswith("memory_probe "):
                entry = json.loads(line.removeprefix("memory_probe "))
                require(entry["event"] == "attached", "missing process attestation")
                return entry["argv"]
    raise ValueError(f"{path}: missing process arguments")


def archive(root: Path, group: str, *, candidate: bool) -> dict:
    build, captured = read(root, "build"), read(root, "capture")
    selected = _cases_from_build(group, build)
    steps = int(build.get("steps", DEFAULT_STEPS))
    ram_cap_gib = build.get("ram_cap_gib")
    require(captured == {"cases": [str(c.path) for c in selected], "failures": {}} and
            build["gate"] == group and bool(build.get("instrument")) == candidate, f"incomplete capture at {root}")
    require(len(bytes.fromhex(build["sha256"])) == 32 and
            set(build["sources"]) == set(build["models"]) == {c.slot for c in selected}
            and all(build["sources"].values()), "missing build or source identity")
    if candidate:
        require(observer_digests(group).items() <= build.items(), "different observer")
    for case in selected:
        path = root / case.path
        command = read(path, "command")
        argv = gate._server_command(Path(build["binary"]), Path(build["models"][case.slot]), list(case.flags),
                                    build["port"])
        require(command["argv"] == argv and read(path, "inputs") == case.inputs(),
                f"{case.path}: wrong model, flags or prompts")
        if ram_cap_gib is not None:
            require(command["backing"].get("cgroup_limit_gib") == ram_cap_gib,
                    f"{case.path}: cgroup RAM cap mismatch (expected {ram_cap_gib} GiB)")
        if candidate:
            require(command["plan"] == [argv[0], "plan", argv[2], *case.flags, "--json"] and
                    observed_args(path / "server.log") == argv, f"{case.path}: wrong plan or server command")
            if case.cold:
                observed = observed_args(path / "validate.log")
                require(observed[:-6] == [argv[0], "validate", argv[2], *case.flags] and
                        observed[-6::2] == ["--prompts", "--record-logits", "--decode-steps"] and
                        Path(observed[-5]).name == "prompts.json" and Path(observed[-3]).name == "logits.bin"
                        and observed[-1] == str(steps), "wrong observed validation arguments")
            prefix, expected = command["prefix"], observer_command(case)
            for i, arg in enumerate(expected):
                if arg == "-x" and Path(prefix[i + 1]).name == Path(expected[i + 1]).name:
                    prefix[i + 1] = expected[i + 1]
            require(prefix == list(expected), f"{case.path}: missing probe")
            require(read(path, "result") == {"case": str(case.path), "error": None}, "failed case")
        if case.cold:
            require(read(path, "prompts") == [{"name": "continuation", "prompt": long_prompt(case.chunk)}],
                    "wrong logits input")
    return build


def verify(group: str, root: Path, control: Path) -> int:
    if group == STARTUP:
        print("Single-GPU startup replay. Non-P2P transfer needs separate multi-GPU evidence.", file=sys.stderr)
    old, new = archive(control, group, candidate=False), archive(root, group, candidate=True)
    require(old["sha256"] != new["sha256"], "control and candidate binaries are identical")
    for key in ("models", "sources", "port", "families", "chunk", "steps", "ram_cap_gib", "vram_budget", "drafter"):
        require(old.get(key) == new.get(key), f"unmatched {key}")
    for key in ("gpu_name", "cc", "vram_gib", "driver", "host_ram_gib", "os"):
        require(old["hardware"][key] == new["hardware"][key] != "unknown", f"unmatched hardware {key}")
    selected = _cases_from_build(group, new)
    steps = int(new.get("steps", DEFAULT_STEPS))
    ram_cap_gib = new.get("ram_cap_gib")
    failures, eager = {}, {}
    for case in selected:
        path, reference = root / case.path, control / case.path
        try:
            previous, actual = (read(d, "command")["backing"] for d in (reference, path))
            for key in ("tier", "fs_type", "model_size_gib", "cgroup_limit_gib"):
                require(previous.get(key) == actual.get(key), f"different source backing {key}")
            plan = read(path, "plan")
            nvme_tier = uses_nvme_tier(plan)
            expected = inspect_case(
                reference, case, candidate=False, nvme_tier=nvme_tier,
                hardware=old["hardware"], expected_ram_cap_gib=ram_cap_gib, steps=steps,
            )
            tokens = None
            vocab = None
            if case.cold:
                tokens = logits(path, reference, chunk=case.chunk, steps=steps)
                vocab = read_logits_header(path)["vocab_size"]
                if case.variant == "on":
                    logits(path, path.parent / "off", chunk=case.chunk, steps=steps, vocab=vocab)
            result = inspect_case(
                path, case, candidate=True, nvme_tier=nvme_tier,
                hardware=new["hardware"], expected_ram_cap_gib=ram_cap_gib,
                tokens=tokens, vocab=vocab, steps=steps,
            )
            require(result["identity"] == expected["identity"], "different precision, model or hardware")
            for i, (actual_turn, baseline_turn) in enumerate(zip(result["turns"], expected["turns"], strict=True), 1):
                require(actual_turn["wire"] == baseline_turn["wire"],
                        f"turn {i}: different greedy completion or token count")
            geom = geometry_from_plan(plan)
            if group == STARTUP:
                result["layout"] = check_layout(path, case, geom, result)
            else:
                _, _, result["layout"] = boundaries(path, case, geom, result)
            if case.variant == "off":
                eager[case.slot] = result["turns"][0]["wire"]
            if case.variant == "on":
                require(result["turns"][0]["wire"] == eager[case.slot], "eager/graph completion mismatch")
            print(case.path, json.dumps(result), flush=True)
        except (OSError, ValueError, TypeError, IndexError, KeyError) as exc:
            failures[str(case.path)] = str(exc)
    print(json.dumps({"gate": group, "control": old["sha256"], "candidate": new["sha256"],
                      "failures": failures}, indent=2))
    return int(bool(failures))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", choices=(STARTUP, COLD), required=True)
    parser.add_argument("--bin", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="new directory for inputs, logs and outputs")
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--family", action="append", default=[],
                        help="shipped model family to cover (repeatable; defaults to all SEPPIA_RUNTIME_FAMILIES)")
    parser.add_argument("--chunk", type=int, default=DEFAULT_CHUNK, help="cold prefill chunk size")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="validation decode steps")
    parser.add_argument("--ctx-startup", type=int, default=4096, help="context length for startup_order cases")
    parser.add_argument("--ctx-cold", type=int, default=16384, help="context length for cold_chunk_continuation")
    parser.add_argument("--ram-cap-gib", type=float, default=None,
                        help="optional expected cgroup RAM cap in GiB (enforced only when explicitly set)")
    parser.add_argument("--vram-budget", type=str, default=None,
                        help="optional --vram-budget flag forwarded to seppia (e.g. 16gb, 24gb, 32gb)")
    parser.add_argument("--drafter", type=str, default="none",
                        help="optional --drafter mode forwarded to seppia (default: none)")
    parser.add_argument("--case", action="append", default=[], help="capture a declared slot/variant, repeatable")
    parser.add_argument("--resume", action="store_true", help="continue a partial capture without overwriting cases")
    parser.add_argument("--instrument", action="store_true", help="record actual operations with the Linux GDB probe")
    parser.add_argument("--control", type=Path, help="matched reference capture for verification")
    parser.add_argument("--verify-only", action="store_true", help="check a completed capture offline")
    args = parser.parse_args()
    if args.verify_only:
        if not args.control or args.case or args.resume:
            parser.error("--verify-only requires --control and both complete archives")
        return verify(args.gate, args.out, args.control)
    if not args.bin or not args.manifest:
        parser.error("capture requires --bin and --manifest")
    args.instrument |= bool(args.control)
    status = capture(args)
    if args.control and not status:
        return verify(args.gate, args.out, args.control)
    return status


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        sys.exit(f"memory evidence rejected: {exc}")
