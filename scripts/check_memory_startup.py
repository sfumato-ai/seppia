#!/usr/bin/env python3
"""Capture or verify the 4090 startup and cold-prefill regressions on real checkpoints."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import release_gate_gpu as gate
from memory_layout import boundaries, check_layout
from memory_startup import CHUNK, STEPS, inspect_case, logits, read, require

STARTUP = "startup_order"
COLD = "cold_chunk_continuation"
CITY = "Return the name of the capital of Italy in English. Reply with just the city name."
CONFIRM = CITY + "\nPlease confirm."
LONG = "Read the padding below and then answer the question.\n" + " a" * (CHUNK + 64) + "\n" + CITY
NEMO = gate.select_cases("release", ["B3_tight_12g_mistral5"])[0]["required_slots"]
SLOTS = {family: slot for family, (slot, _) in gate.FAMILY_MANIFEST_SLOTS.items()}


@dataclass(frozen=True)
class Case:
    slot: str
    variant: str
    flags: tuple[str, ...]

    @property
    def cold(self) -> bool:
        return self.variant in ("off", "on")

    @property
    def path(self) -> Path:
        return Path(self.slot, self.variant)

    def inputs(self) -> list[dict]:
        prompts = [LONG, LONG] if self.cold else [CITY, CONFIRM, CONFIRM]
        return [{"model": "default", "messages": [{"role": "user", "content": prompt}],
                 "temperature": 0.0, "seed": 42, "max_tokens": 128 if self.cold else 32, "stream": False}
                for prompt in prompts]


def cases(group: str) -> list[Case]:
    if group == COLD:
        return [Case(slot, mode, ("--drafter", "none", "--ctx", "16384", "--prefill-chunk", str(CHUNK),
                                 "--checkpoint-slots", "0", "--cuda-graphs", mode))
                for slot in NEMO for mode in ("off", "on")]
    flags = ("--drafter", "none", "--ctx", "4096")
    slots = [SLOTS[k] for k in ("muse_glimmer", "qwen35", "inkling2")] + list(NEMO)
    slots += [SLOTS["deepseek"], SLOTS["qwen4"]]
    result = [Case(slot, "none", flags) for slot in slots]
    result += [Case(slot, "eager", (*flags, "--cuda-graphs", "off")) for slot in NEMO]
    for family in ("muse_glimmer", "qwen35", "qwen4"):
        slot = SLOTS[family]
        result.append(Case(slot, "two", (*flags, "--max-batch", "2")))
        for active, checkpoints in ((1, 1), (2, 1), (2, 0)):
            result.append(Case(slot, f"pool-{active}-{checkpoints}",
                               (*flags, "--max-batch", str(active), "--checkpoint-slots", str(checkpoints))))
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


def collect(case: Case, binary: Path, model: Path, out: Path, port: int, *, instrument: bool = False) -> None:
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
        write(out / "prompts.json", [{"name": "continuation", "prompt": LONG}])
        cmd = [binary, "validate", model, *flags, "--prompts", out / "prompts.json",
               "--record-logits", out / "logits.bin", "--decode-steps", str(STEPS)]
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


def capture(args: argparse.Namespace) -> int:
    binary = args.bin.resolve(strict=True)
    models = gate.load_and_resolve_manifest(args.manifest)
    selected = cases(args.gate)
    slots = sorted({case.slot for case in selected})
    sources_by_slot = {slot: sources(models[slot]) for slot in slots}
    digest = gate.binary_digest(binary)
    build = {"binary": str(binary), "sha256": digest, "hardware": gate._build_hardware(binary),
             "sources": sources_by_slot, "gate": args.gate, "port": args.port,
             "models": {slot: str(models[slot]) for slot in slots}, "instrument": args.instrument}
    if args.instrument:
        build.update(observer_digests(args.gate))
    pending = remaining(args.out, build, selected, args.case, args.resume)
    failed = False
    for case in pending:
        out = args.out / case.path
        print("Capturing", case.path, flush=True)
        error = None
        try:
            collect(case, binary, models[case.slot], out, args.port, instrument=args.instrument)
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
    selected = cases(group)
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
        require(command["argv"] == argv and command["backing"]["cgroup_limit_gib"] == 34 and
                read(path, "inputs") == case.inputs(), f"{case.path}: wrong model, flags, pressure or prompts")
        if candidate:
            require(command["plan"] == [argv[0], "plan", argv[2], *case.flags, "--json"] and
                    observed_args(path / "server.log") == argv, f"{case.path}: wrong plan or server command")
            if case.cold:
                observed = observed_args(path / "validate.log")
                require(observed[:-6] == [argv[0], "validate", argv[2], *case.flags] and
                        observed[-6::2] == ["--prompts", "--record-logits", "--decode-steps"] and
                        Path(observed[-5]).name == "prompts.json" and Path(observed[-3]).name == "logits.bin"
                        and observed[-1] == str(STEPS), "wrong observed validation arguments")
            prefix, expected = command["prefix"], observer_command(case)
            for i, arg in enumerate(expected):
                if arg == "-x" and Path(prefix[i + 1]).name == Path(expected[i + 1]).name:
                    prefix[i + 1] = expected[i + 1]
            require(prefix == list(expected), f"{case.path}: missing probe")
            require(read(path, "result") == {"case": str(case.path), "error": None}, "failed case")
        if case.cold:
            require(read(path, "prompts") == [{"name": "continuation", "prompt": LONG}], "wrong logits input")
    return build


def verify(group: str, root: Path, control: Path) -> int:
    if group == STARTUP:
        print("Single-GPU startup replay. Non-P2P transfer needs separate multi-GPU evidence.", file=sys.stderr)
    old, new = archive(control, group, candidate=False), archive(root, group, candidate=True)
    require(old["sha256"] != new["sha256"], "control and candidate binaries are identical")
    for key in ("models", "sources", "port"):
        require(old[key] == new[key], f"unmatched {key}")
    for key in ("gpu_name", "cc", "vram_gib", "driver", "host_ram_gib", "os"):
        require(old["hardware"][key] == new["hardware"][key] != "unknown", f"unmatched hardware {key}")
    failures, eager = {}, {}
    for case in cases(group):
        path, reference = root / case.path, control / case.path
        try:
            previous, actual = (read(d, "command")["backing"] for d in (reference, path))
            for key in ("tier", "fs_type", "model_size_gib"):
                require(previous[key] == actual[key], f"different source backing {key}")
            deepseek = case.slot == SLOTS["deepseek"]
            expected = inspect_case(reference, case, candidate=False, deepseek=deepseek)
            tokens = logits(path, reference) if case.cold else None
            if case.variant == "on":
                logits(path, path.parent / "off")
            result = inspect_case(path, case, candidate=True, deepseek=deepseek, tokens=tokens)
            require(result["identity"] == expected["identity"], "different precision, model or hardware")
            for i, (actual, baseline) in enumerate(zip(result["turns"], expected["turns"], strict=True), 1):
                require(actual["wire"] == baseline["wire"], f"turn {i}: different greedy completion or token count")
            if group == STARTUP:
                family = "nemochonk" if case.slot in NEMO else next(k for k, v in SLOTS.items() if v == case.slot)
                result["layout"] = check_layout(path, case, family, result)
            else:
                _, _, result["layout"] = boundaries(path, case, "nemochonk", result)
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
