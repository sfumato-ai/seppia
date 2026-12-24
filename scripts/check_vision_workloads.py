#!/usr/bin/env python3
"""Exercise a real vision server. Run separately from throughput measurements.

Example:
  python3 scripts/check_vision_workloads.py --binary build/sm89/seppia --model MODEL \
    --family qwen4 --out EVIDENCE --vision dynamic -- --vision-path PROJECTOR
Use a fresh output directory for each of auto, resident, dynamic and off.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import secrets
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import release_gate_gpu as gate
from vision_workloads import GRIDS, Case, Image, check_identity, expected, matrix, verify_wave

PROBE = Path(__file__).with_name("vision_probe.py").resolve()
PREFIX = ("gdb", "-nx", "-q", "-batch", "--return-child-result", "-iex", "set auto-load off",
          "-iex", "set debuginfod enabled off", "-ex", "set startup-with-shell off",
          "-ex", "set print thread-events off", "-ex", "set disable-randomization off",
          "-ex", "handle SIGTERM nostop print pass", "-ex", "start", "-x", str(PROBE),
          "-ex", "continue", "--args")


def events(path, offset=0):
    with path.open("rb") as f:
        f.seek(offset)
        return [json.loads(line.split(b" ", 1)[1]) for line in f
                if line.startswith(b"vision_probe ") and line.endswith(b"\n")]


def prepare(case: Case, grid, chunk, history, count):
    images = [expected(grid, image, chunk) for image in case.images]
    visual = sum(im["tokens"] for im in images)
    target = case.prompt_tokens or case.text_tokens + visual
    question = ("Name the dominant color of every image in this conversation in chronological "
                "order. Reply with only one English color word per image, separated by spaces.")
    if case.reply_long:
        question = ("Name the image's dominant color in one English word. Then count from 1 to "
                    "200 in digits separated by spaces. No other words.")
    previous = history if case.history else []
    incoming = case.images[-1:] if case.history else case.images
    parts = [image.part() for image in incoming]
    padding = 0
    alphabet = " a b c d e f g h i j k l m n o p q r s t u v w x y z"
    for _ in range(6):
        filler = (alphabet * ((padding + 25) // 26))[:2 * padding]
        text = f"Ignore the filler on the next line.\n{filler}\n{question}"
        messages = [*previous, {"role": "user", "content": [*parts, {"type": "text", "text": text}]}]
        measured = count(messages)
        if type(measured) is not int or measured <= 0:
            raise ValueError(f"invalid tokenizer response {measured}")
        if measured == target:
            return dict(case=case, target=target, expected=images, padding=padding, id=secrets.token_hex(16),
                        limit=256 if case.reply_long else 24), messages
        padding += target - measured
        if not 0 <= padding <= 2 * target:
            break
    raise ValueError(f"cannot reach {target} prompt tokens with {visual} visual tokens")


def partial(stream, ready):
    answer = ""
    for line in stream:
        if not line.startswith(b"data: "):
            continue
        data = line[6:].strip()
        if data == b"[DONE]":
            break
        choice, = json.loads(data)["choices"]
        if choice.get("finish_reason"):
            break
        answer += choice["delta"].get("content") or ""
        if answer.strip() and ready():
            return answer
    raise ValueError("stream terminated without an active cancellation opportunity")


def send(url, model, item, messages, tenant, barrier, ready):
    body = dict(model=model, messages=messages, temperature=0, seed=42, enable_thinking=False,
                max_tokens=item["limit"], stream=item["case"].cancel, cache_prompt=item["case"].cache)
    data = json.dumps(body).encode()
    item["body_sha256"] = hashlib.sha256(data).hexdigest()
    request = urllib.request.Request(url + "/v1/chat/completions", data=data, headers={
        "Content-Type": "application/json", "X-Request-Id": item["id"], "X-Seppia-Cache-Namespace": tenant})
    barrier.wait(timeout=30)
    item["sent"] = time.monotonic_ns()
    try:
        response = urllib.request.urlopen(request, timeout=600)
    except urllib.error.HTTPError as error:
        raise ValueError(f"{item['id']} chat HTTP {error.code} {error.read()!r}") from error
    with response:
        if response.headers.get("X-Request-Id") != item["id"]:
            raise ValueError("wrong request identity")
        if body["stream"]:
            item["answer"] = partial(response, ready)
            item["kv"] = gate._http_json(url + "/v1/stats")["kv"]
        else:
            reply = json.load(response)
            choice, = reply["choices"]
            item.update(answer=choice["message"]["content"], usage=reply["usage"], finish=choice["finish_reason"])
        item["received"] = time.monotonic_ns()


def refusal(url, model, off):
    # stb_image rejects a side over 16,384 before the server sees its dimensions.
    # Exercise that decoder boundary AND exceed 2^25 pixels with both axes legal.
    cases = [(Image(40, 40, "red"), "vision is disabled")] if off else [
        (Image(16385, 1, "red"), "not a supported PNG"),
        (Image(8192, 4097, "red"), "pixels is too large"),
    ]
    rejected = []
    for image, detail in cases:
        content = [image.part(), {"type": "text", "text": "Name the color."}]
        payload = {"model": model, "messages": [{"role": "user", "content": content}]}
        try:
            gate._http_json(url + "/v1/chat/completions", payload)
        except urllib.error.HTTPError as error:
            result = json.load(error)
            if error.code != 400 or detail not in result["error"]["message"]:
                raise ValueError(f"{image} expected HTTP 400 with {detail!r}, received {error.code} {result}") from error
            rejected.append(dict(image=image, response=result))
        else:
            raise ValueError(f"server accepted {image} expected to fail with {detail!r}")
    return rejected


def run(url, log, out, family, mode, clients, require_growth):
    stats = gate._http_json(url + "/v1/stats")
    (out / "initial.json").write_text(json.dumps(stats))
    model = stats["model"]
    chunk = stats["prefill_chunk_tokens"]
    if [e["kind"] for e in events(log)] != ["installed"]:
        raise ValueError("missing or dirty worker probe")
    off = mode == "off"
    rejected = refusal(url, model, off)
    (out / "refusal.json").write_text(json.dumps(rejected))
    if [e["kind"] for e in events(log)] != ["installed"]:
        raise ValueError("refused image reached the worker")
    if off:
        (out / "final.json").write_text(json.dumps(gate._http_json(url + "/v1/stats")))
        return
    if not stats["has_vision"] or stats["batch"]["max"] < clients or chunk < 1:
        raise ValueError("missing requested vision or batch capability")

    def count(messages):
        payload = dict(model=model, messages=messages, thinking={"type": "disabled"})
        try:
            return gate._http_json(url + "/v1/messages/count_tokens", payload)["input_tokens"]
        except urllib.error.HTTPError as error:
            raise ValueError(f"count_tokens HTTP {error.code} {error.read()!r}") from error

    history = []
    prior_images = []
    tenant = secrets.token_hex(16)
    seen = {}
    epochs = set()
    request_ids = set()
    for i, cases in enumerate(matrix(chunk, clients)):
        prepared = [prepare(c, GRIDS[family], chunk, history, count) for c in cases]
        items = [item for item, _ in prepared]
        offset = log.stat().st_size
        barrier = threading.Barrier(len(cases))

        def ready():
            return any(e["kind"] == "decode" and len(e["slots"]) == len(cases) for e in events(log, offset))

        path = out / f"wave-{i:02}.json"
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(cases)) as pool:
                futures = [pool.submit(send, url, model, item, messages, tenant, barrier, ready)
                           for item, messages in prepared]
                for future in futures:
                    future.result()
        finally:
            record = dict(requests=[dict(item, case=item["case"]._asdict()) for item in items],
                          tenant=tenant, offset=offset)
            path.write_text(json.dumps(record, indent=2))
        trace = events(log, offset)
        rows, proof = verify_wave(items, trace, chunk, stats["kv"], require_growth)
        for item, row in zip(items, rows, strict=True):
            if row["epoch"] in epochs or item["id"] in request_ids:
                raise ValueError("stale worker epoch or request ID")
            request_ids.add(item["id"])
            epochs.add(row["epoch"])
            check_identity(item, row, seen, prior_images)
        prior_images = rows[0]["images"]
        history = [*prepared[0][1], {"role": "assistant", "content": items[0]["answer"]}]
        record.update(worker=rows, dispatch=proof)
        path.write_text(json.dumps(record, indent=2))
        print(f"PASS {mode} wave {i}, prompt tokens {[r['prompt'] for r in rows]}, "
              f"slots {[r['slot'] for r in rows]}", flush=True)
    (out / "final.json").write_text(json.dumps(gate._http_json(url + "/v1/stats")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--family", required=True, choices=GRIDS)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--vision", choices=("auto", "resident", "dynamic", "off"), required=True)
    parser.add_argument("--clients", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--ctx", default="65536")
    parser.add_argument("--kv-grow", choices=("on", "off"), default="on")
    parser.add_argument("--prefill-chunk", default="4096")
    parser.add_argument("--port", type=int, default=19084)
    parser.add_argument("flags", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    flags = ["--vision", args.vision, "--max-batch", str(args.clients), "--drafter", "none",
             "--ctx", args.ctx, "--kv-grow", args.kv_grow, "--prefill-chunk", args.prefill_chunk]
    flags.extend(args.flags[1:] if args.flags[:1] == ["--"] else args.flags)
    command = dict(family=args.family, grid=GRIDS[args.family]._asdict(),
                   binary_sha256=gate.binary_digest(args.binary), probe_sha256=gate.binary_digest(PROBE),
                   argv=gate._server_command(args.binary, args.model, flags, args.port), prefix=PREFIX)
    (args.out / "command.json").write_text(json.dumps(command, indent=2))
    with gate.managed_server(args.binary, args.model, flags, args.port, startup_timeout_s=600, prefix=PREFIX,
                             log_path=args.out / "server.log") as (url, log):
        run(url, log, args.out, args.family, args.vision, args.clients, args.kv_grow == "on")
    print(f"PASS {args.family} {args.vision}")


if __name__ == "__main__":
    main()
