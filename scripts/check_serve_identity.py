#!/usr/bin/env python3
"""Serve-level greedy determinism, batch identity (Solo == C=N), lifecycle & long-prompt gate.

Runs pure stdlib HTTP checks against a live `seppia serve` OpenAI `/v1/chat/completions`
endpoint (`temperature=0.0`, `seed=42`, `max_tokens=64`):
  1. Repeat determinism   : prompt 0 twice back-to-back solo -> must match byte-for-byte.
  2. Batch identity       : N distinct prompts solo, then concurrently (C=N) -> every slot == solo.
  3. Post-batch lifecycle : solo prompt 0 immediately after C=N burst -> must not error or drift.
  4. Long-prompt prefill  : ~1,500-token deterministic prompt (`--long-prompt`) -> valid output.
  5. Cross-mode / build   : `--save-ref` / `--compare-ref` exact greedy diff (e.g. spec vs no-spec).
  6. Multi-size vision    : `--vision` sweeps `{33x19, 256x256, 1280x720, 720x1280, 2560x1440, 3000x40}`,
                            repeat determinism, 2-image turn, C=4 concurrent mixed-size burst, and post-vision text turn.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import math
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any

DEFAULT_PROMPTS: tuple[tuple[str, str], ...] = (
    ("code", "Write a concise Python function `fib(n)` returning the n-th Fibonacci number iteratively, with a 1-line docstring."),
    ("json", "Return a compact JSON object with keys `slot`, `planet`, `moons`, and `rings` for Saturn with `slot` set to \"SLOT_TAG_01\". No markdown fences."),
    ("prose", "Explain in three short sentences why L2 cache locality matters for GPU matrix-vector multiplication."),
    ("math", "Compute 37 * 43 step by step using the distributive property, then state the final integer."),
    ("json_mars", "Return a compact JSON object with keys `slot`, `planet`, `color` for Mars with `slot` set to \"SLOT_TAG_04\". No markdown fences."),
    ("math_493", "Compute 17 * 29 carefully and state only the final bold integer (e.g. **123**). Reference id SLOT_TAG_05."),
    ("sql", "Write a single SQL query selecting `user_id` and total `amount` from table `orders` grouped by `user_id` having total > 100. Tag SLOT_TAG_06."),
    ("regex", "Give one compact regex matching IPv4 octets 0-255 and explain it in one sentence. Tag SLOT_TAG_07."),
    ("json_jup", "Return a compact JSON object with keys `slot`, `planet`, `type` for Jupiter with `slot` set to \"SLOT_TAG_08\". No markdown fences."),
    ("math_851", "Compute 23 * 37 step by step and end with the final integer. Tag SLOT_TAG_09."),
    ("bitmath", "What is `(0x5A & 0x3C) | (0x12 << 1)` in decimal and hex? Answer in two lines. Tag SLOT_TAG_10."),
    ("json_ven", "Return a compact JSON object with keys `slot`, `planet`, `hot` (boolean) for Venus with `slot` set to \"SLOT_TAG_11\". No markdown fences."),
    ("math_1189", "Compute 29 * 41 step by step and state the final integer. Tag SLOT_TAG_12."),
    ("logic", "If all P are Q and no Q are R, can any P be R? Answer in one short sentence. Tag SLOT_TAG_13."),
    ("json_nep", "Return a compact JSON object with keys `slot`, `planet`, `order` (integer 8) for Neptune with `slot` set to \"SLOT_TAG_14\". No markdown fences."),
    ("math_1517", "Compute 37 * 41 step by step and state the final integer. Tag SLOT_TAG_15."),
)

SLOT_TAG_RE_PREFIX = "SLOT_TAG_"

DEFAULT_VISION_CASES: tuple[tuple[str, int, int, str, str], ...] = (
    ("33x19", 33, 19, "red_border", "Describe the main color of this image in one short sentence."),
    ("256x256", 256, 256, "green_blue_split", "Describe the two colors and layout of this image in one short sentence."),
    ("1280x720", 1280, 720, "blue_yellow_band", "Describe the colors and orientation of this image in one short sentence."),
    ("720x1280", 720, 1280, "yellow_purple_stripe", "Describe the colors and vertical layout of this image in one short sentence."),
    ("2560x1440", 2560, 1440, "cyan_magenta_quad", "Describe the colors and quadrants of this image in one short sentence."),
    ("3000x40", 3000, 40, "red_white_stripes", "Describe the stripe pattern and aspect ratio of this image in one short sentence."),
)


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def make_test_png_bytes(width_px: int, height_px: int, pattern: str = "red_border") -> bytes:
    if width_px < 1 or height_px < 1:
        raise ValueError(f"invalid PNG dimensions: {width_px}x{height_px}")

    def solid_row(rgb: tuple[int, int, int]) -> bytes:
        return b"\x00" + bytes(rgb) * width_px

    if pattern == "red_border":
        border = solid_row((245, 245, 245))
        if width_px >= 3:
            inner = b"\x00" + bytes((245, 245, 245)) + bytes((220, 30, 30)) * (width_px - 2) + bytes((245, 245, 245))
        else:
            inner = solid_row((220, 30, 30))
        raw = b"".join([border if (y == 0 or y == height_px - 1) else inner for y in range(height_px)])
    elif pattern == "green_blue_split":
        top_n = height_px // 2
        raw = solid_row((25, 200, 55)) * top_n + solid_row((25, 65, 220)) * (height_px - top_n)
    elif pattern == "blue_yellow_band":
        y0 = height_px // 3
        y1 = (2 * height_px) // 3
        blue = solid_row((25, 90, 230))
        yellow = solid_row((245, 220, 20))
        raw = blue * y0 + yellow * (y1 - y0) + blue * (height_px - y1)
    elif pattern == "yellow_purple_stripe":
        x0 = width_px // 3
        x1 = (2 * width_px) // 3
        row = (
            b"\x00"
            + bytes((245, 200, 20)) * x0
            + bytes((140, 30, 210)) * (x1 - x0)
            + bytes((245, 200, 20)) * (width_px - x1)
        )
        raw = row * height_px
    elif pattern == "cyan_magenta_quad":
        half_w = width_px // 2
        half_h = height_px // 2
        top_row = solid_row((20, 210, 220))
        bot_row = b"\x00" + bytes((20, 210, 220)) * half_w + bytes((185, 25, 145)) * (width_px - half_w)
        raw = top_row * half_h + bot_row * (height_px - half_h)
    elif pattern == "red_white_stripes":
        stripe_px = max(1, width_px // 12)
        parts: list[bytes] = [b"\x00"]
        x = 0
        toggle = False
        while x < width_px:
            run = min(stripe_px, width_px - x)
            parts.append(bytes((230, 30, 30) if not toggle else (245, 245, 245)) * run)
            x += run
            toggle = not toggle
        raw = b"".join(parts) * height_px
    else:
        raw = solid_row((100, 140, 200)) * height_px

    ihdr = struct.pack(">IIBBBBB", width_px, height_px, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw, level=1)
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def make_test_png_data_uri(width_px: int, height_px: int, pattern: str = "red_border") -> str:
    b64 = base64.b64encode(make_test_png_bytes(width_px, height_px, pattern)).decode("ascii")
    return f"data:image/png;base64,{b64}"


def make_long_prompt(target_tokens: int = 1500, *, tag: str = "") -> str:
    tag_prefix = f"[{tag}] " if tag else ""
    header = f"{tag_prefix}Below is a numbered hardware telemetry log. Read all entries carefully.\n"
    unit = (
        f"{tag_prefix}Entry {{i:04d}}: node=gpu{{g}} temp_c={{t}} power_w={{p}} "
        "ecc_err=0 clock_mhz=1890 mem_gb=22.4 status=nominal.\n"
    )
    # ~18-22 tokens per entry -> scale entries to reach >= target_tokens
    toks_per_entry = 20 if tag else 18
    n_entries = max(10, target_tokens // toks_per_entry)
    body = "".join(unit.format(i=i, g=i % 4, t=52 + (i % 17), p=240 + (i % 70)) for i in range(1, n_entries + 1))
    footer = f"\nQuestion: What was the total entry count (last entry number) and what was `ecc_err` on Entry {n_entries:04d}? Answer in one sentence."
    return header + body + footer


DEFAULT_TRAIN_SPEED_PROMPT = (
    "Two trains start 360 kilometers apart and travel toward each other on parallel tracks. "
    "Train A leaves Station X at 75 km/h, and Train B leaves Station Y 30 minutes later at 105 km/h. "
    "How many minutes after Train A departs do they meet, and how far from Station X is the meeting point? "
    "Show your reasoning step by step and clearly state the final answers."
)

DEFAULT_TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative repository file path"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_files",
            "description": "Search repository files for a regex pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern to search for"},
                    "path": {"type": "string", "description": "Directory or file to search"},
                },
                "required": ["pattern", "path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact target snippet in a file with new text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative repository file path"},
                    "old_string": {"type": "string", "description": "Exact text to replace"},
                    "new_string": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
]


def _make_tools_warmup_messages() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "You are a precise coding assistant. Use tools directly without extra chatter."},
        {"role": "user", "content": "Inspect src/config.h and src/main.cpp to check the default batch limit."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_read_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "src/config.h"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_read_1",
            "name": "read_file",
            "content": "struct RuntimeConfig {\n    struct Limits {\n        int max_batch = 4;\n        int max_tokens = 2048;\n    } limits;\n};\n",
        },
        {"role": "user", "content": "Now read src/main.cpp using read_file."},
    ]


def _make_tools_grep_messages() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "You are a precise coding assistant. Use tools directly without extra chatter."},
        {"role": "user", "content": "Search src/ for `max_batch` using grep_files."},
    ]


def _make_tools_ag_nested_messages() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "You are a precise coding assistant. Emit exactly ONE edit_file tool call and stop."},
        {
            "role": "user",
            "content": (
                "Update src/config.h so that inside `RuntimeConfig::Limits`, `int max_batch = 4;` becomes "
                "`int max_batch = 8;`. Make exactly one `edit_file` tool call."
            ),
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_read_nested",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "src/config.h"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_read_nested",
            "name": "read_file",
            "content": "struct RuntimeConfig {\n    struct Limits {\n        int max_batch = 4;\n        int max_tokens = 2048;\n    } limits;\n};\n",
        },
        {
            "role": "user",
            "content": "Apply the edit to src/config.h now with a single edit_file call changing `int max_batch = 4;` to `int max_batch = 8;`.",
        },
    ]


def make_long_ctx_math_prompt(target_tokens: int = 4000) -> str:
    header = (
        "Annual Laboratory Procurement & Facility Audit Ledger (FY2026).\n"
        "Read the entire ledger carefully; all pricing entries are authoritative.\n\n"
    )
    filler_unit = (
        "Audit Section {i:03d}: Wing B-{w} calibration verified on bench {b}; "
        "ambient_temp_c=21.{d} humidity_pct={h} airflow_cfm=420 power_rail_v=12.0 "
        "safety_interlock=armed filter_grade=HEPA14 status=compliant notes=routine_check.\n"
    )
    # ~34 tokens per filler line -> split evenly before and after the embedded equipment facts (~50% mark).
    total_lines = max(20, int(target_tokens) // 34)
    half = total_lines // 2
    first_half = "".join(
        filler_unit.format(i=i, w=(i % 6) + 1, b=(i % 12) + 1, d=i % 9, h=40 + (i % 15))
        for i in range(1, half + 1)
    )
    facts_block = (
        "\n--- Capital Equipment Pricing Schedule ---\n"
        "Equipment Item M-104 (Confocal Microscope): approved unit purchase price is $45,000.\n"
        "Equipment Item S-208 (Mass Spectrometer): approved unit purchase price is exactly 2x the price of the Confocal Microscope.\n"
        "Equipment Item C-312 (Ultracentrifuge): approved unit purchase price is $15,000 less than the Mass Spectrometer.\n"
        "--- End Capital Equipment Pricing Schedule ---\n\n"
    )
    second_half = "".join(
        filler_unit.format(i=i, w=(i % 6) + 1, b=(i % 12) + 1, d=i % 9, h=40 + (i % 15))
        for i in range(half + 1, total_lines + 1)
    )
    question = (
        "\nQuestion: Based strictly on the Capital Equipment Pricing Schedule above, what is the combined "
        "total cost in dollars of the Confocal Microscope, the Mass Spectrometer, and the Ultracentrifuge? "
        "State each of the three prices and give the final total clearly."
    )
    return header + first_half + facts_block + second_half + question


def check_long_ctx_math_answer(text: str) -> tuple[bool, str | None]:
    has_expected = ("210,000" in text) or ("210000" in text)
    has_forbidden = ("225,000" in text) or ("225000" in text)
    if has_forbidden:
        return False, "answer contains wrong total 225,000/225000 (#572/#569 long-ctx math regression)"
    if not has_expected:
        return False, f"answer missing expected total 210,000/210000 (got: {text[:160]!r})"
    return True, None


def _normalize_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_calls, list):
        return []
    out: list[dict[str, Any]] = []
    for tc in raw_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "")
        args_raw = fn.get("arguments")
        args_str = args_raw if isinstance(args_raw, str) else json.dumps(args_raw, sort_keys=True)
        out.append({"function": {"name": name, "arguments": args_str}})
    return out


def _canonical_tool_args(args_str: str) -> tuple[bool, str]:
    try:
        parsed = json.loads(args_str)
    except (ValueError, TypeError):
        return False, args_str
    if not isinstance(parsed, dict):
        return False, args_str
    return True, json.dumps(parsed, sort_keys=True, separators=(",", ":"))


def _first_diff(a: str, b: str) -> str:
    n = min(len(a), len(b))
    idx = next((i for i in range(n) if a[i] != b[i]), n)
    return f"first diff at char {idx}: ref={a[max(0, idx - 12):idx + 28]!r} vs got={b[max(0, idx - 12):idx + 28]!r}"


def _http_json(
    url: str,
    payload: dict[str, Any] | None,
    api_key: str,
    timeout_s: float,
    *,
    extra_headers: dict[str, str] | None = None,
) -> tuple[dict[str, Any], float]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="GET" if payload is None else "POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed = time.perf_counter() - t0
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}: {raw[:200]}")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        raise RuntimeError(f"HTTP {exc.code}: {body[:200]}") from exc
    except urllib.error.URLError as exc:
        raise ConnectionError(f"request failed ({url}): {exc.reason}") from exc
    obj = json.loads(raw)
    if isinstance(obj, dict) and obj.get("error"):
        raise RuntimeError(f"API error: {obj['error']}")
    return obj, elapsed


def discover_model(base_url: str, api_key: str, timeout_s: float) -> str:
    try:
        obj, _ = _http_json(f"{base_url.rstrip('/')}/v1/models", None, api_key, timeout_s)
        items = obj.get("data") or []
        if items and isinstance(items[0], dict) and items[0].get("id"):
            return str(items[0]["id"])
    except (ConnectionError, RuntimeError, ValueError, KeyError):
        pass
    return "default"


def fetch_server_stats(base_url: str, api_key: str, timeout_s: float) -> dict[str, Any] | None:
    try:
        obj, _ = _http_json(f"{base_url.rstrip('/')}/v1/stats", None, api_key, timeout_s)
        return obj if isinstance(obj, dict) else None
    except (ConnectionError, RuntimeError, ValueError, KeyError):
        return None


def _check_strict_perf(
    stats: dict[str, Any] | None,
    *,
    expect_mega_graph: bool,
    expect_l2_persist: bool,
    allowed_fallback_notes: set[str] | frozenset[str] | None = None,
    failures: list[str],
) -> bool:
    if not isinstance(stats, dict):
        failures.append("strict_perf: /v1/stats unavailable")
        return False
    gates = stats.get("perf_gates")
    if not isinstance(gates, dict):
        failures.append("strict_perf: /v1/stats missing perf_gates object")
        return False
    ok = True
    allowed = {str(t).strip() for t in (allowed_fallback_notes or ()) if str(t).strip()}
    notes = gates.get("fallback_notes") or []
    unexpected_notes = [
        n for n in notes if isinstance(n, dict) and str(n.get("tag") or "") not in allowed
    ]
    if unexpected_notes:
        summary = ", ".join(
            f"{n.get('tag', '?')}(x{n.get('count', 1)})" for n in unexpected_notes
        )
        failures.append(f"strict_perf: non-zero fallback notes [{summary}]")
        ok = False
    dec = str(gates.get("decode_graph") or "")
    spec = str(gates.get("spec_graph") or "")
    spec_covers_decode = spec.startswith("ON")
    if dec == "N/A":
        if not spec_covers_decode:
            failures.append(
                f"strict_perf: decode_graph={dec!r} with spec_graph={spec!r} (expected decode_graph=ON or spec_graph=ON)"
            )
            ok = False
    elif not dec.startswith("ON"):
        allow_nvme_offload = (
            dec == "OFF(tier3_nvme_experts)" and "decode_graph_off_offload_tier" in allowed
        )
        if not allow_nvme_offload:
            failures.append(f"strict_perf: decode_graph={dec!r} (expected ON)")
            ok = False
    if spec and spec != "N/A" and not spec.startswith("ON"):
        failures.append(f"strict_perf: spec_graph={spec!r} (expected ON or N/A)")
        ok = False
    mega = str(gates.get("mega_graph") or "")
    if expect_mega_graph and not mega.startswith("ON"):
        failures.append(f"strict_perf: mega_graph={mega!r} (expected ON)")
        ok = False
    l2p = str(gates.get("l2_persist") or "")
    if expect_l2_persist and not l2p.startswith("ON"):
        failures.append(f"strict_perf: l2_persist={l2p!r} (expected ON)")
        ok = False
    for gname in ("decode_graph", "spec_graph", "mega_graph", "batch_tree", "l2_hints", "l2_persist"):
        val = str(gates.get(gname) or "")
        if "partial=" in val:
            if gname == "mega_graph" and val.startswith("ON(") and "partial=constraint)" in val:
                continue
            failures.append(f"strict_perf: {gname}={val!r} dropped partially out of fast path")
            ok = False
    return ok


def _complete_messages(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    seed: int,
    api_key: str,
    timeout_s: float,
    want_logprobs: bool = False,
    top_logprobs: int = 5,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if tools is not None:
        payload["tools"] = tools
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice
    if want_logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = top_logprobs
    try:
        obj, elapsed = _http_json(
            f"{base_url.rstrip('/')}/v1/chat/completions",
            payload,
            api_key,
            timeout_s,
            extra_headers=extra_headers,
        )
    except RuntimeError as exc:
        if want_logprobs and "HTTP 400" in str(exc) and "logprobs" in str(exc).lower():
            payload.pop("logprobs", None)
            payload.pop("top_logprobs", None)
            obj, elapsed = _http_json(
                f"{base_url.rstrip('/')}/v1/chat/completions",
                payload,
                api_key,
                timeout_s,
                extra_headers=extra_headers,
            )
        else:
            raise
    choices = obj.get("choices") or []
    if not choices:
        raise RuntimeError(f"missing choices in response: {str(obj)[:200]}")
    msg = choices[0].get("message") or {}
    reply_content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or "")
    tool_calls = _normalize_tool_calls(msg.get("tool_calls"))
    text = f"<think>{reasoning}</think>{reply_content}" if reasoning else reply_content
    finish_reason = str(choices[0].get("finish_reason") or "")
    lp_obj = choices[0].get("logprobs")
    lp_content = lp_obj.get("content") if isinstance(lp_obj, dict) and isinstance(lp_obj.get("content"), list) else None
    usage = obj.get("usage") or {}
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    comp_toks = int(usage.get("completion_tokens") or 0)
    prompt_details = usage.get("prompt_tokens_details")
    cached_toks = int(prompt_details.get("cached_tokens") or 0) if isinstance(prompt_details, dict) else 0
    if not text.strip() and not tool_calls:
        raise RuntimeError(f"empty completion (finish_reason={finish_reason!r}, usage={usage})")
    res: dict[str, Any] = {
        "text": text,
        "content": reply_content,
        "reasoning_content": reasoning,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "elapsed_s": round(elapsed, 4),
    }
    if tool_calls:
        res["tool_calls"] = tool_calls
    if lp_content is not None:
        res["logprobs"] = lp_content
    return res


def _complete_content(
    base_url: str,
    model: str,
    content: str | list[dict[str, Any]],
    *,
    max_tokens: int,
    seed: int,
    api_key: str,
    timeout_s: float,
    want_logprobs: bool = False,
    top_logprobs: int = 5,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    return _complete_messages(
        base_url,
        model,
        [{"role": "user", "content": content}],
        max_tokens=max_tokens,
        seed=seed,
        api_key=api_key,
        timeout_s=timeout_s,
        want_logprobs=want_logprobs,
        top_logprobs=top_logprobs,
        extra_headers=extra_headers,
    )


def complete_one(
    base_url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int,
    seed: int,
    api_key: str,
    timeout_s: float,
    want_logprobs: bool = False,
    top_logprobs: int = 5,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    return _complete_content(
        base_url,
        model,
        prompt,
        max_tokens=max_tokens,
        seed=seed,
        api_key=api_key,
        timeout_s=timeout_s,
        want_logprobs=want_logprobs,
        top_logprobs=top_logprobs,
        extra_headers=extra_headers,
    )


def complete_vision(
    base_url: str,
    model: str,
    image_uris: list[str],
    prompt: str,
    *,
    max_tokens: int,
    seed: int,
    api_key: str,
    timeout_s: float,
) -> dict[str, Any]:
    parts: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": uri}} for uri in image_uris
    ]
    parts.append({"type": "text", "text": prompt})
    return _complete_content(
        base_url,
        model,
        parts,
        max_tokens=max_tokens,
        seed=seed,
        api_key=api_key,
        timeout_s=timeout_s,
    )


def _extract_slot_tags(text: str) -> set[str]:
    tags: set[str] = set()
    start = 0
    while True:
        idx = text.find(SLOT_TAG_RE_PREFIX, start)
        if idx < 0:
            break
        end = idx + len(SLOT_TAG_RE_PREFIX)
        while end < len(text) and (text[end].isalnum() or text[end] == "_"):
            end += 1
        tags.add(text[idx:end])
        start = end
    return tags


def detect_stutter_corruption(text: str) -> str | None:
    """Detect repeated-token stutters such as '**493**\\n\\n3**\\n\\n3**' or duplicate JSON fragments."""
    n = len(text)
    if n < 12:
        return None
    for span in range(3, min(40, n // 3 + 1)):
        for i in range(0, n - span * 3 + 1):
            chunk = text[i : i + span]
            if not chunk.strip():
                continue
            if text[i + span : i + 2 * span] == chunk and text[i + 2 * span : i + 3 * span] == chunk:
                if len(set(chunk)) > 1:
                    return f"3x repeated fragment {chunk!r} at char {i}"
    return None


def _check_slot_health(
    label: str,
    name: str,
    prompt: str,
    res: dict[str, Any],
    all_tags: set[str],
    failures: list[str],
) -> bool:
    ok = True
    own_tags = _extract_slot_tags(prompt)
    found_tags = _extract_slot_tags(res["text"])
    leaked = sorted((found_tags & all_tags) - own_tags)
    if leaked:
        failures.append(f"{label}: cross-slot tag leak {leaked}")
        ok = False
    stutter = detect_stutter_corruption(res.get("content") or res["text"])
    if stutter is not None:
        failures.append(f"{label}: duplicate-token stutter ({stutter})")
        ok = False
    if name.startswith("json") and res.get("finish_reason") == "stop":
        body = (res.get("content") or res["text"]).strip()
        if body.startswith("{") or body.startswith("["):
            try:
                json.loads(body)
            except json.JSONDecodeError as exc:
                failures.append(f"{label}: invalid JSON ({exc.msg}): {body[:120]!r}")
                ok = False
    return ok


def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _token_matches(a: dict[str, Any], b: dict[str, Any]) -> bool:
    a_bytes = a.get("bytes")
    b_bytes = b.get("bytes")
    if isinstance(a_bytes, list) and isinstance(b_bytes, list) and a_bytes and b_bytes:
        return a_bytes == b_bytes
    a_tok = a.get("token")
    b_tok = b.get("token")
    return isinstance(a_tok, str) and isinstance(b_tok, str) and a_tok == b_tok


def _top2_logprob_entries(ref_entry: dict[str, Any]) -> list[tuple[float, dict[str, Any]]] | None:
    if _finite_float(ref_entry.get("logprob")) is None:
        return None
    raw_tops = ref_entry.get("top_logprobs")
    if not isinstance(raw_tops, list) or not raw_tops:
        return None
    scored_tops: list[tuple[float, int, dict[str, Any]]] = []
    for cand in raw_tops:
        if not isinstance(cand, dict):
            return None
        lp_val = _finite_float(cand.get("logprob"))
        cand_tok = cand.get("token")
        if lp_val is None or not isinstance(cand_tok, str) or not cand_tok:
            return None
        scored_tops.append((lp_val, 1 if _token_matches(cand, ref_entry) else 0, cand))
    if not scored_tops:
        return None
    scored_tops.sort(key=lambda item: (item[0], item[1]), reverse=True)
    top2 = [(lp, cand) for lp, _, cand in scored_tops[:2]]
    return top2 if _token_matches(top2[0][1], ref_entry) else None


def _match_top2_prefix(
    top2: list[tuple[float, dict[str, Any]]],
    rem: str,
    canon: Any = None,
) -> tuple[float | None, str]:
    best_lp: float | None = None
    best_tok = ""
    for lp_val, cand in top2:
        cand_tok = cand.get("token")
        if not isinstance(cand_tok, str) or not cand_tok:
            continue
        tok = canon(cand_tok) if canon is not None else cand_tok
        if tok and rem.startswith(tok) and len(tok) > len(best_tok):
            best_lp = lp_val
            best_tok = tok
    return best_lp, best_tok


def _check_equal(label: str, ref: dict[str, Any], got: dict[str, Any], failures: list[str]) -> bool:
    if ref["text"] != got["text"]:
        failures.append(f"{label}: text mismatch ({_first_diff(ref['text'], got['text'])})")
        return False
    if ref["finish_reason"] != got["finish_reason"]:
        failures.append(f"{label}: finish_reason mismatch ({ref['finish_reason']!r} vs {got['finish_reason']!r})")
        return False
    return True


def _check_batch_equal(
    label: str,
    ref: dict[str, Any],
    got: dict[str, Any],
    *,
    strict_batch_exact: bool,
    max_logprob_gap: float,
    fetch_solo_logprobs: Any,
    failures: list[str],
    fetch_batch_logprobs: Any = None,
) -> tuple[bool, dict[str, Any] | None]:
    if ref["text"] == got["text"] and ref["finish_reason"] == got["finish_reason"]:
        return True, None
    if strict_batch_exact or fetch_solo_logprobs is None:
        return _check_equal(label, ref, got, failures), None

    solo_lp = fetch_solo_logprobs()
    if not isinstance(solo_lp, dict):
        return _check_equal(label, ref, got, failures), None
    lp_text = solo_lp.get("text")
    ref_lps = solo_lp.get("logprobs")
    if not isinstance(lp_text, str) or not (isinstance(ref_lps, list) and ref_lps):
        return _check_equal(label, ref, got, failures), None

    def _canon_lp_tok(tok: str) -> str:
        if tok == "[THINK]":
            return "<think>"
        if tok == "[/THINK]":
            return "</think>"
        return tok

    lp_full = "".join(
        _canon_lp_tok(e.get("token"))
        for e in ref_lps
        if isinstance(e, dict) and isinstance(e.get("token"), str)
    )
    aligned_ref = ref["text"]
    aligned_got = got["text"]
    aligned_lp = lp_text
    in_synthetic_think = False
    if aligned_ref.startswith("<think>") and not lp_full.startswith("<think>"):
        if not aligned_got.startswith("<think>") or not aligned_lp.startswith("<think>"):
            return _check_equal(label, ref, got, failures), None
        aligned_ref = aligned_ref[len("<think>") :]
        aligned_got = aligned_got[len("<think>") :]
        aligned_lp = aligned_lp[len("<think>") :]
        in_synthetic_think = True

    def _matches_aligned_prefix(idx: int) -> bool:
        piece = ""
        first_checked = False
        for j in range(idx, min(len(ref_lps), idx + 4)):
            entry = ref_lps[j]
            raw = entry.get("token") if isinstance(entry, dict) else None
            if not isinstance(raw, str) or not raw:
                return False
            ct = _canon_lp_tok(raw)
            if not first_checked:
                first_checked = True
                if not aligned_lp.startswith(ct):
                    if ct.lstrip() and aligned_lp.startswith(ct.lstrip()):
                        ct = ct.lstrip()
                    else:
                        return False
            cand_piece = piece + ct
            if aligned_lp.startswith(cand_piece):
                piece = cand_piece
                continue
            if aligned_lp[len(piece) :].startswith("</think>"):
                break
            return False
        return bool(piece)

    start_lp_idx = 0
    if in_synthetic_think and ref_lps:
        first_raw = ref_lps[0].get("token") if isinstance(ref_lps[0], dict) else None
        first_ok = (
            isinstance(first_raw, str)
            and bool(first_raw)
            and _matches_aligned_prefix(0)
        )
        if not first_ok:
            max_hdr = min(len(ref_lps), 16)
            sep_idx = -1
            for k in range(max_hdr):
                cand = ref_lps[k]
                cand_tok = cand.get("token") if isinstance(cand, dict) else None
                if isinstance(cand_tok, str) and cand_tok.strip() == "<|message|>":
                    sep_idx = k
                    break
            if 0 <= sep_idx + 1 < len(ref_lps) and _matches_aligned_prefix(sep_idx + 1):
                start_lp_idx = sep_idx + 1
            else:
                for k in range(1, max_hdr):
                    if _matches_aligned_prefix(k):
                        start_lp_idx = k
                        break

    pos = 0
    for div_idx, ref_entry in enumerate(ref_lps[start_lp_idx:], start=start_lp_idx):
        if not isinstance(ref_entry, dict):
            return _check_equal(label, ref, got, failures), None
        raw_tok_s = ref_entry.get("token")
        if not isinstance(raw_tok_s, str) or not raw_tok_s:
            return _check_equal(label, ref, got, failures), None
        tok_s = _canon_lp_tok(raw_tok_s)
        if pos == 0 and div_idx == start_lp_idx and not aligned_lp.startswith(tok_s):
            if tok_s.lstrip() and aligned_lp.startswith(tok_s.lstrip()):
                tok_s = tok_s.lstrip()
        if not aligned_lp[pos:].startswith(tok_s):
            stripped = tok_s.strip()
            near_think_end = (
                aligned_lp[pos:].startswith("</think>")
                or aligned_lp[:pos].endswith("</think>")
            )
            if near_think_end and not stripped:
                continue
            if (
                in_synthetic_think
                and stripped.startswith("<|")
                and stripped.endswith("|>")
                and not aligned_lp[pos:].startswith("<|")
            ):
                continue
            if aligned_lp[:pos].endswith("</think>") and aligned_lp[pos:].startswith(tok_s.lstrip()):
                tok_s = tok_s.lstrip()
            elif stripped == "</think>" and aligned_lp[pos:].startswith("</think>"):
                tok_s = "</think>"
            elif (
                aligned_lp[pos:].startswith(tok_s.rstrip())
                and aligned_lp[pos + len(tok_s.rstrip()) :].startswith("</think>")
            ):
                tok_s = tok_s.rstrip()
            elif (
                in_synthetic_think
                and aligned_lp[pos:].startswith("</think>")
                and (stripped.startswith("<|") or stripped in ("assistant", "final", "thought", "commentary", "self", "to=user", "to=self"))
            ):
                continue
            elif (
                in_synthetic_think
                and aligned_lp[pos:].startswith("</think>")
                and aligned_lp[pos + len("</think>") :].startswith(tok_s.lstrip())
            ):
                pos += len("</think>")
                tok_s = tok_s.lstrip()
            else:
                return _check_equal(label, ref, got, failures), None
        ref_matches_lp = aligned_ref[pos:].startswith(tok_s)
        got_matches_lp = aligned_got[pos:].startswith(tok_s)
        if ref_matches_lp and got_matches_lp:
            pos += len(tok_s)
            continue

        top2 = _top2_logprob_entries(ref_entry)
        if top2 is None:
            return _check_equal(label, ref, got, failures), None
        top1_lp, _top1_entry = top2[0]

        ref_rem = aligned_ref[pos:]
        got_rem = aligned_got[pos:]
        ref_lp, ref_tok = _match_top2_prefix(top2, ref_rem, _canon_lp_tok)
        got_lp, got_tok = _match_top2_prefix(top2, got_rem, _canon_lp_tok)

        if ref_lp is None or got_lp is None:
            top2_desc = [(c.get("token"), round(lp, 4)) for lp, c in top2]
            miss_side = "batch" if got_lp is None else "solo"
            miss_rem = got_rem if got_lp is None else ref_rem
            failures.append(
                f"{label}: token[{div_idx}] {miss_side}={miss_rem[:24]!r} outside solo top-2 "
                f"{top2_desc} ({_first_diff(ref['text'], got['text'])})"
            )
            return False, None

        if ref_tok == got_tok:
            lp_branch_gap = abs(top1_lp - ref_lp)
            if (
                fetch_batch_logprobs is not None
                and math.isfinite(lp_branch_gap)
                and 0.0 <= lp_branch_gap <= max_logprob_gap
            ):
                batch_lp = fetch_batch_logprobs()
                if isinstance(batch_lp, dict) and isinstance(batch_lp.get("text"), str):
                    lp_ok, lp_flip = _check_batch_equal(
                        label,
                        solo_lp,
                        batch_lp,
                        strict_batch_exact=False,
                        max_logprob_gap=max_logprob_gap,
                        fetch_solo_logprobs=lambda: solo_lp,
                        failures=failures,
                    )
                    if not lp_ok:
                        return False, None
                    return True, lp_flip or {
                        "slot": label,
                        "token_index": div_idx,
                        "solo_token": ref_tok,
                        "batch_token": got_tok,
                        "solo_top1_logprob": round(top1_lp, 6),
                        "batch_in_solo_logprob": round(ref_lp, 6),
                        "gap_nats": round(lp_branch_gap, 6),
                        "verified_via_batch_logprobs": True,
                    }
            return _check_equal(label, ref, got, failures), None

        gap = abs(ref_lp - got_lp)
        if not math.isfinite(gap) or gap < 0.0 or gap > max_logprob_gap:
            failures.append(
                f"{label}: token[{div_idx}] logprob gap {gap:.4f} nats > {max_logprob_gap:.4f} "
                f"(solo={ref_tok!r}:{ref_lp:.4f} vs batch={got_tok!r}:{got_lp:.4f}) "
                f"({_first_diff(ref['text'], got['text'])})"
            )
            return False, None

        return True, {
            "slot": label,
            "token_index": div_idx,
            "solo_token": ref_tok,
            "batch_token": got_tok,
            "solo_top1_logprob": round(top1_lp, 6),
            "batch_in_solo_logprob": round(got_lp, 6),
            "gap_nats": round(gap, 6),
        }

    return _check_equal(label, ref, got, failures), None


def _run_concurrent_wave(
    wave_prompts: list[tuple[str, str]],
    solo: dict[str, dict[str, Any]],
    call: Any,
    label_prefix: str,
    all_tags: set[str],
    failures: list[str],
    *,
    strict_batch_exact: bool = True,
    max_logprob_gap: float = 0.15,
    fetch_solo_logprobs_for: Any = None,
    call_with_logprobs: Any = None,
) -> tuple[bool, dict[str, dict[str, Any]], float, int, float, list[dict[str, Any]]]:
    c = len(wave_prompts)
    barrier = threading.Barrier(c)
    batch: dict[str, dict[str, Any]] = {}
    batch_errors: dict[str, str] = {}

    def worker(name: str, prompt: str) -> tuple[str, dict[str, Any] | None, str | None]:
        barrier.wait(timeout=15.0)
        try:
            return name, call(prompt), None
        except Exception as exc:
            return name, None, str(exc)

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
        futs = [pool.submit(worker, name, prompt) for name, prompt in wave_prompts]
        for fut in futs:
            name, res, err = fut.result()
            if err is not None:
                batch_errors[name] = err
                failures.append(f"{label_prefix}[{name}]: {err}")
            elif res is not None:
                batch[name] = res
    wall_s = time.perf_counter() - t0
    ok = not batch_errors
    near_ties: list[dict[str, Any]] = []
    batch_lp_cache: dict[str, dict[str, Any]] | None = None

    def fetch_batch_logprobs_for(target_name: str) -> dict[str, Any] | None:
        nonlocal batch_lp_cache
        if call_with_logprobs is None:
            return None
        if batch_lp_cache is None:
            batch_lp_cache = {}
            lp_barrier = threading.Barrier(c)

            def lp_worker(w_name: str, w_prompt: str) -> tuple[str, dict[str, Any] | None]:
                lp_barrier.wait(timeout=15.0)
                try:
                    return w_name, call_with_logprobs(w_prompt)
                except Exception:  # noqa: BLE001
                    return w_name, None

            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as lp_pool:
                lp_futs = [lp_pool.submit(lp_worker, w_name, w_prompt) for w_name, w_prompt in wave_prompts]
                for lp_fut in lp_futs:
                    w_name, w_res = lp_fut.result()
                    if isinstance(w_res, dict):
                        batch_lp_cache[w_name] = w_res
        return batch_lp_cache.get(target_name)

    for name, prompt in wave_prompts:
        if name in batch:
            lp_fetcher = (
                (lambda n=name, p=prompt: fetch_solo_logprobs_for(n, p))
                if fetch_solo_logprobs_for is not None
                else None
            )
            batch_lp_fetcher = (
                (lambda n=name: fetch_batch_logprobs_for(n))
                if call_with_logprobs is not None
                else None
            )
            eq_ok, flip = _check_batch_equal(
                f"{label_prefix}[{name}]",
                solo[name],
                batch[name],
                strict_batch_exact=strict_batch_exact,
                max_logprob_gap=max_logprob_gap,
                fetch_solo_logprobs=lp_fetcher,
                failures=failures,
                fetch_batch_logprobs=batch_lp_fetcher,
            )
            if flip is not None:
                near_ties.append(flip)
            ok = eq_ok and ok
            ok = _check_slot_health(f"{label_prefix}[{name}]", name, prompt, batch[name], all_tags, failures) and ok
    toks = sum(r["completion_tokens"] for r in batch.values())
    tps = round(toks / wall_s, 2) if wall_s > 0 else 0.0
    return ok, batch, wall_s, toks, tps, near_ties


def _run_vision_checks(
    base_url: str,
    model: str,
    *,
    solo_text_name: str,
    solo_text_prompt: str,
    solo_text_ref: dict[str, Any],
    max_tokens: int,
    seed: int,
    api_key: str,
    timeout_s: float,
    checks: dict[str, str],
    failures: list[str],
) -> dict[str, Any]:
    uris: dict[str, str] = {}
    prompts: dict[str, str] = {}
    for label, width_px, height_px, pattern, prompt in DEFAULT_VISION_CASES:
        uris[label] = make_test_png_data_uri(width_px, height_px, pattern)
        prompts[label] = prompt

    def call_vision(img_uris: list[str], prompt: str) -> dict[str, Any]:
        return complete_vision(
            base_url,
            model,
            img_uris,
            prompt,
            max_tokens=max_tokens,
            seed=seed,
            api_key=api_key,
            timeout_s=timeout_s,
        )

    def check_vision_health(label: str, res: dict[str, Any]) -> bool:
        stutter = detect_stutter_corruption(res.get("content") or res["text"])
        if stutter is not None:
            failures.append(f"{label}: duplicate-token stutter ({stutter})")
            return False
        return True

    # V1: Single-image multi-size sweep
    sizes_out: dict[str, dict[str, Any]] = {}
    sizes_ok = True
    for label, _w, _h, _pat, prompt in DEFAULT_VISION_CASES:
        try:
            res = call_vision([uris[label]], prompt)
            sizes_out[label] = res
            sizes_ok = check_vision_health(f"vision_sizes[{label}]", res) and sizes_ok
        except Exception as exc:
            sizes_out[label] = {"error": str(exc)}
            failures.append(f"vision_sizes[{label}]: {exc}")
            sizes_ok = False
    valid_texts = {r["text"] for r in sizes_out.values() if isinstance(r, dict) and "text" in r}
    if len(sizes_out) == len(DEFAULT_VISION_CASES) and len(valid_texts) < 2:
        failures.append("vision_sizes: all distinct color/pattern images produced identical degenerate output")
        sizes_ok = False
    checks["vision_sizes"] = "PASS" if sizes_ok else "FAIL"

    # V2: Repeat determinism on the same image (Solo_A == Solo_B)
    repeat_label = "256x256"
    repeat_out: dict[str, Any] = {}
    repeat_ok = False
    if "text" in sizes_out.get(repeat_label, {}):
        try:
            repeat_out = call_vision([uris[repeat_label]], prompts[repeat_label])
            repeat_ok = _check_equal(
                f"vision_repeat[{repeat_label}]",
                sizes_out[repeat_label],
                repeat_out,
                failures,
            )
        except Exception as exc:
            repeat_out = {"error": str(exc)}
            failures.append(f"vision_repeat[{repeat_label}]: {exc}")
    else:
        failures.append(f"vision_repeat[{repeat_label}]: reference solo image failed")
    checks["vision_repeat"] = "PASS" if repeat_ok else "FAIL"

    # V3: Multi-image turn (2 different-size images in one message)
    multi_out: dict[str, Any] = {}
    multi_ok = False
    try:
        multi_out = call_vision(
            [uris["33x19"], uris["256x256"]],
            "Compare the main colors of the first image and the second image in one short sentence.",
        )
        multi_ok = check_vision_health("vision_multi_image", multi_out)
    except Exception as exc:
        multi_out = {"error": str(exc)}
        failures.append(f"vision_multi_image: {exc}")
    checks["vision_multi_image"] = "PASS" if multi_ok else "FAIL"

    # V4: Concurrent C=4 mixed-size image requests
    conc_labels = ("33x19", "256x256", "720x1280", "3000x40")
    barrier = threading.Barrier(len(conc_labels))
    conc_out: dict[str, dict[str, Any]] = {}
    conc_ok = True

    def vision_worker(label: str) -> tuple[str, dict[str, Any] | None, str | None]:
        barrier.wait(timeout=15.0)
        try:
            return label, call_vision([uris[label]], prompts[label]), None
        except Exception as exc:
            return label, None, str(exc)

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(conc_labels)) as pool:
        futs = [pool.submit(vision_worker, lbl) for lbl in conc_labels]
        for fut in futs:
            lbl, res, err = fut.result()
            if err is not None:
                conc_out[lbl] = {"error": err}
                failures.append(f"vision_concurrent[{lbl}]: {err}")
                conc_ok = False
            elif res is not None:
                conc_out[lbl] = res
                conc_ok = check_vision_health(f"vision_concurrent[{lbl}]", res) and conc_ok
    conc_wall_s = round(time.perf_counter() - t0, 3)
    checks["vision_concurrent"] = "PASS" if conc_ok else "FAIL"

    # V5: Post-vision text-only turn (proves vision did not corrupt KV / prefix cache)
    post_text_out: dict[str, Any] = {}
    post_text_ok = False
    try:
        post_text_out = complete_one(
            base_url,
            model,
            solo_text_prompt,
            max_tokens=max_tokens,
            seed=seed,
            api_key=api_key,
            timeout_s=timeout_s,
        )
        post_text_ok = _check_equal(
            f"vision_post_text[{solo_text_name}]",
            solo_text_ref,
            post_text_out,
            failures,
        )
    except Exception as exc:
        post_text_out = {"error": str(exc)}
        failures.append(f"vision_post_text[{solo_text_name}]: {exc}")
    checks["vision_post_text"] = "PASS" if post_text_ok else "FAIL"

    all_ok = sizes_ok and repeat_ok and multi_ok and conc_ok and post_text_ok
    checks["vision"] = "PASS" if all_ok else "FAIL"
    return {
        "sizes": sizes_out,
        "repeat": repeat_out,
        "multi_image": multi_out,
        "concurrent": {
            "concurrency": len(conc_labels),
            "wall_s": conc_wall_s,
            "outputs": conc_out,
        },
        "post_text": post_text_out,
        "passed": all_ok,
    }


def _run_kv_reuse_checks(
    base_url: str,
    model: str,
    *,
    target_tokens: int,
    max_tokens: int,
    seed: int,
    api_key: str,
    timeout_s: float,
    checks: dict[str, str],
    failures: list[str],
) -> dict[str, Any]:
    eff_tokens = max(2560, int(target_tokens))
    gen_tokens = min(max(16, max_tokens), 48)

    def send(msgs: list[dict[str, Any]]) -> dict[str, Any]:
        out = _complete_messages(
            base_url,
            model,
            msgs,
            max_tokens=gen_tokens,
            seed=seed,
            api_key=api_key,
            timeout_s=timeout_s,
        )
        st = fetch_server_stats(base_url, api_key, timeout_s)
        if isinstance(st, dict) and isinstance(st.get("last_request"), dict):
            out["reuse"] = str(st["last_request"].get("reuse") or "")
        return out

    def check_hit(label: str, base_turn: dict[str, Any], next_turn: dict[str, Any]) -> bool:
        base_prompt = int(base_turn.get("prompt_tokens") or 0)
        cached = int(next_turn.get("cached_tokens") or 0)
        reuse = str(next_turn.get("reuse") or "")
        min_cached = max(1, base_prompt // 2)
        ok = True
        if base_prompt <= 2048:
            failures.append(
                f"{label}: base prompt_tokens={base_prompt} <= 2048 (must exceed elastic VMM initial floor)"
            )
            ok = False
        if cached < min_cached:
            failures.append(
                f"{label}: cached_tokens={cached} < {min_cached} "
                f"(base_prompt={base_prompt}, reuse={reuse or 'unknown'})"
            )
            ok = False
        if reuse == "none":
            failures.append(f"{label}: /v1/stats last_request.reuse='none' (expected extend/checkpoint/parked)")
            ok = False
        return ok

    # 1. Single-conversation growth (S1 -> S2) above the 2,048-token elastic VMM floor.
    s1_prompt = make_long_prompt(eff_tokens, tag="CONV_SINGLE_S1")
    s1_msgs: list[dict[str, Any]] = [{"role": "user", "content": s1_prompt}]
    s1 = send(s1_msgs)
    s2_msgs = [
        *s1_msgs,
        {"role": "assistant", "content": s1.get("content") or s1["text"]},
        {"role": "user", "content": "Follow-up S2: restate the last entry number and ecc_err in one sentence."},
    ]
    s2 = send(s2_msgs)
    single_ok = check_hit("kv_reuse_single[S1->S2]", s1, s2)
    checks["kv_reuse_single"] = "PASS" if single_ok else "FAIL"

    # 2. Alternating two >2K conversations (A1 -> B1 -> A2 -> B2) forcing cache switch & parking/restore.
    a1_prompt = make_long_prompt(eff_tokens, tag="CONV_ALT_A")
    b1_prompt = make_long_prompt(eff_tokens, tag="CONV_ALT_B")
    a1_msgs: list[dict[str, Any]] = [{"role": "user", "content": a1_prompt}]
    b1_msgs: list[dict[str, Any]] = [{"role": "user", "content": b1_prompt}]
    a1 = send(a1_msgs)
    b1 = send(b1_msgs)
    a2_msgs = [
        *a1_msgs,
        {"role": "assistant", "content": a1.get("content") or a1["text"]},
        {"role": "user", "content": "Follow-up A2: confirm the last entry number in CONV_ALT_A in one sentence."},
    ]
    a2 = send(a2_msgs)
    alt_a2_ok = check_hit("kv_reuse_alt[A2]", a1, a2)
    checks["kv_reuse_alt_a2"] = "PASS" if alt_a2_ok else "FAIL"

    b2_msgs = [
        *b1_msgs,
        {"role": "assistant", "content": b1.get("content") or b1["text"]},
        {"role": "user", "content": "Follow-up B2: confirm the last entry number in CONV_ALT_B in one sentence."},
    ]
    b2 = send(b2_msgs)
    alt_b2_ok = check_hit("kv_reuse_alt[B2]", b1, b2)
    checks["kv_reuse_alt_b2"] = "PASS" if alt_b2_ok else "FAIL"

    all_ok = single_ok and alt_a2_ok and alt_b2_ok
    checks["kv_reuse"] = "PASS" if all_ok else "FAIL"
    return {
        "target_tokens": eff_tokens,
        "single": {"s1": s1, "s2": s2},
        "alternating": {"a1": a1, "b1": b1, "a2": a2, "b2": b2},
        "passed": all_ok,
    }


def _check_tool_calls_equal(
    label: str,
    ref: dict[str, Any],
    got: dict[str, Any],
    failures: list[str],
) -> bool:
    ref_calls = _normalize_tool_calls(ref.get("tool_calls"))
    got_calls = _normalize_tool_calls(got.get("tool_calls"))
    if len(ref_calls) != len(got_calls):
        failures.append(f"{label}: tool_calls count mismatch ({len(ref_calls)} vs {len(got_calls)})")
        return False
    for idx, (rc, gc) in enumerate(zip(ref_calls, got_calls)):
        r_name = rc["function"]["name"]
        g_name = gc["function"]["name"]
        if r_name != g_name:
            failures.append(f"{label}: tool_calls[{idx}].function.name mismatch ({r_name!r} vs {g_name!r})")
            return False
        r_ok, r_args = _canonical_tool_args(rc["function"]["arguments"])
        g_ok, g_args = _canonical_tool_args(gc["function"]["arguments"])
        if not r_ok or not g_ok or r_args != g_args:
            if rc["function"]["arguments"] != gc["function"]["arguments"]:
                failures.append(
                    f"{label}: tool_calls[{idx}].function.arguments mismatch "
                    f"({rc['function']['arguments']!r} vs {gc['function']['arguments']!r})"
                )
                return False
    return True


def _tool_call_near_tie_flip(
    label: str,
    ref: dict[str, Any],
    got: dict[str, Any],
    fetch_logprobs: Any,
    *,
    max_logprob_gap: float = 0.15,
) -> dict[str, Any] | None:
    ref_calls = _normalize_tool_calls(ref.get("tool_calls"))
    got_calls = _normalize_tool_calls(got.get("tool_calls"))
    if len(ref_calls) != 1 or len(got_calls) != 1:
        return None
    if ref_calls[0]["function"]["name"] != got_calls[0]["function"]["name"]:
        return None
    r_ok, r_canon = _canonical_tool_args(ref_calls[0]["function"]["arguments"])
    g_ok, g_canon = _canonical_tool_args(got_calls[0]["function"]["arguments"])
    if not r_ok or not g_ok or r_canon == g_canon:
        return None
    r_obj = json.loads(r_canon)
    g_obj = json.loads(g_canon)
    if not isinstance(r_obj, dict) or not isinstance(g_obj, dict) or r_obj.keys() != g_obj.keys():
        return None
    diff_keys = [k for k in r_obj if r_obj[k] != g_obj[k]]
    if not diff_keys or any(not isinstance(r_obj[k], str) or not isinstance(g_obj[k], str) for k in diff_keys):
        return None

    lp_out = fetch_logprobs()
    if not isinstance(lp_out, dict):
        return None
    lp_entries = lp_out.get("logprobs")
    if not isinstance(lp_entries, list) or not lp_entries:
        return None
    lp_calls = _normalize_tool_calls(lp_out.get("tool_calls"))
    if len(lp_calls) != 1 or lp_calls[0]["function"]["name"] != ref_calls[0]["function"]["name"]:
        return None
    lp_ok, lp_canon = _canonical_tool_args(lp_calls[0]["function"]["arguments"])
    if not lp_ok:
        return None
    if lp_canon == r_canon:
        lp_obj, other_obj = r_obj, g_obj
    elif lp_canon == g_canon:
        lp_obj, other_obj = g_obj, r_obj
    else:
        return None

    raw_parts: list[str] = []
    spans: list[tuple[int, int, int, dict[str, Any]]] = []
    cursor = 0
    for idx, entry in enumerate(lp_entries):
        if not isinstance(entry, dict) or not isinstance(entry.get("token"), str):
            return None
        tok = entry["token"]
        raw_parts.append(tok)
        spans.append((cursor, cursor + len(tok), idx, entry))
        cursor += len(tok)
    raw_text = "".join(raw_parts)

    best_loc: tuple[int, str, str, str] | None = None
    for k in diff_keys:
        lp_val = lp_obj[k]
        other_val = other_obj[k]
        key_pos = raw_text.find(k)
        search_from = key_pos + len(k) if key_pos >= 0 else 0
        for candidate in (lp_val, json.dumps(lp_val)[1:-1]):
            if not candidate:
                continue
            pos = raw_text.find(candidate, search_from)
            if pos < 0:
                pos = raw_text.find(candidate)
            if pos >= 0:
                other_cand = other_val if candidate == lp_val else json.dumps(other_val)[1:-1]
                if best_loc is None or pos < best_loc[0]:
                    best_loc = (pos, k, candidate, other_cand)
                break
    if best_loc is None:
        return None

    val_pos, diff_key, lp_val_s, other_val_s = best_loc
    off = 0
    while off < len(lp_val_s) and off < len(other_val_s) and lp_val_s[off] == other_val_s[off]:
        off += 1
    div_char = val_pos + off
    div_entry: tuple[int, dict[str, Any]] | None = None
    for s_pos, _e_pos, idx, entry in spans:
        if s_pos == div_char:
            div_entry = (idx, entry)
            break
    if div_entry is None:
        return None

    div_idx, ref_entry = div_entry
    top2 = _top2_logprob_entries(ref_entry)
    if top2 is None:
        return None
    lp_match_lp, lp_match_tok = _match_top2_prefix(top2, lp_val_s[off:])
    other_match_lp, other_match_tok = _match_top2_prefix(top2, other_val_s[off:])
    if lp_match_lp is None or other_match_lp is None or lp_match_tok == other_match_tok:
        return None
    gap = abs(lp_match_lp - other_match_lp)
    if not math.isfinite(gap) or gap < 0.0 or gap > max_logprob_gap:
        return None
    return {
        "slot": label,
        "key": diff_key,
        "token_index": div_idx,
        "solo_token": lp_match_tok,
        "batch_token": other_match_tok,
        "gap_nats": round(gap, 6),
    }


def _run_tools_checks(
    base_url: str,
    model: str,
    *,
    max_tokens: int,
    seed: int,
    api_key: str,
    timeout_s: float,
    checks: dict[str, str],
    failures: list[str],
) -> dict[str, Any]:
    tool_max_tokens = max(1024, int(max_tokens))

    def send_tools(
        messages: list[dict[str, Any]], *, ns: str | None = None, want_logprobs: bool = False
    ) -> dict[str, Any]:
        hdrs = {"X-Seppia-Cache-Namespace": ns} if ns else None
        return _complete_messages(
            base_url,
            model,
            messages,
            max_tokens=tool_max_tokens,
            seed=seed,
            api_key=api_key,
            timeout_s=timeout_s,
            want_logprobs=want_logprobs,
            tools=DEFAULT_TOOLS_SPEC,
            tool_choice="auto",
            extra_headers=hdrs,
        )

    # 1. Warm-up 2-hop read_file tool session
    warmup_out = send_tools(_make_tools_warmup_messages())
    warmup_calls = _normalize_tool_calls(warmup_out.get("tool_calls"))
    warmup_ok = len(warmup_calls) >= 1 and warmup_calls[0]["function"]["name"] == "read_file"
    if not warmup_ok:
        failures.append(f"tools_warmup: expected read_file tool call, got {warmup_calls!r}")
    checks["tools_warmup"] = "PASS" if warmup_ok else "FAIL"

    # 2. Multi-tool grep_files request
    grep_out = send_tools(_make_tools_grep_messages())
    grep_calls = _normalize_tool_calls(grep_out.get("tool_calls"))
    grep_ok = len(grep_calls) >= 1 and grep_calls[0]["function"]["name"] == "grep_files"
    if not grep_ok:
        failures.append(f"tools_grep: expected grep_files tool call, got {grep_calls!r}")
    checks["tools_grep"] = "PASS" if grep_ok else "FAIL"

    # 3. ag-nested single-call invariant (#591 class) + repeat determinism
    ag_msgs = _make_tools_ag_nested_messages()
    ag_1 = send_tools(ag_msgs)
    ag_2 = send_tools(ag_msgs)
    ag_calls = _normalize_tool_calls(ag_1.get("tool_calls"))
    ag_ok = True
    if len(ag_calls) != 1:
        failures.append(f"tools_ag_nested: expected len(tool_calls) == 1 (#591), got {len(ag_calls)}: {ag_calls!r}")
        ag_ok = False
    else:
        fn_name = ag_calls[0]["function"]["name"]
        if fn_name != "edit_file":
            failures.append(f"tools_ag_nested: expected function.name == 'edit_file', got {fn_name!r}")
            ag_ok = False
        args_ok, _ = _canonical_tool_args(ag_calls[0]["function"]["arguments"])
        if not args_ok:
            failures.append(
                f"tools_ag_nested: invalid JSON object arguments: {ag_calls[0]['function']['arguments']!r}"
            )
            ag_ok = False
    near_ties: list[dict[str, Any]] = []
    if ag_ok:
        probe_failures: list[str] = []
        ag_ok = _check_tool_calls_equal("tools_ag_nested[repeat]", ag_1, ag_2, probe_failures)
        if not ag_ok:
            flip = _tool_call_near_tie_flip(
                "tools_ag_nested[repeat]",
                ag_1,
                ag_2,
                lambda: send_tools(ag_msgs, want_logprobs=True),
                max_logprob_gap=0.15,
            )
            if flip is not None:
                near_ties.append(flip)
                ag_ok = True
            else:
                failures.extend(probe_failures)
    checks["tools_ag_nested"] = "PASS" if ag_ok else "FAIL"

    all_ok = warmup_ok and grep_ok and ag_ok
    checks["tools"] = "PASS" if all_ok else "FAIL"
    return {
        "warmup": warmup_out,
        "grep": grep_out,
        "ag_nested": ag_1,
        "ag_nested_repeat": ag_2,
        "near_ties": near_ties,
        "passed": all_ok,
    }


def _run_long_determinism_checks(
    base_url: str,
    model: str,
    *,
    max_tokens: int,
    seed: int,
    api_key: str,
    timeout_s: float,
    checks: dict[str, str],
    failures: list[str],
) -> dict[str, Any]:
    nonce = f"{int(time.time() * 1000)}"
    det_max_tokens = max(64, int(max_tokens))

    def send_ns(ns: str, *, want_logprobs: bool = False) -> dict[str, Any]:
        return _complete_messages(
            base_url,
            model,
            [{"role": "user", "content": DEFAULT_TRAIN_SPEED_PROMPT}],
            max_tokens=det_max_tokens,
            seed=seed,
            api_key=api_key,
            timeout_s=timeout_s,
            want_logprobs=want_logprobs,
            extra_headers={"X-Seppia-Cache-Namespace": ns},
        )

    cold_runs: list[dict[str, Any]] = []
    for i in range(3):
        cold_runs.append(send_ns(f"long_det_cold_{nonce}_{i}", want_logprobs=(i == 0)))

    cached_ns = f"long_det_cached_{nonce}"
    cached_runs: list[dict[str, Any]] = [send_ns(cached_ns), send_ns(cached_ns)]

    ref = cold_runs[0]
    ref_reason = str(ref.get("reasoning_content") or "")
    ref_content = str(ref.get("content") or "")
    ref_fr = str(ref.get("finish_reason") or "")
    ok = True
    near_ties: list[dict[str, Any]] = []

    all_labeled = [
        ("cold[1]", cold_runs[1]),
        ("cold[2]", cold_runs[2]),
        ("cached[0]", cached_runs[0]),
        ("cached[1]", cached_runs[1]),
    ]
    for label, got in all_labeled:
        got_reason = str(got.get("reasoning_content") or "")
        got_content = str(got.get("content") or "")
        got_fr = str(got.get("finish_reason") or "")
        if got_reason == ref_reason and got_content == ref_content and got_fr == ref_fr:
            continue
        probe_failures: list[str] = []
        eq_ok, flip = _check_batch_equal(
            f"long_determinism[{label}]",
            ref,
            got,
            strict_batch_exact=False,
            max_logprob_gap=0.15,
            fetch_solo_logprobs=lambda: ref,
            failures=probe_failures,
        )
        if flip is not None:
            near_ties.append(flip)
        if eq_ok:
            continue
        if got_reason != ref_reason:
            failures.append(
                f"long_determinism[{label}]: reasoning_content drift ({_first_diff(ref_reason, got_reason)})"
            )
        if got_content != ref_content:
            failures.append(
                f"long_determinism[{label}]: content drift ({_first_diff(ref_content, got_content)})"
            )
        if got_fr != ref_fr:
            failures.append(
                f"long_determinism[{label}]: finish_reason mismatch ({ref_fr!r} vs {got_fr!r})"
            )
        ok = False

    checks["long_determinism"] = "PASS" if ok else "FAIL"
    return {
        "max_tokens": det_max_tokens,
        "cold_runs": cold_runs,
        "cached_runs": cached_runs,
        "near_ties": near_ties,
        "passed": ok,
    }


def _run_long_ctx_math_checks(
    base_url: str,
    model: str,
    *,
    target_tokens: int,
    max_tokens: int,
    seed: int,
    api_key: str,
    timeout_s: float,
    checks: dict[str, str],
    failures: list[str],
) -> dict[str, Any]:
    prompt = make_long_ctx_math_prompt(target_tokens)
    math_max_tokens = max(1024, int(max_tokens))
    out = _complete_messages(
        base_url,
        model,
        [{"role": "user", "content": prompt}],
        max_tokens=math_max_tokens,
        seed=seed,
        api_key=api_key,
        timeout_s=timeout_s,
    )
    answer_body = str(out.get("content") or "").strip() or str(out.get("text") or "")
    ok, err = check_long_ctx_math_answer(answer_body)
    if not ok and err is not None:
        failures.append(f"long_ctx_math: {err}")
    checks["long_ctx_math"] = "PASS" if ok else "FAIL"
    return {
        "target_tokens": target_tokens,
        "output": out,
        "passed": ok,
    }


def run_identity_suite(
    base_url: str,
    *,
    model: str | None = None,
    prompts: list[tuple[str, str]] | None = None,
    concurrency: int = 4,
    concurrency_levels: list[int] | None = None,
    max_tokens: int = 64,
    seed: int = 42,
    api_key: str = "",
    timeout_s: float = 120.0,
    run_long_prompt: bool = True,
    long_prompt_tokens: int = 1500,
    prefill_lengths: list[int] | None = None,
    run_vision: bool = False,
    run_kv_reuse: bool = False,
    kv_reuse_tokens: int = 4096,
    run_tools: bool = False,
    run_long_determinism: bool = False,
    long_determinism_max_tokens: int = 512,
    run_long_ctx_math: bool = False,
    long_ctx_math_tokens: int = 4000,
    compare_ref: dict[str, Any] | None = None,
    require_concurrency: bool = True,
    max_overlap_ratio: float = 0.85,
    min_concurrency_solo_s: float = 0.04,
    strict_perf: bool = False,
    expect_mega_graph: bool = False,
    expect_l2_persist: bool = False,
    allowed_fallback_notes: set[str] | frozenset[str] | None = None,
    strict_batch_exact: bool = True,
    max_logprob_gap: float = 0.15,
) -> dict[str, Any]:
    if _finite_float(max_logprob_gap) is None or max_logprob_gap < 0.0:
        raise ValueError(f"max_logprob_gap must be a finite non-negative float, got {max_logprob_gap!r}")
    resolved_model = model or discover_model(base_url, api_key, timeout_s)
    base_prompts = list(prompts or DEFAULT_PROMPTS)
    levels = list(concurrency_levels) if concurrency_levels else [concurrency]
    if not levels or any(c < 1 for c in levels):
        raise ValueError("concurrency levels must be >= 1")
    max_c = max(levels)
    active = [
        (f"{base_prompts[i % len(base_prompts)][0]}_{i}" if i >= len(base_prompts) else base_prompts[i][0], base_prompts[i % len(base_prompts)][1])
        for i in range(max_c)
    ]
    all_tags: set[str] = set()
    for _, prompt in active:
        all_tags |= _extract_slot_tags(prompt)

    failures: list[str] = []
    checks: dict[str, str] = {}
    solo_lp_cache: dict[str, dict[str, Any] | None] = {}

    def call(
        p: str,
        *,
        with_logprobs: bool = False,
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        return complete_one(
            base_url,
            resolved_model,
            p,
            max_tokens=max_tokens,
            seed=seed,
            api_key=api_key,
            timeout_s=timeout_s,
            want_logprobs=with_logprobs,
            top_logprobs=5,
            extra_headers=extra_headers,
        )

    def fetch_solo_logprobs_for(name: str, prompt: str) -> dict[str, Any] | None:
        if name not in solo_lp_cache:
            try:
                solo_lp_cache[name] = call(prompt, with_logprobs=True)
            except (ConnectionError, RuntimeError, ValueError, KeyError):
                solo_lp_cache[name] = None
        return solo_lp_cache[name]

    # 1. Solo reference for all prompts up to max(levels) + repeat determinism on prompt 0
    solo: dict[str, dict[str, Any]] = {}
    for name, prompt in active:
        solo[name] = call(prompt)
    total_near_ties: list[dict[str, Any]] = []
    repeat_out = call(active[0][1])
    repeat_name, repeat_prompt = active[0]
    if (
        repeat_out["text"] == solo[repeat_name]["text"]
        and repeat_out["finish_reason"] == solo[repeat_name]["finish_reason"]
    ):
        checks["repeat"] = "PASS"
    elif (
        not strict_batch_exact
        and repeat_out.get("cached_tokens", 0) != solo[repeat_name].get("cached_tokens", 0)
    ):
        repeat2 = call(repeat_prompt)
        det_a, det_b = repeat_out, repeat2
        extra_to_verify: list[dict[str, Any]] = [repeat_out]
        if repeat2.get("cached_tokens", 0) != repeat_out.get("cached_tokens", 0):
            repeat3 = call(repeat_prompt)
            det_a, det_b = repeat2, repeat3
            extra_to_verify.append(repeat2)
        if not _check_equal(f"repeat[{repeat_name}]", det_a, det_b, failures):
            checks["repeat"] = "FAIL"
        else:
            rep_ok = True
            for cand in extra_to_verify:
                if (
                    cand["text"] == solo[repeat_name]["text"]
                    and cand["finish_reason"] == solo[repeat_name]["finish_reason"]
                ):
                    continue
                ok_c, rep_tie = _check_batch_equal(
                    f"repeat[{repeat_name}]",
                    solo[repeat_name],
                    cand,
                    strict_batch_exact=False,
                    max_logprob_gap=max_logprob_gap,
                    fetch_solo_logprobs=lambda: fetch_solo_logprobs_for(repeat_name, repeat_prompt),
                    failures=failures,
                )
                if rep_tie is not None:
                    total_near_ties.append(rep_tie)
                if not ok_c:
                    rep_ok = False
            checks["repeat"] = "PASS" if rep_ok else "FAIL"
    else:
        checks["repeat"] = (
            "PASS"
            if _check_equal(f"repeat[{repeat_name}]", solo[repeat_name], repeat_out, failures)
            else "FAIL"
        )

    # 2. Concurrent C=N batch identity across all requested concurrency levels (e.g. C=4 & C=16)
    batch_waves: dict[str, dict[str, Any]] = {}
    first_batch: dict[str, dict[str, Any]] = {}
    first_wall_s = 0.0
    first_toks = 0
    first_tps = 0.0
    concurrency_ok = True
    wave_nonce = f"{int(time.time() * 1000)}"
    for idx, c in enumerate(levels):
        wave_prompts = active[:c]
        label = "batch" if len(levels) == 1 else f"batch_c{c}"
        wave_headers = (
            {"X-Seppia-Cache-Namespace": f"batch-c{c}-{wave_nonce}"}
            if len(levels) > 1
            else None
        )
        wave_call = lambda p, h=wave_headers: call(p, extra_headers=h)
        wave_call_lp = (
            None
            if strict_batch_exact
            else (lambda p, h=wave_headers: call(p, with_logprobs=True, extra_headers=h))
        )
        ok, wave_batch, wall_s, toks, tps, wave_near_ties = _run_concurrent_wave(
            wave_prompts,
            solo,
            wave_call,
            label,
            all_tags,
            failures,
            strict_batch_exact=strict_batch_exact,
            max_logprob_gap=max_logprob_gap,
            fetch_solo_logprobs_for=None if strict_batch_exact else fetch_solo_logprobs_for,
            call_with_logprobs=wave_call_lp,
        )
        total_near_ties.extend(wave_near_ties)
        solo_sum_s = sum(float(solo[name]["elapsed_s"]) for name, _ in wave_prompts)
        overlap_ratio = round(wall_s / solo_sum_s, 3) if solo_sum_s > 0 else 0.0
        speedup = round(solo_sum_s / wall_s, 2) if wall_s > 0 else 0.0
        if require_concurrency and c > 1 and solo_sum_s >= min_concurrency_solo_s and overlap_ratio > max_overlap_ratio:
            ok = False
            concurrency_ok = False
            failures.append(
                f"concurrency[{label}]: wall={wall_s:.3f}s > {max_overlap_ratio:.2f} * solo_sum({solo_sum_s:.3f}s) "
                f"(overlap={overlap_ratio:.2f}, speedup={speedup:.2f}x; C={c} ran serially!)"
            )
        checks[label] = "PASS" if ok else "FAIL"
        batch_waves[f"c{c}"] = {
            "concurrency": c,
            "wall_s": round(wall_s, 3),
            "solo_sum_s": round(solo_sum_s, 3),
            "overlap_ratio": overlap_ratio,
            "speedup": speedup,
            "completion_tokens": toks,
            "agg_tok_s": tps,
            "near_tie_flips": len(wave_near_ties),
            "near_tie_details": wave_near_ties,
            "passed": ok,
            "outputs": wave_batch,
        }
        if idx == 0:
            first_batch = wave_batch
            first_wall_s = wall_s
            first_toks = toks
            first_tps = tps
    if len(levels) > 1:
        checks["batch"] = "PASS" if all(w["passed"] for w in batch_waves.values()) else "FAIL"

    # 3. Post-batch Solo lifecycle check (Solo -> C=N... -> Solo)
    try:
        post_solo = call(active[0][1])
        checks["post_batch_solo"] = "PASS" if _check_equal(f"post_batch_solo[{active[0][0]}]", solo[active[0][0]], post_solo, failures) else "FAIL"
    except Exception as exc:
        post_solo = {"error": str(exc)}
        failures.append(f"post_batch_solo[{active[0][0]}]: {exc}")
        checks["post_batch_solo"] = "FAIL"

    # 4. Long-prompt prefill check(s) (e.g. 1500, 8192, 32768)
    long_out: dict[str, Any] | None = None
    long_runs: dict[str, dict[str, Any]] = {}
    if run_long_prompt:
        lengths = list(prefill_lengths) if prefill_lengths else [long_prompt_tokens]
        all_long_ok = True
        for plen in lengths:
            key = "long_prompt" if len(lengths) == 1 else f"long_prompt_{plen}"
            try:
                out = call(make_long_prompt(plen))
                long_runs[str(plen)] = out
                if long_out is None:
                    long_out = out
                checks[key] = "PASS"
            except Exception as exc:
                err_obj = {"error": str(exc)}
                long_runs[str(plen)] = err_obj
                if long_out is None:
                    long_out = err_obj
                failures.append(f"{key}: {exc}")
                checks[key] = "FAIL"
                all_long_ok = False
        if len(lengths) > 1:
            checks["long_prompt"] = "PASS" if all_long_ok else "FAIL"

    # 5. Optional multi-size vision suite (--vision)
    vision_rep: dict[str, Any] | None = None
    if run_vision:
        vision_rep = _run_vision_checks(
            base_url,
            resolved_model,
            solo_text_name=active[0][0],
            solo_text_prompt=active[0][1],
            solo_text_ref=solo[active[0][0]],
            max_tokens=max_tokens,
            seed=seed,
            api_key=api_key,
            timeout_s=timeout_s,
            checks=checks,
            failures=failures,
        )

    # 5b. Optional multi-turn & alternating-conversation KV reuse gate (--kv-reuse)
    kv_reuse_rep: dict[str, Any] | None = None
    if run_kv_reuse:
        try:
            kv_reuse_rep = _run_kv_reuse_checks(
                base_url,
                resolved_model,
                target_tokens=kv_reuse_tokens,
                max_tokens=max_tokens,
                seed=seed,
                api_key=api_key,
                timeout_s=timeout_s,
                checks=checks,
                failures=failures,
            )
        except Exception as exc:
            kv_reuse_rep = {"error": str(exc), "passed": False}
            failures.append(f"kv_reuse: {exc}")
            checks["kv_reuse"] = "FAIL"

    # 5c. Optional multi-turn tool-call warm-up + ag-nested single-call invariant (--tools, #591)
    tools_rep: dict[str, Any] | None = None
    if run_tools:
        try:
            tools_rep = _run_tools_checks(
                base_url,
                resolved_model,
                max_tokens=max_tokens,
                seed=seed,
                api_key=api_key,
                timeout_s=timeout_s,
                checks=checks,
                failures=failures,
            )
        except Exception as exc:
            tools_rep = {"error": str(exc), "passed": False}
            failures.append(f"tools: {exc}")
            checks["tools"] = "FAIL"

    # 5d. Optional long-output 5-run cold+cached determinism check (--long-determinism, #549)
    long_det_rep: dict[str, Any] | None = None
    if run_long_determinism:
        try:
            long_det_rep = _run_long_determinism_checks(
                base_url,
                resolved_model,
                max_tokens=long_determinism_max_tokens,
                seed=seed,
                api_key=api_key,
                timeout_s=timeout_s,
                checks=checks,
                failures=failures,
            )
        except Exception as exc:
            long_det_rep = {"error": str(exc), "passed": False}
            failures.append(f"long_determinism: {exc}")
            checks["long_determinism"] = "FAIL"

    # 5e. Optional ~4,000-token mid-document math check (--long-ctx-math, #572/#569)
    long_ctx_math_rep: dict[str, Any] | None = None
    if run_long_ctx_math:
        try:
            long_ctx_math_rep = _run_long_ctx_math_checks(
                base_url,
                resolved_model,
                target_tokens=long_ctx_math_tokens,
                max_tokens=max_tokens,
                seed=seed,
                api_key=api_key,
                timeout_s=timeout_s,
                checks=checks,
                failures=failures,
            )
        except Exception as exc:
            long_ctx_math_rep = {"error": str(exc), "passed": False}
            failures.append(f"long_ctx_math: {exc}")
            checks["long_ctx_math"] = "FAIL"

    # 6. Cross-mode / cross-build reference compare
    if compare_ref is not None:
        ref_ok = True
        compared = 0
        ref_solo = compare_ref.get("solo") or {}
        for name, got in solo.items():
            if name in ref_solo:
                compared += 1
                ref_ok = _check_equal(f"compare_ref[solo:{name}]", ref_solo[name], got, failures) and ref_ok
        ref_long = compare_ref.get("long_prompt")
        if long_out and "text" in long_out and isinstance(ref_long, dict) and "text" in ref_long:
            compared += 1
            ref_ok = _check_equal("compare_ref[long_prompt]", ref_long, long_out, failures) and ref_ok
        ref_tools = compare_ref.get("tools")
        if isinstance(tools_rep, dict) and isinstance(ref_tools, dict):
            for tkey in ("warmup", "grep", "ag_nested"):
                if isinstance(tools_rep.get(tkey), dict) and isinstance(ref_tools.get(tkey), dict):
                    compared += 1
                    ref_ok = (
                        _check_tool_calls_equal(
                            f"compare_ref[tools:{tkey}]",
                            ref_tools[tkey],
                            tools_rep[tkey],
                            failures,
                        )
                        and ref_ok
                    )
        if compared == 0:
            ref_ok = False
            failures.append("compare_ref: no overlapping prompt keys found in reference JSON")
        checks["compare_ref"] = "PASS" if ref_ok else "FAIL"

    # 7. Server /v1/stats batch capacity & strict fast-path gate
    server_stats = fetch_server_stats(base_url, api_key, timeout_s)
    if require_concurrency and max_c > 1:
        if isinstance(server_stats, dict) and isinstance(server_stats.get("batch"), dict):
            batch_max = int(server_stats["batch"].get("max") or 0)
            if batch_max > 0 and batch_max < max_c:
                concurrency_ok = False
                failures.append(
                    f"concurrency_cap: server /v1/stats batch.max={batch_max} < requested concurrency C={max_c}"
                )
        checks["concurrency"] = "PASS" if concurrency_ok else "FAIL"
    if strict_perf or expect_mega_graph or expect_l2_persist:
        perf_ok = _check_strict_perf(
            server_stats,
            expect_mega_graph=expect_mega_graph,
            expect_l2_persist=expect_l2_persist,
            allowed_fallback_notes=allowed_fallback_notes,
            failures=failures,
        )
        checks["strict_perf"] = "PASS" if perf_ok else "FAIL"

    return {
        "url": base_url,
        "model": resolved_model,
        "concurrency": levels[0],
        "concurrency_levels": levels,
        "max_tokens": max_tokens,
        "seed": seed,
        "batch_wall_s": round(first_wall_s, 3),
        "batch_completion_tokens": first_toks,
        "batch_agg_tok_s": first_tps,
        "near_tie_flips": len(total_near_ties),
        "near_tie_details": total_near_ties,
        "batch_waves": batch_waves,
        "server_stats": server_stats,
        "checks": checks,
        "solo": solo,
        "repeat": repeat_out,
        "batch": first_batch,
        "post_batch_solo": post_solo,
        "long_prompt": long_out,
        "long_prompts": long_runs,
        "vision": vision_rep,
        "kv_reuse": kv_reuse_rep,
        "tools": tools_rep,
        "long_determinism": long_det_rep,
        "long_ctx_math": long_ctx_math_rep,
        "failures": failures,
        "passed": len(failures) == 0,
    }


def format_summary(rep: dict[str, Any]) -> str:
    levels = rep.get("concurrency_levels") or [rep["concurrency"]]
    lines = [
        f"=== Serve Identity Gate: {rep['url']} (model={rep['model']}, C={','.join(str(c) for c in levels)}, max_tokens={rep['max_tokens']}) ===",
    ]
    waves = rep.get("batch_waves") or {}
    if waves:
        for w in waves.values():
            extra = (
                f", speedup={w['speedup']:.2f}x (overlap={w['overlap_ratio']:.2f})"
                if "speedup" in w
                else ""
            )
            flips = int(w.get("near_tie_flips") or 0)
            flip_s = f", near_tie_flips={flips}" if flips > 0 else ""
            lines.append(
                f"Batch C={w['concurrency']}: wall={w['wall_s']:.2f}s, tokens={w['completion_tokens']}, agg={w['agg_tok_s']:.1f} tok/s{extra}{flip_s}"
            )
    else:
        lines.append(
            f"Batch C={rep['concurrency']}: wall={rep['batch_wall_s']:.2f}s, tokens={rep['batch_completion_tokens']}, agg={rep['batch_agg_tok_s']:.1f} tok/s"
        )
    vision = rep.get("vision")
    if isinstance(vision, dict):
        sizes = vision.get("sizes") or {}
        ok_sizes = sum(1 for v in sizes.values() if isinstance(v, dict) and "text" in v)
        conc = vision.get("concurrent") or {}
        lines.append(
            f"Vision: sizes={ok_sizes}/{len(sizes)}, C={conc.get('concurrency', 0)} wall={float(conc.get('wall_s') or 0.0):.2f}s"
        )
    kv_reuse = rep.get("kv_reuse")
    if isinstance(kv_reuse, dict) and "single" in kv_reuse and "alternating" in kv_reuse:
        s2 = kv_reuse["single"]["s2"]
        a2 = kv_reuse["alternating"]["a2"]
        b2 = kv_reuse["alternating"]["b2"]
        lines.append(
            f"KV Reuse (>{kv_reuse.get('target_tokens', 0)} tok): "
            f"S2={s2.get('cached_tokens', 0)}/{s2.get('prompt_tokens', 0)}({s2.get('reuse', '?')}), "
            f"A2={a2.get('cached_tokens', 0)}/{a2.get('prompt_tokens', 0)}({a2.get('reuse', '?')}), "
            f"B2={b2.get('cached_tokens', 0)}/{b2.get('prompt_tokens', 0)}({b2.get('reuse', '?')})"
        )
    for name, status in rep["checks"].items():
        lines.append(f"  [{status}] {name}")
    if rep["failures"]:
        lines.append("FAILURES:")
        lines += [f"  - {f}" for f in rep["failures"]]
    else:
        lines.append("SERVE IDENTITY GATE: PASS")
    return "\n".join(lines)


def _parse_int_csv(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals or any(v < 1 for v in vals):
        raise ValueError(f"invalid positive integer CSV: {raw!r}")
    return vals


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Seppia serve greedy determinism & C=N batch identity gate")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="Base URL of running seppia serve")
    ap.add_argument("--model", default=None, help="Model ID (auto-discovered via /v1/models if omitted)")
    ap.add_argument("--api-key", default="", help="Optional Bearer API key")
    ap.add_argument("--concurrency", type=int, default=4, help="Concurrent batch size C (default: 4)")
    ap.add_argument(
        "--concurrency-levels",
        default=None,
        help="Comma-separated concurrent batch sizes to test in one run (e.g. '4,16' for batch_tree ON + OFF)",
    )
    ap.add_argument("--max-tokens", type=int, default=64, help="Greedy max_tokens per request (default: 64)")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42)")
    ap.add_argument("--timeout-s", type=float, default=120.0, help="Per-request HTTP timeout seconds (default: 120)")
    ap.add_argument("--long-prompt", action=argparse.BooleanOptionalAction, default=True, help="Run long-prompt prefill check(s) (default: on)")
    ap.add_argument("--long-prompt-tokens", type=int, default=1500, help="Approximate token length for --long-prompt (default: 1500)")
    ap.add_argument(
        "--prefill-lengths",
        default=None,
        help="Comma-separated approximate prefill token lengths (e.g. '1500,8192,32768')",
    )
    ap.add_argument(
        "--vision",
        action="store_true",
        help="Run multi-size vision checks: single images {33x19, 256x256, 1280x720, 720x1280, 2560x1440, 3000x40}, repeat determinism, 2-image turn, C=4 concurrent mixed-size burst, and post-vision text turn",
    )
    ap.add_argument(
        "--kv-reuse",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run >2K-token single-conversation growth (S1->S2) and alternating conversation (A1->B1->A2->B2) KV reuse checks",
    )
    ap.add_argument(
        "--kv-reuse-tokens",
        type=int,
        default=4096,
        help="Approximate prompt token length (>2048) for --kv-reuse conversations (default: 4096)",
    )
    ap.add_argument(
        "--tools",
        action="store_true",
        help="Run multi-turn tool-call warm-up (read_file + grep_files) and ag-nested single-call edit_file invariant (#591)",
    )
    ap.add_argument(
        "--long-determinism",
        action="store_true",
        help="Run 512-tok train-speed prompt across 3 fresh cold namespaces + 2 shared cached namespace runs (#549)",
    )
    ap.add_argument(
        "--long-determinism-max-tokens",
        type=int,
        default=512,
        help="max_tokens for --long-determinism runs (default: 512)",
    )
    ap.add_argument(
        "--long-ctx-math",
        action="store_true",
        help="Run ~4,000-token mid-document lab equipment math check expecting 210,000 and rejecting 225,000 (#572/#569)",
    )
    ap.add_argument(
        "--long-ctx-math-tokens",
        type=int,
        default=4000,
        help="Approximate prompt token length for --long-ctx-math (default: 4000)",
    )
    ap.add_argument("--prompts-json", default=None, help="Optional JSON list of {name, prompt} overrides")
    ap.add_argument("--save-ref", default=None, help="Save greedy outputs JSON for cross-mode/cross-build compare")
    ap.add_argument("--compare-ref", default=None, help="Compare greedy outputs against a saved reference JSON")
    ap.add_argument("--require-concurrency", action=argparse.BooleanOptionalAction, default=True, help="Assert true concurrent batching (batch.max >= C and wall < max_overlap_ratio * solo_sum)")
    ap.add_argument("--max-overlap-ratio", type=float, default=0.85, help="Max allowed wall / sum(solo) ratio for C>1 waves (default: 0.85)")
    ap.add_argument("--strict-perf", action="store_true", help="Assert /v1/stats reports 0 fallback notes and decode_graph=ON")
    ap.add_argument(
        "--allow-fallback-note",
        action="append",
        default=[],
        help="Repeatable fallback note tag allowed under --strict-perf (e.g. auto_embed_host)",
    )
    ap.add_argument("--expect-mega-graph", action="store_true", help="With /v1/stats, assert mega_graph=ON")
    ap.add_argument("--expect-l2-persist", action="store_true", help="With /v1/stats, assert l2_persist=ON")
    batch_match_grp = ap.add_mutually_exclusive_group()
    batch_match_grp.add_argument(
        "--strict-batch-exact",
        action="store_true",
        help="Require exact text/finish_reason match on C=N batch waves (ON by default; mutually exclusive with --allow-top2-tie)",
    )
    batch_match_grp.add_argument(
        "--allow-top2-tie",
        action="store_true",
        help="Explicit opt-out from default strict exact batch matching: allow top-2 logprob-margin near-tie equivalence for debugging",
    )
    ap.add_argument(
        "--max-logprob-gap",
        type=float,
        default=0.15,
        help="Max solo top-1 vs batch token logprob gap in nats for top-2 near-tie equivalence (default: 0.15)",
    )
    ap.add_argument("--json", default=None, help="Write full JSON receipt to path")
    a = ap.parse_args(argv)

    prompts = None
    compare_ref = None
    try:
        concurrency_levels = _parse_int_csv(a.concurrency_levels) if a.concurrency_levels else None
        prefill_lengths = _parse_int_csv(a.prefill_lengths) if a.prefill_lengths else None
        if a.prompts_json:
            raw = json.loads(Path(a.prompts_json).read_text(encoding="utf-8"))
            prompts = [(str(x["name"]), str(x["prompt"])) for x in raw]
        if a.compare_ref:
            compare_ref = json.loads(Path(a.compare_ref).read_text(encoding="utf-8"))
        rep = run_identity_suite(
            a.url,
            model=a.model,
            prompts=prompts,
            concurrency=a.concurrency,
            concurrency_levels=concurrency_levels,
            max_tokens=a.max_tokens,
            seed=a.seed,
            api_key=a.api_key,
            timeout_s=a.timeout_s,
            run_long_prompt=a.long_prompt,
            long_prompt_tokens=a.long_prompt_tokens,
            prefill_lengths=prefill_lengths,
            run_vision=a.vision,
            run_kv_reuse=a.kv_reuse,
            kv_reuse_tokens=a.kv_reuse_tokens,
            run_tools=a.tools,
            run_long_determinism=a.long_determinism,
            long_determinism_max_tokens=a.long_determinism_max_tokens,
            run_long_ctx_math=a.long_ctx_math,
            long_ctx_math_tokens=a.long_ctx_math_tokens,
            compare_ref=compare_ref,
            require_concurrency=a.require_concurrency,
            max_overlap_ratio=a.max_overlap_ratio,
            strict_perf=a.strict_perf,
            expect_mega_graph=a.expect_mega_graph,
            expect_l2_persist=a.expect_l2_persist,
            allowed_fallback_notes=set(a.allow_fallback_note or ()),
            strict_batch_exact=not a.allow_top2_tie,
            max_logprob_gap=a.max_logprob_gap,
        )
    except (ConnectionError, OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    for out_p in (a.save_ref, a.json):
        if out_p:
            p = Path(out_p)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    print(format_summary(rep))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
