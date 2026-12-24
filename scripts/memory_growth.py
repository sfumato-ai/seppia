"""Probe the live 64K int8 working set with exact token counts at both sides of each boundary."""

from __future__ import annotations

import json
import urllib.error
from collections.abc import Callable
from pathlib import Path
from typing import Any

CONTEXT = 65536
PAGE = 16
CHUNK = 4096
INITIAL = 512
SHORT = 128
GROW = INITIAL * PAGE

# Different salts force cold admissions. Equal salts make true prefix extensions.
CASES = (
    (SHORT, 0),
    (CHUNK - 1, 1), (CHUNK, 2), (CHUNK + 1, 3),
    (GROW - 1, 4), (GROW, 5), (GROW + 1, 6),
    (GROW + PAGE + 1, 6), (GROW + PAGE + 1, 6),
    (2 * GROW - 1, 7), (2 * GROW, 8), (2 * GROW + 1, 9),
    (4 * GROW + 1, 10), (CONTEXT - 32, 11), (CONTEXT - 1, 12),
    (CONTEXT, 13), (SHORT, 0), (GROW + 1, 6), (2 * GROW + 1, 9), (SHORT, 0),
)


def payload(length: int, salt: int) -> dict[str, Any]:
    # The legacy token endpoint consumes exactly these IDs without a text template.
    ids = [400 + ((i * 101 + salt * 887 + i // 197) % 20000) for i in range(length)]
    return dict(model="default", prompt=ids, max_tokens=min(32, max(1, CONTEXT - length)),
                temperature=0.0, seed=42, stream=False, cache_prompt=True)


def check_log(log_text: str, expected_turns: int) -> None:
    """Parse server.log directly so zero [seppia:perf:warn] lines slip through."""
    records = 0
    warns: list[str] = []
    for line in log_text.splitlines():
        if "[seppia:perf:warn]" in line:
            _, _, body = line.partition("[seppia:perf:warn]")
            warns.append(body.strip())
        elif "[seppia:perf]" in line:
            records += 1
    if records != expected_turns or warns:
        raise ValueError(f"incomplete growth trace ({records}/{expected_turns}) or performance warning: {warns}")


def exercise(
    url: str,
    initial: dict,
    http: Callable[..., dict],
    *,
    log_path: Path | None = None,
    log_offset: int = 0,
) -> dict[str, int]:
    """Fail on silent truncation, lost reuse, wrong replies, or a cache that never recovers."""
    resident = initial["moe_cache"]["live_slots"]
    original = initial["kv"]
    if (original["mapped_pages"], original["reserved_pages"], original["max_tokens"]) != (
        INITIAL, CONTEXT // PAGE, CONTEXT
    ):
        raise ValueError("unexpected starting KV geometry")
    page_bytes, incomplete = divmod(original["bytes"], INITIAL)
    if (incomplete or page_bytes <= 0 or original["vmm_committed_bytes"] < original["bytes"]
            or original["vmm_reserved_bytes"] < page_bytes * original["reserved_pages"]):
        raise ValueError("invalid initial page backing")
    peak_pages = INITIAL
    lowest_slots = resident
    recovered = 0
    grew = False
    replies = {}
    for i, (length, salt) in enumerate(CASES):
        request = payload(length, salt)
        try:
            response = http(f"{url}/v1/completions", request, timeout_s=320.0)
        except urllib.error.HTTPError as error:
            with error:
                if length != CONTEXT or error.code != 400:
                    raise
                rejection = json.loads(error.read())["error"]
            if rejection["param"] != "prompt" or "context_length_exceeded" not in rejection["message"]:
                raise ValueError(f"unrelated refusal for context limit: {rejection}")
            continue
        if length == CONTEXT:
            raise ValueError("admitted a prompt with no space for generation")
        sample = http(f"{url}/v1/stats", None, timeout_s=10.0)
        usage = response["usage"]
        last = sample["last_request"]
        if usage["prompt_tokens"] != length or last["prompt_tokens"] != length:
            raise ValueError(f"shortened or stale prompt at {length}")
        generated = usage["completion_tokens"]
        if (type(generated) is not int or not 1 <= generated <= request["max_tokens"]
                or generated != last["generated_tokens"]):
            raise ValueError(f"invalid generated length at {length}")
        choices = response["choices"]
        if (usage["total_tokens"] != length + generated
                or usage["prompt_tokens_details"]["cached_tokens"] != last["reused_tokens"]
                or not 0 <= last["reused_tokens"] <= length):
            raise ValueError(f"usage disagrees with engine at {length}")
        key = (length, salt)
        if len(choices) != 1 or replies.setdefault(key, choices) != choices:
            raise ValueError(f"greedy output changed at {length}")
        finish = choices[0]["finish_reason"]
        if (finish not in ("stop", "length")
                or finish != ("length" if last["finish"] == "ctx_limit" else last["finish"])
                or (finish == "length" and generated != request["max_tokens"])
                or (last["finish"] == "ctx_limit" and length + generated < CONTEXT)):
            raise ValueError(f"premature completion at {length}")
        if i and salt == CASES[i - 1][1] and last["reused_tokens"] < GROW:
            raise ValueError(f"lost the grown prefix at {length}")
        kv = sample["kv"]
        pages = kv["mapped_pages"]
        slots = sample["moe_cache"]["live_slots"]
        if (kv["format"] != "int8" or kv["max_tokens"] != CONTEXT
                or kv["reserved_pages"] != CONTEXT // PAGE or type(pages) is not int
                or not INITIAL <= pages <= CONTEXT // PAGE or not length <= kv["used_tokens"] <= pages * PAGE
                or kv["bytes"] != pages * page_bytes
                or kv["vmm_reserved_bytes"] != original["vmm_reserved_bytes"]
                or not kv["bytes"] <= kv["vmm_committed_bytes"] <= kv["vmm_reserved_bytes"]):
            raise ValueError(f"impossible KV occupancy at {length}")
        if (type(slots) is not int or slots != sample["spill"]["min_layer_live_slots"]
                or not 0 < slots <= sample["moe_cache"]["max_slots"]):
            raise ValueError(f"inconsistent cache residency at {length}")
        if length > GROW and (pages * PAGE < length or
                              kv["vmm_committed_bytes"] <= original["vmm_committed_bytes"]):
            raise ValueError(f"missing physical growth at {length}")
        grew |= pages > INITIAL
        peak_pages = max(peak_pages, pages)
        lowest_slots = min(lowest_slots, slots)
        if length == SHORT and i:
            if (not grew or pages != INITIAL or slots < resident or
                    kv["vmm_committed_bytes"] != original["vmm_committed_bytes"]):
                raise ValueError(f"did not restore {INITIAL} pages and {resident} expert slots at turn {i + 1}")
            recovered += 1
            grew = False
    if lowest_slots >= resident:
        raise ValueError("no expert capacity was lent to KV")
    turns = len(CASES) - 1
    if log_path is not None:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[log_offset:]
        check_log(tail, turns)
    return {"growth_peak_pages": peak_pages, "growth_min_expert_slots": lowest_slots,
            "growth_recoveries": recovered, "growth_turns": turns}
