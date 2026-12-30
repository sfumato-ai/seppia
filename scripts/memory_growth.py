"""Probe the live 64K int8 working set with exact token counts at both sides of each boundary."""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

CONTEXT = 65536
PAGE = 16
CHUNK = 4096
INITIAL = 512
SHORT = 128
GROW = INITIAL * PAGE

FORBIDDEN_ALWAYS_WARN_TAGS: frozenset[str] = frozenset(
    {
        "pruned_unembed_oom",
        "pageable_h2d",
        "uncached_lt",
        "dequant_fallback",
        "mtp_q4_head_row_major",
        "mtp_slot_eager",
        "mtp_q4_head_oom",
        "tier_host_disabled",
        "spill_mode_gpu_fallback",
        "kv_grow_oom_clamped",
    }
)
AUTO_MAX_CTX_ALLOWED_WARN_TAGS: frozenset[str] = frozenset(
    {"auto_embed_host", "ctx_reconciled_post_capture"}
)
_WARN_TAG_RE = re.compile(r"^([A-Za-z0-9_]+)\(")
_DECODE_GRAPH_ON_RE = re.compile(r"\bdecode_graph=ON(?:\([^)]*\))?(?=\s|$)")
_DECODE_GRAPH_OFF_RE = re.compile(r"\bdecode_graph=OFF(?:\([^)]*\))?(?=\s|$)")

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


def _request_payload(length: int, salt: int, max_tokens: int) -> dict[str, Any]:
    ids = [400 + ((i * 101 + salt * 887 + i // 197) % 20000) for i in range(length)]
    return dict(model="default", prompt=ids, max_tokens=max_tokens,
                temperature=0.0, seed=42, stream=False, cache_prompt=True)


def payload(length: int, salt: int) -> dict[str, Any]:
    return _request_payload(length, salt, min(32, max(1, CONTEXT - length)))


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


def parse_perf_log_delta_stats(log_path: Path, offset: int) -> tuple[int, int, int, list[str], int]:
    """Read new log bytes from offset and return (perf_lines_seen, decode_graph_on_count, decode_graph_off_count, warn_tags, new_offset)."""
    text = log_path.read_text(encoding="utf-8", errors="replace")
    start = max(0, min(offset, len(text)))
    delta = text[start:]
    perf_lines_seen = 0
    decode_graph_on_count = 0
    decode_graph_off_count = 0
    warn_tags: list[str] = []
    for line in delta.splitlines():
        if "[seppia:perf:warn]" in line:
            _, _, body = line.partition("[seppia:perf:warn]")
            for raw_item in body.split(";"):
                if tag := _extract_warn_tag(raw_item):
                    warn_tags.append(tag)
        elif "[seppia:perf]" in line:
            perf_lines_seen += 1
            if _DECODE_GRAPH_OFF_RE.search(line):
                decode_graph_off_count += 1
            elif _DECODE_GRAPH_ON_RE.search(line):
                decode_graph_on_count += 1
    return perf_lines_seen, decode_graph_on_count, decode_graph_off_count, warn_tags, len(text)


def parse_perf_log_delta(log_path: Path, offset: int) -> tuple[int, list[str], int]:
    """Read new log bytes from offset and return (decode_graph_off_count, warn_tags, new_offset)."""
    _, _, decode_graph_off_count, warn_tags, new_offset = parse_perf_log_delta_stats(log_path, offset)
    return decode_graph_off_count, warn_tags, new_offset


def _extract_warn_tag(raw_item: str) -> str:
    item = raw_item.strip()
    match = _WARN_TAG_RE.match(item)
    return match.group(1) if match else (item.split()[0] if item else "")


def _check_completion_usage(
    response: dict[str, Any],
    *,
    expected_prompt_tokens: int,
    expected_completion_tokens: int | None = None,
    label: str,
) -> None:
    usage = response.get("usage")
    choices = response.get("choices")
    if not isinstance(usage, dict) or not isinstance(choices, list) or len(choices) != 1:
        raise ValueError(f"{label}: invalid completion response payload")
    prompt_tokens = usage.get("prompt_tokens")
    if type(prompt_tokens) is not int or prompt_tokens != expected_prompt_tokens:
        raise ValueError(
            f"{label}: prompt_tokens={prompt_tokens!r} != expected {expected_prompt_tokens}"
        )
    completion_tokens = usage.get("completion_tokens")
    if type(completion_tokens) is not int or completion_tokens < 1:
        raise ValueError(f"{label}: invalid completion_tokens={completion_tokens!r}")
    if expected_completion_tokens is not None and completion_tokens != expected_completion_tokens:
        raise ValueError(
            f"{label}: completion_tokens={completion_tokens!r} != expected {expected_completion_tokens}"
        )


def _stats_vram_and_fds(stats: dict[str, Any]) -> tuple[int | None, int | None]:
    gpu = stats.get("gpu") if isinstance(stats.get("gpu"), dict) else {}
    vram_raw = gpu.get("process_vram_bytes")
    if type(vram_raw) is not int or vram_raw <= 0:
        vram_raw = gpu.get("vram_used_bytes")
    vram = vram_raw if type(vram_raw) is int and vram_raw > 0 else None
    fd_raw = stats.get("open_fds")
    if fd_raw is None and isinstance(stats.get("process"), dict):
        fd_raw = stats["process"].get("open_fds")
    fds = fd_raw if type(fd_raw) is int and fd_raw > 0 else None
    return vram, fds


def _check_stats_perf_gates(
    stats: dict[str, Any],
    label: str,
    *,
    allowed_warn_tags: frozenset[str] = AUTO_MAX_CTX_ALLOWED_WARN_TAGS,
    forbidden_warn_tags: frozenset[str] = FORBIDDEN_ALWAYS_WARN_TAGS,
) -> str:
    gates = stats.get("perf_gates")
    if not isinstance(gates, dict):
        return "N/A"
    decode_graph = str(gates.get("decode_graph") or "N/A")
    spec_graph = str(gates.get("spec_graph") or "N/A")
    if decode_graph == "N/A":
        if spec_graph != "N/A" and not spec_graph.startswith("ON"):
            raise ValueError(f"{label}: spec_graph={spec_graph!r} degraded after recovery")
    elif not decode_graph.startswith("ON") or "partial=" in decode_graph:
        raise ValueError(f"{label}: decode_graph={decode_graph!r} degraded after recovery")
    eff_allowed = allowed_warn_tags - forbidden_warn_tags
    bad_notes: list[str] = []
    for note in gates.get("fallback_notes") or []:
        if not isinstance(note, dict):
            continue
        tag = _extract_warn_tag(str(note.get("tag") or ""))
        if not tag:
            continue
        if tag in forbidden_warn_tags or tag not in eff_allowed:
            bad_notes.append(tag)
    if bad_notes:
        raise ValueError(f"{label}: forbidden or unexpected perf warnings in /v1/stats: {bad_notes}")
    return decode_graph


def _stats_mapped_pages(stats: dict[str, Any]) -> int | None:
    kv = stats.get("kv") if isinstance(stats, dict) else None
    if not isinstance(kv, dict):
        return None
    val = kv.get("mapped_pages")
    return val if type(val) is int and val >= 0 else None


def stats_active_slots(stats: Any) -> int:
    """Return active batch slot count from /v1/stats, or -1 if payload is not a dict."""
    if not isinstance(stats, dict):
        return -1
    raw = stats.get("active_slots")
    if type(raw) is int:
        return raw
    batch = stats.get("batch")
    if isinstance(batch, dict):
        for key in ("active_slots", "current", "active"):
            val = batch.get(key)
            if type(val) is int:
                return val
    return 0


def _stats_kv_vmm_committed_bytes(stats: dict[str, Any]) -> int | None:
    kv = stats.get("kv") if isinstance(stats, dict) else None
    if not isinstance(kv, dict):
        return None
    val = kv.get("vmm_committed_bytes")
    return val if type(val) is int and val >= 0 else None


def exercise_auto_max_ctx(
    url: str,
    initial: dict[str, Any],
    http: Callable[..., dict[str, Any]],
    *,
    log_path: Path | None = None,
    log_offset: int = 0,
    sleep_fn: Callable[[float], None] = time.sleep,
    allowed_warn_tags: frozenset[str] | None = None,
    forbidden_warn_tags: frozenset[str] | None = None,
    max_probe_tokens: int | None = None,
) -> dict[str, Any]:
    """Probe live --ctx auto advertised kv.max_tokens at near-max, exact max_tokens-1, and max_tokens."""
    eff_forbid = FORBIDDEN_ALWAYS_WARN_TAGS if forbidden_warn_tags is None else forbidden_warn_tags
    base_allowed = AUTO_MAX_CTX_ALLOWED_WARN_TAGS if allowed_warn_tags is None else allowed_warn_tags
    eff_allowed = base_allowed - eff_forbid
    init_kv = initial.get("kv") if isinstance(initial, dict) else None
    init_max = init_kv.get("max_tokens") if isinstance(init_kv, dict) else None
    if type(init_max) is int and init_max > 8:
        warm_turn1 = min(SHORT, max(2, init_max // 8))
        warm_turn2 = min(SHORT * 2, max(warm_turn1 + 2, init_max // 4))
        if warm_turn2 >= init_max - 1:
            warm_turn1 = max(1, init_max // 4)
            warm_turn2 = max(warm_turn1 + 1, init_max // 2)
        warm_cap = init_max
    else:
        warm_turn1, warm_turn2, warm_cap = SHORT, SHORT * 2, CONTEXT

    for step_idx, warm_len in enumerate((warm_turn1, warm_turn2), start=1):
        gen_room = min(16, max(1, warm_cap - warm_len))
        resp = http(
            f"{url}/v1/completions",
            _request_payload(warm_len, salt=101, max_tokens=gen_room),
            timeout_s=180.0,
        )
        _check_completion_usage(resp, expected_prompt_tokens=warm_len, label=f"warmup_{step_idx}")

    live_stats = http(f"{url}/v1/stats", None, timeout_s=10.0)
    kv = live_stats.get("kv") if isinstance(live_stats, dict) else None
    max_tokens = kv.get("max_tokens") if isinstance(kv, dict) else None
    if type(max_tokens) is not int or max_tokens <= 1:
        raise ValueError(f"invalid live kv.max_tokens={max_tokens!r}")
    vram_before, fds_before = _stats_vram_and_fds(live_stats)
    start_mapped_pages = _stats_mapped_pages(live_stats)
    kv_vmm_before = _stats_kv_vmm_committed_bytes(live_stats)

    near_len = max(1, min(max_tokens - 16, (max_tokens * 95) // 100))
    exact_len = max_tokens - 1
    probes: list[tuple[str, int, int]] = []
    if max_probe_tokens is not None and max_probe_tokens > 0 and max_probe_tokens < exact_len:
        probe_len = max(min(exact_len, warm_turn2 + 16), min(exact_len, max_probe_tokens))
        probes.append(("grow_probe", probe_len, 204))
    else:
        if near_len < exact_len:
            probes.append(("near_max_ctx", near_len, 201))
        probes.append(("exact_max_minus_1", exact_len, 202))

    for label, expected_len, salt in probes:
        try:
            resp = http(
                f"{url}/v1/completions",
                _request_payload(expected_len, salt=salt, max_tokens=1),
                timeout_s=320.0,
            )
        except urllib.error.HTTPError as err:
            with err:
                body = err.read().decode("utf-8", errors="replace")
            raise ValueError(
                f"{label} prompt ({expected_len}/{max_tokens}) failed with HTTP {err.code}: {body[:240]}"
            ) from err
        _check_completion_usage(
            resp,
            expected_prompt_tokens=expected_len,
            expected_completion_tokens=1,
            label=label,
        )

    peak_stats = http(f"{url}/v1/stats", None, timeout_s=10.0)
    peak_mapped_pages = _stats_mapped_pages(peak_stats)

    try:
        http(
            f"{url}/v1/completions",
            _request_payload(max_tokens, salt=203, max_tokens=1),
            timeout_s=180.0,
        )
    except urllib.error.HTTPError as err:
        with err:
            status = err.code
            raw_body = err.read().decode("utf-8", errors="replace")
        if status != 400:
            raise ValueError(
                f"exact max_tokens ({max_tokens}) returned HTTP {status} instead of 400: {raw_body[:240]}"
            ) from err
        try:
            err_doc = json.loads(raw_body)
            rejection = err_doc.get("error", {}) if isinstance(err_doc, dict) else {}
            msg = str(rejection.get("message") or raw_body)
        except json.JSONDecodeError:
            msg = raw_body
        if "context_length_exceeded" not in msg:
            raise ValueError(f"unrelated HTTP 400 refusal at max_tokens={max_tokens}: {msg[:240]}") from err
    else:
        raise ValueError(f"admitted exact max_tokens ({max_tokens}) prompt with zero generation room")

    rec_len = min(warm_turn1, exact_len)
    rec_resp = http(
        f"{url}/v1/completions",
        _request_payload(rec_len, salt=101, max_tokens=1),
        timeout_s=180.0,
    )
    _check_completion_usage(
        rec_resp,
        expected_prompt_tokens=rec_len,
        expected_completion_tokens=1,
        label="recovery",
    )

    post_stats: dict[str, Any] = {}
    for poll_idx in range(20):
        post_stats = http(f"{url}/v1/stats", None, timeout_s=10.0)
        if stats_active_slots(post_stats) == 0 or poll_idx == 19:
            break
        sleep_fn(0.05)
    end_mapped_pages = _stats_mapped_pages(post_stats)
    decode_graph = _check_stats_perf_gates(
        post_stats,
        "auto_max_ctx_recovery",
        allowed_warn_tags=eff_allowed,
        forbidden_warn_tags=eff_forbid,
    )
    vram_after, fds_after = _stats_vram_and_fds(post_stats)
    kv_vmm_after = _stats_kv_vmm_committed_bytes(post_stats)
    allowed_kv_growth = 0
    if (
        start_mapped_pages is not None
        and end_mapped_pages is not None
        and end_mapped_pages > start_mapped_pages
        and kv_vmm_before is not None
        and kv_vmm_after is not None
        and kv_vmm_after > kv_vmm_before
    ):
        allowed_kv_growth = kv_vmm_after - kv_vmm_before
    if vram_before is not None and vram_after is not None and vram_after - allowed_kv_growth > vram_before:
        raise ValueError(f"VRAM grew across auto_max_ctx probe: {vram_before} -> {vram_after} bytes")
    if fds_before is not None and fds_after is not None and fds_after > fds_before:
        raise ValueError(f"FD leak across auto_max_ctx probe: {fds_before} -> {fds_after}")

    decode_graph_off_count = 0
    warn_tags: list[str] = []
    new_offset = log_offset
    if log_path is not None:
        decode_graph_off_count, warn_tags, new_offset = parse_perf_log_delta(log_path, log_offset)
        if decode_graph_off_count > 0:
            raise ValueError(f"decode_graph=OFF observed {decode_graph_off_count} time(s) during auto_max_ctx probe")
        bad_warns = [
            tag for tag in warn_tags
            if tag in eff_forbid or tag not in eff_allowed
        ]
        if bad_warns:
            raise ValueError(f"forbidden or unexpected perf warnings during auto_max_ctx probe: {bad_warns}")

    return {
        "fitted_ctx_tokens": max_tokens,
        "auto_max_ctx_tokens": max_tokens,
        "near_max_prompt_tokens": near_len,
        "exact_max_minus_1_tokens": exact_len,
        "peak_mapped_pages": peak_mapped_pages,
        "end_mapped_pages": end_mapped_pages,
        "rejected_exact_max_tokens": True,
        "decode_graph": decode_graph,
        "decode_graph_off_count": decode_graph_off_count,
        "perf_warns": warn_tags,
        "log_offset": new_offset,
    }


def http_json(url: str, request: dict[str, Any] | None = None, *, timeout_s: float = 180.0) -> dict[str, Any]:
    data = None if request is None else json.dumps(request).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if request is None else "POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Probe live seppia serve elastic KV growth and auto max_ctx admission")
    ap.add_argument("--url", required=True, help="Base URL of live seppia serve (e.g. http://127.0.0.1:8080)")
    ap.add_argument("--probe-auto-max-ctx", action="store_true", help="Run near-max_ctx and exact max_tokens-1 probe")
    ap.add_argument("--log-path", default=None, help="Optional server.log path for perf telemetry verification")
    args = ap.parse_args(argv)
    base_url = args.url.rstrip("/")
    log_path = Path(args.log_path) if args.log_path else None
    log_offset = len(log_path.read_text(encoding="utf-8", errors="replace")) if log_path and log_path.is_file() else 0
    initial = http_json(f"{base_url}/v1/stats", None, timeout_s=10.0)
    if args.probe_auto_max_ctx:
        result = exercise_auto_max_ctx(base_url, initial, http_json, log_path=log_path, log_offset=log_offset)
    else:
        result = exercise(base_url, initial, http_json, log_path=log_path, log_offset=log_offset)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
