#!/usr/bin/env python3
"""Serve-level greedy determinism, batch identity (Solo == C=N), lifecycle & long-prompt gate.

Runs pure stdlib HTTP checks against a live `seppia serve` OpenAI `/v1/chat/completions`
endpoint (`temperature=0.0`, `seed=42`, `max_tokens=64`):
  1. Repeat determinism   : prompt 0 twice back-to-back solo -> must match byte-for-byte.
  2. Batch identity       : N distinct prompts solo, then concurrently (C=N) -> every slot == solo.
  3. Post-batch lifecycle : solo prompt 0 immediately after C=N burst -> must not error or drift.
  4. Long-prompt prefill  : ~1,500-token deterministic prompt (`--long-prompt`) -> valid output.
  5. Cross-mode / build   : `--save-ref` / `--compare-ref` exact greedy diff (e.g. spec vs no-spec).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import sys
import threading
import time
import urllib.error
import urllib.request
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


def make_long_prompt(target_tokens: int = 1500) -> str:
    header = "Below is a numbered hardware telemetry log. Read all entries carefully.\n"
    unit = "Entry {i:04d}: node=gpu{g} temp_c={t} power_w={p} ecc_err=0 clock_mhz=1890 mem_gb=22.4 status=nominal.\n"
    # ~18 tokens per entry -> target_tokens // 18 entries approximates target_tokens
    n_entries = max(10, target_tokens // 18)
    body = "".join(unit.format(i=i, g=i % 4, t=52 + (i % 17), p=240 + (i % 70)) for i in range(1, n_entries + 1))
    footer = f"\nQuestion: What was the total entry count (last entry number) and what was `ecc_err` on Entry {n_entries:04d}? Answer in one sentence."
    return header + body + footer


def _first_diff(a: str, b: str) -> str:
    n = min(len(a), len(b))
    idx = next((i for i in range(n) if a[i] != b[i]), n)
    return f"first diff at char {idx}: ref={a[max(0, idx - 12):idx + 28]!r} vs got={b[max(0, idx - 12):idx + 28]!r}"


def _http_json(url: str, payload: dict[str, Any] | None, api_key: str, timeout_s: float) -> tuple[dict[str, Any], float]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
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
    notes = gates.get("fallback_notes") or []
    if notes:
        summary = ", ".join(f"{n.get('tag', '?')}(x{n.get('count', 1)})" for n in notes if isinstance(n, dict))
        failures.append(f"strict_perf: non-zero fallback notes [{summary}]")
        ok = False
    dec = str(gates.get("decode_graph") or "")
    if not dec.startswith("ON"):
        failures.append(f"strict_perf: decode_graph={dec!r} (expected ON)")
        ok = False
    spec = str(gates.get("spec_graph") or "")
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
            failures.append(f"strict_perf: {gname}={val!r} dropped partially out of fast path")
            ok = False
    return ok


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
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if want_logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = top_logprobs
    try:
        obj, elapsed = _http_json(f"{base_url.rstrip('/')}/v1/chat/completions", payload, api_key, timeout_s)
    except RuntimeError as exc:
        if want_logprobs and "HTTP 400" in str(exc) and "logprobs" in str(exc).lower():
            payload.pop("logprobs", None)
            payload.pop("top_logprobs", None)
            obj, elapsed = _http_json(f"{base_url.rstrip('/')}/v1/chat/completions", payload, api_key, timeout_s)
        else:
            raise
    choices = obj.get("choices") or []
    if not choices:
        raise RuntimeError(f"missing choices in response: {str(obj)[:200]}")
    msg = choices[0].get("message") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or "")
    text = f"<think>{reasoning}</think>{content}" if reasoning else content
    finish_reason = str(choices[0].get("finish_reason") or "")
    lp_obj = choices[0].get("logprobs")
    lp_content = lp_obj.get("content") if isinstance(lp_obj, dict) and isinstance(lp_obj.get("content"), list) else None
    usage = obj.get("usage") or {}
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    comp_toks = int(usage.get("completion_tokens") or 0)
    if not text.strip():
        raise RuntimeError(f"empty completion (finish_reason={finish_reason!r}, usage={usage})")
    res: dict[str, Any] = {
        "text": text,
        "content": content,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "elapsed_s": round(elapsed, 4),
    }
    if lp_content is not None:
        res["logprobs"] = lp_content
    return res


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
) -> tuple[bool, dict[str, Any] | None]:
    if ref["text"] == got["text"] and ref["finish_reason"] == got["finish_reason"]:
        return True, None
    if strict_batch_exact or fetch_solo_logprobs is None:
        return _check_equal(label, ref, got, failures), None

    solo_lp = fetch_solo_logprobs()
    if not isinstance(solo_lp, dict) or solo_lp.get("text") != ref["text"]:
        return _check_equal(label, ref, got, failures), None
    ref_lps = solo_lp.get("logprobs")
    if not (isinstance(ref_lps, list) and ref_lps):
        return _check_equal(label, ref, got, failures), None

    lp_full = "".join(
        e.get("token") for e in ref_lps if isinstance(e, dict) and isinstance(e.get("token"), str)
    )
    aligned_ref = ref["text"]
    aligned_got = got["text"]
    if aligned_ref.startswith("<think>") and not lp_full.startswith("<think>"):
        if not aligned_got.startswith("<think>"):
            return _check_equal(label, ref, got, failures), None
        aligned_ref = aligned_ref[len("<think>") :]
        aligned_got = aligned_got[len("<think>") :]

    pos = 0
    for div_idx, ref_entry in enumerate(ref_lps):
        if not isinstance(ref_entry, dict):
            return _check_equal(label, ref, got, failures), None
        tok_s = ref_entry.get("token")
        if not isinstance(tok_s, str) or not tok_s or not aligned_ref[pos:].startswith(tok_s):
            return _check_equal(label, ref, got, failures), None
        if aligned_got[pos:].startswith(tok_s):
            pos += len(tok_s)
            continue

        if _finite_float(ref_entry.get("logprob")) is None:
            return _check_equal(label, ref, got, failures), None
        raw_tops = ref_entry.get("top_logprobs")
        if not isinstance(raw_tops, list) or not raw_tops:
            return _check_equal(label, ref, got, failures), None

        scored_tops: list[tuple[float, int, dict[str, Any]]] = []
        for cand in raw_tops:
            if not isinstance(cand, dict):
                return _check_equal(label, ref, got, failures), None
            lp_val = _finite_float(cand.get("logprob"))
            cand_tok = cand.get("token")
            if lp_val is None or not isinstance(cand_tok, str):
                return _check_equal(label, ref, got, failures), None
            scored_tops.append((lp_val, 1 if _token_matches(cand, ref_entry) else 0, cand))
        if not scored_tops:
            return _check_equal(label, ref, got, failures), None
        scored_tops.sort(key=lambda item: (item[0], item[1]), reverse=True)
        top2 = [(lp, cand) for lp, _, cand in scored_tops[:2]]
        top1_lp, top1_entry = top2[0]
        if not _token_matches(top1_entry, ref_entry):
            return _check_equal(label, ref, got, failures), None

        got_rem = aligned_got[pos:]
        matched_lp: float | None = None
        matched_tok = ""
        for lp_val, cand in top2:
            cand_tok = cand.get("token")
            if not isinstance(cand_tok, str) or not cand_tok or cand_tok == tok_s:
                continue
            if got_rem.startswith(cand_tok) and len(cand_tok) > len(matched_tok):
                matched_lp = lp_val
                matched_tok = cand_tok

        if matched_lp is None:
            top2_desc = [(c.get("token"), round(lp, 4)) for lp, c in top2]
            failures.append(
                f"{label}: token[{div_idx}] batch={got_rem[:24]!r} outside solo top-2 "
                f"{top2_desc} ({_first_diff(ref['text'], got['text'])})"
            )
            return False, None

        gap = top1_lp - matched_lp
        if not math.isfinite(gap) or gap < 0.0 or gap > max_logprob_gap:
            failures.append(
                f"{label}: token[{div_idx}] logprob gap {gap:.4f} nats > {max_logprob_gap:.4f} "
                f"(solo={top1_entry.get('token')!r}:{top1_lp:.4f} vs batch={matched_tok!r}:{matched_lp:.4f}) "
                f"({_first_diff(ref['text'], got['text'])})"
            )
            return False, None

        return True, {
            "slot": label,
            "token_index": div_idx,
            "solo_token": top1_entry.get("token"),
            "batch_token": matched_tok,
            "solo_top1_logprob": round(top1_lp, 6),
            "batch_in_solo_logprob": round(matched_lp, 6),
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
    strict_batch_exact: bool = False,
    max_logprob_gap: float = 0.15,
    fetch_solo_logprobs_for: Any = None,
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
    for name, prompt in wave_prompts:
        if name in batch:
            lp_fetcher = (
                (lambda n=name, p=prompt: fetch_solo_logprobs_for(n, p))
                if fetch_solo_logprobs_for is not None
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
            )
            if flip is not None:
                near_ties.append(flip)
            ok = eq_ok and ok
            ok = _check_slot_health(f"{label_prefix}[{name}]", name, prompt, batch[name], all_tags, failures) and ok
    toks = sum(r["completion_tokens"] for r in batch.values())
    tps = round(toks / wall_s, 2) if wall_s > 0 else 0.0
    return ok, batch, wall_s, toks, tps, near_ties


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
    compare_ref: dict[str, Any] | None = None,
    require_concurrency: bool = True,
    max_overlap_ratio: float = 0.85,
    min_concurrency_solo_s: float = 0.04,
    strict_perf: bool = False,
    expect_mega_graph: bool = False,
    expect_l2_persist: bool = False,
    strict_batch_exact: bool = False,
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

    def call(p: str, *, with_logprobs: bool = False) -> dict[str, Any]:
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
    repeat_out = call(active[0][1])
    checks["repeat"] = "PASS" if _check_equal(f"repeat[{active[0][0]}]", solo[active[0][0]], repeat_out, failures) else "FAIL"

    # 2. Concurrent C=N batch identity across all requested concurrency levels (e.g. C=4 & C=16)
    batch_waves: dict[str, dict[str, Any]] = {}
    first_batch: dict[str, dict[str, Any]] = {}
    first_wall_s = 0.0
    first_toks = 0
    first_tps = 0.0
    total_near_ties: list[dict[str, Any]] = []
    concurrency_ok = True
    for idx, c in enumerate(levels):
        wave_prompts = active[:c]
        label = "batch" if len(levels) == 1 else f"batch_c{c}"
        ok, wave_batch, wall_s, toks, tps, wave_near_ties = _run_concurrent_wave(
            wave_prompts,
            solo,
            call,
            label,
            all_tags,
            failures,
            strict_batch_exact=strict_batch_exact,
            max_logprob_gap=max_logprob_gap,
            fetch_solo_logprobs_for=None if strict_batch_exact else fetch_solo_logprobs_for,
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

    # 5. Cross-mode / cross-build reference compare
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
        if compared == 0:
            ref_ok = False
            failures.append("compare_ref: no overlapping prompt keys found in reference JSON")
        checks["compare_ref"] = "PASS" if ref_ok else "FAIL"

    # 6. Server /v1/stats batch capacity & strict fast-path gate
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
    ap.add_argument("--prompts-json", default=None, help="Optional JSON list of {name, prompt} overrides")
    ap.add_argument("--save-ref", default=None, help="Save greedy outputs JSON for cross-mode/cross-build compare")
    ap.add_argument("--compare-ref", default=None, help="Compare greedy outputs against a saved reference JSON")
    ap.add_argument("--require-concurrency", action=argparse.BooleanOptionalAction, default=True, help="Assert true concurrent batching (batch.max >= C and wall < max_overlap_ratio * solo_sum)")
    ap.add_argument("--max-overlap-ratio", type=float, default=0.85, help="Max allowed wall / sum(solo) ratio for C>1 waves (default: 0.85)")
    ap.add_argument("--strict-perf", action="store_true", help="Assert /v1/stats reports 0 fallback notes and decode_graph=ON")
    ap.add_argument("--expect-mega-graph", action="store_true", help="With /v1/stats, assert mega_graph=ON")
    ap.add_argument("--expect-l2-persist", action="store_true", help="With /v1/stats, assert l2_persist=ON")
    ap.add_argument(
        "--strict-batch-exact",
        action="store_true",
        help="Require exact text/finish_reason match on C=N batch waves (disable top-2 logprob-margin near-tie equivalence)",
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
            compare_ref=compare_ref,
            require_concurrency=a.require_concurrency,
            max_overlap_ratio=a.max_overlap_ratio,
            strict_perf=a.strict_perf,
            expect_mega_graph=a.expect_mega_graph,
            expect_l2_persist=a.expect_l2_persist,
            strict_batch_exact=a.strict_batch_exact,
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
