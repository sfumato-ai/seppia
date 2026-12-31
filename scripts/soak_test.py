#!/usr/bin/env python3
"""Real-life continuous workload soak harness for live `seppia serve` instances.

Combines locked Solo greedy accuracy, C=N batch identity, near-max_ctx VMM grow/shrink,
prefix reuse, mid-stream SSE cancel/abort storms, optional before/after logits validation,
NVML VRAM / Linux RSS / FD leak regression slopes, and incremental perf-log verification.

Strictly acyclic dependency DAG:
  {profile_mem, check_serve_identity, memory_growth} -> soak_test -> release_gate_gpu
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import contextlib
import ctypes
import http.client
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_serve_identity as serve_id  # noqa: E402
import memory_growth  # noqa: E402
import profile_mem  # noqa: E402

DEFAULT_FORBIDDEN_WARN_TAGS: frozenset[str] = memory_growth.FORBIDDEN_ALWAYS_WARN_TAGS


_METRICS_TIER_HIT_RE = re.compile(
    r'^seppia_prefix_cache_hits_tokens_total\{[^}]*tier="(?:l2_ram|l3_disk)"[^}]*\}\s+([0-9]+(?:\.[0-9]+)?)\s*$',
    re.MULTILINE,
)


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _sample_linux_host(pid: int) -> tuple[float, int]:
    kv = profile_mem.parse_kv(f"/proc/{pid}/status", ("VmRSS",), {"VmRSS"})
    rss_mib = float(kv.get("VmRSS", 0)) / (1024.0 * 1024.0)
    try:
        fd_count = len(os.listdir(f"/proc/{pid}/fd"))
    except OSError:
        fd_count = 0
    return rss_mib, fd_count


def _configure_win_api(fn: Any, argtypes: list[Any], restype: Any) -> None:
    """Configure ctypes argtypes/restype on real Win32 FFI pointers or mock FFI stubs."""
    cfunc_base = getattr(ctypes, "_CFuncPtr", None)
    is_cfunc = cfunc_base is not None and isinstance(fn, cfunc_base)
    if is_cfunc or (hasattr(fn, "argtypes") and hasattr(fn, "restype")):
        fn.argtypes = argtypes
        fn.restype = restype


def _sample_windows_host(
    pid: int,
    *,
    kernel32: Any = None,
    psapi: Any = None,
) -> tuple[float, int]:
    k32 = kernel32 if kernel32 is not None else ctypes.WinDLL("kernel32", use_last_error=True)
    ps = psapi if psapi is not None else (
        k32 if hasattr(k32, "K32GetProcessMemoryInfo") else ctypes.WinDLL("psapi", use_last_error=True)
    )
    mem_fn = getattr(ps, "K32GetProcessMemoryInfo", None) or getattr(ps, "GetProcessMemoryInfo", None)
    if mem_fn is None:
        return 0.0, 0
    open_fn = k32.OpenProcess
    handle_cnt_fn = k32.GetProcessHandleCount
    close_fn = k32.CloseHandle
    _configure_win_api(open_fn, [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32], ctypes.c_void_p)
    _configure_win_api(
        mem_fn,
        [ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCounters), ctypes.c_uint32],
        ctypes.c_int,
    )
    _configure_win_api(handle_cnt_fn, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)], ctypes.c_int)
    _configure_win_api(close_fn, [ctypes.c_void_p], ctypes.c_int)
    access = 0x1000 | 0x0010  # PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ
    raw_handle = open_fn(ctypes.c_uint32(access), ctypes.c_int(0), ctypes.c_uint32(pid))
    handle_val = raw_handle.value if isinstance(raw_handle, ctypes.c_void_p) else raw_handle
    if not handle_val:
        return 0.0, 0
    handle_ptr = ctypes.c_void_p(handle_val)
    try:
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        ok_mem = mem_fn(handle_ptr, ctypes.byref(counters), ctypes.c_uint32(counters.cb))
        rss_mib = (float(counters.WorkingSetSize) / (1024.0 * 1024.0)) if ok_mem else 0.0
        handles = ctypes.c_uint32(0)
        ok_hd = handle_cnt_fn(handle_ptr, ctypes.byref(handles))
        fd_count = int(handles.value) if ok_hd else 0
        return rss_mib, fd_count
    finally:
        close_fn(handle_ptr)


@dataclass(frozen=True)
class ProcessSample:
    vram_mib: float
    rss_mib: float
    fd_count: int


class ProcessSampler:
    """Samples NVML per-process VRAM, RSS, and handle/FD count (Linux /proc and Windows ctypes)."""

    def __init__(self, gpu_index: int | None = None) -> None:
        self._gpu = profile_mem.GpuMonitor(gpu_index)

    def sample(self, pid: int) -> ProcessSample:
        _tot_mib, procs = self._gpu.sample()
        vram_mib = float(procs.get(pid, 0.0))
        if os.name == "nt" or sys.platform == "win32":
            rss_mib, fd_count = _sample_windows_host(pid)
        else:
            rss_mib, fd_count = _sample_linux_host(pid)
        return ProcessSample(vram_mib=vram_mib, rss_mib=rss_mib, fd_count=fd_count)

    def close(self) -> None:
        self._gpu.close()


def _coerce_sample(raw: Any) -> ProcessSample:
    if isinstance(raw, ProcessSample):
        return raw
    if isinstance(raw, dict):
        return ProcessSample(
            vram_mib=float(raw["vram_mib"]),
            rss_mib=float(raw["rss_mib"]),
            fd_count=int(raw["fd_count"]),
        )
    if isinstance(raw, (tuple, list)) and len(raw) == 3:
        return ProcessSample(vram_mib=float(raw[0]), rss_mib=float(raw[1]), fd_count=int(raw[2]))
    raise ValueError(f"unsupported ProcessSample value: {raw!r}")


def _stats_vram_mib(stats: dict[str, Any] | None) -> float:
    if not isinstance(stats, dict):
        return 0.0
    gpu = stats.get("gpu")
    if not isinstance(gpu, dict):
        return 0.0
    raw = gpu.get("vram_used_bytes")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
        return float(raw) / (1024.0 * 1024.0)
    return 0.0


def _take_sample(
    sampler: Any,
    pid: int,
    *,
    stats_fallback: Callable[[], dict[str, Any] | None] | None = None,
) -> ProcessSample:
    raw = sampler.sample(pid) if hasattr(sampler, "sample") else sampler(pid)
    sample = _coerce_sample(raw)
    if not (math.isfinite(sample.vram_mib) and math.isfinite(sample.rss_mib)):
        raise ValueError(f"non-finite process sample: {sample}")
    if sample.vram_mib <= 0.0 and stats_fallback is not None:
        fallback_mib = _stats_vram_mib(stats_fallback())
        if fallback_mib > 0.0 and math.isfinite(fallback_mib):
            sample = ProcessSample(
                vram_mib=fallback_mib,
                rss_mib=sample.rss_mib,
                fd_count=sample.fd_count,
            )
    return sample


def ols_slope(xs: list[float], ys: list[float]) -> float | None:
    """Compute ordinary least-squares slope dy/dx; returns None if n < 2 or x span == 0."""
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    x_mean = sum(xs) / n
    y_mean = sum(ys) / n
    denom = sum((x - x_mean) ** 2 for x in xs)
    if denom <= 0.0 or not math.isfinite(denom):
        return None
    num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    slope = num / denom
    return slope if math.isfinite(slope) else None


_extract_active_slots = memory_growth.stats_active_slots


def _poll_until_idle(
    url: str,
    http_fn: Callable[..., dict[str, Any]],
    *,
    timeout_s: float,
    clock: Callable[[], float],
    sleep_fn: Callable[[float], None],
    max_polls: int = 40,
) -> tuple[bool, int, dict[str, Any]]:
    deadline = clock() + timeout_s
    last_stats: dict[str, Any] = {}
    active = -1
    for attempt in range(max_polls):
        last_stats = http_fn(f"{url}/v1/stats", None, timeout_s=10.0)
        active = _extract_active_slots(last_stats)
        if active == 0:
            return True, 0, last_stats
        if clock() >= deadline or attempt + 1 == max_polls:
            break
        sleep_fn(0.05)
    return False, active, last_stats


def _abort_one_sse_stream(
    base_url: str,
    model: str,
    prompt: str,
    *,
    chunks_before_abort: int,
    timeout_s: float,
) -> bool:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = (parsed.path.rstrip("/") or "") + "/v1/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": 64,
            "stream": True,
        }
    ).encode("utf-8")
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout_s)
    try:
        conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"SSE cancel probe got HTTP {resp.status}")
        chunks_seen = 0
        while chunks_seen < chunks_before_abort:
            line = resp.readline()
            if not line:
                break
            if line.startswith(b"data:"):
                chunks_seen += 1
        return chunks_seen > 0
    finally:
        with contextlib.suppress(OSError):
            conn.close()


def _run_cancel_storm(
    base_url: str,
    model: str,
    burst_size: int,
    *,
    timeout_s: float,
) -> int:
    if burst_size <= 0:
        return 0
    aborted = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=burst_size) as pool:
        futs = [
            pool.submit(
                _abort_one_sse_stream,
                base_url,
                model,
                serve_id.DEFAULT_PROMPTS[i % len(serve_id.DEFAULT_PROMPTS)][1],
                chunks_before_abort=1 + (i % 3),
                timeout_s=timeout_s,
            )
            for i in range(burst_size)
        ]
        for fut in futs:
            if not bool(fut.result()):
                raise RuntimeError("SSE cancel probe received 0 data chunks before abort (fail-closed)")
            aborted += 1
    return aborted


def _extract_cycle_tok_s(rep: dict[str, Any]) -> float:
    batch_tps = rep.get("batch_agg_tok_s")
    if isinstance(batch_tps, (int, float)) and not isinstance(batch_tps, bool) and math.isfinite(batch_tps) and batch_tps > 0.0:
        return float(batch_tps)
    solo = rep.get("solo") if isinstance(rep.get("solo"), dict) else {}
    toks = sum(int(v.get("completion_tokens") or 0) for v in solo.values() if isinstance(v, dict))
    elapsed = sum(float(v.get("elapsed_s") or 0.0) for v in solo.values() if isinstance(v, dict))
    return (toks / elapsed) if elapsed > 0.0 and toks > 0 else 0.0


def _count_identity_requests(rep: dict[str, Any]) -> int:
    solo = rep.get("solo") if isinstance(rep.get("solo"), dict) else {}
    batch = rep.get("batch") if isinstance(rep.get("batch"), dict) else {}
    return len(solo) + len(batch) + 2


def _filter_warn_tags(
    warn_tags: list[str],
    allowed: frozenset[str],
    forbidden: frozenset[str],
) -> list[str]:
    bad: list[str] = []
    for tag in warn_tags:
        if tag in forbidden or tag not in allowed:
            bad.append(tag)
    return bad


def _admin_http_json(
    admin_url: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    api_key: str = "",
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["X-API-Key"] = api_key
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{admin_url.rstrip('/')}{path}",
        data=data,
        headers=headers,
        method="GET" if payload is None else "POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as err:
        with err:
            body = err.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"admin {path} HTTP {err.code}: {body}") from err


def _fetch_metrics_text(url: str, *, api_key: str = "", timeout_s: float = 10.0) -> str | None:
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["X-API-Key"] = api_key
    req = urllib.request.Request(f"{url.rstrip('/')}/metrics", headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if resp.status != 200:
                return None
            return resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, OSError, ValueError):
        return None


def parse_l2_l3_prefix_hit_tokens(metrics_text: str | None) -> float | None:
    if not metrics_text:
        return None
    matches = _METRICS_TIER_HIT_RE.findall(metrics_text)
    if not matches:
        return None
    return sum(float(v) for v in matches)


def _detect_kv_grow_active(stats: dict[str, Any]) -> bool:
    kv = stats.get("kv") if isinstance(stats, dict) else None
    if not isinstance(kv, dict):
        return False
    vmm_res = kv.get("vmm_reserved_bytes")
    if type(vmm_res) is int and vmm_res > 0:
        return True
    mapped = kv.get("mapped_pages")
    reserved = kv.get("reserved_pages")
    return type(mapped) is int and type(reserved) is int and reserved > mapped > 0


def _detect_tiering_enabled(stats: dict[str, Any]) -> bool:
    parking = stats.get("parking") if isinstance(stats, dict) else None
    if not isinstance(parking, dict):
        return False
    for tier_key in ("host", "disk"):
        info = parking.get(tier_key)
        if isinstance(info, dict):
            budget = info.get("budget_bytes")
            if type(budget) is int and budget > 0:
                return True
    return False


def _has_parked_tier_usage(stats: dict[str, Any]) -> bool:
    parking = stats.get("parking") if isinstance(stats, dict) else None
    if not isinstance(parking, dict):
        return False
    for tier_key in ("host", "disk"):
        info = parking.get(tier_key)
        if not isinstance(info, dict):
            continue
        slots = info.get("slots_used")
        used = info.get("used_bytes")
        if type(slots) is int and slots > 0 and type(used) is int and used > 0:
            return True
    return False


def _last_request_restored_parked(stats: dict[str, Any]) -> bool:
    last = stats.get("last_request") if isinstance(stats, dict) else None
    if not isinstance(last, dict):
        return False
    reused = last.get("reused_tokens")
    return str(last.get("reuse") or "") == "parked" and type(reused) is int and reused > 0


def _count_disk_tmp_files(disk_dir: Path | None) -> int:
    if disk_dir is None or not disk_dir.is_dir():
        return 0
    return sum(1 for p in disk_dir.rglob("*") if p.is_file() and ".kv.tmp." in p.name)


def _send_vision_probe(
    url: str,
    model: str,
    img_data_uri: str,
    http_fn: Callable[..., dict[str, Any]],
    *,
    timeout_s: float,
) -> str:
    resp = http_fn(
        f"{url}/v1/chat/completions",
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": img_data_uri}},
                        {"type": "text", "text": "Name the dominant color of this image in one word."},
                    ],
                }
            ],
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": 16,
            "stream": False,
        },
        timeout_s=timeout_s,
    )
    choices = resp.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise RuntimeError("vision probe returned empty choices")
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "")


def _run_validate_cmd(validate_cmd: str) -> float:
    argv = shlex.split(validate_cmd)
    proc = subprocess.run(argv, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"validate command failed (rc={proc.returncode}): {proc.stderr[-300:]}")
    raw = proc.stdout.strip()
    if not raw:
        raise RuntimeError("validate command produced empty stdout (expected JSON with finite max_kl)")
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"validate command stdout is not valid JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise RuntimeError(f"validate command JSON must be an object, got {type(doc).__name__}")
    if doc.get("pass") is False:
        raise RuntimeError(f"validate command reported pass=False: {doc}")
    if "max_kl" not in doc:
        raise RuntimeError("validate command JSON missing required 'max_kl' field")
    raw_kl = doc["max_kl"]
    if isinstance(raw_kl, bool) or not isinstance(raw_kl, (int, float)):
        raise RuntimeError(f"validate command returned non-numeric max_kl={raw_kl!r}")
    val = float(raw_kl)
    if not math.isfinite(val):
        raise RuntimeError(f"validate returned non-finite max_kl={val!r}")
    return val


def run_soak(
    url: str,
    *,
    server_pid: int | None,
    log_path: Path | None,
    gpu_index: int | None = None,
    duration_s: float | None = None,
    max_cycles: int | None = None,
    concurrency: int = 4,
    cancel_burst_size: int = 4,
    allowed_warn_tags: frozenset[str] = frozenset(),
    forbidden_warn_tags: frozenset[str] | None = None,
    validate_fn: Callable[[], float] | None = None,
    http: Callable[..., dict[str, Any]] | None = None,
    admin_url: str | None = None,
    admin_api_key: str = "",
    exercise_admin_controls: bool = False,
    admin_http: Callable[..., dict[str, Any]] | None = None,
    metrics_fn: Callable[[], str | None] | None = None,
    require_vmm_shrink: bool | None = None,
    require_tier_park: bool | None = None,
    vision_fixture: Path | None = None,
    disk_dir: Path | None = None,
    disk_quota_mib: int | None = None,
    sampler: Any = None,
    clock: Callable[[], float] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    max_rss_slope_mib_per_hr: float = 5.0,
    max_rss_slope_kib_per_cycle: float = 64.0,
    min_throughput_retention: float = 0.95,
    idle_poll_timeout_s: float = 15.0,
    timeout_s: float = 120.0,
    intermediate_probe_tokens: int | None = None,
    strict_batch_exact: bool = True,
    require_concurrency: bool | None = None,
) -> dict[str, Any]:
    """Run continuous mixed soak cycles and return a fail-closed structured JSON receipt."""
    if (duration_s is None) == (max_cycles is None):
        raise ValueError("specify exactly one of duration_s or max_cycles")
    if duration_s is not None and (not math.isfinite(duration_s) or duration_s <= 0.0):
        raise ValueError(f"duration_s must be finite > 0, got {duration_s!r}")
    if max_cycles is not None and (type(max_cycles) is not int or max_cycles < 1):
        raise ValueError(f"max_cycles must be int >= 1, got {max_cycles!r}")
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency!r}")
    if exercise_admin_controls and not (admin_url and admin_url.strip()):
        raise ValueError("--exercise-admin-controls requires --admin-url")
    if vision_fixture is not None and not vision_fixture.is_file():
        raise ValueError(f"vision fixture not found: {vision_fixture}")

    base_url = url.rstrip("/")
    clean_admin_url = admin_url.rstrip("/") if admin_url and admin_url.strip() else None
    http_fn = http or memory_growth.http_json
    now = clock or time.monotonic
    wait_fn = sleep_fn or time.sleep
    forbid_tags = DEFAULT_FORBIDDEN_WARN_TAGS if forbidden_warn_tags is None else forbidden_warn_tags
    eff_allowed = allowed_warn_tags - forbid_tags
    eff_require_concurrency = (concurrency > 1) if require_concurrency is None else bool(require_concurrency)
    eff_strict_batch_exact = bool(strict_batch_exact)

    def _call_admin(path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        assert clean_admin_url is not None
        if admin_http is not None:
            return admin_http(f"{clean_admin_url}{path}", payload, timeout_s=timeout_s)
        return _admin_http_json(
            clean_admin_url, path, payload, api_key=admin_api_key, timeout_s=timeout_s
        )

    def _read_metrics_l2_l3() -> float | None:
        if metrics_fn is not None:
            return parse_l2_l3_prefix_hit_tokens(metrics_fn())
        txt = _fetch_metrics_text(clean_admin_url or base_url, api_key=admin_api_key if clean_admin_url else "")
        if txt is None and clean_admin_url is not None:
            txt = _fetch_metrics_text(base_url)
        return parse_l2_l3_prefix_hit_tokens(txt)

    vision_uri: str | None = None
    if vision_fixture is not None:
        vision_uri = "data:image/png;base64," + base64.b64encode(vision_fixture.read_bytes()).decode("ascii")

    failures: list[str] = []
    forbidden_warns: list[str] = []
    decode_graph_off_count = 0
    solo_accuracy_mismatches = 0
    batch_identity_mismatches = 0
    requests_total = 0
    aborts_total = 0
    cycles = 0
    vmm_grow_shrink_cycles = 0
    tier_park_restore_cycles = 0
    admin_control_cycles = 0
    model_sleep_supported = True
    vision_requests_total = 0
    kv_grow_active = bool(require_vmm_shrink) if require_vmm_shrink is not None else False
    tiering_enabled = bool(require_tier_park) if require_tier_park is not None else False
    validate_max_kl: float | None = None

    vram_start_mib = 0.0
    vram_end_mib = 0.0
    rss_start_mib = 0.0
    rss_end_mib = 0.0
    fd_start = 0
    fd_end = 0
    tok_s_start = 0.0
    tok_s_end = 0.0
    rss_time_hr_xs: list[float] = []
    rss_cycle_xs: list[float] = []
    rss_mib_ys: list[float] = []
    rss_kib_ys: list[float] = []

    log_offset = 0
    perf_lines_seen = 0
    decode_graph_on_count = 0
    if log_path is not None and log_path.is_file():
        log_offset = len(log_path.read_text(encoding="utf-8", errors="replace"))

    owned_sampler: ProcessSampler | None = None
    active_sampler = sampler

    def _drain_log() -> None:
        nonlocal log_offset, perf_lines_seen, decode_graph_on_count, decode_graph_off_count
        if log_path is None or not log_path.is_file():
            return
        seen_c, on_c, off_c, warn_tags, log_offset = memory_growth.parse_perf_log_delta_stats(
            log_path, log_offset
        )
        perf_lines_seen += seen_c
        decode_graph_on_count += on_c
        decode_graph_off_count += off_c
        forbidden_warns.extend(_filter_warn_tags(warn_tags, eff_allowed, forbid_tags))

    steady_t0 = now()
    park_prompt = (
        "Deterministic tiering anchor prompt for L2/L3 KV cache park and restore verification. "
        + " ".join(f"segment_{i:03d}=0x{(i * 2654435761) & 0xFFFF:04x}" for i in range(64))
        + " Summarize segment_063 in one word."
    )
    golden_vision: str | None = None

    try:
        if server_pid is not None and active_sampler is None:
            owned_sampler = ProcessSampler(gpu_index=gpu_index)
            active_sampler = owned_sampler
        if validate_fn is not None:
            kl_before = float(validate_fn())
            if not math.isfinite(kl_before):
                failures.append(f"pre-soak validate_max_kl non-finite: {kl_before!r}")
                validate_max_kl = float("inf")
            else:
                validate_max_kl = kl_before

        model = serve_id.discover_model(base_url, "", timeout_s)
        prompt0_name, prompt0_text = serve_id.DEFAULT_PROMPTS[0]
        batch_identity_failure_samples: list[str] = []

        stats_warm = http_fn(f"{base_url}/v1/stats", None, timeout_s=10.0)
        if require_vmm_shrink is None:
            kv_grow_active = _detect_kv_grow_active(stats_warm)
        if require_tier_park is None:
            tiering_enabled = _detect_tiering_enabled(stats_warm)
        if tiering_enabled:
            serve_id.complete_one(
                base_url, model, park_prompt, max_tokens=16, seed=42, api_key="", timeout_s=timeout_s
            )
            requests_total += 1
        memory_growth.exercise_auto_max_ctx(
            base_url,
            stats_warm,
            http_fn,
            log_path=None,
            sleep_fn=wait_fn,
            allowed_warn_tags=eff_allowed,
            forbidden_warn_tags=forbid_tags,
        )
        requests_total += 6
        if intermediate_probe_tokens is not None:
            stats_warm_mid = http_fn(f"{base_url}/v1/stats", None, timeout_s=10.0)
            memory_growth.exercise_auto_max_ctx(
                base_url,
                stats_warm_mid,
                http_fn,
                log_path=None,
                sleep_fn=wait_fn,
                allowed_warn_tags=eff_allowed,
                forbidden_warn_tags=forbid_tags,
                max_probe_tokens=intermediate_probe_tokens,
            )
            requests_total += 6

        if exercise_admin_controls and clean_admin_url is not None:
            if tiering_enabled:
                _call_admin("/admin/cache/park", {"model": model})
                _call_admin("/admin/cache/flush", {"model": model, "tier": "l1"})
                serve_id.complete_one(
                    base_url, model, park_prompt, max_tokens=16, seed=42, api_key="", timeout_s=timeout_s
                )
                requests_total += 1
            _call_admin("/admin/cache/park", {"model": model})
            _call_admin("/admin/cache/flush", {"model": model, "tier": "all"})

        if vision_uri is not None:
            golden_vision = _send_vision_probe(base_url, model, vision_uri, http_fn, timeout_s=timeout_s)
            vision_requests_total += 1
            requests_total += 1
            if not golden_vision.strip():
                failures.append("warmup vision probe returned empty response")

        aborts_total += _run_cancel_storm(base_url, model, cancel_burst_size, timeout_s=timeout_s)
        idle_ok, active_after, _ = _poll_until_idle(
            base_url, http_fn, timeout_s=idle_poll_timeout_s, clock=now, sleep_fn=wait_fn
        )
        if not idle_ok:
            failures.append(f"warmup cancel storm left active_slots={active_after} > 0")
        if tiering_enabled:
            stats_warm_l2 = http_fn(f"{base_url}/v1/stats", None, timeout_s=10.0)
            memory_growth.exercise_auto_max_ctx(
                base_url,
                stats_warm_l2,
                http_fn,
                log_path=None,
                sleep_fn=wait_fn,
                allowed_warn_tags=eff_allowed,
                forbidden_warn_tags=forbid_tags,
            )
            requests_total += 6
        if intermediate_probe_tokens is not None:
            stats_warm_mid2 = http_fn(f"{base_url}/v1/stats", None, timeout_s=10.0)
            memory_growth.exercise_auto_max_ctx(
                base_url,
                stats_warm_mid2,
                http_fn,
                log_path=None,
                sleep_fn=wait_fn,
                allowed_warn_tags=eff_allowed,
                forbidden_warn_tags=forbid_tags,
                max_probe_tokens=intermediate_probe_tokens,
            )
            requests_total += 6

        warm_id = serve_id.run_identity_suite(
            base_url,
            model=model,
            concurrency=concurrency,
            timeout_s=timeout_s,
            run_long_prompt=False,
            require_concurrency=eff_require_concurrency,
            strict_batch_exact=eff_strict_batch_exact,
        )
        requests_total += _count_identity_requests(warm_id)
        golden_solo = {
            name: rec["text"]
            for name, rec in (warm_id.get("solo") or {}).items()
            if isinstance(rec, dict) and "text" in rec
        }
        if not golden_solo:
            failures.append("warmup identity suite returned empty golden_solo baseline (fail-closed)")
        if not warm_id.get("passed", False):
            warm_fails = warm_id.get("failures") or ()
            batch_identity_mismatches += max(1, len(warm_fails))
            for item in warm_fails:
                if len(batch_identity_failure_samples) < 5:
                    batch_identity_failure_samples.append(f"warmup: {item}")
        tok_s_start = _extract_cycle_tok_s(warm_id)
        tok_s_end = tok_s_start
        steady_tok_s_samples: list[float] = []
        follow_warm = serve_id.complete_one(
            base_url, model, prompt0_text, max_tokens=64, seed=42, api_key="", timeout_s=timeout_s
        )
        requests_total += 1
        if prompt0_name in golden_solo and follow_warm["text"] != golden_solo[prompt0_name]:
            solo_accuracy_mismatches += 1
        if max_cycles is not None and max_cycles >= 10:
            for _ in range(80):
                serve_id.complete_one(
                    base_url, model, prompt0_text, max_tokens=1, seed=42, api_key="", timeout_s=timeout_s
                )
                requests_total += 1
        _drain_log()

        def _fetch_stats_for_vram() -> dict[str, Any] | None:
            try:
                return http_fn(f"{base_url}/v1/stats", None, timeout_s=10.0)
            except Exception:  # noqa: BLE001
                return None

        def _host_park_alloc_mib(label: str) -> float:
            st = _fetch_stats_for_vram()
            if not isinstance(st, dict):
                return 0.0
            parking = st.get("parking")
            host = parking.get("host") if isinstance(parking, dict) else None
            if not isinstance(host, dict):
                return 0.0
            alloc_b = host.get("allocated_bytes")
            budget_b = host.get("budget_bytes")
            if type(alloc_b) is not int or alloc_b < 0:
                return 0.0
            if type(budget_b) is int and budget_b > 0 and alloc_b > budget_b:
                failures.append(
                    f"{label}: parking.host.allocated_bytes={alloc_b} > budget_bytes={budget_b}"
                )
                return float(budget_b) / (1024.0 * 1024.0)
            return float(alloc_b) / (1024.0 * 1024.0)

        steady_t0 = now()
        if server_pid is not None:
            try:
                base_sample = _take_sample(
                    active_sampler, server_pid, stats_fallback=_fetch_stats_for_vram
                )
            except Exception as exc:  # noqa: BLE001
                failures.append(f"process sampler failed at baseline: {exc}")
                base_sample = ProcessSample(0.0, 0.0, 0)
            vram_start_mib = base_sample.vram_mib
            vram_end_mib = base_sample.vram_mib
            rss_start_mib = base_sample.rss_mib
            rss_end_mib = base_sample.rss_mib
            fd_start = base_sample.fd_count
            fd_end = base_sample.fd_count
            if vram_start_mib <= 0.0:
                failures.append(f"sampler fail-closed: vram_start_mib={vram_start_mib} <= 0")
            if rss_start_mib <= 0.0:
                failures.append(f"sampler fail-closed: rss_start_mib={rss_start_mib} <= 0")
            if fd_start <= 0:
                failures.append(f"sampler fail-closed: fd_start={fd_start} <= 0")
            base_net_rss_mib = max(0.0, rss_start_mib - _host_park_alloc_mib("baseline"))
            rss_time_hr_xs.append(0.0)
            rss_cycle_xs.append(0.0)
            rss_mib_ys.append(base_net_rss_mib)
            rss_kib_ys.append(base_net_rss_mib * 1024.0)

        while True:
            if max_cycles is not None and cycles >= max_cycles:
                break
            if duration_s is not None and (now() - steady_t0) >= duration_s:
                break

            cycle_id = serve_id.run_identity_suite(
                base_url,
                model=model,
                concurrency=concurrency,
                timeout_s=timeout_s,
                run_long_prompt=False,
                require_concurrency=eff_require_concurrency,
                strict_batch_exact=eff_strict_batch_exact,
            )
            requests_total += _count_identity_requests(cycle_id)
            cur_solo = cycle_id.get("solo") or {}
            for name, ref_text in golden_solo.items():
                got_rec = cur_solo.get(name)
                if not isinstance(got_rec, dict) or got_rec.get("text") != ref_text:
                    solo_accuracy_mismatches += 1
            if not cycle_id.get("passed", False):
                cyc_fails = cycle_id.get("failures") or ()
                batch_identity_mismatches += max(1, len(cyc_fails))
                for item in cyc_fails:
                    if len(batch_identity_failure_samples) < 5:
                        batch_identity_failure_samples.append(f"cycle {cycles + 1}: {item}")

            cycle_tps = _extract_cycle_tok_s(cycle_id)
            if cycle_tps > 0.0:
                steady_tok_s_samples.append(cycle_tps)
                if len(steady_tok_s_samples) >= 7:
                    head = sorted(steady_tok_s_samples[1:4])
                    tail = sorted(steady_tok_s_samples[-3:])
                    tok_s_start = head[1]
                    tok_s_end = tail[1]
                elif len(steady_tok_s_samples) >= 3:
                    head = sorted(steady_tok_s_samples[:3])
                    tail = sorted(steady_tok_s_samples[-3:])
                    tok_s_start = head[1]
                    tok_s_end = tail[1]
                else:
                    tok_s_end = cycle_tps

            metrics_before_tier = _read_metrics_l2_l3() if tiering_enabled else None
            if tiering_enabled:
                serve_id.complete_one(
                    base_url, model, park_prompt, max_tokens=16, seed=42, api_key="", timeout_s=timeout_s
                )
                requests_total += 1

            stats_pre = http_fn(f"{base_url}/v1/stats", None, timeout_s=10.0)
            is_boundary_cycle = (cycles == 0) or (
                max_cycles is not None and cycles + 1 >= max_cycles
            )
            probe_kwargs: dict[str, Any] = {
                "log_path": None,
                "sleep_fn": wait_fn,
                "allowed_warn_tags": eff_allowed,
                "forbidden_warn_tags": forbid_tags,
            }
            if intermediate_probe_tokens is not None and not is_boundary_cycle:
                probe_kwargs["max_probe_tokens"] = intermediate_probe_tokens
            probe = memory_growth.exercise_auto_max_ctx(
                base_url,
                stats_pre,
                http_fn,
                **probe_kwargs,
            )
            requests_total += 6

            idle_grow_ok, active_grow, stats_after_grow = _poll_until_idle(
                base_url, http_fn, timeout_s=idle_poll_timeout_s, clock=now, sleep_fn=wait_fn
            )
            if not idle_grow_ok:
                failures.append(f"cycle {cycles + 1}: grow/shrink left active_slots={active_grow} > 0")

            peak_pages = probe.get("peak_mapped_pages")
            end_pages = probe.get("end_mapped_pages")
            idle_pages = (stats_after_grow.get("kv") or {}).get("mapped_pages") if isinstance(stats_after_grow, dict) else None
            final_end_pages = (
                min(end_pages, idle_pages)
                if type(end_pages) is int and type(idle_pages) is int
                else (end_pages if type(end_pages) is int else (idle_pages if type(idle_pages) is int else None))
            )
            if type(peak_pages) is int and type(final_end_pages) is int and peak_pages > final_end_pages:
                vmm_grow_shrink_cycles += 1

            if tiering_enabled:
                park_verified = False
                if clean_admin_url is not None:
                    park_resp = _call_admin("/admin/cache/park", {"model": model})
                    parked_cnt = park_resp.get("parked")
                    stats_parked = http_fn(f"{base_url}/v1/stats", None, timeout_s=10.0)
                    park_verified = (type(parked_cnt) is int and parked_cnt > 0) or _has_parked_tier_usage(stats_parked)
                    _call_admin("/admin/cache/flush", {"model": model, "tier": "l1"})
                else:
                    park_verified = _has_parked_tier_usage(stats_after_grow)

                serve_id.complete_one(
                    base_url, model, park_prompt, max_tokens=16, seed=42, api_key="", timeout_s=timeout_s
                )
                requests_total += 1
                stats_restored = http_fn(f"{base_url}/v1/stats", None, timeout_s=10.0)
                metrics_after_tier = _read_metrics_l2_l3()
                metrics_delta_ok = (
                    metrics_before_tier is not None
                    and metrics_after_tier is not None
                    and metrics_after_tier > metrics_before_tier
                )
                restore_verified = _last_request_restored_parked(stats_restored) or metrics_delta_ok
                if park_verified and restore_verified:
                    tier_park_restore_cycles += 1

            if exercise_admin_controls:
                assert clean_admin_url is not None
                _call_admin("/admin/cache/park", {"model": model})
                _call_admin("/admin/cache/flush", {"model": model, "tier": "all"})
                if model_sleep_supported:
                    try:
                        _call_admin("/admin/models/sleep", {"model": model})
                    except RuntimeError as exc:
                        if "HTTP 400:" in str(exc) and "does not support RAM parking" in str(exc):
                            model_sleep_supported = False
                        else:
                            raise
                    else:
                        _call_admin("/admin/models/wake", {"model": model})
                admin_control_cycles += 1

            if vision_uri is not None:
                v_out = _send_vision_probe(base_url, model, vision_uri, http_fn, timeout_s=timeout_s)
                vision_requests_total += 1
                requests_total += 1
                if golden_vision is not None and v_out != golden_vision:
                    solo_accuracy_mismatches += 1

            aborts_total += _run_cancel_storm(base_url, model, cancel_burst_size, timeout_s=timeout_s)
            idle_abort_ok, active_abort, _ = _poll_until_idle(
                base_url, http_fn, timeout_s=idle_poll_timeout_s, clock=now, sleep_fn=wait_fn
            )
            if not idle_abort_ok:
                failures.append(
                    f"cycle {cycles + 1}: mid-stream cancel storm left active_slots={active_abort} > 0"
                )
            follow = serve_id.complete_one(
                base_url, model, prompt0_text, max_tokens=64, seed=42, api_key="", timeout_s=timeout_s
            )
            requests_total += 1
            if prompt0_name in golden_solo and follow["text"] != golden_solo[prompt0_name]:
                solo_accuracy_mismatches += 1

            cycles += 1
            if server_pid is not None:
                try:
                    cur_sample = _take_sample(
                        active_sampler, server_pid, stats_fallback=_fetch_stats_for_vram
                    )
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"process sampler failed at cycle {cycles}: {exc}")
                else:
                    vram_end_mib = cur_sample.vram_mib
                    rss_end_mib = cur_sample.rss_mib
                    fd_end = cur_sample.fd_count
                    cur_net_rss_mib = max(
                        0.0, rss_end_mib - _host_park_alloc_mib(f"cycle {cycles}")
                    )
                    rss_time_hr_xs.append(max(0.0, now() - steady_t0) / 3600.0)
                    rss_cycle_xs.append(float(cycles))
                    rss_mib_ys.append(cur_net_rss_mib)
                    rss_kib_ys.append(cur_net_rss_mib * 1024.0)
            _drain_log()

        if validate_fn is not None:
            kl_after = float(validate_fn())
            if not math.isfinite(kl_after):
                failures.append(f"post-soak validate_max_kl non-finite: {kl_after!r}")
                validate_max_kl = float("inf")
            else:
                validate_max_kl = max(validate_max_kl or 0.0, kl_after)
    finally:
        if owned_sampler is not None:
            owned_sampler.close()

    elapsed_s = max(0.0, now() - steady_t0)
    if cycles < 2:
        failures.append(f"insufficient post-warmup cycles ({cycles} < 2) for OLS slope verification")
    if kv_grow_active and vmm_grow_shrink_cycles == 0:
        failures.append(
            "vmm_grow_shrink_cycles=0 (kv_grow active but peak_mapped_pages never exceeded end_mapped_pages)"
        )
    if tiering_enabled and tier_park_restore_cycles == 0:
        failures.append(
            "tier_park_restore_cycles=0 (L2/L3 tiering enabled but 0 verified park->restore cycles)"
        )
    disk_tmp_files_remaining = _count_disk_tmp_files(disk_dir)
    if disk_dir is not None and disk_tmp_files_remaining > 0:
        failures.append(f"disk_tmp_files_remaining={disk_tmp_files_remaining} > 0 in {disk_dir}")

    vram_delta_mib = round(vram_end_mib - vram_start_mib, 3)
    fd_delta = int(fd_end - fd_start)
    rss_slope_mib_per_hr: float | None = None
    rss_slope_kib_per_cycle: float | None = None

    if server_pid is not None:
        if vram_delta_mib > 0.0:
            failures.append(
                f"vram_delta_mib={vram_delta_mib:.3f} MiB > 0.0 "
                f"({vram_start_mib:.2f} -> {vram_end_mib:.2f} MiB)"
            )
        if fd_delta != 0:
            failures.append(f"fd_delta={fd_delta} != 0 ({fd_start} -> {fd_end})")
        if cycles >= 2:
            rss_slope_kib_per_cycle = ols_slope(rss_cycle_xs, rss_kib_ys)
            if rss_slope_kib_per_cycle is None:
                failures.append("failed to compute OLS rss_slope_kib_per_cycle")
            else:
                rss_slope_kib_per_cycle = round(rss_slope_kib_per_cycle, 4)
                if max_cycles is not None and rss_slope_kib_per_cycle > max_rss_slope_kib_per_cycle:
                    failures.append(
                        f"rss_slope_kib_per_cycle={rss_slope_kib_per_cycle:.4f} > cap {max_rss_slope_kib_per_cycle:.4f}"
                    )
            rss_slope_mib_per_hr = ols_slope(rss_time_hr_xs, rss_mib_ys)
            if rss_slope_mib_per_hr is None:
                failures.append("zero elapsed time span for OLS rss_slope_mib_per_hr")
            else:
                rss_slope_mib_per_hr = round(rss_slope_mib_per_hr, 4)
                if duration_s is not None and rss_slope_mib_per_hr > max_rss_slope_mib_per_hr:
                    failures.append(
                        f"rss_slope_mib_per_hr={rss_slope_mib_per_hr:.4f} > cap {max_rss_slope_mib_per_hr:.4f}"
                    )
    else:
        rss_slope_mib_per_hr = 0.0
        rss_slope_kib_per_cycle = 0.0
        if duration_s is not None and elapsed_s <= 0.0:
            failures.append("zero elapsed time span for time-boxed soak")

    retention = round(tok_s_end / tok_s_start, 4) if tok_s_start > 0.0 else 0.0
    if tok_s_start <= 0.0 or retention < min_throughput_retention:
        failures.append(
            f"throughput_retention_ratio={retention:.4f} < min {min_throughput_retention:.4f} "
            f"({tok_s_start:.2f} -> {tok_s_end:.2f} tok/s)"
        )
    if solo_accuracy_mismatches != 0:
        failures.append(f"solo_accuracy_mismatches={solo_accuracy_mismatches} != 0")
    if batch_identity_mismatches != 0:
        detail = f" ({'; '.join(batch_identity_failure_samples)})" if batch_identity_failure_samples else ""
        failures.append(f"batch_identity_mismatches={batch_identity_mismatches} != 0{detail}")
    if validate_max_kl is not None and (not math.isfinite(validate_max_kl) or validate_max_kl > 0.0):
        failures.append(f"validate_max_kl={validate_max_kl} > 0.0")
    if decode_graph_off_count > 0:
        failures.append(f"decode_graph_off_count={decode_graph_off_count} > 0")
    if log_path is not None:
        if perf_lines_seen == 0:
            failures.append("perf_lines_seen=0 (no [seppia:perf] lines observed in server log)")
        elif decode_graph_on_count == 0 and decode_graph_off_count == 0:
            failures.append("decode_graph_on_count=0 (no decode_graph=ON observed in server log)")
    if forbidden_warns:
        failures.append(f"forbidden_warns={sorted(set(forbidden_warns))}")

    return {
        "url": base_url,
        "admin_url": clean_admin_url,
        "duration_s": round(elapsed_s, 3),
        "cycles": cycles,
        "requests_total": requests_total,
        "aborts_total": aborts_total,
        "kv_grow_active": kv_grow_active,
        "vmm_grow_shrink_cycles": vmm_grow_shrink_cycles,
        "tiering_enabled": tiering_enabled,
        "tier_park_restore_cycles": tier_park_restore_cycles,
        "admin_control_cycles": admin_control_cycles,
        "model_sleep_supported": model_sleep_supported,
        "vision_requests_total": vision_requests_total,
        "disk_quota_mib": disk_quota_mib,
        "disk_tmp_files_remaining": disk_tmp_files_remaining,
        "vram_start_mib": round(vram_start_mib, 3),
        "vram_end_mib": round(vram_end_mib, 3),
        "vram_delta_mib": vram_delta_mib,
        "rss_start_mib": round(rss_start_mib, 3),
        "rss_end_mib": round(rss_end_mib, 3),
        "rss_slope_mib_per_hr": rss_slope_mib_per_hr,
        "rss_slope_kib_per_cycle": rss_slope_kib_per_cycle,
        "fd_start": fd_start,
        "fd_end": fd_end,
        "fd_delta": fd_delta,
        "solo_accuracy_mismatches": solo_accuracy_mismatches,
        "batch_identity_mismatches": batch_identity_mismatches,
        "strict_batch_exact": eff_strict_batch_exact,
        "require_concurrency": eff_require_concurrency,
        "validate_max_kl": validate_max_kl,
        "tok_s_start": round(tok_s_start, 3),
        "tok_s_end": round(tok_s_end, 3),
        "tok_s_samples": [round(x, 3) for x in steady_tok_s_samples],
        "throughput_retention_ratio": retention,
        "decode_graph_off_count": decode_graph_off_count,
        "decode_graph_on_count": decode_graph_on_count,
        "perf_lines_seen": perf_lines_seen,
        "forbidden_warns": sorted(set(forbidden_warns)),
        "failures": failures,
        "passed": len(failures) == 0,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Seppia real-life continuous workload soak harness")
    ap.add_argument("--url", required=True, help="Base URL of live seppia serve (e.g. http://127.0.0.1:8080)")
    ap.add_argument("--admin-url", default=None, help="Base URL of live seppia admin listener (--admin-port)")
    ap.add_argument("--admin-api-key", default="", help="Optional API key for --admin-url routes")
    ap.add_argument(
        "--exercise-admin-controls",
        action="store_true",
        help="Exercise /admin/cache/flush, /admin/cache/park, /admin/models/sleep & /admin/models/wake on --admin-url",
    )
    ap.add_argument("--vision-fixture", default=None, help="Optional PNG fixture path for multimodal vision turns")
    ap.add_argument("--disk-dir", default=None, help="Optional L3 disk cache dir checked for 0 leftover .kv.tmp.* files")
    ap.add_argument("--disk-quota-mib", type=int, default=None, help="Optional L3 disk quota MiB for receipt metadata")
    stop = ap.add_mutually_exclusive_group(required=True)
    stop.add_argument("--cycles", type=int, default=None, help="Cycle-compressed post-warmup cycle count (>= 2)")
    stop.add_argument("--duration-s", type=float, default=None, help="Time-boxed post-warmup duration in seconds")
    stop.add_argument("--hours", type=float, default=None, help="Overnight wall-clock soak duration in hours")
    ap.add_argument("--server-pid", type=int, default=None, help="PID of live seppia serve process for VRAM/RSS/FD sampling")
    ap.add_argument("--gpu-index", type=int, default=None, help="Explicit NVML GPU index for VRAM sampling")
    ap.add_argument("--log-path", default=None, help="Path to server.log for incremental perf/warn verification")
    ap.add_argument("--concurrency", type=int, default=4, help="Concurrent batch width (default: 4)")
    ap.add_argument("--cancel-burst-size", type=int, default=4, help="Mid-stream SSE abort burst size (default: 4)")
    ap.add_argument("--validate-cmd", default=None, help="Optional before/after `seppia validate --compare-logits ...` command")
    ap.add_argument("--json-out", default=None, help="Write structured soak receipt JSON to PATH")
    ap.add_argument("--max-rss-slope-mib-per-hr", type=float, default=5.0)
    ap.add_argument("--max-rss-slope-kib-per-cycle", type=float, default=64.0)
    ap.add_argument("--min-throughput-retention", type=float, default=0.95)
    ap.add_argument("--allow-warn-tag", action="append", default=[], help="Explicitly allowed [seppia:perf:warn] tag")
    ap.add_argument(
        "--allow-relaxed-batch-exact",
        action="store_true",
        help="Explicit opt-out from default strict_batch_exact=True on soak identity checks (recorded in receipt)",
    )
    ap.add_argument(
        "--allow-serialized-concurrency",
        action="store_true",
        help="Explicit opt-out from default require_concurrency=(concurrency > 1) on soak identity checks (recorded in receipt)",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cycles is not None and args.cycles < 2:
        print("ERROR: --cycles must be >= 2 for OLS slope verification", file=sys.stderr)
        return 2
    if args.duration_s is not None and (not math.isfinite(args.duration_s) or args.duration_s <= 0.0):
        print("ERROR: --duration-s must be > 0", file=sys.stderr)
        return 2
    if args.hours is not None and (not math.isfinite(args.hours) or args.hours <= 0.0):
        print("ERROR: --hours must be > 0", file=sys.stderr)
        return 2
    if args.exercise_admin_controls and not (args.admin_url and args.admin_url.strip()):
        print("ERROR: --exercise-admin-controls requires --admin-url", file=sys.stderr)
        return 2

    duration_s = args.duration_s if args.duration_s is not None else (args.hours * 3600.0 if args.hours is not None else None)
    validate_fn = (lambda: _run_validate_cmd(args.validate_cmd)) if args.validate_cmd else None
    rep = run_soak(
        args.url,
        server_pid=args.server_pid,
        log_path=Path(args.log_path) if args.log_path else None,
        gpu_index=args.gpu_index,
        duration_s=duration_s,
        max_cycles=args.cycles,
        concurrency=args.concurrency,
        cancel_burst_size=args.cancel_burst_size,
        allowed_warn_tags=frozenset(args.allow_warn_tag),
        validate_fn=validate_fn,
        admin_url=args.admin_url,
        admin_api_key=args.admin_api_key,
        exercise_admin_controls=args.exercise_admin_controls,
        vision_fixture=Path(args.vision_fixture) if args.vision_fixture else None,
        disk_dir=Path(args.disk_dir) if args.disk_dir else None,
        disk_quota_mib=args.disk_quota_mib,
        max_rss_slope_mib_per_hr=args.max_rss_slope_mib_per_hr,
        max_rss_slope_kib_per_cycle=args.max_rss_slope_kib_per_cycle,
        min_throughput_retention=args.min_throughput_retention,
        strict_batch_exact=not args.allow_relaxed_batch_exact,
        require_concurrency=False if args.allow_serialized_concurrency else None,
    )
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
