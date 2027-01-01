#!/usr/bin/env python3
"""Tier-3 Pairwise Real-Weights Pre-Tag GPU Gate for Seppia (v0.8.1+).

Executes a strength-2 pairwise covering array over real checkpoints, verifies hard
fast-path/memory/correctness floors, ratchets against a previous-tag JSON baseline,
and writes a machine-readable release receipt JSON.

Exit codes:
  0 = PASS
  1 = REGRESSION / GATE FAILURE
  2 = ENV / CONFIG / MISSING-CHECKPOINT ERROR (fail closed)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import datetime
import fnmatch
import glob
import hashlib
import io
import json
import math
import os
import platform
import re
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_nsys_budget  # noqa: E402
import gate_contract  # noqa: E402
import memory_growth  # noqa: E402
import profile_mem  # noqa: E402
import soak_test  # noqa: E402

SCHEMA_VERSION = 1

DEFAULT_RATCHET_POLICY: dict[str, float] = {
    "min_prefill_ratio": 0.99,
    "min_decode_ratio": 0.99,
    "min_verify_ratio": 0.99,
    "min_ctx_ratio": 1.0,
    "min_hwm_ratio": 0.99,
    "min_accept_delta": -0.15,
    "min_reuse_pct": 95.0,
    "max_dflash2_ws_mib": 64.0,
    "max_vram_leak_mb": 0.0,
    "max_fd_leak": 2,
    "max_logit_kl": 0.001,
    "max_truetok_drop": 0.0,
}

FORBIDDEN_ALWAYS_WARN_TAGS: frozenset[str] = memory_growth.FORBIDDEN_ALWAYS_WARN_TAGS
M6_MIN_FITTED_CTX_TOKENS: int = 900_000
BATCH_TORTURE_LADDER: tuple[int, ...] = (2, 3, 4, 8, 16)
BATCH_TORTURE_SERVE_IDENTITY_FLAGS: tuple[str, ...] = (
    "--long-prompt",
    "--tools",
    "--long-determinism",
    "--long-ctx-math",
    "--strict-perf",
)
BATCH_MATRIX_CASE_IDS: frozenset[str] = frozenset({
    "C2_batch_matrix_nemochonk",
    "C3_batch_matrix_qwen",
})
_SERVE_IDENTITY_FLAG_TO_CHECK_KEY: dict[str, str] = {
    "--strict-perf": "strict_perf",
    "--long-prompt": "long_prompt",
    "--tools": "tools",
    "--long-determinism": "long_determinism",
    "--long-ctx-math": "long_ctx_math",
}


def batch_matrix_concurrency_levels(
    admissible_slots: int,
    *,
    max_cap: int = 16,
    min_floor: int = 4,
) -> tuple[int, ...]:
    if type(admissible_slots) is not int or admissible_slots < min_floor:
        raise RuntimeError(f"planned admissible_slots={admissible_slots!r} < min_floor={min_floor}")
    cap = min(admissible_slots, max_cap)
    return tuple(c for c in BATCH_TORTURE_LADDER if c <= cap)


_CASE_REQUIRED_KEYS: dict[str, tuple[str, ...]] = {
    "C2_batch_matrix_nemochonk": (
        "concurrency_levels",
        "serve_identity_checks",
        "requested_slots",
        "actual_slots",
        "serve_identity_pass",
        "c2_accept_rate",
        "post_c4_c2_accept_rate",
    ),
    "C3_batch_matrix_qwen": (
        "concurrency_levels",
        "serve_identity_checks",
        "requested_slots",
        "actual_slots",
        "serve_identity_pass",
        "c2_accept_rate",
        "post_c4_c2_accept_rate",
    ),
    "M1_auto_ctx_near_max_admit": (
        "fitted_ctx_tokens",
        "rejected_exact_max_tokens",
        "decode_graph",
        "decode_graph_off_count",
        "perf_warns",
    ),
    "M4_soak_smoke": (
        "soak",
        "vram_leak_mb",
        "fd_leak",
        "decode_graph",
        "perf_warns",
    ),
    "M5_vram_budget_ladder": (
        "ladder_rungs",
        "decode_graph",
        "perf_warns",
    ),
    "M6_1m_grow_shrink_direct_recovery": (
        "near_1m_http_200",
        "fitted_ctx_tokens",
        "baseline_live_slots",
        "post_live_slots",
        "baseline_direct_experts",
        "post_direct_experts",
        "baseline_decode_tok_s",
        "post_decode_tok_s",
        "baseline_vram_mib",
        "post_vram_mib",
        "vram_leak_mb",
        "live_graph_inst_count",
        "decode_graph",
        "perf_warns",
    ),
    "M7_mixed_soak_vision_abort_diskfull": (
        "soak",
        "admin_control_cycles",
        "disk_tmp_files_remaining",
        "vram_leak_mb",
        "fd_leak",
        "orphans",
        "decode_graph",
        "perf_warns",
    ),
    "M8_wddm_wsl2_native_parity": (
        "is_wddm",
        "vmm_ram_parking",
        "host_pin_limit_bytes",
        "host_ram_total_bytes",
        "os_reserve_bytes",
        "dedicated_vram_used_bytes",
        "physical_vram_bytes",
        "tdr_or_304_crashes",
        "decode_graph",
        "perf_warns",
    ),
    "M9_multigpu_isolation": (
        "soak_gpu0",
        "soak_gpu1",
        "cross_gpu_exhausted_count",
        "bit_exact_parity",
        "decode_graph",
        "perf_warns",
    ),
}
_TDR_OR_304_RE = re.compile(
    r"(?i:"
    r"\bcudaErrorOperatingSystem\b"
    r"|\bcudaErrorLaunchTimeout\b"
    r"|\bCUDA_ERROR_OPERATING_SYSTEM\b"
    r"|\bCUDA_ERROR_LAUNCH_TIMEOUT\b"
    r"|\bTDR\b"
    r"|\btimeout\s+detection\s+and\s+recovery\b"
    r"|\b(?:cuda|(?-i:cu[A-Z][A-Za-z0-9_]*)|err(?:or)?|status|code|rc|timeout|crash|failed)\b[^\n]{0,40}\b(?:304|702)\b"
    r"|\b(?:304|702)\b[^\n]{0,40}\b(?:cuda|operating\s+system|launch\s+timeout|tdr)\b"
    r")"
)
_LIVE_GRAPH_INST_VALUE_RE = re.compile(r"\blive_graph_inst\s*=\s*(\d+)\b")
_LIVE_GRAPH_INST_MARKER_RE = re.compile(
    r"(?i:\bcudaGraphInstantiate\w*\b|\bgraph_rebuild\w*\b|\bgraph_recapture\w*\b)"
)


def compute_wddm_pin_cap_bytes(
    host_ram_bytes: int,
    os_reserve_bytes: int = 2 * (1024 ** 3),
) -> int:
    """Compute WDDM/WSL2 host pin cap: 50% of host RAM minus OS reserve (clamped >= 0)."""
    if host_ram_bytes <= 0 or os_reserve_bytes < 0:
        return 0
    return max(0, (host_ram_bytes // 2) - os_reserve_bytes)


def count_tdr_or_304_crashes(log_path: Path | None) -> int:
    """Scan server log for CUDA 304/702/OperatingSystem/LaunchTimeout/TDR crash markers (fail-closed if unreadable)."""
    if log_path is None or not log_path.is_file():
        raise RuntimeError(f"M8 server log missing or unreadable: {log_path}")
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise RuntimeError(f"M8 failed to read server log {log_path}: {exc}") from exc
    return sum(1 for ln in text.splitlines() if _TDR_OR_304_RE.search(ln))


def _extract_stats_graph_inst(stats: dict[str, Any]) -> int | None:
    if not isinstance(stats, dict):
        return None
    for parent_key, field in (
        ("perf_gates", "live_graph_inst_count"),
        ("perf_gates", "graph_instantiations"),
        ("graph", "live_instantiations"),
        ("graph", "live_graph_inst_count"),
    ):
        sub = stats.get(parent_key)
        if isinstance(sub, dict):
            val = sub.get(field)
            if type(val) is int and val >= 0:
                return val
    top = stats.get("live_graph_inst_count")
    return top if type(top) is int and top >= 0 else None


def _measure_live_graph_inst_count(
    post_stats: dict[str, Any],
    base_stats: dict[str, Any],
    log_delta: str,
    nsys_rep: dict[str, Any] | None = None,
) -> int | None:
    """Measure post-baseline live cudaGraphInstantiate count from nsys, /v1/stats, or server log."""
    log_marker_hits = sum(1 for ln in log_delta.splitlines() if _LIVE_GRAPH_INST_MARKER_RE.search(ln))
    log_explicit_vals = [int(m.group(1)) for m in _LIVE_GRAPH_INST_VALUE_RE.finditer(log_delta)]

    note_hits = 0
    gates = post_stats.get("perf_gates") if isinstance(post_stats, dict) else None
    if isinstance(gates, dict):
        for note in gates.get("fallback_notes") or []:
            if not isinstance(note, dict):
                continue
            tag = str(note.get("tag") or "")
            if _LIVE_GRAPH_INST_MARKER_RE.search(tag) or "graph_inst" in tag.lower():
                cnt = note.get("count")
                note_hits += cnt if type(cnt) is int and cnt > 0 else 1

    if isinstance(nsys_rep, dict):
        admit = nsys_rep.get("admit_graph_inst_check")
        if isinstance(admit, dict) and type(admit.get("inst_count")) is int:
            return max(int(admit["inst_count"]), log_marker_hits, note_hits)
        api = nsys_rep.get("api")
        if isinstance(api, dict) and type(api.get("live_graph_inst")) is int:
            return max(int(api["live_graph_inst"]), log_marker_hits, note_hits)

    post_cnt = _extract_stats_graph_inst(post_stats)
    if post_cnt is not None:
        base_cnt = _extract_stats_graph_inst(base_stats)
        delta_cnt = max(0, post_cnt - base_cnt) if base_cnt is not None else post_cnt
        return max(delta_cnt, log_marker_hits, note_hits)

    if log_explicit_vals:
        return max(sum(log_explicit_vals), log_marker_hits, note_hits)

    if log_marker_hits > 0 or note_hits > 0:
        return log_marker_hits + note_hits

    return None


def _count_orphan_processes(root_pid: int | None, known_start: dict[int, int]) -> int:
    """Count surviving child/descendant processes for root_pid via profile_mem /proc scan."""
    if root_pid is None or root_pid <= 0:
        raise RuntimeError(f"M7 invalid root_pid={root_pid!r} for orphan process scan")
    surviving, _ = profile_mem.discover_tree(root_pid, known_start, None)
    return len(surviving)


def _require_m8_field(
    plan_doc: dict[str, Any],
    stats_doc: dict[str, Any],
    key: str,
    expected_type: type,
    nested_stats_path: tuple[str, ...] = (),
) -> Any:
    val = plan_doc.get(key)
    if val is None and isinstance(stats_doc, dict):
        val = stats_doc.get(key)
        if val is None and nested_stats_path:
            cur: Any = stats_doc
            for part in nested_stats_path:
                cur = cur.get(part) if isinstance(cur, dict) else None
            val = cur
    if type(val) is not expected_type:
        raise RuntimeError(
            f"M8 missing or invalid {key!r} in plan --json / /v1/stats (got {val!r}, expected {expected_type.__name__})"
        )
    return val
TIGHT_VRAM_ALLOWED_WARN_TAGS: frozenset[str] = frozenset({"auto_embed_host"})
CASE_ALLOWED_WARN_TAGS: dict[str, frozenset[str]] = {
    "A6_deepseek_golden": frozenset({"decode_graph_off_offload_tier"}),
    "M3_deepseek_paged_mla": frozenset({"decode_graph_off_offload_tier"}),
    "B1_tight_20g_qwen4": TIGHT_VRAM_ALLOWED_WARN_TAGS,
    "B2_tight_12g_qwen4": TIGHT_VRAM_ALLOWED_WARN_TAGS,
    "B3_tight_12g_mistral5": TIGHT_VRAM_ALLOWED_WARN_TAGS,
    "C1_batch3_kvgrow_identity": TIGHT_VRAM_ALLOWED_WARN_TAGS,
    "C2_batch_matrix_nemochonk": frozenset({"auto_embed_host"}),
    "M1_auto_ctx_near_max_admit": frozenset({"auto_embed_host", "ctx_reconciled_post_capture"}),
    "M2_wsl2_sim_ple_verify": frozenset({"auto_embed_host", "ple_mmap_fallback"}),
    "M4_soak_smoke": frozenset({"auto_embed_host", "ctx_reconciled_post_capture"}),
    "M5_vram_budget_ladder": frozenset({"auto_embed_host", "ctx_reconciled_post_capture"}),
    "M6_1m_grow_shrink_direct_recovery": frozenset({"auto_embed_host", "ctx_reconciled_post_capture"}),
    "M7_mixed_soak_vision_abort_diskfull": frozenset(
        {"auto_embed_host", "ctx_reconciled_post_capture", "tier_bg_park_inflight_cap"}
    ),
    "M8_wddm_wsl2_native_parity": frozenset({"auto_embed_host", "ctx_reconciled_post_capture"}),
    "M9_multigpu_isolation": frozenset({"auto_embed_host", "ctx_reconciled_post_capture"}),
}
M5_QUICK_BUDGETS_GB: tuple[float, ...] = (18.0, 22.0, 23.0)
M5_RELEASE_BUDGETS_GB: tuple[float, ...] = (16.0, 18.0, 20.0, 21.0, 22.0, 22.5, 23.0, 23.5, 24.0)
DEFAULT_BASELINE_DIR: Path | None = None
BASELINE_VERSION_RE = re.compile(r"^v(\d+)(?:\.(\d+)(?:\.(\d+))?)?", re.IGNORECASE)

CANONICAL_ARCH_FAMILIES: tuple[str, ...] = gate_contract.parse_runtime_families()


def resolve_baseline_dir(cli_baseline_dir: str | None = None) -> Path | None:
    """Resolve baseline directory from explicit CLI arg or $SEPPIA_BASELINE_DIR (never hardcoded)."""
    raw = cli_baseline_dir or os.environ.get("SEPPIA_BASELINE_DIR")
    if not raw or not str(raw).strip():
        return None
    return Path(os.path.expanduser(os.path.expandvars(str(raw).strip())))


def compute_vram_ladder_budgets(vram_gib: float, *, tier: str = "release") -> tuple[float, ...]:
    """Derive strictly increasing M5 VRAM budget ladder rungs from actual detected GPU VRAM."""
    if vram_gib <= 0.0:
        return M5_QUICK_BUDGETS_GB if tier == "quick" else M5_RELEASE_BUDGETS_GB
    if vram_gib <= 26.0:
        base = M5_QUICK_BUDGETS_GB if tier == "quick" else M5_RELEASE_BUDGETS_GB
        fitted = tuple(b for b in base if b <= vram_gib)
        if len(fitted) >= 2:
            return fitted
        fracs = (0.75, 0.875, 0.95) if tier == "quick" else (0.65, 0.75, 0.85, 0.92, 0.96)
    elif vram_gib <= 48.0:
        fracs = (
            (0.625, 0.8125, 0.9375)
            if tier == "quick"
            else (0.50, 0.625, 0.75, 0.8125, 0.875, 0.9375, 0.96875)
        )
    else:
        fracs = (
            (0.50, 0.75, 0.9375)
            if tier == "quick"
            else (0.25, 0.375, 0.50, 0.625, 0.75, 0.875, 0.9375)
        )
    rungs: list[float] = []
    for frac in fracs:
        val = min(vram_gib, round((vram_gib * frac) * 2.0) / 2.0)
        if val > 0.0 and (not rungs or val > rungs[-1]):
            rungs.append(val)
    return tuple(rungs)

FAMILY_MANIFEST_SLOTS: dict[str, tuple[str, str]] = {
    "inkling2": ("inkling2_q4km", "inkling2_logits_ref"),
    "qwen35": ("qwen36_fp8_or_nvfp4", "qwen35_logits_ref"),
    "qwen4": ("qwen4_iq4xs", "qwen4_logits_ref"),
    "deepseek": ("deepseek_checkpoint", "deepseek_logits_ref"),
    "nemochonk": ("mistral5_mxfp4", "nemochonk_logits_ref"),
    "muse_glimmer": ("muse_glimmer_checkpoint", "muse_glimmer_logits_ref"),
}

CASE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "A1_kv_8bit_reuse",
        "tiers": ("quick", "release"),
        "required_slots": ("qwen4_iq4xs", "qwen4_dflash2"),
        "description": "Qwen4 IQ4_XS + DFlash2 kv=int8 64K 2-turn prefix reuse",
    },
    {
        "id": "A2_kv_fp8_reuse",
        "tiers": ("pr", "release"),
        "required_slots": ("qwen36_fp8_or_nvfp4",),
        "optional_slots": ("qwen36_dflash2",),
        "description": "Qwen3.6 FP8/NVFP4 kv=fp8 64K 2-turn prefix reuse",
    },
    {
        "id": "A3_kv_seal2_1m",
        "tiers": ("quick", "release"),
        "required_slots": ("qwen4_iq4xs", "qwen4_dflash2"),
        "description": "Qwen4 IQ4_XS + DFlash2 kv=seal2 1M kv-grow boot residency + 2-turn reuse",
    },
    {
        "id": "A4_kv_seal4_seal42",
        "tiers": ("release",),
        "required_slots": ("qwen4_iq4xs",),
        "description": "Qwen4 IQ4_XS kv=seal4 & kv=seal42 64K 2-turn reuse",
    },
    {
        "id": "A5_kv_int8_seal4",
        "tiers": ("pr", "release"),
        "required_slots": ("inkling2_q4km",),
        "description": "Inkling2-Mini kv=int8 & kv=seal4 32K 2-turn reuse",
    },
    {
        "id": "A6_deepseek_golden",
        "tiers": ("release",),
        "required_slots": ("deepseek_checkpoint",),
        "optional_slots": ("deepseek_logits_ref",),
        "description": "DeepSeek real-weights golden logits & fast-path verification",
    },
    {
        "id": "A7_muse_glimmer_golden",
        "tiers": ("release",),
        "required_slots": ("muse_glimmer_checkpoint",),
        "optional_slots": ("muse_glimmer_logits_ref",),
        "description": "MuseGlimmer real-weights golden logits & fast-path verification",
    },
    {
        "id": "A8_muse_glimmer_reuse",
        "tiers": ("pr", "release"),
        "required_slots": ("muse_glimmer_checkpoint",),
        "optional_slots": ("muse_glimmer_dflash2",),
        "description": "MuseGlimmer-30B throughput ratchet, 2-turn prefix reuse & plan==live parity",
    },
    {
        "id": "F1_tiny_fixtures_golden",
        "tiers": ("quick", "release"),
        "required_slots": (),
        "optional_slots": ("inkling2_q4km", "inkling2_logits_ref"),
        "description": "Pinned HF + local deterministic tiny 2L GGUF fixtures + live inkling2 validate across all canonical families",
    },
    {
        "id": "B1_tight_20g_qwen4",
        "tiers": ("quick", "release"),
        "required_slots": ("qwen4_iq4xs", "qwen4_dflash2"),
        "description": "Qwen4 IQ4_XS + DFlash2 --vram-budget 20gb slot floor >=200 & draft_ws <=64MiB",
    },
    {
        "id": "B2_tight_12g_qwen4",
        "tiers": ("release",),
        "required_slots": ("qwen4_iq4xs", "qwen4_dflash2"),
        "description": "Qwen4 IQ4_XS + DFlash2 --vram-budget 12gb slot floor >=100 & draft_ws <=64MiB",
    },
    {
        "id": "B3_tight_12g_mistral5",
        "tiers": ("release",),
        "required_slots": ("mistral5_mxfp4", "mistral5_q4kxl"),
        "description": "Mistral 5 95B MXFP4 (24GB hybrid) & UD-Q4_K_XL (12GB auto)",
    },
    {
        "id": "C1_batch3_kvgrow_identity",
        "tiers": ("quick", "release"),
        "required_slots": ("qwen4_iq4xs", "qwen4_dflash2"),
        "description": "seppia serve --max-batch 3 --kv-grow on slots==3 + check_serve_identity C=3",
    },
    {
        "id": "C2_batch_matrix_nemochonk",
        "tiers": ("pr", "release"),
        "required_slots": ("mistral5_mxfp4",),
        "optional_slots": ("mistral5_q4kxl",),
        "serve_identity_flags": BATCH_TORTURE_SERVE_IDENTITY_FLAGS,
        "description": "NemoChonk 95B plan-driven multi-C serve torture + MTP matrix",
    },
    {
        "id": "C3_batch_matrix_qwen",
        "tiers": ("pr", "release"),
        "required_slots": ("qwen4_iq4xs",),
        "optional_slots": ("qwen36_fp8_or_nvfp4", "muse_glimmer_checkpoint", "inkling2_q4km"),
        "serve_identity_flags": BATCH_TORTURE_SERVE_IDENTITY_FLAGS,
        "description": "Qwen4/Qwen3.6/MuseGlimmer/Inkling2 plan-driven multi-C serve torture matrix",
    },
    {
        "id": "D1_quant_lora_ctrlvec",
        "tiers": ("release",),
        "required_slots": ("qwen36_fp8_or_nvfp4", "qwen4_iq4xs"),
        "description": "Quantized dense --lora zero-delta/active + --control-vector zero-delta/active",
    },
    {
        "id": "E1_mem_leak_and_quality",
        "tiers": ("quick", "release"),
        "required_slots": ("qwen4_iq4xs", "qwen4_dflash2"),
        "optional_slots": ("qwen36_fp8_or_nvfp4", "mistral5_mxfp4", "muse_glimmer_checkpoint", "inkling2_q4km"),
        "description": "profile_mem 0 MiB VRAM leak + validate --compare-logits + all-5 plan==live parity (+ optional truetok/nsys)",
    },
    {
        "id": "Z1_zero_flag_defaults",
        "tiers": ("quick", "release"),
        "required_slots": ("qwen4_iq4xs",),
        "optional_slots": (
            "qwen4_dflash2",
            "qwen36_fp8_or_nvfp4",
            "mistral5_mxfp4",
            "muse_glimmer_checkpoint",
            "inkling2_q4km",
        ),
        "description": "Zero tuning flags: seppia plan --json == /v1/stats parity across all shipped models + decode/spec/l2_hints ON + 0 fallbacks",
    },
    {
        "id": "L1_long_ctx_kv_grow",
        "tiers": ("release",),
        "required_slots": ("qwen4_iq4xs",),
        "optional_slots": ("qwen4_dflash2",),
        "description": "512K-700K kv-grow elastic shrink bound, spill hit floor, and full MoE regrow recovery",
    },
    {
        "id": "V1_vision_serve_matrix",
        "tiers": ("release",),
        "required_slots": ("qwen4_iq4xs",),
        "optional_slots": (
            "qwen4_mmproj",
            "qwen36_fp8_or_nvfp4",
            "mistral5_mxfp4",
            "muse_glimmer_checkpoint",
            "inkling2_q4km",
        ),
        "description": "Multimodal /v1/chat/completions vision serve matrix across shipped models: 2-turn multi-image KV reuse + repeat determinism",
    },
    {
        "id": "M1_auto_ctx_near_max_admit",
        "tiers": ("quick", "release"),
        "required_slots": ("qwen4_iq4xs", "qwen4_dflash2"),
        "description": "Tight-VRAM Qwen4 --ctx auto near-max_ctx admission proof (95% & exact max_tokens-1 HTTP 200, max_tokens HTTP 400)",
    },
    {
        "id": "M2_wsl2_sim_ple_verify",
        "tiers": ("release",),
        "required_slots": ("qwen4_iq4xs", "qwen4_dflash2"),
        "description": "Qwen4 kv=seal3 + DFlash2 + --embed-host + --vision dynamic under SEPPIA_SIMULATE_WSL2=1 & 50% host pin cap",
    },
    {
        "id": "M3_deepseek_paged_mla",
        "tiers": ("release",),
        "required_slots": ("deepseek_checkpoint",),
        "description": "DeepSeek paged MLA C=4 batch identity, prefix reuse, L2/L3 park+restore & --kv-resident auto parity",
    },
    {
        "id": "M4_soak_smoke",
        "tiers": ("release",),
        "required_slots": ("qwen4_iq4xs", "qwen4_dflash2"),
        "description": "Cycle-compressed continuous workload soak (25 cycles: Solo+C=4 identity, near-max_ctx VMM grow/shrink, SSE cancel storms)",
    },
    {
        "id": "M5_vram_budget_ladder",
        "tiers": ("quick", "release"),
        "required_slots": ("qwen4_iq4xs", "qwen4_dflash2"),
        "description": "VRAM budget ladder: nvml_process_vram_bytes(B)<=B, strict monotonicity (ctx, live_moe_slots, decode>=0.95x, batch), 0 floor-collapse, 0 tier_host_disabled",
    },
    {
        "id": "M6_1m_grow_shrink_direct_recovery",
        "tiers": ("release",),
        "required_slots": ("qwen4_iq4xs", "qwen4_dflash2"),
        "description": "Near-1M auto_max_ctx -> 16K -> short prompt: exact live_slots & direct_experts recovery, post_decode>=0.99x, 0 MiB leak, 0 live cudaGraphInstantiate",
    },
    {
        "id": "M7_mixed_soak_vision_abort_diskfull",
        "tiers": ("release",),
        "required_slots": ("qwen4_iq4xs", "qwen4_dflash2"),
        "description": "Mixed C=4 soak with vision fixture, tight disk LRU/ENOSPC (0 .kv.tmp.*, 0 zombies), and real /admin/cache/{flush,park} + /admin/models/{sleep,wake}",
    },
    {
        "id": "M8_wddm_wsl2_native_parity",
        "tiers": ("release",),
        "required_slots": ("qwen4_iq4xs", "qwen4_dflash2"),
        "description": "Win11/WSL2 + Linux sim parity: is_wddm==true, vmm_ram_parking==false, host_pin_limit<=50%-OS_reserve, dedicated_vram<=physical_vram, 0 TDR/304 crashes",
    },
    {
        "id": "M9_multigpu_isolation",
        "tiers": ("release",),
        "required_slots": ("qwen4_iq4xs", "qwen4_dflash2"),
        "min_gpus": 2,
        "description": "Multi-GPU isolation (gpu_count>=2): concurrent --device 0 + --device 1 --vram-budget 20gb soak (10 cycles), 0 cross-GPU Exhausted, bit-exact parity",
    },
)

ZERO_FLAG_FORBIDDEN_ARGS: frozenset[str] = frozenset(
    {
        "--quant",
        "--ctx",
        "--prefill-chunk",
        "--vram-budget",
        "--vram-reserve",
        "--vram-reserve-mib",
        "--moe-host-budget",
        "--moe-host-mb",
        "--kv-host-budget",
        "--kv-grow",
        "--spill-mode",
        "--max-batch",
        "--embed-host",
        "--vision",
        "--lm-head-q6",
        "--draft-tokens",
        "--draft-profile",
        "--profile",
    }
)

PERF_KV_RE = re.compile(r"([A-Za-z0-9_]+)=(OFF\([^()=]*\)(?=\s|$)|\S+)")
MOE_CACHE_RE = re.compile(r"moe-cache\s+(\d+)/(\d+)\s+slots")
DFLASH2_WS_RE = re.compile(
    r"draft_ws=([0-9.]+)\s*MiB(?:,\s*commit_ws=([0-9.]+)\s*MiB)?(?:,\s*scratch=([0-9.]+)\s*MiB)?(?:,\s*heap=([0-9.]+)\s*MiB)?"
)
QUALITY_TRACKS = ("agentic_swe", "humanevalplus", "bfcl_v3", "ruler", "reasoning", "everyday")
TRUETOK_FAST_SUITES = "multithread,ruler,humanevalplus,bfcl"
TRUETOK_FAST_TRACKS = ("humanevalplus", "bfcl_v3", "ruler")
TRUETOK_SOLO_TRACKS = ("humanevalplus", "bfcl_v3", "reasoning", "everyday")
TRUETOK_QUALITY_5_TRACKS = ("agentic_swe", "humanevalplus", "bfcl_v3", "reasoning", "everyday")
_GGUF_QUANTS: frozenset[str] = frozenset({"IQ4_XS", "Q4_K_XL", "Q4_K_M", "Q4_K", "Q8_0", "GGUF"})
_QUANT_TOKENS: tuple[tuple[str, str], ...] = (
    ("nvfp4", "NVFP4"), ("mxfp4", "MXFP4"), ("mxfp8", "MXFP8"), ("fp8", "FP8"), ("iq4_xs", "IQ4_XS"),
    ("q4_k_xl", "Q4_K_XL"), ("q4_k_m", "Q4_K_M"), ("q4_k", "Q4_K"), ("q8_0", "Q8_0"), ("exl3", "EXL3"),
)
TRUETOK_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen4": {
        "slots": (
            {"slot": "qwen4_nvfp4", "quant": "NVFP4", "min_vram": 28.0, "blackwell": True},
            {"slot": "qwen4_iq4xs", "quant": "IQ4_XS"},
            {"slot": "qwen4_nvfp4", "quant": "NVFP4"},
        ),
        "drafter_slot": "qwen4_dflash2",
    },
    "qwen36": {
        "slots": ({"slot": "qwen36_fp8_or_nvfp4", "quant": "FP8"},),
        "drafter_slot": "qwen36_dflash2",
        "drafter_glob": "qwen3.6*dflash*",
    },
    "nemochonk": {
        "slots": (
            {"slot": "mistral5_mxfp4", "quant": "MXFP4", "min_vram": 28.0},
            {"slot": "mistral5_q4kxl", "quant": "Q4_K_XL"},
            {"slot": "mistral5_mxfp4", "quant": "MXFP4"},
        ),
    },
    "muse_glimmer": {
        "slots": ({"slot": "muse_glimmer_checkpoint", "quant": "NVFP4"},),
        "drafter_slot": "muse_glimmer_dflash2",
    },
    "inkling2": {
        "slots": ({"slot": "inkling2_q4km", "quant": "Q4_K_M"},),
        "drafter_slot": "inkling2_dflash2",
    },
}
WARN_TAG_RE = re.compile(r"^([A-Za-z0-9_]+)\(")
LAYER_IDX_RE = re.compile(r"\.layers\.(\d+)\.")
VISION_PREFIX_SEGMENTS: frozenset[str] = frozenset(
    {"visual", "vision_tower", "vision_model", "mm_projector", "multi_modal_projector"}
)
DRAFTER_PREFIX_SEGMENTS: frozenset[str] = frozenset({"mtp", "dspark", "draft", "drafter", "eagle"})
NON_LANGUAGE_PREFIX_SEGMENTS: frozenset[str] = VISION_PREFIX_SEGMENTS | DRAFTER_PREFIX_SEGMENTS
REMOTE_FS_TYPES: frozenset[str] = frozenset(
    {"nfs", "nfs4", "cifs", "smb", "smb3", "smbfs", "ceph", "lustre", "glusterfs", "9p", "virtiofs", "fuse"}
)
RAM_FIT_HEADROOM = 0.85
BACKING_TIER_RANK: dict[str, int] = {"ram": 0, "unknown": 1, "nvme_mmap": 2, "nfs_mmap": 3}
SPLIT_GGUF_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
LEDGER_HEADER = (
    "| Date (UTC) | Tag | SHA | GPU | Backing | Case / Model | Quant | "
    "Prefill (tok/s) | Decode (tok/s) | TrueTok | Status |\n"
    "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- |\n"
)


def _strip_suffix_float(raw: str, suffix: str) -> float | None:
    s = raw[:-len(suffix)] if suffix and raw.endswith(suffix) else raw
    try:
        return float(s)
    except ValueError:
        return None


def parse_perf_lines(stderr_text: str) -> dict[str, Any]:
    """Parse canonical [seppia:perf] and [seppia:perf:warn] lines from stderr."""
    records: list[dict[str, Any]] = []
    warns: list[str] = []
    for raw_line in stderr_text.splitlines():
        line = raw_line.strip()
        if "[seppia:perf:warn]" in line:
            _, _, body = line.partition("[seppia:perf:warn]")
            warns.append(body.strip())
            continue
        if "[seppia:perf]" not in line:
            continue
        _, _, body = line.partition("[seppia:perf]")
        fields: dict[str, str] = {}
        for k, v in PERF_KV_RE.findall(body):
            fields[k] = v
        reused = int(fields["reused"]) if fields.get("reused", "").isdigit() else 0
        prefilled = int(fields["prefilled"]) if fields.get("prefilled", "").isdigit() else 0
        generated = int(fields["generated"]) if fields.get("generated", "").isdigit() else 0
        prompt_total = reused + prefilled
        reused_pct = round(100.0 * reused / prompt_total, 2) if prompt_total > 0 else 0.0
        prefill_s = _strip_suffix_float(fields.get("prefill", ""), "s") or 0.0
        decode_s = _strip_suffix_float(fields.get("decode", ""), "s") or 0.0
        ttft_s = _strip_suffix_float(fields.get("ttft", ""), "s") or 0.0
        total_s = _strip_suffix_float(fields.get("total", ""), "s") or 0.0
        accept = _strip_suffix_float(fields.get("accept", ""), "/rnd")
        prefill_tok_s = round(prefilled / prefill_s, 2) if prefill_s > 0.0 and prefilled > 0 else 0.0
        decode_tok_s = (
            round((generated - 1) / decode_s, 2)
            if decode_s > 0.0 and generated > 1
            else 0.0
        )
        rec: dict[str, Any] = {
            "decode_graph": fields.get("decode_graph", "N/A"),
            "spec_graph": fields.get("spec_graph", "N/A"),
            "mega_graph": fields.get("mega_graph", "N/A"),
            "wide_suffix": fields.get("wide_suffix", "N/A"),
            "batch_tree": fields.get("batch_tree", "N/A"),
            "l2_hints": fields.get("l2_hints", "N/A"),
            "l2_persist": fields.get("l2_persist", "N/A"),
            "kv_format": fields.get("kv_format", ""),
            "reuse_mode": fields.get("reuse", "none"),
            "reused": reused,
            "prefilled": prefilled,
            "generated": generated,
            "reused_pct": reused_pct,
            "accept_rate": accept if accept is not None else 0.0,
            "prefill_s": prefill_s,
            "decode_s": decode_s,
            "ttft_ms": round(ttft_s * 1000.0, 2),
            "total_s": total_s,
            "prefill_tok_s": prefill_tok_s,
            "decode_tok_s": decode_tok_s,
            "spill_mode": fields.get("spill_mode"),
            "spill_hit_pct": _strip_suffix_float(fields.get("spill_hit", ""), "%"),
            "cpu_misses": int(fields["cpu_misses"]) if fields.get("cpu_misses", "").isdigit() else None,
            "promotions": int(fields["promotions"]) if fields.get("promotions", "").isdigit() else None,
            "crossover_tokens": int(fields["m_cross"]) if fields.get("m_cross", "").isdigit() else None,
        }
        if "vram" in fields and "/" in fields["vram"]:
            used_s, tot_s = fields["vram"].split("/", 1)
            rec["vram_used_gib"] = _strip_suffix_float(used_s, "GiB")
            rec["vram_total_gib"] = _strip_suffix_float(tot_s, "GiB")
        records.append(rec)
    return {"records": records, "perf_warns": warns}


POOL_FIELDS = ("pool_slots", "checkpoint_slots", "verify_rows", "neural_slots", "suffix_slots")
POOL_PATTERN = re.compile(
    r"engine: batch pool slots=(\d+) ckpt=(\d+) verify_rows=(\d+) "
    r"neural=(\d+) suffix=(\d+)(?=\s|$)"
)


def parse_engine_telemetry(stderr_text: str) -> dict[str, Any]:
    """Extract MoE cache resident slots and dflash2 workspace sizes from engine logs."""
    out: dict[str, Any] = {}
    pools = POOL_PATTERN.findall(stderr_text)
    if len(pools) == 1:
        out.update(zip(POOL_FIELDS, map(int, pools[0])))
    moe_matches = MOE_CACHE_RE.findall(stderr_text)
    if moe_matches:
        res_s, tot_s = moe_matches[-1]
        out["moe_resident_slots"] = int(res_s)
        out["moe_total_experts"] = int(tot_s)
    backing = re.search(r"\bbacking=(file_mmap|pinned_ram)\b", stderr_text)
    if backing:
        out["expert_backing"] = backing.group(1)
    ws_matches = DFLASH2_WS_RE.findall(stderr_text)
    if ws_matches:
        d_ws, c_ws, sc_ws, hp_ws = ws_matches[-1]
        out["dflash2_draft_ws_mib"] = float(d_ws)
        if c_ws:
            out["dflash2_commit_ws_mib"] = float(c_ws)
        if sc_ws:
            out["dflash2_scratch_mib"] = float(sc_ws)
        if hp_ws:
            out["dflash2_heap_mib"] = float(hp_ws)
    return out


def parse_server_stats(stats: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize key health and capacity metrics from /v1/stats JSON."""
    if not isinstance(stats, dict):
        return {"available": False, "perf_warns": ["server /v1/stats unavailable"]}
    batch = stats.get("batch") if isinstance(stats.get("batch"), dict) else {}
    drafter = stats.get("drafter") if isinstance(stats.get("drafter"), dict) else {}
    gates = stats.get("perf_gates") if isinstance(stats.get("perf_gates"), dict) else {}
    spill = stats.get("spill") if isinstance(stats.get("spill"), dict) else {}
    moe_cache = stats.get("moe_cache") if isinstance(stats.get("moe_cache"), dict) else {}
    kv = stats.get("kv") if isinstance(stats.get("kv"), dict) else {}
    head = stats.get("head") if isinstance(stats.get("head"), dict) else {}
    parking = stats.get("parking") if isinstance(stats.get("parking"), dict) else {}
    parking_host = parking.get("host") if isinstance(parking.get("host"), dict) else {}
    kv_tier = stats.get("kv_tier") if isinstance(stats.get("kv_tier"), dict) else {}
    kv_tier_host = kv_tier.get("host") if isinstance(kv_tier.get("host"), dict) else {}

    pruned_active: bool | None = None
    for candidate in (
        gates.get("pruned_unembed_active"),
        head.get("pruned_unembed_active"),
        stats.get("pruned_unembed_active"),
    ):
        if isinstance(candidate, bool):
            pruned_active = candidate
            break

    host_kv_budget: int | None = None
    for cand_b in (parking_host.get("budget_bytes"), kv_tier_host.get("capacity_bytes")):
        if isinstance(cand_b, int) and not isinstance(cand_b, bool):
            host_kv_budget = cand_b
            break

    warns: list[str] = []
    for n in gates.get("fallback_notes") or []:
        if isinstance(n, dict):
            warns.append(f"{n.get('tag', 'unknown')}(x{n.get('count', 1)})")
    ws_bytes = int(drafter.get("workspace_bytes") or 0)
    out: dict[str, Any] = {
        "available": True,
        "actual_slots": int(batch.get("max") or 0),
        "drafter_kind": str(drafter.get("kind") or "none"),
        "drafter_format": str(drafter.get("format") or ""),
        "drafter_max_verify_nodes": (
            int(drafter["max_verify_nodes"])
            if isinstance(drafter.get("max_verify_nodes"), int)
            else None
        ),
        "drafter_workspace_mib": round(ws_bytes / (1024.0 * 1024.0), 2),
        "decode_graph": str(gates.get("decode_graph") or "N/A"),
        "spec_graph": str(gates.get("spec_graph") or "N/A"),
        "l2_hints": str(gates.get("l2_hints") or "N/A"),
        "pruned_unembed_active": pruned_active,
        "host_kv_budget_bytes": host_kv_budget,
        "kv_format": str(kv.get("format") or ""),
        "kv_mapped_pages": int(kv.get("mapped_pages") or 0),
        "kv_reserved_pages": int(kv.get("reserved_pages") or 0),
        "spill_active": bool(spill.get("active", False)),
        "spill_mode": str(spill.get("mode") or ""),
        "spill_hit_pct": _finite_num(spill.get("hit_pct")),
        "spill_elastic_layers": (
            int(spill["elastic_layers"]) if isinstance(spill.get("elastic_layers"), int) else None
        ),
        "min_layer_live_slots": (
            int(spill["min_layer_live_slots"])
            if isinstance(spill.get("min_layer_live_slots"), int)
            else (
                int(moe_cache["live_slots"])
                if isinstance(moe_cache.get("live_slots"), int)
                else None
            )
        ),
        "max_layer_slots": (
            int(spill["max_layer_slots"])
            if isinstance(spill.get("max_layer_slots"), int)
            else (
                int(moe_cache["max_slots"])
                if isinstance(moe_cache.get("max_slots"), int)
                else None
            )
        ),
        "perf_warns": warns,
    }
    return out


REQUIRED_VALIDATE_JSON_KEYS: tuple[str, ...] = (
    "pass",
    "max_kl",
    "mean_kl",
    "top1_rate",
    "non_finite_stages",
    "prompt_ids_match",
    "reference_oracle",
    "stages",
)


def parse_validate_json_doc(doc: Any) -> dict[str, Any]:
    """Fail-closed parser for `seppia validate --compare-logits ... --json <OUT>`."""
    if not isinstance(doc, dict):
        raise RuntimeError("validate JSON output must be a JSON object")
    missing = [k for k in REQUIRED_VALIDATE_JSON_KEYS if k not in doc]
    if missing:
        raise RuntimeError(f"validate JSON missing required key(s): {', '.join(missing)}")
    passed = doc["pass"]
    if not isinstance(passed, bool):
        raise RuntimeError(f"validate JSON 'pass' must be boolean, got {passed!r}")
    max_kl = _finite_num(doc["max_kl"])
    mean_kl = _finite_num(doc["mean_kl"])
    top1_rate = _finite_num(doc["top1_rate"])
    non_finite = doc["non_finite_stages"]
    prompt_match = doc["prompt_ids_match"]
    stages = doc["stages"]
    if not isinstance(non_finite, int) or isinstance(non_finite, bool) or non_finite < 0:
        raise RuntimeError(f"validate JSON 'non_finite_stages' invalid: {non_finite!r}")
    if not isinstance(prompt_match, bool):
        raise RuntimeError(f"validate JSON 'prompt_ids_match' must be boolean: {prompt_match!r}")
    if not isinstance(stages, int) or isinstance(stages, bool) or stages <= 0:
        raise RuntimeError(f"validate JSON 'stages' must be > 0, got {stages!r}")
    if max_kl is None:
        raise RuntimeError("validate JSON 'max_kl' is null or non-finite")
    if mean_kl is None:
        raise RuntimeError("validate JSON 'mean_kl' is null or non-finite")
    if top1_rate is None:
        raise RuntimeError("validate JSON 'top1_rate' is null or non-finite")
    if non_finite > 0:
        raise RuntimeError(f"validate JSON reported non_finite_stages={non_finite}")
    if not prompt_match:
        raise RuntimeError("validate JSON reported prompt_ids_match=false")
    if not passed:
        raise RuntimeError(
            f"validate JSON reported pass=false (max_kl={max_kl:.6g}, top1_rate={top1_rate:.4f})"
        )
    return {
        "pass": passed,
        "max_kl": max_kl,
        "mean_kl": mean_kl,
        "top1_rate": top1_rate,
        "non_finite_stages": non_finite,
        "prompt_ids_match": prompt_match,
        "reference_oracle": str(doc["reference_oracle"]),
        "stages": stages,
    }


def golden_validate_extra_args(golden_path: Path) -> list[str]:
    """Return default validate CLI flags matching the golden file's reference oracle."""
    if not golden_path.is_file():
        raise RuntimeError(f"golden logits file not found: {golden_path}")
    try:
        doc = json.loads(golden_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"invalid golden logits JSON {golden_path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise RuntimeError(
            f"invalid golden logits JSON {golden_path}: expected object, got {type(doc).__name__}"
        )
    if doc.get("reference_oracle") in ("seppia_bf16_eager", "pytorch_fp32"):
        return ["--quant", "dense=bf16,kv=bf16", "--drafter", "none"]
    return []


def run_validate_logits_json(
    seppia_bin: Path,
    model_path: Path,
    golden_path: Path,
    *,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Run `seppia validate --compare-logits <golden> --json <tmp>` and fail closed on any error."""
    if not golden_path.is_file():
        raise RuntimeError(f"golden logits file not found: {golden_path}")
    resolved_extra = (
        golden_validate_extra_args(golden_path) if extra_args is None else list(extra_args)
    )
    with tempfile.TemporaryDirectory(prefix="seppia_val_json_") as td:
        out_json = Path(td) / "val.json"
        cmd = [
            str(seppia_bin),
            "validate",
            str(model_path),
            "--compare-logits",
            str(golden_path),
            "--json",
            str(out_json),
            *resolved_extra,
        ]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if not out_json.is_file():
            raise RuntimeError(
                f"seppia validate did not emit --json output (rc={proc.returncode}): {proc.stderr[-400:]}"
            )
        try:
            raw_doc = json.loads(out_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"invalid validate --json output: {exc}") from exc
        parsed = parse_validate_json_doc(raw_doc)
        parsed["perf_warns"] = parse_perf_lines(proc.stderr)["perf_warns"]
        if proc.returncode != 0:
            raise RuntimeError(
                f"seppia validate exited {proc.returncode} despite JSON output: {proc.stderr[-400:]}"
            )
        return parsed


def _is_tiny_fixture_name(name: str) -> bool:
    return name.strip().lower().startswith("tiny_")


def _is_tiny_golden_doc(golden_path: Path, doc: dict[str, Any] | None) -> bool:
    if _is_tiny_fixture_name(golden_path.name):
        return True
    if isinstance(doc, dict):
        ckpt_id = str(doc.get("checkpoint_id") or "")
        if _is_tiny_fixture_name(ckpt_id):
            return True
    return False


def _read_gguf_header_geometry(gguf_path: Path) -> tuple[int | None, int | None, int | None]:
    """Read (vocab_size, block_count, embedding_length) from a GGUF header without loading tensors."""
    scalar_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    try:
        with gguf_path.open("rb") as f:
            hdr = f.read(24)
            if len(hdr) < 24 or hdr[:4] != b"GGUF":
                return (None, None, None)
            _ver, _n_tensors, n_kv = struct.unpack("<IQQ", hdr[4:24])
            if n_kv > 8192:
                return (None, None, None)
            vocab_size: int | None = None
            block_count: int | None = None
            embedding_length: int | None = None

            def _read_str() -> str:
                raw_n = f.read(8)
                if len(raw_n) < 8:
                    raise EOFError
                n = struct.unpack("<Q", raw_n)[0]
                if n > 16 * 1024 * 1024:
                    raise ValueError("gguf string too large")
                data = f.read(n)
                if len(data) < n:
                    raise EOFError
                return data.decode("utf-8", errors="replace")

            def _skip_val(vtype: int) -> Any:
                if vtype == 8:
                    return _read_str()
                if vtype == 9:
                    arr_hdr = f.read(12)
                    if len(arr_hdr) < 12:
                        raise EOFError
                    et, n = struct.unpack("<IQ", arr_hdr)
                    if et in scalar_sizes:
                        f.seek(scalar_sizes[et] * n, os.SEEK_CUR)
                    elif et == 8:
                        for _ in range(n):
                            ln_raw = f.read(8)
                            if len(ln_raw) < 8:
                                raise EOFError
                            ln = struct.unpack("<Q", ln_raw)[0]
                            f.seek(ln, os.SEEK_CUR)
                    else:
                        raise ValueError("nested gguf array")
                    return ("array", n)
                if vtype in scalar_sizes:
                    sz = scalar_sizes[vtype]
                    raw = f.read(sz)
                    if len(raw) < sz:
                        raise EOFError
                    if vtype == 4:
                        return struct.unpack("<I", raw)[0]
                    if vtype == 5:
                        return struct.unpack("<i", raw)[0]
                    if vtype == 10:
                        return struct.unpack("<Q", raw)[0]
                    if vtype == 11:
                        return struct.unpack("<q", raw)[0]
                    return None
                raise ValueError(f"unknown gguf type {vtype}")

            for _ in range(n_kv):
                key = _read_str()
                vt_raw = f.read(4)
                if len(vt_raw) < 4:
                    break
                vt = struct.unpack("<I", vt_raw)[0]
                val = _skip_val(vt)
                if key == "tokenizer.ggml.tokens" and isinstance(val, tuple) and val[0] == "array":
                    vocab_size = int(val[1])
                elif key.endswith(".block_count") and isinstance(val, int) and val > 0:
                    block_count = int(val)
                elif key.endswith(".embedding_length") and isinstance(val, int) and val > 0:
                    embedding_length = int(val)
                if vocab_size is not None and block_count is not None and embedding_length is not None:
                    break
            return (vocab_size, block_count, embedding_length)
    except (OSError, EOFError, ValueError, struct.error):
        return (None, None, None)


def _read_gguf_header_dims(gguf_path: Path) -> tuple[int | None, int | None]:
    """Read (vocab_size, block_count) from a GGUF header without loading tensor payloads."""
    vocab_size, block_count, _emb = _read_gguf_header_geometry(gguf_path)
    return (vocab_size, block_count)


def detect_model_geometry(
    model_path: Path,
    *,
    seppia_bin: Path | None = None,
) -> tuple[int, int]:
    """Derive (hidden_size, num_layers) from checkpoint config/GGUF header or seppia plan --json."""
    hidden: int | None = None
    layers: int | None = None

    if model_path.is_dir():
        for cfg_name in ("config.json", "params.json"):
            cfg_p = model_path / cfg_name
            if not cfg_p.is_file():
                continue
            with contextlib.suppress(OSError, json.JSONDecodeError):
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                if not isinstance(cfg, dict):
                    continue
                tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
                for src in (tc, cfg):
                    if hidden is None:
                        for hk in ("hidden_size", "dim", "d_model", "n_embd"):
                            val = src.get(hk)
                            if type(val) is int and val > 0:
                                hidden = val
                                break
                    if layers is None:
                        for lk in ("num_hidden_layers", "n_layers", "num_layers"):
                            val = src.get(lk)
                            if type(val) is int and val > 0:
                                layers = val
                                break
    elif model_path.is_file() and model_path.name.lower().endswith(".gguf"):
        _vs, nl, emb = _read_gguf_header_geometry(model_path)
        layers = nl
        hidden = emb

    if (hidden is None or layers is None) and seppia_bin is not None:
        with contextlib.suppress(RuntimeError):
            plan_doc = run_seppia_plan_json(seppia_bin, model_path)
            if layers is None:
                tl = plan_doc.get("total_layers")
                if type(tl) is int and tl > 0:
                    layers = tl
                else:
                    shape = (plan_doc.get("layout_v1") or {}).get("shape")
                    if isinstance(shape, dict) and isinstance(shape.get("layer_ids"), list) and shape["layer_ids"]:
                        layers = len(shape["layer_ids"])
            if hidden is None:
                for hk in ("hidden_size", "embedding_length"):
                    hv = plan_doc.get(hk)
                    if type(hv) is int and hv > 0:
                        hidden = hv
                        break

    if hidden is None or layers is None or hidden <= 0 or layers <= 0:
        raise RuntimeError(
            f"unable to derive (hidden_size, num_layers) for {model_path} "
            f"(got hidden={hidden!r}, layers={layers!r})"
        )
    return hidden, layers


def _read_checkpoint_dims(model_path: Path | None) -> dict[str, Any]:
    """Extract lightweight checkpoint metadata (tiny flag, stem, vocab_size, num_layers)."""
    if model_path is None:
        return {"is_tiny": False, "stem": "", "vocab_size": None, "num_layers": None}
    name_l = model_path.name.lower()
    stem_l = model_path.stem.lower()
    out: dict[str, Any] = {
        "is_tiny": _is_tiny_fixture_name(name_l),
        "stem": stem_l,
        "vocab_size": None,
        "num_layers": None,
    }
    if model_path.is_dir():
        for cfg_name in ("config.json", "params.json"):
            cfg_p = model_path / cfg_name
            if not cfg_p.is_file():
                continue
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(cfg, dict):
                continue
            tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
            for src in (cfg, tc):
                if out["vocab_size"] is None:
                    vs = src.get("vocab_size")
                    if isinstance(vs, int) and not isinstance(vs, bool) and vs > 0:
                        out["vocab_size"] = vs
                if out["num_layers"] is None:
                    for lk in ("num_hidden_layers", "n_layers", "num_layers"):
                        nl = src.get(lk)
                        if isinstance(nl, int) and not isinstance(nl, bool) and nl > 0:
                            out["num_layers"] = nl
                            break
    elif model_path.is_file() and name_l.endswith(".gguf"):
        vs, nl = _read_gguf_header_dims(model_path)
        out["vocab_size"] = vs
        out["num_layers"] = nl
    return out


def _golden_max_token_id(doc: dict[str, Any]) -> int | None:
    max_tid = -1
    cases = doc.get("cases")
    if not isinstance(cases, list):
        return None
    for c in cases:
        if not isinstance(c, dict):
            continue
        for tid in c.get("prompt_ids") or []:
            if isinstance(tid, int) and not isinstance(tid, bool):
                max_tid = max(max_tid, tid)
        pf = c.get("prefill")
        if isinstance(pf, dict):
            for tid in pf.get("top_ids") or []:
                if isinstance(tid, int) and not isinstance(tid, bool):
                    max_tid = max(max_tid, tid)
        for st in c.get("decode") or []:
            if isinstance(st, dict):
                inp = st.get("input_token")
                if isinstance(inp, int) and not isinstance(inp, bool):
                    max_tid = max(max_tid, inp)
                for tid in st.get("top_ids") or []:
                    if isinstance(tid, int) and not isinstance(tid, bool):
                        max_tid = max(max_tid, tid)
    return max_tid if max_tid >= 0 else None


def _check_golden_compatibility(
    golden_path: Path,
    family: str,
    model_path: Path | None,
    *,
    strict: bool,
) -> bool:
    """Verify a golden JSON is compatible with `family` and `model_path` (never tiny for real weights)."""
    try:
        doc = json.loads(golden_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        if strict:
            raise RuntimeError(f"invalid golden logits JSON {golden_path}: {exc}") from exc
        return False
    if not isinstance(doc, dict):
        if strict:
            raise RuntimeError(f"golden logits JSON {golden_path} must be a JSON object")
        return False

    ckpt = _read_checkpoint_dims(model_path)
    if not ckpt["is_tiny"] and _is_tiny_golden_doc(golden_path, doc):
        if strict:
            raise RuntimeError(
                f"refusing tiny fixture golden {golden_path.name} "
                f"(checkpoint_id={doc.get('checkpoint_id')!r}) for real-weight checkpoint {model_path}"
            )
        return False

    doc_fam = doc.get("family")
    if isinstance(doc_fam, str) and doc_fam and doc_fam != family:
        if strict:
            raise RuntimeError(
                f"golden logits {golden_path} family={doc_fam!r} does not match expected family={family!r}"
            )
        return False

    ckpt_vocab = ckpt["vocab_size"]
    if ckpt_vocab is not None:
        doc_vocab = doc.get("vocab_size")
        if isinstance(doc_vocab, int) and not isinstance(doc_vocab, bool) and doc_vocab != ckpt_vocab:
            if strict:
                raise RuntimeError(
                    f"golden logits {golden_path} vocab_size={doc_vocab} != checkpoint vocab_size={ckpt_vocab}"
                )
            return False
        max_tid = _golden_max_token_id(doc)
        if max_tid is not None and max_tid >= ckpt_vocab:
            if strict:
                raise RuntimeError(
                    f"golden logits {golden_path} token_id={max_tid} >= checkpoint vocab_size={ckpt_vocab}"
                )
            return False

    ckpt_layers = ckpt["num_layers"]
    if ckpt_layers is not None:
        for lk in ("num_hidden_layers", "block_count", "num_layers"):
            doc_layers = doc.get(lk)
            if isinstance(doc_layers, int) and not isinstance(doc_layers, bool) and doc_layers != ckpt_layers:
                if strict:
                    raise RuntimeError(
                        f"golden logits {golden_path} {lk}={doc_layers} != checkpoint layers={ckpt_layers}"
                    )
                return False

    return True


def resolve_family_golden_path(
    family: str,
    manifest: dict[str, Path],
    model_path: Path | None = None,
) -> Path | None:
    """Resolve explicit manifest logits_ref or compatible non-tiny golden under tests/golden/logits/<family>/."""
    if family in FAMILY_MANIFEST_SLOTS:
        ref_slot = FAMILY_MANIFEST_SLOTS[family][1]
        explicit = manifest.get(ref_slot)
        if explicit is not None:
            if not explicit.is_file():
                raise RuntimeError(f"explicit manifest {ref_slot} not found: {explicit}")
            _check_golden_compatibility(explicit, family, model_path, strict=True)
            return explicit
    fam_dir = ROOT / "tests" / "golden" / "logits" / family
    if fam_dir.is_dir():
        cands = [
            p
            for p in sorted(fam_dir.glob("*.json"))
            if p.name != "prompts.json"
            and not _is_tiny_fixture_name(p.name)
            and _check_golden_compatibility(p, family, model_path, strict=False)
        ]
        if cands:
            if model_path is not None:
                stem_l = model_path.stem.lower()
                for p in cands:
                    if stem_l and (stem_l in p.stem.lower() or p.stem.lower() in stem_l):
                        return p
            return cands[0]
    return None


def run_self_validate_checkpoint(
    seppia_bin: Path,
    model_path: Path,
    *,
    prompts_path: Path | None = None,
    gen_tokens: int = 16,
) -> dict[str, Any]:
    """Run real-weight self-validation (`--gen-tokens` + `--verify-path`) when no external golden ref exists."""
    prompts_p = prompts_path if prompts_path is not None else (ROOT / "tests" / "golden" / "logits" / "prompts.json")
    if not prompts_p.is_file():
        raise RuntimeError(f"self-validate prompts file not found: {prompts_p}")
    with tempfile.TemporaryDirectory(prefix="seppia_self_val_") as td:
        gen_json = Path(td) / "gen.json"
        verify_json = Path(td) / "verify.json"

        gen_cmd = [
            str(seppia_bin),
            "validate",
            str(model_path),
            "--gen-tokens",
            str(gen_tokens),
            "--prompts",
            str(prompts_p),
            "--temperature",
            "0",
            "--drafter",
            "none",
            "--json",
            str(gen_json),
        ]
        gen_proc = subprocess.run(gen_cmd, cwd=ROOT, capture_output=True, text=True)
        if gen_proc.returncode != 0 or not gen_json.is_file():
            detail = (gen_proc.stderr or "")[-400:] or (gen_proc.stdout or "")[-400:]
            raise RuntimeError(
                f"seppia validate --gen-tokens failed (rc={gen_proc.returncode}): {detail}"
            )
        try:
            gen_doc = json.loads(gen_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"invalid validate --gen-tokens JSON: {exc}") from exc
        items = gen_doc.get("items") if isinstance(gen_doc, dict) else gen_doc
        if not isinstance(items, list) or not items:
            raise RuntimeError("validate --gen-tokens emitted empty prompt list")

        perf_gen = parse_perf_lines(gen_proc.stderr)
        records = perf_gen["records"]
        if not records:
            decode_graph = "OFF(missing_perf_telemetry)"
            spec_graph = "N/A"
        else:
            decode_graph = records[-1]["decode_graph"]
            spec_graph = records[-1]["spec_graph"]
            for rec in records:
                if not _is_graph_ok(rec["decode_graph"], required=True):
                    decode_graph = rec["decode_graph"]
                    break

        ver_cmd = [
            str(seppia_bin),
            "validate",
            str(model_path),
            "--verify-path",
            str(gen_json),
            "--tie-margin",
            "0.0",
            "--drafter",
            "none",
            "--json",
            str(verify_json),
        ]
        ver_proc = subprocess.run(ver_cmd, cwd=ROOT, capture_output=True, text=True)
        if ver_proc.returncode != 0 or not verify_json.is_file():
            out_tail = (ver_proc.stdout or "")[-400:].strip()
            err_tail = (ver_proc.stderr or "")[-400:].strip()
            detail = " | ".join(part for part in (out_tail, err_tail) if part)
            raise RuntimeError(
                f"seppia validate --verify-path failed (rc={ver_proc.returncode}): {detail}"
            )
        try:
            ver_doc = json.loads(verify_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"invalid validate --verify-path JSON: {exc}") from exc
        if not isinstance(ver_doc, dict):
            raise RuntimeError("validate --verify-path JSON must be an object")

        perf_ver = parse_perf_lines(ver_proc.stderr)
        all_warns = [*perf_gen["perf_warns"], *perf_ver["perf_warns"]]

        tokens = int(ver_doc.get("tokens") or 0)
        non_argmax = int(ver_doc.get("non_argmax") or 0)
        over_margin = int(ver_doc.get("over_margin") or 0)
        max_gap = _finite_num(ver_doc.get("max_gap"))
        non_finite = int(ver_doc.get("non_finite_stages") or 0)
        ver_pass = bool(ver_doc.get("pass", False))
        det_ok = bool(
            ver_pass
            and tokens > 0
            and non_argmax == 0
            and over_margin == 0
            and max_gap is not None
            and max_gap <= 0.0
            and non_finite == 0
        )
        return {
            "logit_oracle_mode": "self_validate_no_external_ref",
            "reference_oracle": "self_validate_no_external_ref",
            "logit_validate_pass": det_ok,
            "logit_non_finite_stages": non_finite,
            "self_validate_determinism_ok": det_ok,
            "self_validate_tokens": tokens,
            "self_validate_non_argmax": non_argmax,
            "self_validate_max_gap": max_gap,
            "decode_graph": decode_graph,
            "spec_graph": spec_graph,
            "perf_warns": all_warns,
        }


def assert_zero_tuning_flags(argv: list[str]) -> list[str]:
    """Return any forbidden tuning flags passed to a zero-flag default gate."""
    bad: list[str] = []
    for tok in argv:
        flag = tok.split("=", 1)[0].strip()
        if flag in ZERO_FLAG_FORBIDDEN_ARGS:
            bad.append(tok)
    return bad


def run_seppia_plan_json(
    seppia_bin: Path,
    model_path: Path,
    extra_args: list[str] | None = None,
    *,
    env: dict[str, str] | None = None,
    label: str = "",
) -> dict[str, Any]:
    """Run `seppia plan <model> ... --json` and fail closed on non-zero exit or invalid JSON."""
    cmd = [str(seppia_bin), "plan", str(model_path), *(extra_args or []), "--json"]
    run_kwargs: dict[str, Any] = {"cwd": ROOT, "capture_output": True, "text": True}
    if env is not None:
        run_kwargs["env"] = env
    proc = subprocess.run(cmd, **run_kwargs)
    prefix = f"{label}: " if label else ""
    if proc.returncode != 0 or not (proc.stdout or "").strip():
        raise RuntimeError(
            f"{prefix}seppia plan --json failed (rc={proc.returncode}): {(proc.stderr or '')[-400:]}"
        )
    try:
        doc = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{prefix}invalid seppia plan --json output: {exc}") from exc
    if not isinstance(doc, dict):
        raise RuntimeError(f"{prefix}seppia plan --json must emit a JSON object")
    return doc


def _planned_vram_bytes(plan_doc: dict[str, Any], stats_doc: dict[str, Any] | None = None) -> int | None:
    explicit = plan_doc.get("planned_vram_bytes")
    if type(explicit) is int and explicit > 0:
        return explicit
    cards = plan_doc.get("cards")
    if isinstance(cards, list) and cards and isinstance(cards[0], dict):
        c0 = cards[0]
        parts = [
            c0.get(k)
            for k in (
                "static_weights_bytes",
                "expert_vram_bytes",
                "kv_initial_mapped_bytes",
                "scratch_and_graph_bytes",
            )
        ]
        vals = [p for p in parts if type(p) is int and p >= 0]
        if vals and sum(vals) > 0:
            total = sum(vals)
            kv_init = c0.get("kv_initial_mapped_bytes")
            kv_res = c0.get("kv_reserved_bytes")
            kv_live = stats_doc.get("kv") if isinstance(stats_doc, dict) else None
            kv_committed = kv_live.get("vmm_committed_bytes") if isinstance(kv_live, dict) else None
            if (
                type(kv_init) is int
                and kv_init >= 0
                and type(kv_committed) is int
                and kv_committed > kv_init
            ):
                cap_kv = kv_res if (type(kv_res) is int and kv_res >= kv_init) else kv_committed
                total += min(kv_committed, cap_kv) - kv_init
            return total
    return None


def _live_vram_bytes(stats_doc: dict[str, Any]) -> tuple[int | None, bool]:
    """Return (process_vram_bytes, is_exact_owned) from strictly process-scoped telemetry."""
    gpu = stats_doc.get("gpu") if isinstance(stats_doc.get("gpu"), dict) else {}
    for cand in (stats_doc.get("observed_owned_bytes"), gpu.get("observed_owned_bytes")):
        if type(cand) is int and cand > 0:
            return cand, True
    proc_vram = gpu.get("process_vram_bytes")
    if type(proc_vram) is int and proc_vram > 0:
        return proc_vram, False
    return None, False


def _planned_moe_live_slots(plan_doc: dict[str, Any]) -> tuple[int | None, bool]:
    """Return (planned_min_cache_live_slots, is_explicitly_dense_plan).

    In seppia's runtime, `moe_cache` / `spill_moe` is instantiated ONLY for host-backed or elastic
    MoE layers (`is_elastic == True`, `ram_slots > 0`, or `nvme_slots > 0`). Fully static-resident
    MoE layers live directly in VRAM and legitimately report `moe_cache.live_slots == 0` and
    `spill.min_layer_live_slots == 0`.
    """
    has_spilled = plan_doc.get("has_spilled_experts") is True
    el_count = plan_doc.get("elastic_layers")
    has_elastic = type(el_count) is int and el_count > 0

    exp_layers = plan_doc.get("expert_layers")
    if isinstance(exp_layers, list):
        if not exp_layers:
            return (None, True)
        cached_slots: list[int] = []
        any_layer_metadata = False
        for layer in exp_layers:
            if not isinstance(layer, dict):
                continue
            p_slots = layer.get("primary_vram_slots")
            if type(p_slots) is not int or p_slots <= 0:
                continue
            has_meta = any(k in layer for k in ("is_elastic", "ram_slots", "nvme_slots"))
            any_layer_metadata = any_layer_metadata or has_meta
            is_host_backed = (
                layer.get("is_elastic") is True
                or (type(layer.get("ram_slots")) is int and layer["ram_slots"] > 0)
                or (type(layer.get("nvme_slots")) is int and layer["nvme_slots"] > 0)
            )
            if is_host_backed or (not has_meta and (has_spilled or has_elastic)):
                cached_slots.append(p_slots)
        if cached_slots:
            return (min(cached_slots), False)
        if any_layer_metadata or not (has_spilled or has_elastic):
            return (None, False)

    shape = (plan_doc.get("layout_v1") or {}).get("shape")
    if isinstance(shape, dict) and isinstance(shape.get("expert_slots"), list):
        if len(shape["expert_slots"]) == 0:
            return (None, True)
        if has_spilled or has_elastic:
            eslots = [s for s in shape["expert_slots"] if type(s) is int and s > 0]
            if eslots:
                return (min(eslots), False)
    explicit = plan_doc.get("moe_live_slots")
    if type(explicit) is int and explicit > 0:
        return (explicit, False)
    cards = plan_doc.get("cards")
    if isinstance(cards, list) and cards and isinstance(cards[0], dict):
        if cards[0].get("expert_slots_total") == 0:
            return (None, True)
    return (None, False)


def check_plan_vs_stats_parity(
    plan_doc: dict[str, Any] | None,
    stats_doc: dict[str, Any] | None,
    *,
    expected_slots: int | None = None,
    vram_tol_pct: float = 0.15,
    vram_tol_min_bytes: int | None = None,
) -> list[str]:
    """Validate strict bidirectional contract parity between `seppia plan --json` and live `/v1/stats`."""
    if not isinstance(plan_doc, dict):
        return ["plan_json unavailable or invalid"]
    if not isinstance(stats_doc, dict):
        return ["stats_json unavailable or invalid"]

    mismatches: list[str] = []
    if not plan_doc.get("is_feasible", True):
        mismatches.append(f"plan infeasible: {plan_doc.get('reject_reason', 'unknown')}")

    kv = stats_doc.get("kv") if isinstance(stats_doc.get("kv"), dict) else {}
    plan_kv = str(plan_doc.get("resolved_kv_format") or "").strip().lower()
    stats_kv = str(kv.get("format") or "").strip().lower()
    if plan_kv:
        if not stats_kv:
            mismatches.append(f"kv.format missing in stats (plan={plan_kv!r})")
        elif plan_kv != stats_kv:
            mismatches.append(f"kv.format mismatch: plan={plan_kv!r} vs stats={stats_kv!r}")

    batch = stats_doc.get("batch") if isinstance(stats_doc.get("batch"), dict) else {}
    rec_slots = plan_doc.get("recommended_max_slots")
    explicit_target = type(expected_slots) is int and expected_slots > 0
    target_slots = expected_slots if explicit_target else (rec_slots if type(rec_slots) is int and rec_slots > 0 else None)
    target_label = "requested_slots" if explicit_target else "plan.recommended_max_slots"
    actual_slots = batch.get("max")
    if target_slots is not None:
        if type(actual_slots) is not int or actual_slots <= 0:
            mismatches.append(f"batch.max={actual_slots!r} missing/invalid (expected {target_label}={target_slots})")
        elif actual_slots < target_slots:
            mismatches.append(
                f"batch.max={actual_slots} collapsed below {target_label}={target_slots}"
            )
        elif actual_slots > target_slots:
            mismatches.append(
                f"batch.max={actual_slots} exceeds {target_label}={target_slots}"
            )

    spec = plan_doc.get("spec") if isinstance(plan_doc.get("spec"), dict) else {}
    drafter = stats_doc.get("drafter") if isinstance(stats_doc.get("drafter"), dict) else {}
    plan_dk = str(spec.get("kind") or "").strip().lower()
    stats_dk = str(drafter.get("kind") or "").strip().lower()
    if plan_dk:
        if not stats_dk:
            mismatches.append(f"drafter.kind missing in stats (plan={plan_dk!r})")
        elif plan_dk != stats_dk:
            mismatches.append(f"drafter.kind mismatch: plan={plan_dk!r} vs stats={stats_dk!r}")

    plan_dfmt = str(spec.get("drafter_format") or "").strip().lower()
    stats_dfmt = str(drafter.get("format") or "").strip().lower()
    if plan_dfmt and stats_dfmt and plan_dfmt != stats_dfmt:
        mismatches.append(f"drafter.format mismatch: plan={plan_dfmt!r} vs stats={stats_dfmt!r}")

    plan_nodes = spec.get("max_verify_nodes")
    stats_nodes = drafter.get("max_verify_nodes")
    if type(plan_nodes) is int and type(stats_nodes) is int and plan_nodes != stats_nodes:
        mismatches.append(
            f"drafter.max_verify_nodes mismatch: plan={plan_nodes} vs stats={stats_nodes}"
        )

    plan_shape = (plan_doc.get("layout_v1") or {}).get("shape")
    plan_vrows = None
    for cand in (
        plan_shape.get("verify_rows") if isinstance(plan_shape, dict) else None,
        plan_doc.get("verify_rows"),
        plan_doc.get("max_spec_verify_rows"),
    ):
        if type(cand) is int and cand > 0:
            plan_vrows = cand
            break
    live_vrows = None
    for cand in (
        stats_doc.get("verify_rows"),
        stats_doc.get("max_spec_verify_rows"),
        batch.get("verify_rows"),
        drafter.get("verify_rows"),
    ):
        if type(cand) is int and cand > 0:
            live_vrows = cand
            break
    if plan_vrows is not None and live_vrows is not None and live_vrows != plan_vrows:
        mismatches.append(f"verify_rows mismatch: plan={plan_vrows} vs stats={live_vrows}")

    planned_vram = _planned_vram_bytes(plan_doc, stats_doc)
    live_vram, is_exact_owned = _live_vram_bytes(stats_doc)
    if planned_vram is not None and live_vram is not None:
        eff_min_tol = (
            int(vram_tol_min_bytes)
            if vram_tol_min_bytes is not None
            else (512 * 1024 * 1024 if is_exact_owned else 1536 * 1024 * 1024)
        )
        vram_tol = max(int(planned_vram * vram_tol_pct), eff_min_tol)
        delta_vram = live_vram - planned_vram
        if abs(delta_vram) > vram_tol:
            mismatches.append(
                f"VRAM parity drift: plan={planned_vram} vs live={live_vram} "
                f"(delta={delta_vram:+d}, tol={vram_tol})"
            )
    if isinstance(plan_shape, dict):
        budget_b = plan_shape.get("vram_budget_bytes")
        if type(budget_b) is int and budget_b > 0 and live_vram is not None and live_vram > budget_b:
            mismatches.append(
                f"live VRAM {live_vram} exceeds plan.vram_budget_bytes={budget_b}"
            )

    spill = stats_doc.get("spill") if isinstance(stats_doc.get("spill"), dict) else {}
    moe_cache = stats_doc.get("moe_cache") if isinstance(stats_doc.get("moe_cache"), dict) else {}
    planned_moe_slots, is_dense_plan = _planned_moe_live_slots(plan_doc)
    # Prefer spill.min_layer_live_slots (per-layer min in BOTH GPU moe_cache and hybrid spill_moe);
    # moe_cache.live_slots is the sum across layers in hybrid spill mode.
    raw_spill_min = spill.get("min_layer_live_slots")
    raw_cache_live = moe_cache.get("live_slots")
    if "min_layer_live_slots" in spill and type(raw_spill_min) is int:
        raw_live_moe: Any = raw_spill_min
    else:
        raw_live_moe = raw_cache_live
    if planned_moe_slots is not None:
        if type(raw_live_moe) is not int or raw_live_moe <= 0:
            mismatches.append(
                f"MoE live_slots collapsed/missing: plan={planned_moe_slots} vs live={raw_live_moe!r}"
            )
        elif raw_live_moe < planned_moe_slots:
            mismatches.append(
                f"MoE live_slots collapsed: plan={planned_moe_slots} vs live={raw_live_moe}"
            )
    elif is_dense_plan:
        for field_name, val in (
            ("moe_cache.live_slots", raw_cache_live),
            ("spill.min_layer_live_slots", raw_spill_min),
        ):
            if type(val) is int and val > 0:
                mismatches.append(
                    f"dense model reported unexpected MoE live_slots ({field_name}={val})"
                )

    gates = stats_doc.get("perf_gates") if isinstance(stats_doc.get("perf_gates"), dict) else {}
    for scope_name, container in (("perf_gates", gates), ("stats", stats_doc)):
        sealed = container.get("graph_cache_sealed")
        if sealed is True or (type(sealed) is int and sealed != 0):
            mismatches.append(f"{scope_name}.graph_cache_sealed={sealed!r} != 0")
    for gkey in ("decode_graph", "spec_graph", "mega_graph"):
        gval = str(gates.get(gkey) or "")
        if "graph_cache_sealed" in gval:
            mismatches.append(f"perf_gates.{gkey}={gval!r} hit graph_cache_sealed")
    for note in gates.get("fallback_notes") or []:
        if isinstance(note, dict):
            tag = str(note.get("tag") or "").strip()
            if tag in ("graph_live_capture_blocked", "graph_cache_sealed"):
                mismatches.append(f"forbidden graph seal fallback note: {tag}(x{note.get('count', 1)})")

    if isinstance(plan_doc.get("has_spilled_experts"), bool) and isinstance(spill.get("active"), bool):
        if plan_doc["has_spilled_experts"] != spill["active"]:
            mismatches.append(
                f"spill.active mismatch: plan={plan_doc['has_spilled_experts']} vs stats={spill['active']}"
            )

    plan_elastic: int | None = None
    total_layers: int | None = None
    if isinstance(plan_doc.get("total_layers"), int) and plan_doc["total_layers"] > 0:
        total_layers = int(plan_doc["total_layers"])
    if isinstance(plan_doc.get("elastic_layers"), int):
        plan_elastic = int(plan_doc["elastic_layers"])
    elif isinstance(plan_doc.get("expert_layers"), list):
        el_layers = [
            layer
            for layer in plan_doc["expert_layers"]
            if isinstance(layer, dict) and isinstance(layer.get("is_elastic"), bool)
        ]
        if el_layers:
            plan_elastic = sum(1 for layer in el_layers if layer["is_elastic"])
            if total_layers is None:
                total_layers = len(el_layers)
    stats_elastic = spill.get("elastic_layers")
    plan_host_kv = plan_doc.get("host_kv_budget_bytes")
    sstats = parse_server_stats(stats_doc)
    live_host_kv = sstats.get("host_kv_budget_bytes")

    elastic_jitter_ok = False
    if plan_elastic is not None and isinstance(stats_elastic, int) and plan_elastic != stats_elastic:
        delta_layers = plan_elastic - stats_elastic
        plan_expert_ram = plan_doc.get("expert_ram_bytes")
        partial_elastic_jitter = (
            abs(delta_layers) == 1
            and total_layers is not None
            and 0 < plan_elastic < total_layers
            and 0 < stats_elastic < total_layers
            and isinstance(plan_expert_ram, int)
            and plan_expert_ram > 0
            and isinstance(plan_host_kv, int)
            and not isinstance(plan_host_kv, bool)
            and plan_host_kv > 0
            and live_host_kv is not None
            and live_host_kv > 0
        )
        if partial_elastic_jitter:
            per_layer_ram = plan_expert_ram // plan_elastic
            plan_total_ram = plan_expert_ram + plan_host_kv
            live_total_ram = stats_elastic * per_layer_ram + live_host_kv
            delta_total = live_total_ram - plan_total_ram
            total_tol = min(per_layer_ram, max(int(0.05 * plan_total_ram), 64 * 1024 * 1024))
            dir_ok = (
                (delta_layers > 0 and -total_tol <= delta_total <= 0 and live_host_kv >= plan_host_kv)
                or (delta_layers < 0 and 0 <= delta_total <= total_tol and live_host_kv <= plan_host_kv)
            )
            if dir_ok:
                elastic_jitter_ok = True
            else:
                mismatches.append(
                    f"spill.elastic_layers mismatch: plan={plan_elastic} vs stats={stats_elastic}"
                )
        else:
            mismatches.append(
                f"spill.elastic_layers mismatch: plan={plan_elastic} vs stats={stats_elastic}"
            )

    if isinstance(plan_host_kv, int) and not isinstance(plan_host_kv, bool):
        disable_reason = str(plan_doc.get("host_kv_disable_reason") or "").strip()
        if plan_host_kv <= 0 and not disable_reason:
            mismatches.append(
                "plan.host_kv_budget_bytes == 0 without non-empty host_kv_disable_reason"
            )
        if plan_host_kv > 0 and live_host_kv is not None and not elastic_jitter_ok:
            tol = max(int(0.05 * plan_host_kv), 64 * 1024 * 1024)
            if live_host_kv <= 0:
                mismatches.append(
                    f"host_kv budget collapsed to 0 in live /v1/stats (plan={plan_host_kv})"
                )
            elif abs(live_host_kv - plan_host_kv) > tol:
                mismatches.append(
                    f"host_kv budget parity drift >5%: plan={plan_host_kv} vs stats={live_host_kv}"
                )

    return mismatches


validate_plan_vs_stats_parity = check_plan_vs_stats_parity


def check_elastic_shrink_bound(
    released_moe_bytes: int,
    deficit_bytes: int,
    per_plane_stride_bytes: list[int],
    granularity_bytes: int = 2 * 1024 * 1024,
) -> tuple[bool, int]:
    """Verify released MoE bytes do not exceed deficit + one granularity-aligned step per plane."""
    slack = 0
    for stride in per_plane_stride_bytes:
        if stride <= 0:
            continue
        if granularity_bytes > 0:
            step = ((stride + granularity_bytes - 1) // granularity_bytes) * granularity_bytes
        else:
            step = stride
        slack += step
    limit = max(0, deficit_bytes) + slack
    return released_moe_bytes <= limit, limit


def build_l1_args(
    manifest: dict[str, Path],
    *,
    kv_format: str = "fp8",
    ctx_tokens: int = 1048576,
) -> list[str]:
    """Build CLI flags for L1_long_ctx_kv_grow 512K-700K stress."""
    args = ["--ctx", str(ctx_tokens), "--kv-grow", "on", "--quant", f"kv={kv_format}"]
    dflash = manifest.get("qwen4_dflash2")
    if dflash is not None and dflash.exists():
        args += ["--drafter", "dflash2", "--drafter-path", str(dflash)]
    return args


def build_vram_balloon_profile_cmd(
    seppia_cmd: list[str],
    *,
    leave_mib: int,
    balloon_bin: Path,
    ram_cap: str | None = None,
    warm_max_write_mb: float | None = None,
) -> list[str]:
    """Build a profile_mem.py command using vram_balloon to simulate 12/16/22 GiB tiers."""
    if leave_mib <= 0:
        raise ValueError(f"leave_mib must be > 0, got {leave_mib}")
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "profile_mem.py"),
        "--repeat",
        "2",
        "--vram-leave-mib",
        str(leave_mib),
        "--balloon-bin",
        str(balloon_bin),
        "--forbid-nonzero",
        "--forbid-orphans",
        "--max-vram-leak-mb",
        "0",
    ]
    if ram_cap:
        cmd += ["--ram-cap", ram_cap]
    if warm_max_write_mb is not None:
        cmd += ["--warm-max-write-mb", str(warm_max_write_mb)]
    cmd += ["--", *seppia_cmd]
    return cmd


def build_sm80_qwen4_gate_args(
    manifest: dict[str, Path],
    *,
    cc: str = "sm_80",
) -> list[str]:
    """Build A100/sm_80 (#474) Qwen4+DFlash2 release gate flags (zero tuning flags by default)."""
    if cc.strip().lower() not in ("sm_80", "sm_86", "sm_89", "sm_120", "sm_120a", "sm_121", "sm_121a"):
        raise ValueError(f"unsupported compute capability for Qwen4 gate: {cc!r}")
    args: list[str] = []
    dflash = manifest.get("qwen4_dflash2")
    if dflash is not None and dflash.exists():
        args += ["--drafter", "dflash2", "--drafter-path", str(dflash)]
    return args


def validate_sampled_grammar_gate(
    perf_record: dict[str, Any],
    stats_doc: dict[str, Any],
) -> list[str]:
    """Assert --sampled-grammar disables mega_graph via constraint with zero fallback notes."""
    errors: list[str] = []
    mg = str(perf_record.get("mega_graph") or "")
    if mg != "OFF(constraint)":
        errors.append(f"mega_graph={mg!r} (expected 'OFF(constraint)' under active grammar)")
    sstats = parse_server_stats(stats_doc)
    if sstats.get("perf_warns"):
        errors.append(f"sampled-grammar emitted unexpected fallback_notes: {sstats['perf_warns']}")
    return errors


def filter_unexpected_perf_warns(
    warns: list[str],
    allowed_tags: frozenset[str] = frozenset(),
) -> list[str]:
    """Split semicolon-delimited perf warning lines and drop only explicitly allowed note tags."""
    unexpected: list[str] = []
    for raw in warns:
        for part in str(raw).split(";"):
            item = part.strip()
            if not item:
                continue
            m = WARN_TAG_RE.match(item)
            if m and m.group(1) in allowed_tags:
                continue
            unexpected.append(item)
    return unexpected


def _check_graph_gate(name: str, val: Any, failures: list[str], case_id: str, required: bool) -> None:
    if val is None:
        if required:
            failures.append(f"{case_id}: {name} is missing (expected ON)")
        return
    s = str(val)
    if s == "N/A":
        if required:
            failures.append(f"{case_id}: {name} is N/A (expected ON)")
        return
    if not s.startswith("ON"):
        failures.append(f"{case_id}: {name}={s!r} (expected ON)")
    elif "partial=" in s:
        failures.append(f"{case_id}: {name}={s!r} dropped partially out of fast path")


RATIO_METRICS = (
    ("prefill_tok_s", "prefill (tok/s)", "min_prefill_ratio"),
    ("decode_tok_s", "decode (tok/s)", "min_decode_ratio"),
    ("verify_rounds_s", "verify (rounds/s)", "min_verify_ratio"),
    ("fitted_ctx_tokens", "fitted context (tokens)", "min_ctx_ratio"),
)
WORKLOAD_KEYS = (
    "model_id", "kv_format", "drafter_kind", "drafter_format", "expert_backing",
    "requested_slots", "vram_budget_gb", "model_sha256", "drafter_sha256", "prompt_sha256",
)
PERFORMANCE_CASES = frozenset({
    "A1_kv_8bit_reuse", "A2_kv_fp8_reuse", "A3_kv_seal2_1m", "A4_kv_seal4_seal42",
    "A5_kv_int8_seal4", "A8_muse_glimmer_reuse", "B1_tight_20g_qwen4", "B2_tight_12g_qwen4",
    "B3_tight_12g_mistral5", "L1_long_ctx_kv_grow", "Z1_zero_flag_defaults",
    "V1_vision_serve_matrix", "M2_wsl2_sim_ple_verify",
})
_RATIO_POLICY_KEYS: frozenset[str] = frozenset(
    {"min_prefill_ratio", "min_decode_ratio", "min_verify_ratio", "min_ctx_ratio", "min_hwm_ratio"}
)
_GPU_TOKEN_ALIASES: dict[str, frozenset[str]] = {
    "3090": frozenset({"3090", "rtx3090"}),
    "4090": frozenset({"4090", "rtx4090"}),
    "5090": frozenset({"5090", "rtx5090"}),
    "pro6000": frozenset({"pro6000", "rtxpro6000", "rtx6000"}),
}
SERIES_PREFIX_RE = re.compile(r"^v(\d+)\.(\d+)(?:\.(?:\d+|x|\*))?", re.IGNORECASE)


def merge_ratchet_policy(
    baseline_policy: dict[str, Any] | None = None,
    policy_override: dict[str, float] | None = None,
    *,
    extra_baseline_policies: tuple[dict[str, Any] | None, ...] = (),
) -> dict[str, float]:
    """Merge ratchet policies directionally so older baselines never relax DEFAULT_RATCHET_POLICY."""
    def _validate_policy_item(k: Any, raw_v: Any) -> float:
        if not isinstance(k, str) or not k.startswith(("min_", "max_")):
            raise ValueError(f"unknown ratchet_policy key prefix: {k!r}")
        val = _finite_num(raw_v)
        if val is None:
            raise ValueError(f"invalid numeric ratchet_policy for {k!r}")
        if k in _RATIO_POLICY_KEYS and not (0.0 < val <= 1.0):
            raise ValueError(f"invalid numeric ratchet_policy ratio for {k!r}")
        return val

    merged = {k: _validate_policy_item(k, v) for k, v in DEFAULT_RATCHET_POLICY.items()}
    for src in (baseline_policy, *extra_baseline_policies):
        if src is None:
            continue
        if not isinstance(src, dict):
            raise ValueError("invalid baseline ratchet_policy")
        for k, raw_v in src.items():
            val = _validate_policy_item(k, raw_v)
            if k not in merged:
                merged[k] = val
            elif k.startswith("min_"):
                merged[k] = max(merged[k], val)
            else:
                merged[k] = min(merged[k], val)
    if policy_override is not None:
        if not isinstance(policy_override, dict):
            raise ValueError("invalid policy_override ratchet_policy")
        for k, raw_v in policy_override.items():
            merged[k] = _validate_policy_item(k, raw_v)
    return merged


def _measurement_errors(cid: str, row: dict[str, Any], *, require_rates: bool) -> list[str]:
    errors: list[str] = []
    if not isinstance(row, dict) or not row or row.get("status", "RUN") != "RUN":
        return [f"{cid}: expected a measured case"]
    if require_rates:
        for key in ("model_id", "kv_format", "prefill_tok_s", "decode_tok_s"):
            if key not in row:
                errors.append(f"{cid}: missing {key}")
    for key in WORKLOAD_KEYS:
        if key in row and key not in ("requested_slots", "vram_budget_gb"):
            if not isinstance(row[key], str) or not row[key].strip():
                errors.append(f"{cid}: invalid {key}")
    for key, _, _ in RATIO_METRICS:
        if key in row and (_finite_num(row[key]) or 0) <= 0:
            errors.append(f"{cid}: expected finite positive {key}")
    for key in ("generated_tokens", "fitted_ctx_tokens", "requested_slots", "vram_budget_gb",
                "actual_slots", "moe_slot_floor", "moe_resident_slots", "spec_rounds",
                "spec_plain_rounds", "server_batch_max", *POOL_FIELDS):
        if key in row and (type(row[key]) is not int or not 0 <= row[key] <= sys.maxsize):
            errors.append(f"{cid}: invalid integer {key}")
    for key in ("accept_rate", "c2_accept_rate", "post_c4_c2_accept_rate", "reused_pct",
                "min_spill_hit_pct", "truetok_core_score", "decode_s"):
        if key in row and (_finite_num(row[key]) is None or row[key] < 0):
            errors.append(f"{cid}: invalid {key}")
    for key in ("spill_hit_pct", "dflash2_draft_ws_mib", "vram_leak_mb", "fd_leak", "orphans",
                "logit_non_finite_stages"):
        if row.get(key) is not None and _finite_num(row[key]) is None:
            errors.append(f"{cid}: nonfinite {key}")
    if not errors and "spec_rounds" in row:
        duration = row.get("decode_s")
        rounds = row["spec_rounds"]
        plain_rounds = row.get("spec_plain_rounds", 0)
        total_rounds = rounds + plain_rounds
        generated = row.get("generated_tokens", 0)
        if not duration or generated < 2 or row.get("decode_tok_s") != round((generated - 1) / duration, 2):
            errors.append(f"{cid}: decode_tok_s inconsistent with generated_tokens and decode_s")
        if not duration or (rounds and row.get("verify_rounds_s") != total_rounds / duration):
            errors.append(
                f"{cid}: verify_rounds_s inconsistent with (spec_rounds + spec_plain_rounds) / decode_s"
            )
        if rounds == 0 and ("verify_rounds_s" in row or row.get("accept_rate", 0) > 0):
            errors.append(f"{cid}: positive speculation metrics with zero spec_rounds")
    return errors


def evaluate_case_floors(
    case_id: str,
    metrics: dict[str, Any],
    policy: dict[str, float] | None = None,
) -> list[str]:
    """Evaluate hard non-negotiable release floors on a single case result."""
    pol = merge_ratchet_policy(None, policy)
    failures: list[str] = []

    if metrics.get("status") == "ERROR":
        failures.append(f"{case_id}: execution error: {metrics.get('error', 'unknown')}")
        return failures

    req_keys = _CASE_REQUIRED_KEYS.get(case_id)
    if req_keys:
        missing_keys = [k for k in req_keys if k not in metrics or metrics[k] is None]
        if missing_keys:
            failures.append(f"{case_id}: missing required metrics: {missing_keys}")

    errors = _measurement_errors(
        case_id, metrics, require_rates=metrics.get("status") == "RUN" and case_id in PERFORMANCE_CASES,
    )
    if errors:
        return errors
    if "sub_cases" in metrics and "decode_tok_s" in metrics:
        if not isinstance(metrics["sub_cases"], dict) or not metrics["sub_cases"]:
            return [f"{case_id}: invalid sub_cases"]
        for key, row in metrics["sub_cases"].items():
            failures.extend(_measurement_errors(f"{case_id}/{key}", row, require_rates=True))

    if case_id in ("B1_tight_20g_qwen4", "B2_tight_12g_qwen4"):
        for key in (*POOL_FIELDS, "server_batch_max"):
            if key not in metrics:
                failures.append(f"{case_id}: missing {key} capacity")
        slots = metrics.get("pool_slots", 0)
        if slots == 0 or slots != metrics.get("server_batch_max"):
            failures.append(f"{case_id}: startup pool_slots={slots} disagrees with live batch.max")
        for key in ("neural_slots", "suffix_slots"):
            if metrics.get(key, 0) > slots:
                failures.append(f"{case_id}: {key} exceeds pool_slots")
        if slots < 2 or metrics.get("checkpoint_slots", 0) < 1:
            failures.append(f"{case_id}: lost multi-slot or checkpoint capacity")
        if metrics.get("verify_rows", 0) < slots or metrics.get("neural_slots", 0) < 2:
            failures.append(f"{case_id}: lost multi-slot verification capacity")

    allowed_tags = CASE_ALLOWED_WARN_TAGS.get(case_id, frozenset()) - FORBIDDEN_ALWAYS_WARN_TAGS
    raw_warns = metrics.get("perf_warns") or []
    warns = filter_unexpected_perf_warns(raw_warns, allowed_tags)
    if warns:
        failures.append(f"{case_id}: non-zero perf warnings: {warns}")

    if metrics.get("require_pruned_unembed") and not bool(metrics.get("pruned_unembed_active")):
        failures.append(
            f"{case_id}: pruned_unembed_active={metrics.get('pruned_unembed_active')!r} (expected True)"
        )

    if "decode_graph" in metrics:
        allow_nvme_offload_off = (
            case_id in ("A6_deepseek_golden", "M3_deepseek_paged_mla")
            and metrics.get("backing_tier") == "nvme_mmap"
            and str(metrics["decode_graph"]) == "OFF(tier3_nvme_experts)"
        )
        if not allow_nvme_offload_off:
            spec_covers_decode = _is_graph_ok(metrics.get("spec_graph"), required=True)
            _check_graph_gate(
                "decode_graph",
                metrics["decode_graph"],
                failures,
                case_id,
                required=not spec_covers_decode,
            )
    if "spec_graph" in metrics:
        _check_graph_gate(
            "spec_graph",
            metrics["spec_graph"],
            failures,
            case_id,
            required=bool(metrics.get("require_spec_graph", False)),
        )
    if metrics.get("require_l2_hints"):
        _check_graph_gate("l2_hints", metrics.get("l2_hints", "N/A"), failures, case_id, required=True)

    if "vision_repeat_exact" in metrics and not bool(metrics["vision_repeat_exact"]):
        failures.append(f"{case_id}: vision greedy repeat determinism mismatch")
    if "vision_reuse_ok" in metrics and not bool(metrics["vision_reuse_ok"]):
        failures.append(f"{case_id}: vision 2-turn multi-image KV reuse did not hit")

    if "zero_tuning_flags_ok" in metrics and not bool(metrics["zero_tuning_flags_ok"]):
        failures.append(
            f"{case_id}: forbidden tuning flags passed to zero-flag gate: "
            f"{metrics.get('forbidden_tuning_flags', [])}"
        )
    parity_errs = metrics.get("plan_stats_parity_errors")
    if isinstance(parity_errs, list) and parity_errs:
        failures.append(f"{case_id}: plan --json != /v1/stats parity: {parity_errs}")

    if "min_spill_hit_pct" in metrics:
        floor_hit = float(metrics["min_spill_hit_pct"])
        got_hit = metrics.get("spill_hit_pct")
        if got_hit is None:
            failures.append(f"{case_id}: missing spill_hit_pct telemetry (floor={floor_hit:.1f}%)")
        elif float(got_hit) < floor_hit:
            failures.append(f"{case_id}: spill_hit_pct={float(got_hit):.2f}% < floor {floor_hit:.1f}%")
    if "regrow_recovered" in metrics and not bool(metrics["regrow_recovered"]):
        failures.append(f"{case_id}: MoE cache failed to regrow to max_layer_slots after long-ctx release")
    if "elastic_shrink_within_bound" in metrics and not bool(metrics["elastic_shrink_within_bound"]):
        failures.append(f"{case_id}: elastic MoE shrink exceeded single-step granularity bound")
    sg_errs = metrics.get("sampled_grammar_errors")
    if isinstance(sg_errs, list) and sg_errs:
        failures.append(f"{case_id}: sampled-grammar gate failed: {sg_errs}")

    if "reuse_mode" in metrics and metrics.get("expect_reuse", True):
        rm = str(metrics["reuse_mode"])
        if rm not in ("extend", "checkpoint", "parked"):
            failures.append(f"{case_id}: reuse_mode={rm!r} (expected extend/checkpoint)")
    if "reused_pct" in metrics:
        rp = float(metrics["reused_pct"])
        if rp < pol["min_reuse_pct"]:
            failures.append(f"{case_id}: reused_pct={rp:.2f}% < {pol['min_reuse_pct']:.1f}%")

    if "moe_slot_floor" in metrics:
        floor = int(metrics["moe_slot_floor"])
        got = metrics.get("moe_resident_slots")
        if got is None:
            failures.append(f"{case_id}: missing moe_resident_slots telemetry (floor={floor})")
        elif int(got) < floor:
            failures.append(f"{case_id}: moe_resident_slots={int(got)} < floor {floor}")

    if "dflash2_draft_ws_mib" in metrics and metrics["dflash2_draft_ws_mib"] is not None:
        ws = float(metrics["dflash2_draft_ws_mib"])
        if ws > pol["max_dflash2_ws_mib"]:
            failures.append(
                f"{case_id}: dflash2_draft_ws_mib={ws:.2f} MiB > cap {pol['max_dflash2_ws_mib']:.1f} MiB"
            )

    if "requested_slots" in metrics:
        req_s = int(metrics["requested_slots"])
        act_s = int(metrics.get("actual_slots") or 0)
        if act_s != req_s:
            failures.append(f"{case_id}: actual_slots={act_s} != requested_slots={req_s}")
    if "serve_identity_pass" in metrics and not bool(metrics["serve_identity_pass"]):
        id_fails = metrics.get("serve_identity_failures") or []
        suffix = f" ({'; '.join(str(x) for x in id_fails[:3])})" if id_fails else ""
        failures.append(f"{case_id}: check_serve_identity.py failed{suffix}")
    if case_id in BATCH_MATRIX_CASE_IDS:
        levels = metrics.get("concurrency_levels")
        if levels is not None:
            if (
                not isinstance(levels, (list, tuple))
                or not levels
                or not all(type(c) is int and c > 0 for c in levels)
            ):
                failures.append(f"{case_id}: invalid concurrency_levels={levels!r}")
            else:
                if (
                    "requested_slots" in metrics
                    and type(metrics["requested_slots"]) is int
                    and max(levels) != metrics["requested_slots"]
                ):
                    failures.append(
                        f"{case_id}: max(concurrency_levels)={max(levels)} != requested_slots={metrics['requested_slots']}"
                    )
                checks = metrics.get("serve_identity_checks")
                if checks is not None:
                    if not isinstance(checks, dict):
                        failures.append(f"{case_id}: invalid serve_identity_checks={checks!r}")
                    else:
                        spec = next((s for s in CASE_SPECS if s["id"] == case_id), {})
                        expected_keys = ["repeat", "post_batch_solo"]
                        for flag in spec.get("serve_identity_flags", ()):
                            mapped = _SERVE_IDENTITY_FLAG_TO_CHECK_KEY.get(flag)
                            if mapped:
                                expected_keys.append(mapped)
                        for c in levels:
                            expected_keys.append(f"batch_c{c}")
                        for key in expected_keys:
                            if checks.get(key) != "PASS":
                                failures.append(
                                    f"{case_id}: serve_identity_checks[{key!r}]={checks.get(key)!r} (expected 'PASS')"
                                )
    if case_id in BATCH_MATRIX_CASE_IDS and isinstance(metrics.get("sub_cases"), dict):
        for sub_k, sub_row in metrics["sub_cases"].items():
            if not isinstance(sub_row, dict):
                failures.append(f"{case_id}/{sub_k}: invalid sub_case entry")
                continue
            sub_req = sub_row.get("requested_slots")
            sub_act = sub_row.get("actual_slots")
            if type(sub_req) is int and int(sub_act or 0) != sub_req:
                failures.append(f"{case_id}/{sub_k}: actual_slots={sub_act} != requested_slots={sub_req}")
            if "serve_identity_pass" in sub_row and not bool(sub_row["serve_identity_pass"]):
                failures.append(f"{case_id}/{sub_k}: check_serve_identity.py failed")
            if "decode_graph" in sub_row:
                spec_ok = _is_graph_ok(sub_row.get("spec_graph"), required=True)
                _check_graph_gate(
                    "decode_graph", sub_row["decode_graph"], failures, f"{case_id}/{sub_k}", required=not spec_ok
                )
            if "spec_graph" in sub_row:
                _check_graph_gate(
                    "spec_graph",
                    sub_row["spec_graph"],
                    failures,
                    f"{case_id}/{sub_k}",
                    required=bool(sub_row.get("require_spec_graph", False)),
                )
            for acc_key in ("c2_accept_rate", "post_c4_c2_accept_rate"):
                if acc_key in sub_row and float(sub_row[acc_key] or 0.0) <= 1.0:
                    failures.append(f"{case_id}/{sub_k}: {acc_key}={float(sub_row[acc_key] or 0.0):.2f} <= 1.0")
            sub_levels = sub_row.get("concurrency_levels")
            sub_checks = sub_row.get("serve_identity_checks")
            if isinstance(sub_levels, (list, tuple)) and isinstance(sub_checks, dict):
                spec = next((s for s in CASE_SPECS if s["id"] == case_id), {})
                exp_k = ["repeat", "post_batch_solo"]
                for flag in spec.get("serve_identity_flags", ()):
                    mapped = _SERVE_IDENTITY_FLAG_TO_CHECK_KEY.get(flag)
                    if mapped:
                        exp_k.append(mapped)
                for c in sub_levels:
                    exp_k.append(f"batch_c{c}")
                for key in exp_k:
                    if sub_checks.get(key) != "PASS":
                        failures.append(
                            f"{case_id}/{sub_k}: serve_identity_checks[{key!r}]={sub_checks.get(key)!r} (expected 'PASS')"
                        )
            sub_parity = sub_row.get("plan_stats_parity_errors")
            if isinstance(sub_parity, list) and sub_parity:
                failures.append(f"{case_id}/{sub_k}: plan --json != /v1/stats parity: {sub_parity}")
    if "l0_multiarch_pass" in metrics and not bool(metrics["l0_multiarch_pass"]):
        bad_arches = [
            arch
            for arch, info in (metrics.get("arches") or {}).items()
            if isinstance(info, dict) and not info.get("passed", False)
        ]
        failures.append(f"{case_id}: multi-arch ctest -L l0 failed on arches={bad_arches}")
    if "c2_accept_rate" in metrics:
        c2_acc = float(metrics["c2_accept_rate"] or 0.0)
        if c2_acc <= 1.0:
            failures.append(
                f"{case_id}: c2_accept_rate={c2_acc:.2f} <= 1.0 (neural MTP inactive at C=2)"
            )
    if "post_c4_c2_accept_rate" in metrics:
        post_acc = float(metrics["post_c4_c2_accept_rate"] or 0.0)
        if post_acc <= 1.0:
            failures.append(
                f"{case_id}: post_c4_c2_accept_rate={post_acc:.2f} <= 1.0 (C=4 cooldown poisoned C=2 MTP)"
            )

    for bool_key in (
        "lora_zero_delta_exact",
        "lora_active_ok",
        "ctrlvec_zero_delta_exact",
        "ctrlvec_active_ok",
    ):
        if bool_key in metrics and not bool(metrics[bool_key]):
            failures.append(f"{case_id}: {bool_key} is false")

    if "vram_leak_mb" in metrics and metrics["vram_leak_mb"] is not None:
        leak = float(metrics["vram_leak_mb"])
        if leak > pol["max_vram_leak_mb"]:
            failures.append(
                f"{case_id}: vram_leak_mb={leak:.2f} MiB > max {pol['max_vram_leak_mb']:.2f} MiB"
            )
    if "fd_leak" in metrics and metrics["fd_leak"] is not None:
        max_fd = int(pol["max_fd_leak"])
        if int(metrics["fd_leak"]) > max_fd:
            failures.append(f"{case_id}: fd_leak={int(metrics['fd_leak'])} > {max_fd}")
    if "orphans" in metrics and metrics["orphans"] is not None and int(metrics["orphans"]) > 0:
        failures.append(f"{case_id}: orphans={int(metrics['orphans'])} > 0")
    if "logit_validate_pass" in metrics and not bool(metrics["logit_validate_pass"]):
        failures.append(f"{case_id}: logit_validate_pass is false")
    if "self_validate_determinism_ok" in metrics and not bool(metrics["self_validate_determinism_ok"]):
        failures.append(f"{case_id}: self_validate_determinism_ok is false")
    if "logit_prompt_ids_match" in metrics and not bool(metrics["logit_prompt_ids_match"]):
        failures.append(f"{case_id}: logit_prompt_ids_match is false")
    if "logit_non_finite_stages" in metrics and int(metrics["logit_non_finite_stages"] or 0) > 0:
        failures.append(
            f"{case_id}: logit_non_finite_stages={int(metrics['logit_non_finite_stages'])} > 0"
        )
    if "logit_kl_max" in metrics:
        kl = _finite_num(metrics["logit_kl_max"])
        if kl is None:
            failures.append(f"{case_id}: logit_kl_max is null or non-finite")
        elif kl > pol["max_logit_kl"]:
            failures.append(f"{case_id}: logit_kl_max={kl:.6f} > max {pol['max_logit_kl']:.6f}")

    if "soak" in metrics and metrics["soak"] is not None:
        soak_doc = metrics["soak"]
        if not isinstance(soak_doc, dict) or not bool(soak_doc.get("passed", False)):
            soak_fails = soak_doc.get("failures") if isinstance(soak_doc, dict) else ["invalid soak receipt"]
            failures.append(f"{case_id}: soak failed: {soak_fails}")

    if "ladder_rungs" in metrics and metrics["ladder_rungs"] is not None:
        failures.extend(evaluate_vram_budget_ladder(case_id, metrics["ladder_rungs"]))

    if case_id == "M1_auto_ctx_near_max_admit":
        m1_ctx = metrics.get("fitted_ctx_tokens")
        if type(m1_ctx) is not int or m1_ctx <= 0:
            failures.append(f"{case_id}: invalid fitted_ctx_tokens={m1_ctx!r}")
        if metrics.get("rejected_exact_max_tokens") is not True:
            failures.append(
                f"{case_id}: rejected_exact_max_tokens={metrics.get('rejected_exact_max_tokens')!r} (expected True)"
            )
        m1_off = metrics.get("decode_graph_off_count")
        if type(m1_off) is not int or m1_off != 0:
            failures.append(f"{case_id}: decode_graph_off_count={m1_off!r} != 0")

    if "near_1m_http_200" in metrics and not bool(metrics["near_1m_http_200"]):
        failures.append(f"{case_id}: near-1M auto_max_ctx did not return HTTP 200")
    if case_id == "M6_1m_grow_shrink_direct_recovery" or "min_fitted_ctx_tokens" in metrics:
        min_ctx = int(metrics.get("min_fitted_ctx_tokens") or M6_MIN_FITTED_CTX_TOKENS)
        got_ctx = metrics.get("fitted_ctx_tokens")
        if type(got_ctx) is not int or got_ctx < min_ctx:
            failures.append(
                f"{case_id}: fitted_ctx_tokens={got_ctx!r} < near-1M floor {min_ctx}"
            )
    if "baseline_vram_mib" in metrics or "post_vram_mib" in metrics:
        b_vram = _finite_num(metrics.get("baseline_vram_mib"))
        p_vram = _finite_num(metrics.get("post_vram_mib"))
        if b_vram is None or b_vram <= 0.0 or p_vram is None or p_vram <= 0.0:
            failures.append(
                f"{case_id}: invalid VRAM measurement (baseline_vram_mib={metrics.get('baseline_vram_mib')!r}, "
                f"post_vram_mib={metrics.get('post_vram_mib')!r})"
            )
    elastic_moe_active = bool(metrics.get("elastic_moe_active", True))
    if "baseline_live_slots" in metrics and "post_live_slots" in metrics:
        b_slots = metrics["baseline_live_slots"]
        p_slots = metrics["post_live_slots"]
        if (
            type(b_slots) is not int
            or type(p_slots) is not int
            or b_slots < 0
            or (elastic_moe_active and b_slots <= 0)
        ):
            failures.append(
                f"{case_id}: invalid live_slots (baseline={b_slots!r}, post={p_slots!r}; expected > 0)"
            )
        elif p_slots != b_slots:
            failures.append(
                f"{case_id}: live_slots did not recover exactly ({b_slots} -> {p_slots})"
            )
    if "baseline_direct_experts" in metrics and "post_direct_experts" in metrics:
        b_dir = metrics["baseline_direct_experts"]
        p_dir = metrics["post_direct_experts"]
        if (
            type(b_dir) is not int
            or type(p_dir) is not int
            or b_dir < 0
            or (elastic_moe_active and b_dir <= 0)
        ):
            failures.append(
                f"{case_id}: invalid direct_experts (baseline={b_dir!r}, post={p_dir!r}; expected > 0)"
            )
        elif p_dir != b_dir:
            failures.append(
                f"{case_id}: direct_experts did not recover exactly ({b_dir} -> {p_dir})"
            )
    if "baseline_decode_tok_s" in metrics and "post_decode_tok_s" in metrics:
        b_dec = _finite_num(metrics["baseline_decode_tok_s"])
        p_dec = _finite_num(metrics["post_decode_tok_s"])
        if b_dec is None or b_dec <= 0.0 or p_dec is None or p_dec < b_dec * pol["min_decode_ratio"]:
            failures.append(
                f"{case_id}: post_decode_tok_s={p_dec} < {pol['min_decode_ratio']:.2f}x baseline ({b_dec})"
            )
    if "live_graph_inst_count" in metrics:
        lgi = metrics["live_graph_inst_count"]
        if type(lgi) is not int or lgi != 0:
            failures.append(
                f"{case_id}: live_graph_inst_count={lgi!r} != 0"
            )

    if "disk_tmp_files_remaining" in metrics and metrics["disk_tmp_files_remaining"] is not None:
        if type(metrics["disk_tmp_files_remaining"]) is not int or metrics["disk_tmp_files_remaining"] > 0:
            failures.append(
                f"{case_id}: disk_tmp_files_remaining={metrics['disk_tmp_files_remaining']!r} > 0"
            )
    if "admin_control_cycles" in metrics and metrics["admin_control_cycles"] is not None:
        if type(metrics["admin_control_cycles"]) is not int or metrics["admin_control_cycles"] <= 0:
            failures.append(f"{case_id}: admin_control_cycles={metrics['admin_control_cycles']!r} <= 0")

    if "is_wddm" in metrics and metrics["is_wddm"] is not True:
        failures.append(f"{case_id}: is_wddm={metrics['is_wddm']!r} (expected True)")
    if "vmm_ram_parking" in metrics and metrics["vmm_ram_parking"] is not False:
        failures.append(f"{case_id}: vmm_ram_parking={metrics['vmm_ram_parking']!r} (expected False)")
    if (
        "host_pin_limit_bytes" in metrics
        and "host_ram_total_bytes" in metrics
        and metrics["host_pin_limit_bytes"] is not None
        and metrics["host_ram_total_bytes"] is not None
    ):
        pin_lim = metrics["host_pin_limit_bytes"]
        ram_tot = metrics["host_ram_total_bytes"]
        os_res = metrics.get("os_reserve_bytes")
        if type(pin_lim) is not int or type(ram_tot) is not int or (os_res is not None and type(os_res) is not int):
            failures.append(
                f"{case_id}: invalid host_pin_limit_bytes/host_ram_total_bytes types "
                f"({pin_lim!r}, {ram_tot!r}, {os_res!r})"
            )
        else:
            cap = compute_wddm_pin_cap_bytes(ram_tot, int(os_res or 0))
            if ram_tot <= 0 or cap <= 0 or pin_lim <= 0 or pin_lim > cap:
                failures.append(
                    f"{case_id}: host_pin_limit_bytes={pin_lim} exceeds 50%-OS_reserve cap {cap}"
                )
    if (
        "dedicated_vram_used_bytes" in metrics
        and "physical_vram_bytes" in metrics
        and metrics["dedicated_vram_used_bytes"] is not None
        and metrics["physical_vram_bytes"] is not None
    ):
        ded = metrics["dedicated_vram_used_bytes"]
        phys = metrics["physical_vram_bytes"]
        if type(ded) is not int or type(phys) is not int or phys <= 0 or ded <= 0 or ded > phys:
            failures.append(
                f"{case_id}: dedicated_vram_used_bytes={ded!r} exceeds physical_vram_bytes={phys!r}"
            )
    if "tdr_or_304_crashes" in metrics and metrics["tdr_or_304_crashes"] is not None:
        tdr = metrics["tdr_or_304_crashes"]
        if type(tdr) is not int or tdr > 0:
            failures.append(f"{case_id}: tdr_or_304_crashes={tdr!r} > 0")

    if "soak_gpu0" in metrics or "soak_gpu1" in metrics:
        for gkey in ("soak_gpu0", "soak_gpu1"):
            sdoc = metrics.get(gkey)
            if not isinstance(sdoc, dict) or not bool(sdoc.get("passed", False)):
                failures.append(f"{case_id}: {gkey} failed: {sdoc.get('failures') if isinstance(sdoc, dict) else 'missing'}")
    if "cross_gpu_exhausted_count" in metrics and metrics["cross_gpu_exhausted_count"] is not None:
        exh = metrics["cross_gpu_exhausted_count"]
        if type(exh) is not int or exh > 0:
            failures.append(f"{case_id}: cross_gpu_exhausted_count={exh!r} > 0")
    if "bit_exact_parity" in metrics and metrics["bit_exact_parity"] is not True:
        failures.append(f"{case_id}: bit_exact_parity is False across GPU 0 and GPU 1")

    return failures


def evaluate_vram_budget_ladder(case_id: str, rungs: Any) -> list[str]:
    """Verify M5 VRAM budget ladder: budget cap, strict monotonicity, 0 floor-collapse, 0 tier_host_disabled."""
    if not isinstance(rungs, list) or len(rungs) < 2:
        return [f"{case_id}: ladder_rungs requires >= 2 measured budgets"]
    failures: list[str] = []
    prev: dict[str, Any] | None = None
    for rung in rungs:
        if not isinstance(rung, dict):
            failures.append(f"{case_id}: invalid ladder rung entry")
            continue
        b_gb = _finite_num(rung.get("budget_gb"))
        if b_gb is None or b_gb <= 0.0:
            failures.append(f"{case_id}: invalid rung budget_gb={rung.get('budget_gb')!r}")
            continue
        b_bytes = int(rung.get("budget_bytes") or round(b_gb * (1024 ** 3)))
        nvml_b = rung.get("nvml_process_vram_bytes")
        if type(nvml_b) is not int or nvml_b <= 0 or nvml_b > b_bytes:
            failures.append(
                f"{case_id}: budget {b_gb}GB nvml_process_vram_bytes={nvml_b} exceeds budget_bytes={b_bytes}"
            )
        ctx = rung.get("fitted_ctx_tokens")
        slots = rung.get("live_moe_slots")
        static_res = bool(rung.get("static_resident", False))
        dec = _finite_num(rung.get("decode_tok_s"))
        batch = rung.get("max_batch_slots")
        if (
            type(ctx) is not int or ctx <= 0
            or (not static_res and (type(slots) is not int or slots <= 0))
            or (static_res and (type(slots) is not int or slots < 0))
            or dec is None or dec <= 0.0
            or type(batch) is not int or batch < 1
            or bool(rung.get("floor_collapsed", False))
        ):
            failures.append(
                f"{case_id}: budget {b_gb}GB floor-collapse or invalid capacity "
                f"(ctx={ctx}, slots={slots}, dec={dec}, batch={batch})"
            )
            continue
        r_warns = [str(w) for w in (rung.get("perf_warns") or [])]
        if any("tier_host_disabled" in w for w in r_warns):
            failures.append(f"{case_id}: budget {b_gb}GB emitted forbidden tier_host_disabled warning")
        if prev is not None:
            prev_gb = float(prev["budget_gb"])
            if b_gb <= prev_gb:
                failures.append(
                    f"{case_id}: duplicate or non-strictly-increasing budget_gb ({prev_gb}GB -> {b_gb}GB)"
                )
            else:
                if ctx < int(prev["fitted_ctx_tokens"]):
                    failures.append(
                        f"{case_id}: non-monotonic fitted_ctx_tokens ({prev['budget_gb']}GB={prev['fitted_ctx_tokens']} -> {b_gb}GB={ctx})"
                    )
                prev_static = bool(prev.get("static_resident", False))
                if prev_static and not static_res:
                    failures.append(
                        f"{case_id}: non-monotonic live_moe_slots ({prev['budget_gb']}GB=static_resident -> {b_gb}GB={slots})"
                    )
                elif not static_res and not prev_static and slots < int(prev["live_moe_slots"]):
                    failures.append(
                        f"{case_id}: non-monotonic live_moe_slots ({prev['budget_gb']}GB={prev['live_moe_slots']} -> {b_gb}GB={slots})"
                    )
                prev_kv_fmt = str(prev.get("kv_format") or "").strip().lower()
                cur_kv_fmt = str(rung.get("kv_format") or "").strip().lower()
                upgraded_to_sealed = (
                    bool(prev_kv_fmt)
                    and not prev_kv_fmt.startswith("seal")
                    and cur_kv_fmt.startswith("seal")
                    and ctx > int(prev["fitted_ctx_tokens"])
                )
                min_dec_ratio = 0.90 if upgraded_to_sealed else 0.95
                if dec < float(prev["decode_tok_s"]) * min_dec_ratio:
                    failures.append(
                        f"{case_id}: non-monotonic decode_tok_s ({prev['budget_gb']}GB={prev['decode_tok_s']:.2f} -> {b_gb}GB={dec:.2f} < {min_dec_ratio:.2f}x)"
                    )
                if batch < int(prev["max_batch_slots"]):
                    failures.append(
                        f"{case_id}: non-monotonic max_batch_slots ({prev['budget_gb']}GB={prev['max_batch_slots']} -> {b_gb}GB={batch})"
                    )
        prev = rung
    return failures


def _baseline_errors(
    baseline_doc: dict[str, Any],
    policy_override: dict[str, float] | None = None,
    *,
    allow_empty_cases: bool = False,
) -> list[str]:
    if not isinstance(baseline_doc, dict) or type(baseline_doc.get("schema_version")) is not int:
        return ["invalid baseline schema_version"]
    if baseline_doc["schema_version"] != SCHEMA_VERSION:
        return [f"baseline schema_version={baseline_doc['schema_version']!r} != {SCHEMA_VERSION}"]
    if baseline_doc.get("dry_run"):
        return ["baseline JSON was produced by --dry-run (refusing non-measured baseline)"]
    base_cases = baseline_doc.get("cases")
    if not isinstance(base_cases, dict):
        return ["baseline JSON missing non-empty 'cases' object"]
    if not base_cases:
        base_tt = baseline_doc.get("truetok_models")
        if not (allow_empty_cases and isinstance(base_tt, dict) and base_tt):
            return ["baseline JSON missing non-empty 'cases' object"]
    if any(not isinstance(cid, str) or not cid.strip() for cid in base_cases):
        return ["invalid baseline case ID"]
    policy = baseline_doc.get("ratchet_policy", {})
    if not isinstance(policy, dict):
        return ["invalid baseline ratchet_policy"]
    try:
        merge_ratchet_policy(policy, policy_override)
    except ValueError as exc:
        return [str(exc)]

    return []


def _verify_rate_exempt_hwm(
    hwm_row: dict[str, Any], cur: dict[str, Any], pol: dict[str, float],
) -> bool:
    """True when HWM verify_rounds_s is lower only because cur emits more tokens/round at >=HWM decode_tok_s."""
    if _verify_rate_exempt_plain_baseline(hwm_row, cur):
        return True
    hwm_dec = _finite_num(hwm_row.get("decode_tok_s"))
    cur_dec = _finite_num(cur.get("decode_tok_s"))
    hwm_acc = _finite_num(hwm_row.get("verify_rounds_s_accept_rate"))
    if hwm_acc is None:
        hwm_acc = _finite_num(hwm_row.get("accept_rate"))
    cur_acc = _finite_num(cur.get("accept_rate"))
    return (
        hwm_dec is not None and hwm_dec > 0.0
        and cur_dec is not None and cur_dec >= hwm_dec * pol["min_hwm_ratio"]
        and hwm_acc is not None and cur_acc is not None and cur_acc > hwm_acc
    )


def _compare_hwm_row(
    cid: str,
    hwm_row: dict[str, Any],
    cur: dict[str, Any],
    pol: dict[str, float],
    row_tags: dict[str, Any],
    default_tag: str,
) -> list[str]:
    failures: list[str] = []
    for key, _, _ in RATIO_METRICS:
        if key not in hwm_row:
            continue
        hwm_v = _finite_num(hwm_row.get(key))
        if hwm_v is None or hwm_v <= 0.0:
            failures.append(f"{cid}: invalid HWM {key}={hwm_row.get(key)!r}")
            continue
        if key == "verify_rounds_s" and _verify_rate_exempt_hwm(hwm_row, cur, pol):
            continue
        ratio = pol["min_ctx_ratio"] if key == "fitted_ctx_tokens" else pol["min_hwm_ratio"]
        floor = hwm_v * ratio
        cur_v = _finite_num(cur.get(key))
        if cur_v is None or cur_v < floor:
            win_tag = str(row_tags.get(key) or default_tag)
            failures.append(
                f"{cid}: {key}={cur.get(key)!r} below HWM({win_tag}) floor {floor:.4f}"
            )
    if isinstance(hwm_row.get("sub_cases"), dict) and isinstance(cur.get("sub_cases"), dict):
        sub_tags = row_tags.get("sub_cases") if isinstance(row_tags.get("sub_cases"), dict) else {}
        for sub_k, sub_h in hwm_row["sub_cases"].items():
            sub_c = cur["sub_cases"].get(sub_k)
            if isinstance(sub_h, dict) and isinstance(sub_c, dict):
                failures.extend(
                    _compare_hwm_row(
                        f"{cid}/{sub_k}",
                        sub_h,
                        sub_c,
                        pol,
                        sub_tags.get(sub_k) if isinstance(sub_tags.get(sub_k), dict) else {},
                        default_tag,
                    )
                )
    return failures


def compare_against_baselines(
    current_cases: dict[str, dict[str, Any]],
    prev_doc: dict[str, Any] | None,
    hwm_doc: dict[str, Any] | None = None,
    policy_override: dict[str, float] | None = None,
    *,
    allow_hwm_reset_reason: str | None = None,
    require_all_baseline_cases: bool = True,
    require_baseline_truetok: bool = False,
) -> list[str]:
    """Compare current run results against previous-tag and series HWM baselines (fail closed)."""
    if allow_hwm_reset_reason is not None and not allow_hwm_reset_reason.strip():
        return ["--allow-hwm-reset requires a non-empty reason"]
    if prev_doc is not None:
        errors = _baseline_errors(prev_doc, policy_override)
        if errors:
            return errors
    hwm_active = hwm_doc is not None and not (allow_hwm_reset_reason and allow_hwm_reset_reason.strip())
    if hwm_active:
        if not isinstance(hwm_doc, dict) or not isinstance(hwm_doc.get("cases"), dict) or not hwm_doc["cases"]:
            return ["invalid HWM baseline document"]
    try:
        pol = merge_ratchet_policy(
            prev_doc.get("ratchet_policy") if isinstance(prev_doc, dict) else None,
            policy_override,
            extra_baseline_policies=(
                hwm_doc.get("ratchet_policy") if isinstance(hwm_doc, dict) else None,
            ),
        )
    except ValueError as exc:
        return [str(exc)]

    failures: list[str] = []
    if prev_doc is not None:
        base_cases = prev_doc["cases"]
        compared = 0
        for cid, b in base_cases.items():
            if cid not in current_cases:
                if require_all_baseline_cases:
                    failures.append(f"{cid}: present in baseline but missing from current run")
                continue
            cur = current_cases[cid]
            if isinstance(cur, dict) and cur.get("status") == "SKIPPED":
                if require_all_baseline_cases:
                    failures.append(f"{cid}: present in baseline but skipped in current run")
                continue
            compared += 1
            if (require_baseline_truetok and cid == "E1_mem_leak_and_quality" and
                    "truetok_pass_rates" not in b and "truetok_core_score" not in b):
                failures.append(
                    f"{cid}: baseline missing truetok_pass_rates (refusing silent quality skip)"
                )
            failures.extend(_compare_row(cid, b, cur, pol, require_rates=cid in PERFORMANCE_CASES))
        if not compared:
            failures.append("baseline comparison matched 0 executed cases")

    if hwm_active and hwm_doc is not None:
        hwm_cases = hwm_doc["cases"]
        hwm_tags = hwm_doc.get("hwm_tags") if isinstance(hwm_doc.get("hwm_tags"), dict) else {}
        default_tag = str(hwm_doc.get("tag") or "hwm")
        hwm_compared = 0
        for cid, cur in current_cases.items():
            h_row = hwm_cases.get(cid)
            if not isinstance(h_row, dict) or not isinstance(cur, dict) or cur.get("status") == "SKIPPED":
                continue
            hwm_compared += 1
            row_tags = hwm_tags.get(cid) if isinstance(hwm_tags.get(cid), dict) else {}
            failures.extend(_compare_hwm_row(cid, h_row, cur, pol, row_tags, default_tag))
        if hwm_compared == 0:
            failures.append("HWM comparison matched 0 overlapping executed cases")

    return failures


def compare_against_baseline(
    current_cases: dict[str, dict[str, Any]],
    baseline_doc: dict[str, Any],
    policy_override: dict[str, float] | None = None,
    *,
    require_all_baseline_cases: bool = True,
) -> list[str]:
    """Compare current run results against a previous-tag baseline JSON (fail closed)."""
    return compare_against_baselines(
        current_cases,
        baseline_doc,
        None,
        policy_override,
        require_all_baseline_cases=require_all_baseline_cases,
    )


_GRAPH_REPLAYS_RE = re.compile(r"\breplays=(\d+)\b")


def _graph_replay_count(val: Any) -> int:
    if not isinstance(val, str):
        return 0
    m = _GRAPH_REPLAYS_RE.search(val)
    return int(m.group(1)) if m else 0


def _verify_rate_exempt_plain_baseline(b: dict[str, Any], cur: dict[str, Any]) -> bool:
    """True when baseline verify_rounds_s mixed >=20% plain M=1 decode steps that cur eliminated while beating decode_tok_s & accept_rate."""
    b_rounds = _finite_num(b.get("spec_rounds"))
    if b_rounds is None or b_rounds <= 0:
        return False
    b_plain = _graph_replay_count(b.get("decode_graph"))
    if b_plain < 2 or (b_plain / b_rounds) < 0.20:
        return False
    cur_plain = _graph_replay_count(cur.get("decode_graph"))
    if cur_plain >= b_plain:
        return False
    b_dec, c_dec = _finite_num(b.get("decode_tok_s")), _finite_num(cur.get("decode_tok_s"))
    b_acc, c_acc = _finite_num(b.get("accept_rate")), _finite_num(cur.get("accept_rate"))
    return (
        b_dec is not None and c_dec is not None and c_dec >= b_dec
        and b_acc is not None and c_acc is not None and c_acc > b_acc
    )


def _compare_row(
    cid: str, b: dict[str, Any], cur: dict[str, Any], pol: dict[str, float], *, require_rates: bool,
) -> list[str]:
    failures = _measurement_errors(f"{cid} baseline", b, require_rates=require_rates)
    failures.extend(_measurement_errors(cid, cur, require_rates=require_rates))
    if failures:
        return failures
    for key in WORKLOAD_KEYS:
        if key not in b:
            continue
        if key == "requested_slots" and cid in BATCH_MATRIX_CASE_IDS:
            cur_val = cur.get(key)
            if type(cur_val) is not int or cur_val < b[key]:
                failures.append(f"{cid}: {key}={cur_val!r} regressed below baseline {b[key]!r}")
            continue
        if cur.get(key) != b[key]:
            failures.append(f"{cid}: {key}={cur.get(key)!r} differs from baseline {b[key]!r}")
    exempt_verify = _verify_rate_exempt_plain_baseline(b, cur)
    floors = {
        key: b[key] * pol[ratio_key]
        for key, _, ratio_key in RATIO_METRICS
        if key in b and not (key == "verify_rounds_s" and exempt_verify)
    }
    if "accept_rate" in b:
        floors["accept_rate"] = b["accept_rate"] + pol["min_accept_delta"]
    if "truetok_core_score" in b:
        floors["truetok_core_score"] = b["truetok_core_score"] - pol["max_truetok_drop"]
    if "truetok_pass_rates" in b:
        failures.extend(_compare_truetok_row(cid, b, cur, pol["max_truetok_drop"]))
    if "moe_slot_floor" in b:
        floors["moe_resident_slots"] = b["moe_slot_floor"]
    if cid in ("B1_tight_20g_qwen4", "B2_tight_12g_qwen4"):
        floors.update({key: b[key] for key in POOL_FIELDS if key in b})
    for key, floor in floors.items():
        if key not in cur or cur[key] < floor:
            failures.append(f"{cid}: {key}={cur.get(key)!r} below baseline floor {floor:.4f}")
    if "decode_tok_s" in b and "sub_cases" in b:
        subs = b["sub_cases"]
        actual = cur.get("sub_cases")
        if not isinstance(subs, dict) or not subs or not isinstance(actual, dict) or actual.keys() != subs.keys():
            failures.append(f"{cid}: missing or mismatched sub_cases")
        else:
            for key, row in subs.items():
                failures.extend(_compare_row(f"{cid}/{key}", row, actual[key], pol, require_rates=True))
    return failures


_GPU_NAME_NOISE_TOKENS: frozenset[str] = frozenset({
    "nvidia", "geforce", "corporation", "corp",
    "workstation", "edition", "gpu", "pcie", "generation",
})
_GPU_SKU_VARIANT_RE = re.compile(r"\b(?:laptop|mobile|ti|super|d)\b")


def _slugify_gpu_name(name: str) -> str:
    raw = name.strip().lower()
    if not raw or raw == "unknown":
        return ""
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", raw) if tok and tok not in _GPU_NAME_NOISE_TOKENS]
    if not tokens:
        tokens = [tok for tok in re.split(r"[^a-z0-9]+", raw) if tok]
    return "".join(tokens)


def detect_gpu_tag(hardware: dict[str, Any] | None) -> str:
    """Map hardware metadata (real gpu_name, or cc arch fallback) to canonical baseline GPU tag without SKU aliasing."""
    hw = hardware if isinstance(hardware, dict) else {}
    name = str(hw.get("gpu_name") or "").strip().lower()
    cc = str(hw.get("cc") or "").lower().strip()
    if name and name != "unknown":
        if "pro 6000" in name or "pro6000" in name:
            return "pro6000"
        if "rtx 6000" in name and "ada" not in name:
            return "pro6000"
        if not _GPU_SKU_VARIANT_RE.search(name):
            if re.search(r"\b5090\b", name):
                return "5090"
            if re.search(r"\b4090\b", name):
                return "4090"
            if re.search(r"\b3090\b", name):
                return "3090"
        slug = _slugify_gpu_name(name)
        if slug:
            return slug
    if cc and cc != "unknown":
        return cc.replace("_", "")
    return "unknown"


def _baseline_version_key(stem: str, doc: dict[str, Any]) -> tuple[int, int, int]:
    tag = str(doc.get("tag") or "").strip()
    for candidate in (tag, stem):
        m = BASELINE_VERSION_RE.match(candidate)
        if not m:
            continue
        if m.group(2) is not None:
            return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))
        digits = m.group(1)
        if len(digits) == 3:
            return (int(digits[0]), int(digits[1]), int(digits[2]))
        if len(digits) == 2:
            return (int(digits[0]), int(digits[1]), 0)
        return (int(digits), 0, 0)
    return (0, 0, 0)


def discover_latest_baseline(
    baseline_dir: Path,
    hardware: dict[str, Any] | None,
) -> Path | None:
    """Auto-select the latest non-dry-run pinned v*_release_gate_<gpu_tag>_*.json in baseline_dir."""
    if not baseline_dir.is_dir():
        return None
    gpu_tag = detect_gpu_tag(hardware)
    if gpu_tag == "unknown":
        return None
    tokens = set(_accepted_gpu_tokens(gpu_tag))
    patterns = [f"v*_release_gate_{tok}_*.json" for tok in sorted(tokens)]

    candidates: list[tuple[tuple[int, int, int], str, float, str, Path]] = []
    seen: set[Path] = set()
    for pat in patterns:
        for path in baseline_dir.glob(pat):
            if not path.is_file() or path in seen or path.name.lower().endswith(".truetok.json"):
                continue
            seen.add(path)
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(doc, dict) or doc.get("dry_run"):
                continue
            if type(doc.get("schema_version")) is not int or doc["schema_version"] != SCHEMA_VERSION:
                continue
            cases = doc.get("cases")
            if not isinstance(cases, dict) or not cases:
                continue
            ver = _baseline_version_key(path.stem, doc)
            rec_utc = str(doc.get("recorded_utc") or "")
            mtime = path.stat().st_mtime
            candidates.append((ver, rec_utc, mtime, path.name, path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)
    return candidates[0][4]


def parse_series_prefix(series_prefix: str) -> tuple[int, int]:
    raw = str(series_prefix or "").strip()
    m = SERIES_PREFIX_RE.match(raw)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    m2 = BASELINE_VERSION_RE.match(raw)
    if m2:
        if m2.group(2) is not None:
            return (int(m2.group(1)), int(m2.group(2)))
        digits = m2.group(1)
        if len(digits) >= 2:
            return (int(digits[0]), int(digits[1]))
    raise ValueError(f"invalid series_prefix: {series_prefix!r}")


def extract_series_prefix(tag: str) -> str | None:
    try:
        maj, min_ = parse_series_prefix(tag)
        return f"v{maj}.{min_}"
    except ValueError:
        return None


def _canonical_gpu_tag(gpu_tag: str) -> str:
    raw = str(gpu_tag or "").strip().lower()
    if not raw or raw == "unknown":
        return "unknown"
    for canon, aliases in _GPU_TOKEN_ALIASES.items():
        if raw in aliases:
            return canon
    detected = detect_gpu_tag({"gpu_name": raw, "cc": raw})
    return detected if detected != "unknown" else raw


def _accepted_gpu_tokens(gpu_tag: str) -> frozenset[str]:
    raw = str(gpu_tag or "").strip().lower()
    canon = _canonical_gpu_tag(raw)
    return _GPU_TOKEN_ALIASES.get(canon, frozenset()) | {raw, canon}


def _aggregate_hwm_row(
    target_row: dict[str, Any],
    target_tags: dict[str, Any],
    src_row: dict[str, Any],
    doc_tag: str,
) -> None:
    for key, _, _ in RATIO_METRICS:
        v = _finite_num(src_row.get(key))
        if v is None or v <= 0.0:
            continue
        cur_best = _finite_num(target_row.get(key))
        if cur_best is None or v > cur_best:
            target_row[key] = src_row[key]
            target_tags[key] = doc_tag
            if key == "verify_rounds_s":
                acc = _finite_num(src_row.get("accept_rate"))
                if acc is not None:
                    target_row["verify_rounds_s_accept_rate"] = acc
                else:
                    target_row.pop("verify_rounds_s_accept_rate", None)
    if isinstance(src_row.get("sub_cases"), dict):
        sub_out = target_row.setdefault("sub_cases", {})
        sub_tags = target_tags.setdefault("sub_cases", {})
        for sub_k, sub_v in src_row["sub_cases"].items():
            if isinstance(sub_v, dict):
                _aggregate_hwm_row(
                    sub_out.setdefault(sub_k, {}),
                    sub_tags.setdefault(sub_k, {}),
                    sub_v,
                    doc_tag,
                )


def discover_hwm_baseline(
    baseline_dir: Path,
    gpu_tag: str,
    series_prefix: str,
) -> dict[str, Any] | None:
    """Scan baseline_dir for exact gpu_tag + v<major>.<minor>.* HWM; fail closed on corrupt JSON."""
    target_series = parse_series_prefix(series_prefix)
    raw_gpu = str(gpu_tag or "").strip().lower()
    if not raw_gpu or raw_gpu == "unknown":
        raise ValueError(f"invalid gpu_tag for HWM discovery: {gpu_tag!r}")
    if not baseline_dir.is_dir():
        return None

    target_canon = _canonical_gpu_tag(raw_gpu)
    accepted_tokens = _accepted_gpu_tokens(raw_gpu)
    series_norm = f"v{target_series[0]}.{target_series[1]}"

    matched_docs: list[tuple[tuple[int, int, int], str, str, Path, dict[str, Any]]] = []
    for path in sorted(baseline_dir.glob("*.json")):
        if not path.is_file() or path.name.lower().endswith(".truetok.json"):
            continue
        if "_release_gate_" not in path.stem.lower():
            continue
        tokens = [t for t in re.split(r"[_-]+", path.stem.lower()) if t]
        if not any(tok in accepted_tokens for tok in tokens):
            continue
        if BASELINE_VERSION_RE.match(path.stem):
            stem_ver = _baseline_version_key(path.stem, {})
            if stem_ver[:2] != target_series:
                continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"corrupt baseline JSON {path}: {exc}") from exc
        if not isinstance(doc, dict):
            raise ValueError(f"corrupt baseline JSON {path}: expected JSON object")
        if doc.get("dry_run"):
            continue
        if type(doc.get("schema_version")) is not int or doc["schema_version"] != SCHEMA_VERSION:
            raise ValueError(f"invalid schema_version in baseline JSON {path}")
        ver = _baseline_version_key(path.stem, doc)
        if ver[:2] != target_series:
            continue
        hw = doc.get("hardware")
        if isinstance(hw, dict):
            doc_gpu = detect_gpu_tag(hw)
            if doc_gpu != "unknown" and doc_gpu != target_canon:
                continue
        cases = doc.get("cases")
        if not isinstance(cases, dict) or not cases:
            raise ValueError(f"corrupt baseline JSON {path}: missing non-empty 'cases' object")
        rec_utc = str(doc.get("recorded_utc") or "")
        matched_docs.append((ver, rec_utc, path.name, path, doc))

    if not matched_docs:
        return None

    matched_docs.sort(key=lambda item: (item[0], item[1], item[2]))
    hwm_cases: dict[str, dict[str, Any]] = {}
    hwm_tags: dict[str, dict[str, Any]] = {}
    policy_sources: list[dict[str, Any] | None] = []
    sources: list[str] = []
    source_tags: list[str] = []

    for _ver, _rec, _name, path, doc in matched_docs:
        doc_tag = str(doc.get("tag") or path.stem)
        sources.append(str(path))
        source_tags.append(doc_tag)
        policy_sources.append(doc.get("ratchet_policy") if isinstance(doc.get("ratchet_policy"), dict) else None)
        for cid, row in doc["cases"].items():
            if not isinstance(row, dict) or row.get("status") in ("SKIPPED", "PLANNED", "ERROR"):
                continue
            _aggregate_hwm_row(
                hwm_cases.setdefault(cid, {}),
                hwm_tags.setdefault(cid, {}),
                row,
                doc_tag,
            )

    hwm_cases = {cid: row for cid, row in hwm_cases.items() if row}
    hwm_tags = {cid: hwm_tags[cid] for cid in hwm_cases}
    merged_pol = merge_ratchet_policy(
        policy_sources[0] if policy_sources else None,
        None,
        extra_baseline_policies=tuple(policy_sources[1:]),
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "tag": f"{series_norm}-hwm",
        "series_prefix": series_norm,
        "gpu_tag": raw_gpu,
        "sources": sources,
        "source_tags": source_tags,
        "ratchet_policy": merged_pol,
        "cases": hwm_cases,
        "hwm_tags": hwm_tags,
    }


def format_baseline_comparison_table(
    current_cases: dict[str, dict[str, Any]],
    baseline_doc: dict[str, Any] | None,
    policy_override: dict[str, float] | None = None,
    *,
    hwm_doc: dict[str, Any] | None = None,
) -> str:
    """Format a markdown comparison table against previous-tag and optional series HWM baselines."""
    if baseline_doc is not None:
        errors = _baseline_errors(baseline_doc, policy_override)
        if errors:
            return "\n".join(errors)
    pol = merge_ratchet_policy(
        baseline_doc.get("ratchet_policy") if isinstance(baseline_doc, dict) else None,
        policy_override,
        extra_baseline_policies=(
            hwm_doc.get("ratchet_policy") if isinstance(hwm_doc, dict) else None,
        ),
    )

    if hwm_doc is not None:
        prev_cases = baseline_doc["cases"] if isinstance(baseline_doc, dict) else {}
        prev_tag = str(baseline_doc.get("tag") or "prev") if isinstance(baseline_doc, dict) else "-"
        hwm_cases = hwm_doc.get("cases") if isinstance(hwm_doc.get("cases"), dict) else {}
        hwm_tags = hwm_doc.get("hwm_tags") if isinstance(hwm_doc.get("hwm_tags"), dict) else {}
        hwm_default = str(hwm_doc.get("tag") or "hwm")
        lines = [
            "| Case | Metric | HWM (tag) | PREV (tag) | AFTER | vs PREV | vs HWM | Status |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
        for cid, cur in current_cases.items():
            if not isinstance(cur, dict) or cur.get("status") == "SKIPPED":
                continue
            b = prev_cases.get(cid) if isinstance(prev_cases.get(cid), dict) else {}
            h = hwm_cases.get(cid) if isinstance(hwm_cases.get(cid), dict) else {}
            htags = hwm_tags.get(cid) if isinstance(hwm_tags.get(cid), dict) else {}
            for key, label, ratio_key in RATIO_METRICS:
                prev_v = _finite_num(b.get(key))
                hwm_v = _finite_num(h.get(key))
                if (prev_v is None or prev_v <= 0.0) and (hwm_v is None or hwm_v <= 0.0):
                    continue
                cur_v = _finite_num(cur.get(key)) or 0.0
                hwm_cell = (
                    f"{hwm_v:.1f} ({htags.get(key) or hwm_default})"
                    if hwm_v is not None and hwm_v > 0.0
                    else "-"
                )
                prev_cell = f"{prev_v:.1f} ({prev_tag})" if prev_v is not None and prev_v > 0.0 else "-"
                vs_prev = f"{((cur_v - prev_v) / prev_v) * 100.0:+.1f}%" if prev_v and prev_v > 0.0 else "-"
                vs_hwm = f"{((cur_v - hwm_v) / hwm_v) * 100.0:+.1f}%" if hwm_v and hwm_v > 0.0 else "-"
                prev_exempt = (key == "verify_rounds_s" and _verify_rate_exempt_plain_baseline(b, cur))
                hwm_exempt = (key == "verify_rounds_s" and _verify_rate_exempt_hwm(h, cur, pol))
                prev_ok = prev_exempt or (prev_v is None or prev_v <= 0.0) or cur_v >= prev_v * pol[ratio_key]
                hwm_ratio = pol["min_ctx_ratio"] if key == "fitted_ctx_tokens" else pol["min_hwm_ratio"]
                hwm_ok = hwm_exempt or (hwm_v is None or hwm_v <= 0.0) or cur_v >= hwm_v * hwm_ratio
                status = "PASS" if (prev_ok and hwm_ok) else "FAIL"
                lines.append(
                    f"| `{cid}` | {label} | {hwm_cell} | {prev_cell} | {cur_v:.1f} | {vs_prev} | {vs_hwm} | {status} |"
                )
        if len(lines) == 2:
            lines.append("| (none) | - | - | - | - | - | - | - |")
        return "\n".join(lines)

    assert baseline_doc is not None
    base_cases = baseline_doc["cases"]
    base_tag = str(baseline_doc.get("tag") or "baseline")
    lines = [
        f"| Case | Metric | BEFORE ({base_tag}) | AFTER | Delta % | Status |",
        "| :--- | :--- | ---: | ---: | ---: | :--- |",
    ]
    for cid, cur in current_cases.items():
        b = base_cases.get(cid)
        if not isinstance(b, dict) or not isinstance(cur, dict) or cur.get("status") == "SKIPPED":
            continue
        for key, label, ratio_key in RATIO_METRICS:
            base_v = _finite_num(b.get(key))
            if base_v is None or base_v <= 0.0:
                continue
            cur_v = _finite_num(cur.get(key)) or 0.0
            delta_pct = ((cur_v - base_v) / base_v) * 100.0
            exempt = (key == "verify_rounds_s" and _verify_rate_exempt_plain_baseline(b, cur))
            status = "PASS" if (exempt or cur_v >= base_v * pol[ratio_key]) else "FAIL"
            lines.append(
                f"| `{cid}` | {label} | {base_v:.1f} | {cur_v:.1f} | {delta_pct:+.1f}% | {status} |"
            )
    if len(lines) == 2:
        lines.append("| (none) | - | - | - | - | - |")
    return "\n".join(lines)


def load_and_resolve_manifest(manifest_path: Path) -> dict[str, Path]:
    """Load checkpoint manifest JSON and expand env vars / ~ in paths."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    slots = raw.get("models", raw) if isinstance(raw, dict) else {}
    if not isinstance(slots, dict):
        raise ValueError("manifest JSON must be an object mapping model slot -> path")
    resolved: dict[str, Path] = {}
    for k, v in slots.items():
        if not isinstance(v, str) or not v.strip():
            continue
        expanded = os.path.expanduser(os.path.expandvars(v.strip()))
        resolved[str(k)] = Path(expanded)
    return resolved


def select_cases(tier: str, filter_ids: list[str] | None = None) -> list[dict[str, Any]]:
    wanted = {c.strip() for c in (filter_ids or []) if c.strip()}
    selected: list[dict[str, Any]] = []
    for spec in CASE_SPECS:
        if tier not in spec["tiers"] and not wanted:
            continue
        if wanted and spec["id"] not in wanted:
            continue
        selected.append(spec)
    return selected


def validate_manifest_for_cases(
    manifest: dict[str, Path],
    cases: list[dict[str, Any]],
    *,
    tier: str,
    allow_missing: bool,
    check_exists: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, str], list[str]]:
    """Validate required manifest slots for selected cases (fail closed in release mode)."""
    runnable: list[dict[str, Any]] = []
    skipped: dict[str, str] = {}
    errors: list[str] = []

    if tier == "release" and allow_missing:
        errors.append("--allow-missing is forbidden with --tier release (must fail closed)")
        return [], {}, errors

    for spec in cases:
        missing: list[str] = []
        for slot in spec["required_slots"]:
            p = manifest.get(slot)
            if p is None:
                missing.append(f"{slot} (not in manifest)")
            elif check_exists and not p.exists():
                missing.append(f"{slot} (missing path: {p})")
        if missing:
            reason = "missing required checkpoints: " + ", ".join(missing)
            if allow_missing and tier in ("quick", "pr"):
                skipped[spec["id"]] = reason
            else:
                errors.append(f"{spec['id']}: {reason}")
        else:
            runnable.append(spec)
    return runnable, skipped, errors


def make_reuse_prompt(target_tokens: int = 2048) -> str:
    header = "Analyze the following deterministic system audit ledger and answer the final question.\n"
    unit = "Row {i:04d}: cluster=c{c} rack=r{r} kv_pages={p} latency_us={l} checksum=0x{x:04x} status=ok.\n"
    n_rows = max(16, target_tokens // 20)
    body = "".join(
        unit.format(i=i, c=i % 4, r=i % 8, p=128 + (i % 64), l=400 + (i % 90), x=(i * 73) & 0xFFFF)
        for i in range(1, n_rows + 1)
    )
    return header + body + f"\nQuestion: State the final row number ({n_rows:04d}) and its status in one short sentence."


def write_synthetic_control_vector_gguf(path: Path, hidden: int = 2048, layers: int = 40, scale: float = 0.01) -> None:
    """Write a minimal valid GGUF v3 control vector file (F32 direction vectors)."""
    buf = bytearray()

    def put_str(s: str) -> None:
        b = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(b)))
        buf.extend(b)

    n_tensors = layers
    n_kv = 2
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, n_tensors, n_kv))

    put_str("general.architecture")
    buf.extend(struct.pack("<I", 8))
    put_str("controlvector")

    put_str("controlvector.model_hint")
    buf.extend(struct.pack("<I", 8))
    put_str("seppia_release_gate")

    row_bytes = hidden * 4
    aligned_row = ((row_bytes + 31) // 32) * 32
    offset = 0
    for layer in range(layers):
        put_str(f"direction.{layer}")
        buf.extend(struct.pack("<I", 1))
        buf.extend(struct.pack("<Q", hidden))
        buf.extend(struct.pack("<I", 0))
        buf.extend(struct.pack("<Q", offset))
        offset += aligned_row

    pad = (-len(buf)) % 32
    buf.extend(b"\x00" * pad)
    vec = struct.pack("<" + "f" * hidden, *[scale if (i % 2 == 0) else -scale for i in range(hidden)])
    row_pad = b"\x00" * (aligned_row - row_bytes)
    for _ in range(layers):
        buf.extend(vec)
        buf.extend(row_pad)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


def _read_safetensors_header(st_path: Path) -> dict[str, Any]:
    with st_path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            return {}
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len == 0 or header_len > 128 * 1024 * 1024:
            return {}
        header_raw = f.read(header_len)
        if len(header_raw) != header_len:
            return {}
    obj = json.loads(header_raw.decode("utf-8"))
    return obj if isinstance(obj, dict) else {}


def _is_language_q_proj_key(key: str) -> bool:
    if not (
        key.endswith(".self_attn.q_proj.weight")
        or key.endswith(".self_attn.q_proj.weight_packed")
        or key.endswith(".q_proj.weight")
        or key.endswith(".q_proj.weight_packed")
    ):
        return False
    segments = set(key.split("."))
    return not bool(segments & NON_LANGUAGE_PREFIX_SEGMENTS)


def _q_proj_sort_key(key: str) -> tuple[int, int, str]:
    is_self_attn = 0 if ".self_attn.q_proj." in key else 1
    m = LAYER_IDX_RE.search(key)
    layer_idx = int(m.group(1)) if m else 999999
    return (is_self_attn, layer_idx, key)


def _strip_weight_key_suffix(key: str) -> str:
    if key.endswith(".weight_packed"):
        return key[: -len(".weight_packed")]
    if key.endswith(".weight"):
        return key[: -len(".weight")]
    return key


def _dims_from_tensor_meta(key: str, meta: Any) -> tuple[int, int] | None:
    if not isinstance(meta, dict):
        return None
    shape = meta.get("shape")
    if not isinstance(shape, list) or len(shape) != 2:
        return None
    out_f = int(shape[0])
    in_raw = int(shape[1])
    if out_f <= 0 or in_raw <= 0:
        return None
    dtype = str(meta.get("dtype") or "").upper()
    in_f = in_raw * 2 if (dtype in ("U8", "UINT8") or key.endswith(".weight_packed")) else in_raw
    return in_f, out_f


def _read_config_hidden_size(model_dir: Path) -> int | None:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return None
    with contextlib.suppress(OSError, ValueError, json.JSONDecodeError):
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(cfg, dict):
            text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
            hs = text_cfg.get("hidden_size")
            if isinstance(hs, int) and hs > 0:
                return hs
    return None


def detect_q_proj_target(
    model_path: Path,
    default_prefix: str = "model.layers.0.self_attn.q_proj",
    default_hidden: int = 2048,
) -> tuple[str, int, int]:
    """Detect a real language-model q_proj stem and (in_features, out_features) from safetensors."""
    if model_path.is_dir():
        idx_path = model_path / "model.safetensors.index.json"
        if idx_path.is_file():
            with contextlib.suppress(OSError, ValueError, json.JSONDecodeError):
                idx = json.loads(idx_path.read_text(encoding="utf-8"))
                wmap = idx.get("weight_map") if isinstance(idx, dict) else None
                if isinstance(wmap, dict):
                    cands = sorted(
                        (k for k in wmap if isinstance(k, str) and _is_language_q_proj_key(k)),
                        key=_q_proj_sort_key,
                    )
                    for key in cands:
                        stem = _strip_weight_key_suffix(key)
                        shard_rel = wmap.get(key)
                        if isinstance(shard_rel, str):
                            shard_path = model_path / shard_rel
                            if shard_path.is_file():
                                with contextlib.suppress(OSError, ValueError, json.JSONDecodeError):
                                    hdr = _read_safetensors_header(shard_path)
                                    dims = _dims_from_tensor_meta(key, hdr.get(key))
                                    if dims is not None:
                                        return stem, dims[0], dims[1]
                        cfg_h = _read_config_hidden_size(model_path) or default_hidden
                        return stem, cfg_h, cfg_h

        st_files = sorted(
            p for p in model_path.glob("*.safetensors") if p.name != "adapter_model.safetensors"
        )
        for st_path in st_files:
            with contextlib.suppress(OSError, ValueError, json.JSONDecodeError):
                hdr = _read_safetensors_header(st_path)
                cands = sorted(
                    (k for k in hdr if isinstance(k, str) and _is_language_q_proj_key(k)),
                    key=_q_proj_sort_key,
                )
                for key in cands:
                    dims = _dims_from_tensor_meta(key, hdr.get(key))
                    if dims is not None:
                        return _strip_weight_key_suffix(key), dims[0], dims[1]

    elif model_path.is_file() and model_path.suffix == ".safetensors":
        with contextlib.suppress(OSError, ValueError, json.JSONDecodeError):
            hdr = _read_safetensors_header(model_path)
            cands = sorted(
                (k for k in hdr if isinstance(k, str) and _is_language_q_proj_key(k)),
                key=_q_proj_sort_key,
            )
            for key in cands:
                dims = _dims_from_tensor_meta(key, hdr.get(key))
                if dims is not None:
                    return _strip_weight_key_suffix(key), dims[0], dims[1]

    return default_prefix, default_hidden, default_hidden


def resolve_qwen36_dflash2(manifest: dict[str, Path]) -> Path | None:
    """Resolve explicit qwen36_dflash2 slot or discover a sibling Qwen3.6*DFlash* directory."""
    explicit = manifest.get("qwen36_dflash2")
    if explicit is not None and explicit.exists():
        return explicit
    base = manifest.get("qwen36_fp8_or_nvfp4")
    if base is None:
        return None
    search_dirs: list[Path] = []
    if base.parent.is_dir():
        search_dirs.append(base.parent)
    if base.is_file() and base.parent.parent.is_dir() and base.parent.parent != base.parent:
        search_dirs.append(base.parent.parent)
    for d in search_dirs:
        with contextlib.suppress(OSError):
            for entry in sorted(d.iterdir(), key=lambda p: p.name):
                if entry == base:
                    continue
                if (entry.is_dir() or entry.suffix == ".gguf") and fnmatch.fnmatch(
                    entry.name.lower(), "qwen3.6*dflash*"
                ):
                    return entry
    return None


def build_a2_args(manifest: dict[str, Path]) -> list[str]:
    """Build A2_kv_fp8_reuse CLI args using qwen36_dflash2 when present, else --drafter none."""
    dflash = resolve_qwen36_dflash2(manifest)
    drafter_args = (
        ["--drafter", "dflash2", "--drafter-path", str(dflash)]
        if dflash is not None
        else ["--drafter", "none"]
    )
    return [*drafter_args, "--quant", "kv=fp8", "--ctx", "65536", "--strict-fastpath"]


def build_b3_subcase_args() -> dict[str, list[str]]:
    """Build Mistral 5 tight-budget CLI args (MXFP4 at 24GB, Q4_K_XL at 12GB)."""
    return {
        "mxfp4_24g": [
            "--vram-budget", "24gb",
            "--spill-mode", "hybrid",
            "--ctx", "65536",
            "--kv-grow", "on",
        ],
        "q4kxl_12g": [
            "--vram-budget", "12gb",
            "--spill-mode", "auto",
            "--ctx", "65536",
            "--kv-grow", "on",
        ],
    }


def write_synthetic_lora_safetensors(
    out_dir: Path,
    *,
    tensor_prefix: str = "model.layers.0.self_attn.q_proj",
    in_features: int = 2048,
    out_features: int = 2048,
    rank: int = 8,
    zero_delta: bool = True,
) -> Path:
    """Write a minimal PEFT safetensors adapter directory (zero-delta B=0 or active small-norm B)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": rank,
        "target_modules": ["q_proj"],
        "bias": "none",
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    a_elems = rank * in_features
    b_elems = out_features * rank
    a_bytes = struct.pack("<" + "f" * a_elems, *([0.005] * a_elems))
    b_val = 0.0 if zero_delta else 0.005
    b_bytes = struct.pack("<" + "f" * b_elems, *([b_val] * b_elems))

    header_obj = {
        f"base_model.model.{tensor_prefix}.lora_A.weight": {
            "dtype": "F32",
            "shape": [rank, in_features],
            "data_offsets": [0, len(a_bytes)],
        },
        f"base_model.model.{tensor_prefix}.lora_B.weight": {
            "dtype": "F32",
            "shape": [out_features, rank],
            "data_offsets": [len(a_bytes), len(a_bytes) + len(b_bytes)],
        },
    }
    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    header_bytes += b" " * pad
    st_path = out_dir / "adapter_model.safetensors"
    with st_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(a_bytes)
        f.write(b_bytes)
    return out_dir


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout_s: float = 180.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        raw_body = b""
        try:
            raw_body = exc.read()
        except Exception:
            pass
        finally:
            try:
                exc.close()
            except Exception:
                pass
        body = raw_body.decode("utf-8", errors="replace").strip()
        msg = f"{exc.msg} | {body[:400]}" if body else exc.msg
        raise urllib.error.HTTPError(
            exc.url, exc.code, msg, exc.headers, io.BytesIO(raw_body)
        ) from None


def _chat_completion(
    base_url: str,
    prompt: str,
    max_tokens: int = 64,
    timeout_s: float = 180.0,
    cache_prompt: bool | None = None,
) -> str:
    body: dict[str, Any] = {
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if cache_prompt is not None:
        body["cache_prompt"] = cache_prompt
    obj = _http_json(
        f"{base_url}/v1/chat/completions",
        body,
        timeout_s=timeout_s,
    )
    choices = obj.get("choices") or []
    if not choices:
        raise RuntimeError(f"empty choices from {base_url}")
    msg = choices[0].get("message") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or "")
    return f"<think>{reasoning}</think>{content}" if reasoning else content


def _server_command(binary: Path, model: Path, flags: list[str], port: int) -> list[str]:
    return [str(binary), "serve", str(model), "--host", "127.0.0.1", "--port", str(port), *flags]


def _read_proc_stat(pid: int) -> tuple[str, int] | None:
    """Return (state, ppid) from /proc/<pid>/stat, or None if unavailable."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    rparen = raw.rfind(")")
    if rparen < 0:
        return None
    fields = raw[rparen + 2 :].split()
    if len(fields) < 2:
        return None
    try:
        return fields[0], int(fields[1])
    except ValueError:
        return None


def _proc_has_env_tag(pid: int, tag_bytes: bytes) -> bool:
    try:
        data = Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:
        return False
    return tag_bytes in data.split(b"\x00")


def _proc_matches_cmd(pid: int, cmd0: str) -> bool:
    if not cmd0:
        return False
    try:
        argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\x00")
    except OSError:
        return False
    if not argv or not argv[0]:
        return False
    exe = os.fsdecode(argv[0])
    return exe == cmd0 or Path(exe).name == Path(cmd0).name


def _find_managed_pids(leader: int, tag: str) -> tuple[set[int], dict[int, int]]:
    """Find all non-leader processes in leader's session, PPID tree, or env-tag cohort."""
    tag_bytes = f"_SEPPIA_GATE_PROC_TAG={tag}".encode("utf-8") if tag else b""
    ppid_map: dict[int, int] = {}
    matched: set[int] = set()
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            pid = int(entry.name)
        except ValueError:
            continue
        stat = _read_proc_stat(pid)
        if stat is None:
            continue
        state, ppid = stat
        if state == "Z":
            continue
        ppid_map[pid] = ppid
        if pid == leader:
            continue
        same_sid = False
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            same_sid = os.getsid(pid) == leader
        if same_sid or (tag_bytes and _proc_has_env_tag(pid, tag_bytes)):
            matched.add(pid)
    roots = matched | {leader}
    changed = True
    while changed:
        changed = False
        for pid, ppid in ppid_map.items():
            if pid != leader and pid not in matched and ppid in roots:
                matched.add(pid)
                roots.add(pid)
                changed = True
    return matched, ppid_map


def _signal_pid_set(pids: set[int], sig: int) -> bool:
    found = False
    use_pidfd = hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal")
    for pid in sorted(pids):
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            if use_pidfd:
                handle = os.pidfd_open(pid)
                try:
                    signal.pidfd_send_signal(handle, sig)
                    found = True
                finally:
                    os.close(handle)
            else:
                os.kill(pid, sig)
                found = True
    return found


def _wait_pids_exit(pids: set[int], timeout_s: float) -> set[int]:
    """Wait up to timeout_s for all PIDs to terminate; return still-live PIDs."""
    remaining = set(pids)
    deadline = time.monotonic() + max(0.0, timeout_s)
    while remaining:
        alive: set[int] = set()
        for pid in remaining:
            stat = _read_proc_stat(pid)
            if stat is not None and stat[0] != "Z":
                alive.add(pid)
        remaining = alive
        if not remaining or time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    return remaining


def _signal_children(leader: int, sig: int, tag: str = "") -> bool:
    pids, _ = _find_managed_pids(leader, tag)
    return _signal_pid_set(pids, sig)


@contextlib.contextmanager
def logged_process(
    cmd: list[str],
    log_path: Path,
    *,
    prefix: tuple[str, ...] = (),
    env: dict[str, str] | None = None,
    grace_timeout_s: float | None = None,
) -> Any:
    if prefix and not hasattr(os, "pidfd_open"):
        raise ValueError("instrumented launch requires Linux pidfds and /proc")
    is_linux = sys.platform.startswith("linux")
    tag = f"seppia-gate-{os.getpid()}-{uuid.uuid4().hex}"
    child_env = dict(os.environ if env is None else env)
    child_env["_SEPPIA_GATE_PROC_TAG"] = tag
    with log_path.open("wb") as sink:
        proc = subprocess.Popen(
            [*prefix, *cmd],
            stdout=sink,
            stderr=subprocess.STDOUT,
            start_new_session=hasattr(os, "setsid"),
            env=child_env,
        )
        try:
            yield proc
        finally:
            children, ppid_map = _find_managed_pids(proc.pid, tag) if is_linux else (set(), {})
            if prefix and children:
                parents = {ppid_map.get(p, -1) for p in children}
                leaves = {p for p in children if p not in parents} or children
                cmd_leaves = {p for p in leaves if _proc_matches_cmd(p, cmd[0])} if cmd else set()
                _signal_pid_set(cmd_leaves or leaves, signal.SIGTERM)
            else:
                if proc.poll() is None:
                    proc.terminate()
                if children:
                    _signal_pid_set(children, signal.SIGTERM)

            grace_s = (
                float(grace_timeout_s)
                if grace_timeout_s is not None
                else (60.0 if prefix else 20.0)
            )
            try:
                proc.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                pass

            survivors: set[int] = set()
            if is_linux:
                cur_children, _ = _find_managed_pids(proc.pid, tag)
                survivors = _wait_pids_exit(
                    cur_children, timeout_s=2.0 if proc.poll() is not None else 0.0
                )
            if proc.poll() is None or survivors:
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    if hasattr(os, "killpg"):
                        os.killpg(proc.pid, signal.SIGKILL)
                if proc.poll() is None:
                    with contextlib.suppress(ProcessLookupError, OSError):
                        proc.kill()
                if survivors:
                    _signal_pid_set(survivors, signal.SIGKILL)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=20.0)
                if is_linux:
                    still_alive, _ = _find_managed_pids(proc.pid, tag)
                    survivors = _wait_pids_exit(survivors | still_alive, timeout_s=20.0)
                    if survivors:
                        _signal_pid_set(survivors, signal.SIGKILL)
                        survivors = _wait_pids_exit(survivors, timeout_s=5.0)
                if proc.poll() is None or survivors:
                    raise RuntimeError(
                        f"logged_process failed to reap pid={proc.pid} survivors={sorted(survivors)}"
                    )


@contextlib.contextmanager
def managed_server(
    seppia_bin: Path,
    model_path: Path,
    extra_args: list[str],
    port: int,
    startup_timeout_s: float = 180.0,
    *,
    prefix: tuple[str, ...] = (),
    log_path: Path | None = None,
    env: dict[str, str] | None = None,
    pid_out: list[int] | None = None,
) -> Any:
    env_floor = float(os.environ.get("SEPPIA_GATE_STARTUP_TIMEOUT_S", "0") or 0)
    slow_tier_floor = (
        600.0
        if (
            model_path.exists()
            and detect_backing_tier(model_path).get("tier") in ("nvme_mmap", "nfs_mmap")
        )
        else 0.0
    )
    startup_timeout_s = max(startup_timeout_s, env_floor, slow_tier_floor)
    temporary = log_path is None
    if log_path is None:
        with tempfile.NamedTemporaryFile(prefix="seppia_gate_srv_", suffix=".log", delete=False) as log_file:
            log_path = Path(log_file.name)
    cmd = _server_command(seppia_bin, model_path, extra_args, port)
    base_url = f"http://127.0.0.1:{port}"
    try:
        with logged_process(cmd, log_path, prefix=prefix, env=env) as proc:
            if pid_out is not None:
                pid_out.append(proc.pid)
            deadline = time.monotonic() + startup_timeout_s
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    log_tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                    raise RuntimeError(f"seppia serve exited early (rc={proc.returncode}): {log_tail}")
                try:
                    _http_json(f"{base_url}/v1/models", None, timeout_s=2.0)
                except (urllib.error.URLError, OSError, ValueError):
                    time.sleep(0.3)
                    continue
                yield base_url, log_path
                if proc.poll() is not None:
                    raise RuntimeError(f"seppia serve exited during the case (rc={proc.returncode})")
                return
            raise RuntimeError(f"seppia serve timed out after {startup_timeout_s}s")
    finally:
        if temporary:
            with contextlib.suppress(OSError):
                log_path.unlink()


def _decode_measurements(
    stats: dict[str, Any], turn: dict[str, Any], expected_kv: str | None = None,
) -> dict[str, Any]:
    kv = stats["kv"]
    fmt = kv["format"]
    if expected_kv and fmt != expected_kv:
        raise ValueError(f"kv_format={fmt!r} differs from requested {expected_kv!r}")
    if fmt != turn["kv_format"]:
        raise ValueError(f"kv_format={fmt!r} differs from request log {turn['kv_format']!r}")
    last = stats["last_request"]
    generated = last["generated_tokens"]
    rounds = last["spec_rounds"]
    plain_rounds = last.get("spec_plain_rounds", 0)
    duration = _finite_num(last["decode_s"])
    if type(generated) is not int or generated <= 1 or generated != turn["generated"]:
        raise ValueError(f"invalid or stale last_request.generated_tokens={generated!r}")
    if duration is None or duration <= 0 or not math.isclose(duration, turn["decode_s"], abs_tol=0.0005):
        raise ValueError(f"invalid or stale last_request.decode_s={duration!r}")
    if type(rounds) is not int or not 0 <= rounds <= sys.maxsize or (rounds == 0 and turn["accept_rate"] > 0):
        raise ValueError(f"invalid last_request.spec_rounds={rounds!r}")
    if type(plain_rounds) is not int or not 0 <= plain_rounds <= sys.maxsize:
        raise ValueError(f"invalid last_request.spec_plain_rounds={plain_rounds!r}")
    result = {
        "kv_format": fmt,
        "fitted_ctx_tokens": kv["max_tokens"],
        "drafter_kind": stats["drafter"]["kind"],
        "generated_tokens": generated,
        "spec_rounds": rounds,
        "decode_s": duration,
        "decode_tok_s": round((generated - 1) / duration, 2),
    }
    if "spec_plain_rounds" in last:
        result["spec_plain_rounds"] = plain_rounds
    if rounds:
        result["verify_rounds_s"] = (rounds + plain_rounds) / duration
    return result


def _tight_working_set(
    startup: dict[str, Any],
    snapshots: list[dict[str, Any]],
    turns: list[dict[str, Any]],
) -> dict[str, int]:
    """Check the B1/B2 workload against observed capacity before and after each request."""
    if len(snapshots) != 4 or len(turns) != 3:
        raise ValueError("the tight working set requires readiness and three completed turns")
    for field, minimum in zip(POOL_FIELDS, (2, 1, 48, 2, 2)):
        if type(startup.get(field)) is not int or startup[field] < minimum:
            raise ValueError(f"{field} below the protected minimum {minimum}")
    initial = snapshots[0]["moe_cache"]["live_slots"]
    initial_chunk = snapshots[0]["prefill_chunk_tokens"]
    if type(initial_chunk) is not int or initial_chunk < 4096:
        raise ValueError(f"prefill_chunk_tokens {initial_chunk!r} below protected minimum 4096")
    for i, sample in enumerate(snapshots):
        kv = sample["kv"]
        if kv["format"] != "int8" or kv["max_tokens"] != 65536 or kv["reserved_pages"] != 4096:
            raise ValueError(f"turn {i} changed KV format or capacity")
        mapped = kv["mapped_pages"]
        if type(mapped) is not int or not 512 <= mapped <= 4096 or (i == 0 and mapped != 512):
            raise ValueError(f"turn {i} has {mapped} mapped pages")
        if sample["prefill_chunk_tokens"] != initial_chunk or sample["batch"]["max"] != startup["pool_slots"]:
            raise ValueError(f"turn {i} changed the protected chunk or batch capacity")
        cache = sample["moe_cache"]
        live = cache["live_slots"]
        floor = sample["spill"]["min_layer_live_slots"]
        if (type(live) is not int or type(floor) is not int or type(cache["max_slots"]) is not int
                or not 0 < initial <= live <= cache["max_slots"] or live != floor):
            raise ValueError(f"turn {i} lost expert slots or reported stale residency")
        if not i:
            continue
        turn = turns[i - 1]
        measured = _decode_measurements(sample, turn, "int8")
        last = sample["last_request"]
        if measured["spec_rounds"] == 0 or measured["drafter_kind"] not in ("dflash2", "hybrid"):
            raise ValueError(f"turn {i} did not verify speculative tokens")
        if (last["reused_tokens"] != turn["reused"] or last["reuse"] != turn["reuse_mode"]
                or last["prompt_tokens"] != turn["reused"] + turn["prefilled"]
                or (turn["reused"] > 0) != (i > 1) or (turn["reuse_mode"] == "none") != (i == 1)):
            raise ValueError(f"turn {i} has inconsistent or missing prefix reuse")
    return {
        "moe_resident_slots": initial,
        "prefill_chunk_tokens": snapshots[0]["prefill_chunk_tokens"],
        "kv_initial_pages": snapshots[0]["kv"]["mapped_pages"],
        "kv_reserved_pages": snapshots[0]["kv"]["reserved_pages"],
        "repeat_reused_tokens": turns[2]["reused"],
    }


def _run_reuse(
    seppia_bin: Path,
    model_path: Path,
    extra_args: list[str],
    port: int,
    kv_format: str | None,
    model_id: str,
    moe_slot_floor: int | None = None,
    tight_plan: dict[str, Any] | None = None,
    check_growth: bool = False,
    env: dict[str, str] | None = None,
    startup_timeout_s: float = 180.0,
) -> dict[str, Any]:
    prompt = make_reuse_prompt(2048)
    followup = prompt + "\nConfirm again concisely."
    growth: dict[str, Any] = {}
    server_ctx = (
        managed_server(
            seppia_bin, model_path, extra_args, port, startup_timeout_s=startup_timeout_s, env=env
        )
        if env is not None
        else managed_server(
            seppia_bin, model_path, extra_args, port, startup_timeout_s=startup_timeout_s
        )
    )
    with server_ctx as (url, log_path):
        def stats() -> dict[str, Any]:
            return _http_json(f"{url}/v1/stats", None, timeout_s=10.0)

        snapshots = [stats()] if tight_plan is not None else []
        _chat_completion(url, prompt, max_tokens=64)
        if tight_plan is not None:
            snapshots.append(stats())
        answer = _chat_completion(url, followup, max_tokens=64)
        stats_raw = stats()
        if tight_plan is not None:
            repeat = _chat_completion(url, followup, max_tokens=64)
            if not answer or repeat != answer:
                raise ValueError("repeated greedy continuation changed")
            snapshots.extend((stats_raw, stats()))
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        if check_growth:
            growth = memory_growth.exercise(
                url,
                snapshots[0],
                _http_json,
                log_path=log_path,
                log_offset=len(log_text),
            )

    perf = parse_perf_lines(log_text)
    tel = parse_engine_telemetry(log_text)
    sstats = parse_server_stats(stats_raw)
    recs = perf["records"]
    if len(recs) < 2:
        raise RuntimeError(f"expected >=2 [seppia:perf] lines, got {len(recs)}")
    turn1, turn2 = recs[:2] if tight_plan is not None else recs[-2:]
    res: dict[str, Any] = {
        "model_id": model_id,
        **_decode_measurements(stats_raw, turn2, kv_format),
        "reuse_mode": turn2["reuse_mode"],
        "reused_pct": turn2["reused_pct"],
        "prefill_tok_s": turn1["prefill_tok_s"],
        "ttft_ms": turn2["ttft_ms"],
        "accept_rate": turn2["accept_rate"],
        "decode_graph": turn2["decode_graph"],
        "spec_graph": turn2["spec_graph"],
        "perf_warns": sorted(set(perf["perf_warns"] + sstats["perf_warns"])),
    }
    res.update(tel)
    if moe_slot_floor is not None:
        res["moe_slot_floor"] = moe_slot_floor
    if sstats.get("pruned_unembed_active") is not None:
        res["pruned_unembed_active"] = sstats["pruned_unembed_active"]
    if sstats.get("host_kv_budget_bytes") is not None:
        res["host_kv_budget_bytes"] = sstats["host_kv_budget_bytes"]
    if tight_plan is not None:
        res.update(_tight_working_set(tel, snapshots, recs))
        res.update(growth)
        res["server_batch_max"] = stats_raw["batch"]["max"]
        res["plan_stats_parity_errors"] = validate_plan_vs_stats_parity(tight_plan, stats_raw)
    return res


def _is_graph_ok(val: Any, *, required: bool) -> bool:
    s = str(val or "N/A")
    if s == "N/A":
        return not required
    return s.startswith("ON") and "partial=" not in s


def _soak_decode_graph(*soaks: dict[str, Any]) -> str:
    if not soaks:
        return "N/A"
    if any(int(s.get("decode_graph_off_count") or 0) > 0 for s in soaks):
        return "OFF(soak)"
    if all(
        int(s.get("perf_lines_seen") or 0) > 0 and int(s.get("decode_graph_on_count") or 0) > 0
        for s in soaks
    ):
        return "ON(soak)"
    return "N/A"


def _worst_graph(a: Any, b: Any, *, required: bool) -> str:
    return str(a) if not _is_graph_ok(a, required=required) else str(b)


def _worst_reuse(a: Any, b: Any) -> str:
    return str(a) if str(a) not in ("extend", "checkpoint", "parked") else str(b)


def _merge_two_turn_pair(
    model_id: str,
    kv_format: str,
    key_a: str,
    ra: dict[str, Any],
    key_b: str,
    rb: dict[str, Any],
    *,
    include_reuse: bool = True,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "model_id": model_id,
        "kv_format": kv_format,
        "prefill_tok_s": min(ra["prefill_tok_s"], rb["prefill_tok_s"]),
        "decode_tok_s": min(ra["decode_tok_s"], rb["decode_tok_s"]),
        "decode_graph": _worst_graph(ra["decode_graph"], rb["decode_graph"], required=True),
        "spec_graph": _worst_graph(ra.get("spec_graph", "N/A"), rb.get("spec_graph", "N/A"), required=False),
        "perf_warns": sorted(set(ra["perf_warns"] + rb["perf_warns"])),
        "sub_cases": {key_a: ra, key_b: rb},
    }
    if include_reuse:
        out["reuse_mode"] = _worst_reuse(ra["reuse_mode"], rb["reuse_mode"])
        out["reused_pct"] = min(ra["reused_pct"], rb["reused_pct"])
    return out


def _run_concurrent_c2_probe(url: str, prompts: tuple[str, str], max_tokens: int = 96) -> None:
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_chat_completion, url, p, max_tokens) for p in prompts]
        for fut in futs:
            out = fut.result()
            if not out.strip():
                raise RuntimeError("empty response during C=2 batch MTP probe")


def _min_total_tokens_per_round(records: list[dict[str, Any]]) -> float:
    if not records:
        return 0.0
    return round(min(1.0 + float(r.get("accept_rate") or 0.0) for r in records), 3)


def _allow_fallback_note_args(case_id: str) -> list[str]:
    allowed = sorted(CASE_ALLOWED_WARN_TAGS.get(case_id, frozenset()) - FORBIDDEN_ALWAYS_WARN_TAGS)
    args: list[str] = []
    for tag in allowed:
        args.extend(["--allow-fallback-note", tag])
    return args


def _extract_serve_identity_failures(proc: subprocess.CompletedProcess[str]) -> list[str]:
    lines: list[str] = []
    combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).splitlines()
    in_failures = False
    for raw in combined:
        line = raw.strip()
        if line == "FAILURES:":
            in_failures = True
            continue
        if in_failures and line.startswith("- "):
            lines.append(line[2:].strip())
    if not lines and proc.returncode != 0:
        tail = [ln.strip() for ln in combined if ln.strip()][-3:]
        lines.extend(tail)
    return lines


def _run_batch_matrix_case(
    seppia_bin: Path,
    model_path: Path,
    extra_args: list[str],
    port: int,
    model_id: str,
    case_id: str = "",
    *,
    vram_gib: float = 0.0,
    backing_tier: str | None = None,
    serve_identity_flags: tuple[str, ...] = BATCH_TORTURE_SERVE_IDENTITY_FLAGS,
) -> dict[str, Any]:
    label = f"{case_id}[{model_id}]" if (case_id and model_id) else (case_id or model_id)
    plan_proc = subprocess.run(
        [
            str(seppia_bin),
            "plan",
            str(model_path),
            "--max-batch", "auto",
            "--kv-grow", "on",
            *extra_args,
            "--json",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if plan_proc.returncode != 0 or not plan_proc.stdout.strip():
        raise RuntimeError(
            f"{label}: seppia plan --json failed (rc={plan_proc.returncode}): "
            f"{(plan_proc.stderr or '')[-400:]}"
        )
    try:
        plan_doc = json.loads(plan_proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{label}: invalid seppia plan --json output: {exc}") from exc
    if not isinstance(plan_doc, dict) or plan_doc.get("is_feasible") is False:
        raise RuntimeError(
            f"{label}: seppia plan reported is_feasible="
            f"{plan_doc.get('is_feasible') if isinstance(plan_doc, dict) else None!r}"
        )
    admissible_slots = plan_doc.get("recommended_max_slots")
    if type(admissible_slots) is not int:
        raise RuntimeError(
            f"{label}: seppia plan missing integer recommended_max_slots "
            f"(got {admissible_slots!r})"
        )
    min_floor = 8 if float(vram_gib) >= 80.0 else 4
    if admissible_slots < min_floor:
        floor_proc = subprocess.run(
            [
                str(seppia_bin),
                "plan",
                str(model_path),
                "--max-batch", str(min_floor),
                "--kv-grow", "on",
                *extra_args,
                "--json",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if floor_proc.returncode == 0 and floor_proc.stdout.strip():
            try:
                floor_doc = json.loads(floor_proc.stdout)
            except json.JSONDecodeError:
                floor_doc = None
            if (
                isinstance(floor_doc, dict)
                and floor_doc.get("is_feasible") is True
                and type(floor_doc.get("recommended_max_slots")) is int
                and floor_doc["recommended_max_slots"] >= min_floor
            ):
                plan_doc = floor_doc
                admissible_slots = floor_doc["recommended_max_slots"]
    try:
        levels = batch_matrix_concurrency_levels(admissible_slots, max_cap=16, min_floor=min_floor)
    except RuntimeError as exc:
        raise RuntimeError(f"{label}: {exc}") from exc
    requested_slots = max(levels)

    resolved_backing = (
        backing_tier
        if backing_tier is not None
        else (str(detect_backing_tier(model_path).get("tier") or "") if model_path.exists() else "")
    )
    slow_mmap = resolved_backing in ("nvme_mmap", "nfs_mmap")

    c2_prompts_before = (
        "Write a concise deterministic checklist of 8 numbered steps for verifying a CUDA graph capture.",
        "Explain in 6 short bullet points how paged KV cache reuse works across multi-turn prompts.",
    )
    c2_prompts_after = (
        "List 8 distinct prime numbers above 100 and state their sum in one final sentence.",
        "Summarize in 6 concise sentences how speculative decoding verifies draft tokens in parallel.",
    )
    extra = ["--max-batch", str(requested_slots), "--kv-grow", "on", *extra_args]
    serve_identity_checks: dict[str, str] = {}
    with (
        managed_server(seppia_bin, model_path, extra, port) as (url, log_path),
        tempfile.TemporaryDirectory(prefix="seppia_batch_matrix_id_") as id_tmp,
    ):
        id_json_path = Path(id_tmp) / "serve_identity.json"
        before_offset = len(parse_perf_lines(log_path.read_text(encoding="utf-8", errors="replace"))["records"])
        _run_concurrent_c2_probe(url, c2_prompts_before, max_tokens=96)
        after_c2_perf = parse_perf_lines(log_path.read_text(encoding="utf-8", errors="replace"))
        c2_recs = after_c2_perf["records"][before_offset:]

        id_cmd = [
            sys.executable,
            str(ROOT / "scripts" / "check_serve_identity.py"),
            "--url", url,
            "--concurrency-levels", ",".join(str(c) for c in levels),
            *serve_identity_flags,
            "--timeout-s", "600.0" if slow_mmap else "300.0",
            "--json", str(id_json_path),
            *_allow_fallback_note_args(case_id),
        ]
        if slow_mmap:
            id_cmd += ["--max-overlap-ratio", "1.15"]
        id_rc = subprocess.run(
            id_cmd,
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if id_json_path.is_file():
            try:
                id_doc = json.loads(id_json_path.read_text(encoding="utf-8"))
                raw_checks = id_doc.get("checks") if isinstance(id_doc, dict) else None
                if isinstance(raw_checks, dict):
                    serve_identity_checks = {str(k): str(v) for k, v in raw_checks.items()}
            except (OSError, json.JSONDecodeError):
                serve_identity_checks = {}

        before_post_offset = len(parse_perf_lines(log_path.read_text(encoding="utf-8", errors="replace"))["records"])
        _run_concurrent_c2_probe(url, c2_prompts_after, max_tokens=96)
        full_perf = parse_perf_lines(log_path.read_text(encoding="utf-8", errors="replace"))
        post_c2_recs = full_perf["records"][before_post_offset:]

        stats_raw = _http_json(f"{url}/v1/stats", None, timeout_s=10.0)
        sstats = parse_server_stats(stats_raw)

    spec_kind = str((plan_doc.get("spec") or {}).get("kind") or "").strip().lower()
    live_drafter_kind = str(sstats.get("drafter_kind") or "").strip().lower()
    any_spec_log = any(rec.get("spec_graph", "N/A") != "N/A" for rec in (*c2_recs, *post_c2_recs))
    has_drafter = spec_kind != "none" and not (
        spec_kind == "" and live_drafter_kind == "none" and not any_spec_log
    )
    spec_graph = sstats["spec_graph"]
    for rec in (*c2_recs, *post_c2_recs):
        spec_graph = _worst_graph(spec_graph, rec.get("spec_graph", "N/A"), required=has_drafter)
    parity_errors = check_plan_vs_stats_parity(plan_doc, stats_raw, expected_slots=requested_slots)

    out_row: dict[str, Any] = {
        "model_id": model_id,
        "requested_slots": requested_slots,
        "actual_slots": sstats["actual_slots"],
        "concurrency_levels": list(levels),
        "serve_identity_pass": id_rc.returncode == 0,
        "serve_identity_checks": serve_identity_checks,
        "serve_identity_failures": _extract_serve_identity_failures(id_rc),
        "require_spec_graph": has_drafter,
        "decode_graph": sstats["decode_graph"],
        "spec_graph": spec_graph,
        "plan_stats_parity_errors": parity_errors,
        "perf_warns": sorted(set(full_perf["perf_warns"] + sstats["perf_warns"])),
    }
    if has_drafter:
        out_row["c2_accept_rate"] = _min_total_tokens_per_round(c2_recs)
        out_row["post_c4_c2_accept_rate"] = _min_total_tokens_per_round(post_c2_recs)
    return out_row


def _match_quant_token(text: str) -> str | None:
    probe = text.lower().replace("-", "_")
    for tok, lbl in _QUANT_TOKENS:
        if tok in probe:
            return lbl
    return None


def _infer_quant_from_config(cfg_path: Path, *, allow_dtype_fallback: bool = True) -> str | None:
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if not isinstance(cfg, dict):
        return None
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    qc = next(
        (cand for cand in (
            cfg.get("quantization_config"),
            cfg.get("quantization"),
            text_cfg.get("quantization_config"),
            text_cfg.get("quantization"),
        ) if isinstance(cand, dict)),
        None,
    )
    if isinstance(qc, dict):
        for key in ("quant_algo", "format", "quant_method", "weights_dtype", "dtype"):
            val = qc.get(key)
            if isinstance(val, str) and (lbl := _match_quant_token(val)):
                return lbl
        qlayers = qc.get("quantized_layers")
        if isinstance(qlayers, dict):
            algos = [str(v.get("quant_algo") or "") for v in qlayers.values() if isinstance(v, dict)]
            if lbl := _match_quant_token(" ".join(dict.fromkeys(algos))):
                return lbl
        groups = qc.get("config_groups")
        if isinstance(groups, dict):
            group_labels: list[str] = []
            for grp in groups.values():
                w = grp.get("weights") if isinstance(grp, dict) else None
                if not isinstance(w, dict):
                    continue
                bits, wtype, gsize = w.get("num_bits"), str(w.get("type") or "").lower(), w.get("group_size")
                if bits == 4 and "float" in wtype:
                    group_labels.append("NVFP4" if gsize == 16 else ("MXFP4" if gsize == 32 else "FP4"))
                elif bits == 8 and "float" in wtype:
                    group_labels.append("FP8")
                elif type(bits) is int and bits in (4, 8):
                    group_labels.append(f"INT{bits}")
            for pref in ("NVFP4", "MXFP4", "FP4", "FP8", "INT4", "INT8"):
                if pref in group_labels:
                    return pref
        method = str(qc.get("quant_method") or "").strip().lower()
        if method in ("awq", "gptq"):
            return method.upper()
        bits = qc.get("bits")
        if type(bits) is int and bits in (4, 8):
            return "FP8" if (bits == 8 and "fp" in method) else f"INT{bits}"
    if not allow_dtype_fallback:
        return None
    raw_dtype = str(
        cfg.get("torch_dtype") or cfg.get("dtype") or text_cfg.get("torch_dtype") or text_cfg.get("dtype") or ""
    ).strip().lower()
    if raw_dtype in ("bfloat16", "bf16"):
        return "BF16"
    if raw_dtype in ("float16", "fp16"):
        return "FP16"
    if raw_dtype in ("float32", "fp32"):
        return "FP32"
    if "float8" in raw_dtype or "fp8" in raw_dtype:
        return "FP8"
    return None


def _infer_quant_label(path: Path, fallback: str = "GGUF") -> str:
    if lbl := _match_quant_token(path.name):
        return lbl
    is_gguf = path.suffix.lower() == ".gguf"
    if not is_gguf:
        cfg_dir = path if path.is_dir() else (path.parent if path.suffix.lower() == ".safetensors" else None)
        if cfg_dir is not None:
            for fname, allow_dtype in (("config.json", False), ("hf_quant_config.json", False), ("config.json", True)):
                cfg_path = cfg_dir / fname
                if cfg_path.is_file() and (lbl := _infer_quant_from_config(cfg_path, allow_dtype_fallback=allow_dtype)):
                    return lbl
    if is_gguf or path.suffix.lower() == ".safetensors":
        if lbl := _match_quant_token(path.parent.name):
            return lbl
    if not is_gguf and path.is_dir():
        with contextlib.suppress(OSError):
            entries = list(path.iterdir())
            has_st = any(p.suffix.lower() == ".safetensors" for p in entries)
            ggufs = [p for p in entries if p.suffix.lower() == ".gguf"]
            if ggufs and not has_st:
                for g in sorted(ggufs, key=lambda x: x.name):
                    if lbl := _match_quant_token(g.name):
                        return lbl
                return fallback if fallback in _GGUF_QUANTS else "GGUF"
    if is_gguf:
        return fallback if fallback in _GGUF_QUANTS else "GGUF"
    return fallback if (fallback and fallback not in _GGUF_QUANTS) else "BF16"


def parse_truetok_models(
    raw: str | None, *, tier: str, case_filter: list[str] | None = None, truetok_only: bool = False,
) -> tuple[list[str], bool]:
    valid = tuple(TRUETOK_MODEL_SPECS)
    if raw is None:
        return (list(valid), True) if (truetok_only or (tier == "release" and case_filter != ["E1_mem_leak_and_quality"])) else (["qwen4"], False)
    tokens = [tok.strip().lower() for tok in raw.strip().split(",")]
    if not raw.strip() or any(not tok for tok in tokens):
        raise ValueError(f"invalid --truetok-models={raw!r}")
    if "all" in tokens:
        if len(tokens) > 1:
            raise ValueError("cannot combine 'all' with specific model names in --truetok-models")
        return list(valid), True
    if unknown := [tok for tok in tokens if tok not in TRUETOK_MODEL_SPECS]:
        raise ValueError(f"unknown --truetok-models: {', '.join(unknown)} (valid: {', '.join(valid)}, all)")
    return list(dict.fromkeys(tokens)), False


def resolve_truetok_plan(
    family: str, manifest: dict[str, Path], *,
    vram_gib: float = 0.0, cc: str = "", mode: str = "core", check_exists: bool = False,
) -> dict[str, Any] | None:
    if family not in TRUETOK_MODEL_SPECS or mode not in ("core", "fast"):
        raise ValueError(f"invalid truetok family={family!r} or mode={mode!r}")
    spec = TRUETOK_MODEL_SPECS[family]
    cc_m = re.match(r"^sm_(\d+)", (cc or "").strip().lower())
    is_bw = bool(cc_m and int(cc_m.group(1)) >= 100)
    chosen, model_path = next(
        ((e, manifest[e["slot"]]) for e in spec["slots"]
         if (not e.get("blackwell") or is_bw) and vram_gib >= float(e.get("min_vram", 0.0))
         and e["slot"] in manifest and (not check_exists or manifest[e["slot"]].exists())),
        (None, None),
    )
    if chosen is None or model_path is None:
        return None
    quant = _infer_quant_label(model_path, chosen.get("quant", "GGUF"))
    dpath = manifest.get(spec.get("drafter_slot", ""))
    if dpath is not None and check_exists and not dpath.exists():
        dpath = None
    if dpath is None and spec.get("drafter_glob") and model_path.parent.is_dir():
        with contextlib.suppress(OSError):
            dpath = next((p for p in sorted(model_path.parent.iterdir(), key=lambda x: x.name)
                          if p != model_path and (p.is_dir() or p.suffix == ".gguf")
                          and fnmatch.fnmatch(p.name.lower(), spec["drafter_glob"])), None)
    flags = ["--drafter-path", str(dpath)] if dpath is not None else []
    return {
        "family": family, "slot": chosen["slot"], "model_path": model_path,
        "drafter": "auto", "drafter_path": dpath, "quant": quant, "kv_dtype": "auto",
        "flags": flags, "concurrencies": "1,4" if (mode == "fast" or vram_gib <= 25.0) else "1,4,8", "mode": mode,
    }


def resolve_truetok_plans(
    families: list[str], *, select_all: bool, manifest: dict[str, Path],
    vram_gib: float = 0.0, cc: str = "", mode: str = "core", check_exists: bool = True,
) -> tuple[list[dict[str, Any]], list[str]]:
    plans, errors = [], []
    for fam in families:
        plan = resolve_truetok_plan(fam, manifest, vram_gib=vram_gib, cc=cc, mode=mode, check_exists=check_exists)
        if plan is not None:
            plans.append(plan)
        elif not select_all:
            slots = ", ".join(dict.fromkeys(e["slot"] for e in TRUETOK_MODEL_SPECS[fam]["slots"]))
            errors.append(f"truetok model {fam!r} missing checkpoint in manifest (slots: {slots})")
    return plans, (errors or (["no truetok model families found in manifest"] if select_all and not plans else []))


def build_truetok_eval_cmd(url: str, model: str, revision: str, launch: list[str], plan: dict[str, Any], output: Path) -> list[str]:
    fast_args = ["--suites", TRUETOK_FAST_SUITES, "--humaneval-limit", "10", "--bfcl-limit", "15"] if plan["mode"] == "fast" else []
    return [
        "truetok", "eval", "--url", f"{url}/v1", "--model", model, "--engine", "seppia",
        "--engine-version", revision, "--engine-repo", "https://github.com/sfumato-ai/seppia",
        "--launch-cmd", shlex.join(launch), "--drafter", plan["drafter"], "--quant", plan["quant"],
        "--kv-dtype", plan["kv_dtype"], "--tier", "core", "--contexts", "32768",
        "--concurrencies", plan["concurrencies"], *fast_args, "--out", str(output),
    ]


def _extract_live_truetok_config(stats: dict[str, Any]) -> tuple[str, str]:
    kv_obj = stats.get("kv")
    raw_kv = kv_obj.get("format") if isinstance(kv_obj, dict) else stats.get("kv_format")
    kv_dtype = str(raw_kv or "").strip().lower() or "auto"
    draft_obj = stats.get("drafter")
    raw_draft = draft_obj.get("kind") if isinstance(draft_obj, dict) else (draft_obj if isinstance(draft_obj, str) else None)
    drafter = str(raw_draft or "").strip().lower() or "auto"
    return kv_dtype, drafter


def _quality_metrics(
    receipt: dict[str, Any], model: str, revision: str, *,
    expected_quant: str | None = None, expected_kv_dtype: str | None = None,
    expected_drafter: str | None = None, mode: str = "core", require_c8: bool = False,
) -> dict[str, Any]:
    if mode not in ("core", "fast"):
        raise ValueError(f"unsupported truetok mode: {mode!r}")
    engine, target = receipt["engine"], receipt["model"]
    drafter = str(engine.get("drafter") or "").strip()
    if engine["name"] != "seppia" or engine["version"] != revision or not drafter or (expected_drafter and drafter != expected_drafter):
        raise ValueError("truetok measured a different engine, revision or drafter")
    quant, kv_dtype = str(target.get("quant") or "").strip(), str(target.get("kv_dtype") or "").strip()
    if target["name"] != model or not quant or not kv_dtype or (expected_quant and quant != expected_quant) or (expected_kv_dtype and kv_dtype != expected_kv_dtype):
        raise ValueError("truetok model or precision mismatch")
    tracks, scores, counts = receipt["tracks"], {}, {}
    for key in (QUALITY_TRACKS if mode == "core" else TRUETOK_FAST_TRACKS):
        row = tracks[key]
        total, solved = row["total"], row["solved" if key == "agentic_swe" else "passed"]
        if (row["status"] != "completed" or row["tier"] != "core" or type(total) is not int or type(solved) is not int
                or total <= 0 or not 0 <= solved <= total or _finite_num(row["pass_pct"]) != round(100.0 * solved / total, 2)):
            raise ValueError(f"truetok incomplete or inconsistent {key} results")
        scores[key], counts[key] = solved / total, total
    perf = tracks["multithread"]
    req_mt = ("c1_agg_tps", "c4_agg_tps", "c8_agg_tps") if require_c8 else ("c1_agg_tps", "c4_agg_tps")
    if perf["status"] != "completed" or any((_finite_num(perf.get(k)) or 0) <= 0 for k in req_mt):
        raise ValueError("truetok missing multithread results")
    solo = [v for k in TRUETOK_SOLO_TRACKS if isinstance(tracks.get(k), dict) and (v := _finite_num(tracks[k].get("median_decode_tps"))) and v > 0]
    ruler = tracks.get("ruler") if isinstance(tracks.get("ruler"), dict) else {}
    prefill, ttft = _finite_num(ruler.get("median_cold_prefill_tps")), _finite_num(ruler.get("median_warm_next_turn_ttft_ms"))
    c1, c4, c8 = (_finite_num(perf.get(k)) for k in ("c1_agg_tps", "c4_agg_tps", "c8_agg_tps"))
    q_keys = [k for k in TRUETOK_QUALITY_5_TRACKS if k in scores] or list(scores)
    return {
        "truetok_pass_rates": scores, "truetok_counts": counts,
        "truetok_manifest": receipt["eval_manifest_sha256"], "truetok_receipt_sha256": receipt["receipt_sha256"],
        "truetok_mode": mode, "truetok_quality_pct": round(100.0 * sum(scores[k] for k in q_keys) / len(q_keys), 2),
        "kv_dtype": kv_dtype, "drafter": drafter,
        "solo_decode_tps": round(sum(solo) / len(solo), 2) if solo else None,
        "cold_prefill_tps": round(prefill, 2) if prefill and prefill > 0 else None,
        "warm_ttft_ms": round(ttft, 2) if ttft is not None and ttft >= 0 else None,
        "c1_agg_tps": round(c1, 2) if c1 and c1 > 0 else None,
        "c4_agg_tps": round(c4, 2) if c4 and c4 > 0 else None,
        "c8_agg_tps": round(c8, 2) if c8 and c8 > 0 else None,
    }


def _run_quality(
    binary: Path, manifest: dict[str, Path], port: int, revision: str, output: Path, *,
    family: str = "qwen4", vram_gib: float = 0.0, cc: str = "", mode: str = "core", check_exists: bool = False,
) -> dict[str, Any]:
    plan = resolve_truetok_plan(family, manifest, vram_gib=vram_gib, cc=cc, mode=mode, check_exists=check_exists)
    if plan is None:
        raise ValueError(f"missing manifest checkpoint for truetok model family {family!r}")
    plan_doc = run_seppia_plan_json(binary, plan["model_path"], plan["flags"], label=f"truetok[{family}]")
    launch = _server_command(binary, plan["model_path"], plan["flags"], port)
    with managed_server(binary, plan["model_path"], plan["flags"], port) as (url, _):
        stats = _http_json(f"{url}/v1/stats", None, timeout_s=10.0)
        model = str(stats.get("model") or "").strip()
        if not model:
            raise ValueError("truetok server /v1/stats missing model id")
        parity_errs = check_plan_vs_stats_parity(plan_doc, stats)
        if parity_errs:
            raise RuntimeError(f"truetok[{family}] plan != live parity failed: {parity_errs}")
        live_kv, live_drafter = _extract_live_truetok_config(stats)
        live_plan = {**plan, "kv_dtype": live_kv, "drafter": live_drafter}
        print(f"    [truetok:{family}] live /v1/stats: model={model} kv={live_kv} drafter={live_drafter}", flush=True)
        subprocess.run(build_truetok_eval_cmd(url, model, revision, launch, live_plan, output), cwd=ROOT, check=True)
    subprocess.run(["truetok", "verify", str(output)], cwd=ROOT, check=True)
    metrics = _quality_metrics(
        json.loads(output.read_text(encoding="utf-8")), model, revision,
        expected_quant=live_plan["quant"],
        expected_kv_dtype=None if live_kv == "auto" else live_kv,
        expected_drafter=None if live_drafter == "auto" else live_drafter,
        mode=mode, require_c8="8" in live_plan["concurrencies"].split(","),
    )
    metrics["plan_stats_parity_ok"] = True
    return metrics


def _verify_shipped_models_plan_parity(
    seppia_bin: Path,
    manifest: dict[str, Path],
    port: int,
    *,
    vram_gib: float = 0.0,
    cc: str = "",
    skip_families: frozenset[str] = frozenset(),
    check_exists: bool = True,
) -> tuple[dict[str, dict[str, Any]], list[str], list[str]]:
    """Verify strict bidirectional `seppia plan --json` == live `/v1/stats` parity across all manifest-present shipped models."""
    results: dict[str, dict[str, Any]] = {}
    parity_errors: list[str] = []
    warns: list[str] = []
    for fam in TRUETOK_MODEL_SPECS:
        if fam in skip_families:
            continue
        plan = resolve_truetok_plan(fam, manifest, vram_gib=vram_gib, cc=cc, mode="core", check_exists=check_exists)
        if plan is None:
            continue
        plan_doc = run_seppia_plan_json(seppia_bin, plan["model_path"], plan["flags"], label=f"parity[{fam}]")
        with managed_server(seppia_bin, plan["model_path"], plan["flags"], port) as (url, _log_path):
            stats_raw = _http_json(f"{url}/v1/stats", None, timeout_s=10.0)
        errs = check_plan_vs_stats_parity(plan_doc, stats_raw)
        sstats = parse_server_stats(stats_raw)
        results[fam] = {
            "model_slot": plan["slot"],
            "kv_format": sstats["kv_format"],
            "drafter_kind": sstats["drafter_kind"],
            "actual_slots": sstats["actual_slots"],
            "recommended_max_slots": plan_doc.get("recommended_max_slots"),
            "min_layer_live_slots": sstats.get("min_layer_live_slots"),
            "plan_stats_parity_errors": errs,
        }
        parity_errors.extend(f"[{fam}] {e}" for e in errs)
        warns.extend(sstats.get("perf_warns") or [])
    return results, parity_errors, sorted(set(warns))


def format_truetok_summary_table(truetok_models: dict[str, dict[str, Any]]) -> str:
    lines = ["| Model | Quant | Mode | Quality | Solo | Prefill | Cache TTFT | C=4 | C=8 | Status |", "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"]
    for fam, row in truetok_models.items():
        q, solo, pre, ttft, c4, c8 = (_finite_num(row.get(k)) for k in ("truetok_quality_pct", "solo_decode_tps", "cold_prefill_tps", "warm_ttft_ms", "c4_agg_tps", "c8_agg_tps"))
        st = "PASS" if row.get("status") == "RUN" and row.get("truetok_pass_rates") else str(row.get("status") or "FAIL")
        quant, mode = row.get("quant") or "-", row.get("mode") or row.get("truetok_mode") or "-"
        cells = " | ".join((f"{q:.1f}%" if q is not None else "-", f"{solo:.1f}" if solo is not None else "-", f"{pre:,.0f}" if pre is not None else "-", f"{ttft:.1f} ms" if ttft is not None else "-", f"{c4:,.1f}" if c4 is not None else "-", f"{c8:,.1f}" if c8 is not None else "-"))
        lines.append(f"| `{fam}` | `{quant}` | `{mode}` | {cells} | {st} |")
    return "\n".join(lines)


def _compare_truetok_row(label: str, b: dict[str, Any], cur: dict[str, Any], max_drop: float) -> list[str]:
    failures = [f"{label}: different {k}" for k in ("truetok_manifest", "truetok_counts") if not b.get(k) or b[k] != cur.get(k)]
    old_r, new_r = b.get("truetok_pass_rates"), cur.get("truetok_pass_rates")
    for track in QUALITY_TRACKS:
        prev = _finite_num(old_r.get(track)) if isinstance(old_r, dict) else None
        now = _finite_num(new_r.get(track)) if isinstance(new_r, dict) else None
        if prev is None or now is None or not 0 <= prev <= 1 or not 0 <= now <= 1 or now < prev - max_drop:
            failures.append(f"{label}: invalid or regressed truetok {track} ({prev} -> {now})")
    return failures


def _baseline_truetok_models(baseline_doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    models = baseline_doc.get("truetok_models")
    if isinstance(models, dict) and any(isinstance(v, dict) and v.get("truetok_pass_rates") for v in models.values()):
        return models
    cases = baseline_doc.get("cases")
    e1 = cases.get("E1_mem_leak_and_quality") if isinstance(cases, dict) else None
    if isinstance(e1, dict) and e1.get("truetok_pass_rates"):
        return {"qwen4": e1}
    return {}


def compare_truetok_models(
    current: dict[str, dict[str, Any]], baseline: dict[str, dict[str, Any]],
    policy: dict[str, float], *, require_all: bool = False,
) -> list[str]:
    failures, max_drop = [], float(policy.get("max_truetok_drop", DEFAULT_RATCHET_POLICY["max_truetok_drop"]))
    for fam, b in baseline.items():
        if not isinstance(b, dict) or not b.get("truetok_pass_rates"):
            continue
        cur = current.get(fam)
        if not isinstance(cur, dict):
            if require_all:
                failures.append(f"truetok[{fam}]: present in baseline but missing from current run")
        elif (cur.get("mode") or cur.get("truetok_mode")) != "fast":
            failures.extend(_compare_truetok_row(f"truetok[{fam}]", b, cur, max_drop))
    return failures


def _truetok_meta(plan: dict[str, Any], receipt_path: Path | None = None) -> dict[str, Any]:
    meta = {k: plan[k] for k in ("quant", "kv_dtype", "drafter", "mode", "concurrencies")}
    meta["model_slot"] = plan["slot"]
    if receipt_path is not None:
        meta["receipt_path"] = str(receipt_path)
    return meta


def _run_truetok_sweep(
    plans: list[dict[str, Any]], *, binary: Path, manifest: dict[str, Path], port: int,
    build_sha: str, vram_gib: float, gpu_cc: str, base_out: Path | None,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    out, errs = {}, []
    for plan in plans:
        fam = plan["family"]
        model_out = base_out.with_suffix(f".{fam}.truetok.json") if base_out else None
        meta = _truetok_meta(plan, model_out)
        print(f"==> [truetok:{fam}] {plan['quant']} mode={plan['mode']} flags={shlex.join(plan['flags']) or '(default)'}", flush=True)
        try:
            with tempfile.TemporaryDirectory(prefix=f"seppia_tt_{fam}_") as tt_tmp:
                out_file = model_out or Path(tt_tmp) / f"{fam}.truetok.json"
                out_file.parent.mkdir(parents=True, exist_ok=True)
                metrics = _run_quality(binary, manifest, port, build_sha, out_file, family=fam, vram_gib=vram_gib, cc=gpu_cc, mode=plan["mode"], check_exists=True)
            out[fam] = {"status": "RUN", **meta, **metrics}
        except Exception as exc:  # noqa: BLE001
            out[fam] = {"status": "ERROR", "error": str(exc), **meta}
            errs.append(f"truetok[{fam}]: {exc}")
    return out, errs


def _run_case(
    spec: dict[str, Any],
    *,
    seppia_bin: Path,
    manifest: dict[str, Path],
    port: int,
    with_nsys: bool,
    with_truetok: bool = False,
    build_sha: str = "unknown",
    check_growth: bool = False,
    tier: str = "release",
    vram_gib: float = 0.0,
    gpu_cc: str = "",
    backing_tier: str | None = None,
    skip_parity_families: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    cid = spec["id"]

    if cid == "A1_kv_8bit_reuse":
        return _run_reuse(
            seppia_bin,
            manifest["qwen4_iq4xs"],
            ["--drafter", "dflash2", "--drafter-path", str(manifest["qwen4_dflash2"]), "--quant", "kv=int8", "--ctx", "65536", "--strict-fastpath"],
            port,
            "int8",
            "qwen4_iq4xs",
        )

    if cid == "A2_kv_fp8_reuse":
        return _run_reuse(
            seppia_bin,
            manifest["qwen36_fp8_or_nvfp4"],
            build_a2_args(manifest),
            port,
            "fp8",
            "qwen36_fp8_or_nvfp4",
        )

    if cid == "A3_kv_seal2_1m":
        a3_args = [
            "--drafter", "dflash2",
            "--drafter-path", str(manifest["qwen4_dflash2"]),
            "--quant", "kv=seal2",
            "--ctx", "1048576",
            "--kv-grow", "on",
            "--strict-fastpath",
        ]
        plan_doc = run_seppia_plan_json(seppia_bin, manifest["qwen4_iq4xs"], a3_args, label=cid)
        planned_slots, _ = _planned_moe_live_slots(plan_doc)
        moe_floor = planned_slots if (plan_doc.get("has_spilled_experts") is True and planned_slots) else None
        return _run_reuse(
            seppia_bin,
            manifest["qwen4_iq4xs"],
            a3_args,
            port,
            "seal2",
            "qwen4_iq4xs",
            moe_slot_floor=moe_floor,
        )

    if cid == "A4_kv_seal4_seal42":
        r4 = _run_reuse(
            seppia_bin, manifest["qwen4_iq4xs"], ["--quant", "kv=seal4", "--ctx", "65536", "--strict-fastpath"], port, "seal4", "qwen4_iq4xs"
        )
        r42 = _run_reuse(
            seppia_bin, manifest["qwen4_iq4xs"], ["--quant", "kv=seal42", "--ctx", "65536", "--strict-fastpath"], port, "seal42", "qwen4_iq4xs"
        )
        return _merge_two_turn_pair("qwen4_iq4xs", "seal4+seal42", "seal4", r4, "seal42", r42)

    if cid == "A5_kv_int8_seal4":
        rk = _run_reuse(
            seppia_bin, manifest["inkling2_q4km"], ["--quant", "kv=int8", "--ctx", "32768", "--strict-fastpath"], port, "int8", "inkling2_q4km"
        )
        rt = _run_reuse(
            seppia_bin, manifest["inkling2_q4km"], ["--quant", "kv=seal4", "--ctx", "32768", "--strict-fastpath"], port, "seal4", "inkling2_q4km"
        )
        return _merge_two_turn_pair("inkling2_q4km", "int8+seal4", "int8", rk, "seal4", rt)

    if cid in ("A6_deepseek_golden", "A7_muse_glimmer_golden"):
        family = "deepseek" if cid == "A6_deepseek_golden" else "muse_glimmer"
        slot_name, ref_slot = FAMILY_MANIFEST_SLOTS[family]
        model_path = manifest[slot_name]
        golden_path = resolve_family_golden_path(family, manifest, model_path=model_path)
        if golden_path is not None:
            val = run_validate_logits_json(seppia_bin, model_path, golden_path)
            return {
                "model_id": slot_name,
                "logit_oracle_mode": "external_golden_ref",
                "golden_ref_path": str(golden_path),
                "logit_validate_pass": val["pass"],
                "logit_kl_max": val["max_kl"],
                "logit_mean_kl": val["mean_kl"],
                "logit_top1_rate": val["top1_rate"],
                "logit_non_finite_stages": val["non_finite_stages"],
                "logit_prompt_ids_match": val["prompt_ids_match"],
                "reference_oracle": val["reference_oracle"],
                "perf_warns": val.get("perf_warns", []),
            }
        if tier == "release":
            raise RuntimeError(
                f"{cid}: refusing silent self-determinism downgrade under --tier release "
                f"(no external golden logits reference found for family={family!r}; "
                f"provide manifest slot {ref_slot!r} or a compatible non-tiny golden JSON "
                f"under tests/golden/logits/{family}/)"
            )
        sv = run_self_validate_checkpoint(seppia_bin, model_path)
        return {
            "model_id": slot_name,
            **sv,
        }

    if cid == "A8_muse_glimmer_reuse":
        model_path = manifest["muse_glimmer_checkpoint"]
        extra_args = ["--ctx", "32768", "--strict-fastpath"]
        dpath = manifest.get("muse_glimmer_dflash2")
        if dpath is not None and dpath.exists():
            extra_args = ["--drafter-path", str(dpath), *extra_args]
        plan_doc = run_seppia_plan_json(seppia_bin, model_path, extra_args, label=cid)
        prompt = make_reuse_prompt(2048)
        followup = prompt + "\nConfirm again concisely."
        with managed_server(seppia_bin, model_path, extra_args, port) as (url, log_path):
            _chat_completion(url, prompt, max_tokens=64)
            _chat_completion(url, followup, max_tokens=64)
            stats_raw = _http_json(f"{url}/v1/stats", None, timeout_s=10.0)
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
        perf = parse_perf_lines(log_text)
        sstats = parse_server_stats(stats_raw)
        recs = perf["records"]
        if len(recs) < 2:
            raise RuntimeError(f"A8 expected >=2 [seppia:perf] lines, got {len(recs)}")
        turn1, turn2 = recs[-2], recs[-1]
        return {
            "model_id": "muse_glimmer_checkpoint",
            **_decode_measurements(stats_raw, turn2),
            "reuse_mode": turn2["reuse_mode"],
            "reused_pct": turn2["reused_pct"],
            "prefill_tok_s": turn1["prefill_tok_s"],
            "ttft_ms": turn2["ttft_ms"],
            "accept_rate": turn2["accept_rate"],
            "decode_graph": turn2["decode_graph"],
            "spec_graph": turn2["spec_graph"],
            "plan_stats_parity_errors": check_plan_vs_stats_parity(plan_doc, stats_raw),
            "perf_warns": sorted(set(perf["perf_warns"] + sstats["perf_warns"])),
        }

    if cid == "F1_tiny_fixtures_golden":
        import fetch_hf_fixtures as fh
        import gen_golden_logits as ggl

        hf_manifest_path = ROOT / "tests" / "golden" / "hf_fixtures.json"
        hf_manifest = fh.load_manifest(hf_manifest_path)
        family_by_id = {entry["id"]: entry["family"] for entry in hf_manifest["files"]}
        resolved = fh.fetch_fixtures(hf_manifest_path)
        sub_results: dict[str, Any] = {}
        worst_kl = 0.0
        all_warns: list[str] = []

        for fid, model_path in sorted(resolved.items()):
            fam = family_by_id[fid]
            golden_path = ROOT / "tests" / "golden" / "logits" / fam / f"{fid}.json"
            if not golden_path.is_file():
                raise RuntimeError(f"F1: missing PyTorch golden JSON {golden_path}")
            val = run_validate_logits_json(
                seppia_bin,
                model_path,
                golden_path,
                extra_args=["--quant", "dense=bf16,kv=bf16", "--drafter", "none"],
            )
            sub_results[fid] = val
            worst_kl = max(worst_kl, float(val["max_kl"]))
            all_warns.extend(val.get("perf_warns", []))

        with tempfile.TemporaryDirectory(prefix="seppia_local_tiny_") as td:
            td_p = Path(td)
            for fam in ggl.DYNAMIC_DIM_RUNTIME_FAMILIES:
                fid = f"tiny_{fam}_2l"
                if fid in sub_results:
                    continue
                golden_path = ROOT / "tests" / "golden" / "logits" / fam / f"{fid}.json"
                if not golden_path.is_file():
                    raise RuntimeError(f"F1: missing PyTorch golden JSON {golden_path}")
                gdoc = json.loads(golden_path.read_text(encoding="utf-8"))
                ggl.validate_golden_doc(gdoc)
                if gdoc.get("reference_oracle") != "pytorch_fp32":
                    raise RuntimeError(
                        f"F1: expected reference_oracle='pytorch_fp32' in {golden_path}, got {gdoc.get('reference_oracle')!r}"
                    )
                local_gguf = ggl.build_tiny_gguf(fam, td_p / f"{fid}.gguf")
                val = run_validate_logits_json(
                    seppia_bin,
                    local_gguf,
                    golden_path,
                    extra_args=["--quant", "dense=bf16,kv=bf16", "--drafter", "none"],
                )
                sub_results[fid] = val
                worst_kl = max(worst_kl, float(val["max_kl"]))
                all_warns.extend(val.get("perf_warns", []))

        missing_fixed_dim: list[str] = []
        for fam in CANONICAL_ARCH_FAMILIES:
            if fam in ggl.DYNAMIC_DIM_RUNTIME_FAMILIES:
                continue
            fid = f"tiny_{fam}_2l"
            golden_path = ROOT / "tests" / "golden" / "logits" / fam / f"{fid}.json"
            if not golden_path.is_file():
                raise RuntimeError(f"F1: missing PyTorch golden JSON {golden_path}")
            gdoc = json.loads(golden_path.read_text(encoding="utf-8"))
            ggl.validate_golden_doc(gdoc)
            if gdoc.get("reference_oracle") != "pytorch_fp32":
                raise RuntimeError(
                    f"F1: expected reference_oracle='pytorch_fp32' in {golden_path}, got {gdoc.get('reference_oracle')!r}"
                )
            ckpt_slot = FAMILY_MANIFEST_SLOTS.get(fam, ("", ""))[0]
            ckpt_path = manifest.get(ckpt_slot) if ckpt_slot else None
            if ckpt_path is not None and ckpt_path.exists():
                real_ref = resolve_family_golden_path(fam, manifest, model_path=ckpt_path)
                if real_ref is not None:
                    val = run_validate_logits_json(seppia_bin, ckpt_path, real_ref)
                    sub_results[f"{fam}_real_validate"] = val
                    worst_kl = max(worst_kl, float(val["max_kl"]))
                    all_warns.extend(val.get("perf_warns", []))
                else:
                    if tier == "release":
                        ref_slot = FAMILY_MANIFEST_SLOTS.get(fam, ("", f"{fam}_logits_ref"))[1]
                        raise RuntimeError(
                            f"F1: refusing silent self-determinism downgrade for fixed-dim "
                            f"family={fam!r} under --tier release (no external golden logits "
                            f"reference found; provide manifest slot {ref_slot!r} or a compatible "
                            f"non-tiny golden JSON under tests/golden/logits/{fam}/)"
                        )
                    sv = run_self_validate_checkpoint(seppia_bin, ckpt_path)
                    sub_results[f"{fam}_real_validate"] = {
                        "logit_oracle_mode": sv["logit_oracle_mode"],
                        "self_validate_determinism_ok": bool(sv["self_validate_determinism_ok"]),
                        "non_finite_stages": int(sv["logit_non_finite_stages"]),
                        "reference_oracle": sv["reference_oracle"],
                        "decode_graph": sv["decode_graph"],
                    }
                    all_warns.extend(sv.get("perf_warns", []))
            else:
                missing_fixed_dim.append(fam)

        if missing_fixed_dim and tier == "release":
            raise RuntimeError(
                f"F1: refusing to skip live seppia validate for fixed-dim families {missing_fixed_dim} "
                "(provide checkpoint in manifest)"
            )

        golden_sub_results = [v for v in sub_results.values() if "pass" in v]
        self_val_sub_results = [v for v in sub_results.values() if "self_validate_determinism_ok" in v]
        out_f1: dict[str, Any] = {
            "model_id": "tiny_fixtures_all6",
            "logit_validate_pass": all(bool(v["pass"]) for v in golden_sub_results),
            "logit_kl_max": worst_kl,
            "logit_non_finite_stages": sum(int(v["non_finite_stages"]) for v in sub_results.values()),
            "logit_prompt_ids_match": all(bool(v["prompt_ids_match"]) for v in golden_sub_results),
            "sub_cases": sub_results,
            "perf_warns": all_warns,
        }
        if self_val_sub_results:
            out_f1["self_validate_determinism_ok"] = all(
                bool(v["self_validate_determinism_ok"]) for v in self_val_sub_results
            )
        if missing_fixed_dim:
            out_f1["missing_fixed_dim_checkpoints"] = missing_fixed_dim
        return out_f1

    if cid in ("B1_tight_20g_qwen4", "B2_tight_12g_qwen4"):
        budget_gb = 20 if cid == "B1_tight_20g_qwen4" else 12
        slot_floor = 200 if cid == "B1_tight_20g_qwen4" else 100
        model_path = manifest["qwen4_iq4xs"]
        extra_args = [
            "--drafter", "dflash2",
            "--drafter-path", str(manifest["qwen4_dflash2"]),
            "--vram-budget", f"{budget_gb}gb",
            "--max-batch", "auto",
            "--quant", "kv=int8",
            "--ctx", "65536",
            "--kv-grow", "on",
        ]
        plan_proc = subprocess.run(
            [str(seppia_bin), "plan", str(model_path), *extra_args, "--json"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if plan_proc.returncode != 0 or not plan_proc.stdout.strip():
            raise RuntimeError(
                f"{cid}: seppia plan --json failed (rc={plan_proc.returncode}): {plan_proc.stderr[-400:]}"
            )
        plan_doc = json.loads(plan_proc.stdout)
        res = _run_reuse(
            seppia_bin,
            model_path,
            extra_args,
            port,
            "int8",
            "qwen4_iq4xs",
            moe_slot_floor=slot_floor,
            tight_plan=plan_doc,
            check_growth=check_growth,
        )
        if res.get("pruned_unembed_active") is not None:
            res["require_pruned_unembed"] = True
        balloon_bin = seppia_bin.parent / "vram_balloon"
        if cid == "B1_tight_20g_qwen4" and balloon_bin.is_file():
            hw = collect_hardware_metadata()
            if float(hw.get("vram_gib") or 0.0) >= 22.0:
                bcmd = build_vram_balloon_profile_cmd(
                    [
                        str(seppia_bin),
                        "bench",
                        str(model_path),
                        "--drafter", "dflash2",
                        "--drafter-path", str(manifest["qwen4_dflash2"]),
                        "--max-batch", "auto",
                        "--suite", "smoke",
                        "--limit", "1",
                        "--runs", "1",
                    ],
                    leave_mib=19456,
                    balloon_bin=balloon_bin,
                )
                bp = subprocess.run(bcmd, cwd=ROOT, capture_output=True, text=True)
                if bp.returncode != 0:
                    raise RuntimeError(f"B1 vram_balloon 19 GiB stress failed (rc={bp.returncode}): {bp.stderr[-400:]}")
                res["vram_balloon_leave_mib"] = 19456
        res["vram_budget_gb"] = budget_gb
        return res

    if cid == "B3_tight_12g_mistral5":
        b3_args = build_b3_subcase_args()
        b3_timeout_mx = (
            600.0
            if detect_backing_tier(manifest["mistral5_mxfp4"]).get("tier") == "nfs_mmap"
            else 180.0
        )
        b3_timeout_q4 = (
            600.0
            if detect_backing_tier(manifest["mistral5_q4kxl"]).get("tier") == "nfs_mmap"
            else 180.0
        )
        r_mx = _run_reuse(
            seppia_bin,
            manifest["mistral5_mxfp4"],
            b3_args["mxfp4_24g"],
            port,
            None,
            "mistral5_mxfp4",
            startup_timeout_s=b3_timeout_mx,
        )
        r_q4 = _run_reuse(
            seppia_bin,
            manifest["mistral5_q4kxl"],
            b3_args["q4kxl_12g"],
            port,
            None,
            "mistral5_q4kxl",
            startup_timeout_s=b3_timeout_q4,
        )
        return _merge_two_turn_pair(
            "mistral5_mxfp4+q4kxl", "+".join(dict.fromkeys((r_mx["kv_format"], r_q4["kv_format"]))),
            "mxfp4_24g", r_mx, "q4kxl_12g", r_q4
        )

    if cid == "C1_batch3_kvgrow_identity":
        extra = [
            "--drafter", "dflash2",
            "--drafter-path", str(manifest["qwen4_dflash2"]),
            "--max-batch", "3",
            "--kv-grow", "on",
            "--vram-budget", "20gb",
            "--ctx", "65536",
        ]
        with managed_server(seppia_bin, manifest["qwen4_iq4xs"], extra, port) as (url, _log_path):
            id_rc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "check_serve_identity.py"),
                    "--url", url,
                    "--concurrency", "3",
                    "--long-prompt",
                    "--strict-perf",
                    *_allow_fallback_note_args(cid),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            stats_raw = _http_json(f"{url}/v1/stats", None, timeout_s=10.0)
            sstats = parse_server_stats(stats_raw)
            return {
                "requested_slots": 3,
                "actual_slots": sstats["actual_slots"],
                "serve_identity_pass": id_rc.returncode == 0,
                "serve_identity_failures": _extract_serve_identity_failures(id_rc),
                "decode_graph": sstats["decode_graph"],
                "spec_graph": sstats["spec_graph"],
                "perf_warns": sstats["perf_warns"],
            }

    if cid == "C2_batch_matrix_nemochonk":
        return _run_batch_matrix_case(
            seppia_bin,
            manifest["mistral5_mxfp4"],
            ["--ctx", "32768"],
            port,
            "mistral5_mxfp4",
            cid,
            vram_gib=vram_gib,
            backing_tier=backing_tier,
            serve_identity_flags=tuple(spec.get("serve_identity_flags", BATCH_TORTURE_SERVE_IDENTITY_FLAGS)),
        )

    if cid == "C3_batch_matrix_qwen":
        id_flags = tuple(spec.get("serve_identity_flags", BATCH_TORTURE_SERVE_IDENTITY_FLAGS))
        primary_path = manifest["qwen4_iq4xs"]
        primary_res = _run_batch_matrix_case(
            seppia_bin,
            primary_path,
            ["--ctx", "32768"],
            port,
            "qwen4_iq4xs",
            cid,
            vram_gib=vram_gib,
            backing_tier=backing_tier,
            serve_identity_flags=id_flags,
        )
        optional_drafters = {
            "qwen36_fp8_or_nvfp4": "qwen36_dflash2",
            "muse_glimmer_checkpoint": "muse_glimmer_dflash2",
            "inkling2_q4km": "inkling2_dflash2",
        }
        sub_cases: dict[str, dict[str, Any]] = {}
        all_parity_errs = list(primary_res.get("plan_stats_parity_errors") or [])
        all_warns = list(primary_res.get("perf_warns") or [])
        all_id_pass = bool(primary_res.get("serve_identity_pass", False))
        all_id_fails = list(primary_res.get("serve_identity_failures") or [])
        worst_dg = primary_res.get("decode_graph", "N/A")
        for opt_slot in spec.get("optional_slots", ()):
            opt_path = manifest.get(opt_slot)
            if opt_path is None:
                continue
            if primary_path.exists() and not opt_path.exists():
                continue
            opt_extra = ["--ctx", "32768"]
            dslot = optional_drafters.get(opt_slot)
            if dslot and manifest.get(dslot) is not None and manifest[dslot].exists():
                opt_extra = ["--drafter-path", str(manifest[dslot]), *opt_extra]
            opt_res = _run_batch_matrix_case(
                seppia_bin,
                opt_path,
                opt_extra,
                port,
                opt_slot,
                cid,
                vram_gib=vram_gib,
                backing_tier=backing_tier,
                serve_identity_flags=id_flags,
            )
            sub_cases[opt_slot] = opt_res
            all_id_pass = all_id_pass and bool(opt_res.get("serve_identity_pass", False))
            if not opt_res.get("serve_identity_pass", False):
                all_id_fails.extend(f"[{opt_slot}] {f}" for f in (opt_res.get("serve_identity_failures") or ["failed"]))
            all_parity_errs.extend(f"[{opt_slot}] {e}" for e in (opt_res.get("plan_stats_parity_errors") or []))
            all_warns.extend(opt_res.get("perf_warns") or [])
            worst_dg = _worst_graph(worst_dg, opt_res.get("decode_graph", "N/A"), required=True)
        if sub_cases:
            primary_res["sub_cases"] = {"qwen4_iq4xs": dict(primary_res), **sub_cases}
            primary_res["serve_identity_pass"] = all_id_pass
            primary_res["serve_identity_failures"] = all_id_fails
            primary_res["decode_graph"] = worst_dg
            primary_res["plan_stats_parity_errors"] = all_parity_errs
            primary_res["perf_warns"] = sorted(set(all_warns))
        return primary_res

    if cid == "D1_quant_lora_ctrlvec":
        probe_prompt = "State 17 * 23 as a single integer and nothing else."
        warns: list[str] = []

        def run_probe(model_path: Path, extra_args: list[str]) -> str:
            with managed_server(seppia_bin, model_path, ["--ctx", "8192", *extra_args], port) as (url, log_path):
                out_text = _chat_completion(url, probe_prompt, max_tokens=32)
                log_text = log_path.read_text(encoding="utf-8", errors="replace")
            warns.extend(parse_perf_lines(log_text)["perf_warns"])
            return out_text

        with tempfile.TemporaryDirectory(prefix="seppia_gate_d1_") as tmp_s:
            tmp = Path(tmp_s)
            q36 = manifest["qwen36_fp8_or_nvfp4"]
            q4 = manifest["qwen4_iq4xs"]
            q_stem, q_in, q_out = detect_q_proj_target(q36)
            lora_zero = write_synthetic_lora_safetensors(
                tmp / "lora_zero",
                tensor_prefix=q_stem,
                in_features=q_in,
                out_features=q_out,
                zero_delta=True,
            )
            lora_active = write_synthetic_lora_safetensors(
                tmp / "lora_active",
                tensor_prefix=q_stem,
                in_features=q_in,
                out_features=q_out,
                zero_delta=False,
            )
            cv_hidden, cv_layers = detect_model_geometry(q4, seppia_bin=seppia_bin)
            cv_path = tmp / "ctrlvec.gguf"
            write_synthetic_control_vector_gguf(cv_path, hidden=cv_hidden, layers=cv_layers)

            base_q36 = run_probe(q36, [])
            zero_q36 = run_probe(q36, ["--lora", f"{lora_zero}:1.0"])
            act_q36 = run_probe(q36, ["--lora", f"{lora_active}:1.0"])
            base_q4 = run_probe(q4, [])
            zero_cv = run_probe(q4, ["--control-vector", f"{cv_path}:0.0"])
            act_cv = run_probe(q4, ["--control-vector", f"{cv_path}:0.5"])

        return {
            "lora_target_prefix": q_stem,
            "lora_in_features": q_in,
            "lora_out_features": q_out,
            "ctrlvec_hidden": cv_hidden,
            "ctrlvec_layers": cv_layers,
            "lora_zero_delta_exact": base_q36 == zero_q36 and bool(base_q36.strip()),
            "lora_active_ok": bool(act_q36.strip()),
            "ctrlvec_zero_delta_exact": base_q4 == zero_cv and bool(base_q4.strip()),
            "ctrlvec_active_ok": bool(act_cv.strip()),
            "perf_warns": sorted(set(warns)),
        }

    if cid == "E1_mem_leak_and_quality":
        with tempfile.TemporaryDirectory(prefix="seppia_gate_e1_") as tmp_s:
            mem_json = Path(tmp_s) / "mem.json"
            mem_cmd = [
                sys.executable,
                str(ROOT / "scripts" / "profile_mem.py"),
                "--repeat", "2",
                "--max-vram-leak-mb", "0",
                "--forbid-nonzero",
                "--forbid-orphans",
                "--json", str(mem_json),
                "--",
                str(seppia_bin),
                "bench",
                str(manifest["qwen4_iq4xs"]),
                "--drafter", "dflash2",
                "--drafter-path", str(manifest["qwen4_dflash2"]),
                "--suite", "smoke",
                "--limit", "1",
                "--runs", "1",
            ]
            pm = subprocess.run(mem_cmd, cwd=ROOT, capture_output=True, text=True)
            if pm.returncode != 0 or not mem_json.is_file():
                raise RuntimeError(f"profile_mem failed (rc={pm.returncode}): {pm.stderr[-500:]}")
            mdata = json.loads(mem_json.read_text(encoding="utf-8"))
            runs = mdata.get("runs") or []
            vram_leak = max((float(r.get("vram_leak_mb") or 0.0) for r in runs), default=0.0)
            orphans = max((int(r.get("orphan_count") or 0) for r in runs), default=0)
            fd_leak = (
                max(0, int(runs[-1].get("peak_fds") or 0) - int(runs[0].get("peak_fds") or 0))
                if len(runs) >= 2
                else 0
            )
            out: dict[str, Any] = {
                "vram_leak_mb": vram_leak,
                "fd_leak": fd_leak,
                "orphans": orphans,
                "perf_warns": [],
            }
            q4_ref = resolve_family_golden_path(
                "qwen4", manifest, model_path=manifest["qwen4_iq4xs"]
            )
            if q4_ref is not None:
                val = run_validate_logits_json(
                    seppia_bin,
                    manifest["qwen4_iq4xs"],
                    q4_ref,
                )
                out["logit_validate_pass"] = val["pass"]
                out["logit_kl_max"] = val["max_kl"]
                out["logit_mean_kl"] = val["mean_kl"]
                out["logit_top1_rate"] = val["top1_rate"]
                out["logit_non_finite_stages"] = val["non_finite_stages"]
                out["logit_prompt_ids_match"] = val["prompt_ids_match"]
                out["reference_oracle"] = val["reference_oracle"]
                out["perf_warns"].extend(val.get("perf_warns", []))
            if with_truetok:
                raise ValueError("truetok evaluation runs via _run_truetok_sweep, not inside _run_case")
            if with_nsys:
                trace_prefix = Path(tmp_s) / "e1_nsys"
                nsys_env = dict(os.environ)
                tmpdir_val = nsys_env.get("TMPDIR")
                if tmpdir_val:
                    Path(tmpdir_val).mkdir(parents=True, exist_ok=True)
                nsys_p = subprocess.run(
                    [
                        str(ROOT / "scripts" / "profile_nsys.sh"),
                        "-o", str(trace_prefix),
                        "--",
                        str(seppia_bin),
                        "bench",
                        str(manifest["qwen4_iq4xs"]),
                        "--drafter", "dflash2",
                        "--drafter-path", str(manifest["qwen4_dflash2"]),
                        "--concurrency", "1",
                        "--requests", "1",
                        "--tokens", "256",
                    ],
                    cwd=ROOT,
                    env=nsys_env,
                    capture_output=True,
                    text=True,
                )
                sqlite_path = Path(f"{trace_prefix}.sqlite")
                if nsys_p.returncode != 0 or not sqlite_path.is_file():
                    raise RuntimeError(f"profile_nsys.sh failed (rc={nsys_p.returncode}): {nsys_p.stderr[-400:]}")
                bud_p = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / "check_nsys_budget.py"),
                        "--sqlite", str(sqlite_path),
                        "--strict",
                    ],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                )
                if bud_p.returncode != 0:
                    diag = "\n".join(p for p in (bud_p.stdout.strip(), bud_p.stderr.strip()) if p)
                    raise RuntimeError(
                        f"check_nsys_budget.py failed (rc={bud_p.returncode}): {diag[-1200:]}"
                    )
                out["nsys_checked"] = True
            parity_map, parity_errs, parity_warns = _verify_shipped_models_plan_parity(
                seppia_bin,
                manifest,
                port,
                vram_gib=vram_gib,
                cc=gpu_cc,
                skip_families=skip_parity_families,
                check_exists=True,
            )
            if parity_map:
                out["model_parity"] = parity_map
            if parity_errs:
                out["plan_stats_parity_errors"] = parity_errs
            if parity_warns:
                out["perf_warns"] = sorted(set([*out["perf_warns"], *parity_warns]))
            return out

    if cid == "Z1_zero_flag_defaults":
        model_path = manifest["qwen4_iq4xs"]
        extra_args: list[str] = []
        forbidden = assert_zero_tuning_flags(extra_args)
        plan_doc = run_seppia_plan_json(seppia_bin, model_path, label=cid)
        prompt = make_reuse_prompt(2048)
        with managed_server(seppia_bin, model_path, extra_args, port) as (url, log_path):
            _chat_completion(url, prompt, max_tokens=64)
            _chat_completion(url, prompt + "\nConfirm again concisely.", max_tokens=64)
            stats_raw = _http_json(f"{url}/v1/stats", None, timeout_s=10.0)
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
        perf = parse_perf_lines(log_text)
        sstats = parse_server_stats(stats_raw)
        recs = perf["records"]
        if len(recs) < 2:
            raise RuntimeError(f"Z1 expected >=2 [seppia:perf] lines, got {len(recs)}")
        turn1, turn2 = recs[-2], recs[-1]
        q4_parity_errors = check_plan_vs_stats_parity(plan_doc, stats_raw)
        extra_parity_map, extra_parity_errs, extra_parity_warns = _verify_shipped_models_plan_parity(
            seppia_bin,
            manifest,
            port,
            vram_gib=vram_gib,
            cc=gpu_cc,
            skip_families=frozenset({"qwen4"}),
            check_exists=True,
        )
        parity_errors = [*q4_parity_errors, *extra_parity_errs]
        require_l2_hints = True
        try:
            doc_p = subprocess.run(
                [str(seppia_bin), "doctor", "--json"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=30.0,
            )
            if doc_p.returncode == 0 and doc_p.stdout.strip():
                doc_json = json.loads(doc_p.stdout)
                build_l2 = (doc_json.get("build") or {}).get("l2_hints")
                if isinstance(build_l2, bool):
                    require_l2_hints = build_l2
        except Exception:  # noqa: BLE001
            pass
        out_z1: dict[str, Any] = {
            "model_id": "qwen4_iq4xs",
            **_decode_measurements(stats_raw, turn2),
            "zero_tuning_flags_ok": len(forbidden) == 0,
            "forbidden_tuning_flags": forbidden,
            "plan_stats_parity_errors": parity_errors,
            "require_l2_hints": require_l2_hints,
            "l2_hints": sstats["l2_hints"] if sstats["l2_hints"] != "N/A" else turn2["l2_hints"],
            "pruned_unembed_active": sstats.get("pruned_unembed_active"),
            "host_kv_budget_bytes": sstats.get("host_kv_budget_bytes"),
            "decode_graph": turn2["decode_graph"],
            "spec_graph": turn2["spec_graph"],
            "reuse_mode": turn2["reuse_mode"],
            "reused_pct": turn2["reused_pct"],
            "prefill_tok_s": turn1["prefill_tok_s"],
            "accept_rate": turn2["accept_rate"],
            "perf_warns": sorted(set(perf["perf_warns"] + sstats["perf_warns"] + extra_parity_warns)),
        }
        if extra_parity_map:
            out_z1["model_parity"] = {
                "qwen4": {
                    "model_slot": "qwen4_iq4xs",
                    "kv_format": sstats["kv_format"],
                    "drafter_kind": sstats["drafter_kind"],
                    "actual_slots": sstats["actual_slots"],
                    "recommended_max_slots": plan_doc.get("recommended_max_slots"),
                    "min_layer_live_slots": sstats.get("min_layer_live_slots"),
                    "plan_stats_parity_errors": q4_parity_errors,
                },
                **extra_parity_map,
            }
        return out_z1

    if cid == "L1_long_ctx_kv_grow":
        model_path = manifest["qwen4_iq4xs"]
        extra_args = build_l1_args(manifest, kv_format="fp8", ctx_tokens=1048576)
        short_prompt = "State 19 * 29 as a single integer."
        long_prompt = make_reuse_prompt(524288)
        with managed_server(seppia_bin, model_path, extra_args, port, startup_timeout_s=240.0) as (url, log_path):
            _chat_completion(url, short_prompt, max_tokens=32)
            stats_before = _http_json(f"{url}/v1/stats", None, timeout_s=10.0)
            _chat_completion(url, long_prompt, max_tokens=32, timeout_s=600.0)
            stats_peak = _http_json(f"{url}/v1/stats", None, timeout_s=10.0)
            _chat_completion(url, short_prompt + " Again.", max_tokens=32)
            stats_after = _http_json(f"{url}/v1/stats", None, timeout_s=10.0)
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
        perf = parse_perf_lines(log_text)
        s_before = parse_server_stats(stats_before)
        s_peak = parse_server_stats(stats_peak)
        s_after = parse_server_stats(stats_after)
        recs = perf["records"]
        if len(recs) < 3:
            raise RuntimeError(f"L1 expected >=3 [seppia:perf] lines, got {len(recs)}")
        regrow_ok = True
        baseline_min = (
            s_before["min_layer_live_slots"]
            if s_before["min_layer_live_slots"] is not None
            else s_after["max_layer_slots"]
        )
        if s_after["min_layer_live_slots"] is not None and baseline_min is not None:
            regrow_ok = s_after["min_layer_live_slots"] >= baseline_min
        return {
            "model_id": "qwen4_iq4xs",
            **_decode_measurements(stats_after, recs[-1], "fp8"),
            "decode_graph": recs[-1]["decode_graph"],
            "spec_graph": recs[-1]["spec_graph"],
            "prefill_tok_s": recs[-2]["prefill_tok_s"],
            "kv_mapped_pages_before": s_before["kv_mapped_pages"],
            "kv_mapped_pages_peak": s_peak["kv_mapped_pages"],
            "kv_mapped_pages_after": s_after["kv_mapped_pages"],
            "spill_elastic_layers": s_peak["spill_elastic_layers"],
            "spill_hit_pct": s_peak["spill_hit_pct"],
            "min_layer_live_slots_before": s_before["min_layer_live_slots"],
            "min_layer_live_slots_peak": s_peak["min_layer_live_slots"],
            "min_layer_live_slots_after": s_after["min_layer_live_slots"],
            "max_layer_slots": s_after["max_layer_slots"],
            "regrow_recovered": regrow_ok,
            "perf_warns": sorted(set(perf["perf_warns"] + s_after["perf_warns"])),
        }

    if cid == "V1_vision_serve_matrix":
        import base64

        model_path = manifest["qwen4_iq4xs"]
        fixture_path = ROOT / "tests" / "golden" / "vision" / "fixtures" / "solid_red_40x40.png"
        if not fixture_path.exists():
            raise RuntimeError(f"V1 missing vision fixture: {fixture_path}")
        img_uri = "data:image/png;base64," + base64.b64encode(fixture_path.read_bytes()).decode("ascii")
        turn1_messages = [
            {
                "role": "system",
                "content": (
                    "You are a concise visual inspection assistant evaluating solid color test "
                    "patches for automated multimodal prefix cache verification. Always inspect "
                    "the attached image carefully, identify the single dominant color name in "
                    "plain English, and reply with only that color word and a trailing period "
                    "without any extra explanation or commentary."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img_uri}},
                    {"type": "text", "text": "Name the dominant color of this image in one word."},
                ],
            },
        ]
        turn2_messages = turn1_messages + [
            {"role": "assistant", "content": "Red."},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img_uri}},
                    {"type": "text", "text": "Confirm the color of the second image in one word."},
                ],
            },
        ]

        def _vision_chat(url: str, messages: list[dict[str, Any]]) -> str:
            payload = {
                "model": "seppia",
                "messages": messages,
                "max_tokens": 16,
                "temperature": 0.0,
                "seed": 42,
            }
            resp = _http_json(f"{url}/v1/chat/completions", payload, timeout_s=180.0)
            choices = resp.get("choices") or []
            if not choices:
                return ""
            return str((choices[0].get("message") or {}).get("content") or "")

        def _run_vision_for_model(m_path: Path, m_id: str, mmproj_path: Path | None) -> dict[str, Any] | None:
            mm_args = ["--vision-path", str(mmproj_path)] if (mmproj_path is not None and mmproj_path.exists()) else []
            if m_id != "qwen4_iq4xs":
                probe_plan = run_seppia_plan_json(
                    seppia_bin, m_path, ["--ctx", "8192", "--kv-grow", *mm_args], label=f"V1[{m_id}]"
                )
                if str(probe_plan.get("vision_mode") or "").strip().lower() == "off":
                    return None
            v_args = ["--vision", "dynamic", "--ctx", "8192", "--kv-grow", *mm_args]
            with managed_server(seppia_bin, m_path, v_args, port, startup_timeout_s=180.0) as (
                url,
                log_path,
            ):
                init_stats = _http_json(f"{url}/v1/stats", None, timeout_s=10.0)
                if init_stats.get("has_vision") is False:
                    raise RuntimeError(f"V1[{m_id}]: server started with has_vision=False despite --vision dynamic")
                r1a = _vision_chat(url, turn1_messages)
                r1b = _vision_chat(url, turn1_messages)
                _vision_chat(url, turn2_messages)
                stats_raw = _http_json(f"{url}/v1/stats", None, timeout_s=10.0)
                log_text = log_path.read_text(encoding="utf-8", errors="replace")
            perf = parse_perf_lines(log_text)
            recs = perf["records"]
            if len(recs) < 3:
                raise RuntimeError(f"V1[{m_id}] expected >=3 [seppia:perf] lines, got {len(recs)}")
            return {
                "model_id": m_id,
                "decode_graph": recs[-1]["decode_graph"],
                "vision_repeat_exact": r1a == r1b and len(r1a) > 0,
                "vision_reuse_ok": (
                    recs[-1]["reuse_mode"] in ("extend", "checkpoint", "parked")
                    and float(recs[-1]["reused_pct"]) > 0.0
                ),
                "reuse_mode": recs[-1]["reuse_mode"],
                "turn2_reused_pct": recs[-1]["reused_pct"],
                "prefill_tok_s": recs[-3]["prefill_tok_s"],
                **_decode_measurements(stats_raw, recs[-1]),
                "perf_warns": sorted(set(perf["perf_warns"])),
            }

        primary_v1 = _run_vision_for_model(model_path, "qwen4_iq4xs", manifest.get("qwen4_mmproj"))
        assert primary_v1 is not None
        opt_vision_slots = (
            ("qwen36_fp8_or_nvfp4", "qwen36_mmproj"),
            ("mistral5_mxfp4", "mistral5_mmproj"),
            ("muse_glimmer_checkpoint", "muse_glimmer_mmproj"),
            ("inkling2_q4km", "inkling2_mmproj"),
        )
        v1_subs: dict[str, dict[str, Any]] = {}
        for slot_name, mm_slot in opt_vision_slots:
            opt_p = manifest.get(slot_name)
            if opt_p is None or (model_path.exists() and not opt_p.exists()):
                continue
            sub_res = _run_vision_for_model(opt_p, slot_name, manifest.get(mm_slot))
            if sub_res is not None:
                v1_subs[slot_name] = sub_res
        if v1_subs:
            all_rows = [primary_v1, *v1_subs.values()]
            primary_v1["sub_cases"] = {"qwen4_iq4xs": dict(primary_v1), **v1_subs}
            primary_v1["vision_repeat_exact"] = all(bool(r["vision_repeat_exact"]) for r in all_rows)
            primary_v1["vision_reuse_ok"] = all(bool(r["vision_reuse_ok"]) for r in all_rows)
            for r in v1_subs.values():
                primary_v1["decode_graph"] = _worst_graph(primary_v1["decode_graph"], r["decode_graph"], required=True)
            primary_v1["perf_warns"] = sorted(set(w for r in all_rows for w in r.get("perf_warns", [])))
        return primary_v1

    if cid == "M1_auto_ctx_near_max_admit":
        extra_args = [
            "--drafter", "dflash2",
            "--drafter-path", str(manifest["qwen4_dflash2"]),
            "--ctx", "auto",
            "--vram-budget", "20gb",
            "--quant", "kv=seal3",
            "--embed-host",
            "--vision", "dynamic",
        ]
        with managed_server(seppia_bin, manifest["qwen4_iq4xs"], extra_args, port) as (url, log_path):
            initial_stats = _http_json(f"{url}/v1/stats", None, timeout_s=10.0)
            log_offset = len(log_path.read_text(encoding="utf-8", errors="replace"))
            probe = memory_growth.exercise_auto_max_ctx(
                url,
                initial_stats,
                _http_json,
                log_path=log_path,
                log_offset=log_offset,
            )
            stats_final = _http_json(f"{url}/v1/stats", None, timeout_s=10.0)
        sstats = parse_server_stats(stats_final)
        return {
            "model_id": "qwen4_iq4xs",
            "kv_format": str((stats_final.get("kv") or {}).get("format") or "seal3"),
            "vram_budget_gb": 20,
            **probe,
            "decode_graph": probe.get("decode_graph") or sstats["decode_graph"],
            "spec_graph": probe.get("spec_graph") or sstats["spec_graph"],
            "perf_warns": sorted(set([*(probe.get("perf_warns") or []), *sstats["perf_warns"]])),
        }

    if cid == "M2_wsl2_sim_ple_verify":
        hw = collect_hardware_metadata()
        host_ram_gib = float(hw.get("host_ram_gib") or 0.0)
        half_ram_mib = max(4096, int((host_ram_gib * 1024.0) // 2)) if host_ram_gib > 0.0 else 16384
        wsl2_env = dict(os.environ)
        wsl2_env["SEPPIA_SIMULATE_WSL2"] = "1"
        wsl2_env["SEPPIA_HOST_PIN_LIMIT_MB"] = str(half_ram_mib)
        extra_args = [
            "--drafter", "dflash2",
            "--drafter-path", str(manifest["qwen4_dflash2"]),
            "--quant", "kv=seal3",
            "--ctx", "auto",
            "--embed-host",
            "--vision", "dynamic",
        ]
        res = _run_reuse(
            seppia_bin,
            manifest["qwen4_iq4xs"],
            extra_args,
            port,
            "seal3",
            "qwen4_iq4xs",
            env=wsl2_env,
        )
        res["wsl2_simulated"] = True
        res["host_pin_limit_mb"] = half_ram_mib
        res["require_spec_graph"] = True
        return res

    if cid == "M3_deepseek_paged_mla":
        extra_args = [
            "--max-batch", "4",
            "--kv-grow", "on",
            "--kv-resident", "auto",
            "--ctx", "32768",
        ]
        prompt = make_reuse_prompt(2048)
        followup = prompt + "\nConfirm again concisely."
        ds_tier = detect_backing_tier(manifest["deepseek_checkpoint"]).get("tier")
        id_allow_args = _allow_fallback_note_args(cid) if ds_tier == "nvme_mmap" else []
        if ds_tier == "nvme_mmap":
            id_allow_args = [*id_allow_args, "--max-overlap-ratio", "1.15"]
        ds_req_timeout_s = 600.0 if ds_tier in ("nvme_mmap", "nfs_mmap") else 180.0
        if ds_tier in ("nvme_mmap", "nfs_mmap"):
            id_allow_args = [*id_allow_args, "--timeout-s", "600"]
        with managed_server(seppia_bin, manifest["deepseek_checkpoint"], extra_args, port) as (url, log_path):
            id_rc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "check_serve_identity.py"),
                    "--url", url,
                    "--concurrency", "4",
                    "--long-prompt",
                    "--strict-perf",
                    *id_allow_args,
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            _chat_completion(url, prompt, max_tokens=64, timeout_s=ds_req_timeout_s)
            _chat_completion(url, followup, max_tokens=64, timeout_s=ds_req_timeout_s)
            stats_raw = _http_json(f"{url}/v1/stats", None, timeout_s=10.0)
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
        perf = parse_perf_lines(log_text)
        sstats = parse_server_stats(stats_raw)
        recs = perf["records"]
        if len(recs) < 2:
            raise RuntimeError(f"M3 expected >=2 [seppia:perf] lines, got {len(recs)}")
        turn1, turn2 = recs[-2], recs[-1]
        return {
            "model_id": "deepseek_checkpoint",
            "requested_slots": 4,
            "actual_slots": sstats["actual_slots"],
            "serve_identity_pass": id_rc.returncode == 0,
            "serve_identity_failures": _extract_serve_identity_failures(id_rc),
            **_decode_measurements(stats_raw, turn2),
            "reuse_mode": turn2["reuse_mode"],
            "reused_pct": turn2["reused_pct"],
            "prefill_tok_s": turn1["prefill_tok_s"],
            "decode_graph": turn2["decode_graph"],
            "spec_graph": turn2["spec_graph"],
            "perf_warns": sorted(set(perf["perf_warns"] + sstats["perf_warns"])),
        }

    if cid == "M4_soak_smoke":
        extra_args = [
            "--drafter", "dflash2",
            "--drafter-path", str(manifest["qwen4_dflash2"]),
            "--ctx", "auto",
            "--vram-budget", "20gb",
            "--quant", "kv=seal3",
            "--embed-host",
            "--vision", "dynamic",
        ]
        pid_box: list[int] = []
        with managed_server(
            seppia_bin, manifest["qwen4_iq4xs"], extra_args, port, pid_out=pid_box
        ) as (url, log_path):
            soak_res = soak_test.run_soak(
                url,
                server_pid=pid_box[0] if pid_box else None,
                log_path=log_path,
                max_cycles=25,
                intermediate_probe_tokens=32768,
                allowed_warn_tags=CASE_ALLOWED_WARN_TAGS["M4_soak_smoke"],
                forbidden_warn_tags=FORBIDDEN_ALWAYS_WARN_TAGS,
            )
        return {
            "model_id": "qwen4_iq4xs",
            "kv_format": "seal3",
            "vram_budget_gb": 20,
            "soak": soak_res,
            "vram_leak_mb": max(0.0, float(soak_res.get("vram_delta_mib") or 0.0)),
            "fd_leak": max(0, int(soak_res.get("fd_delta") or 0)),
            "decode_graph": _soak_decode_graph(soak_res),
            "perf_warns": list(soak_res.get("forbidden_warns") or []),
        }

    if cid == "M5_vram_budget_ladder":
        eff_vram_gib = vram_gib if vram_gib > 0.0 else float(collect_hardware_metadata().get("vram_gib") or 0.0)
        budgets = compute_vram_ladder_budgets(eff_vram_gib, tier=tier)
        model_path = manifest["qwen4_iq4xs"]
        prompt = make_reuse_prompt(2048)
        followup_warm = prompt + "\nBriefly summarize the key points above."
        followup = prompt + "\nExplain in detail, step by step, why each constraint and metric above matters."
        rungs: list[dict[str, Any]] = []
        all_warns: list[str] = []
        ladder_decode_graph: str | None = None
        gpu_mon = profile_mem.GpuMonitor(None)
        try:
            for b_gb in budgets:
                b_str = f"{int(b_gb)}" if float(b_gb).is_integer() else f"{b_gb:.1f}"
                extra_args = [
                    "--drafter", "dflash2",
                    "--drafter-path", str(manifest["qwen4_dflash2"]),
                    "--vram-budget", f"{b_str}gb",
                    "--ctx", "auto",
                    "--kv-grow", "on",
                    "--max-batch", "auto",
                ]
                pid_box: list[int] = []
                with managed_server(
                    seppia_bin, model_path, extra_args, port, pid_out=pid_box
                ) as (url, log_path):
                    _chat_completion(url, prompt, max_tokens=64)
                    _chat_completion(url, followup_warm, max_tokens=64)
                    _chat_completion(url, followup, max_tokens=128)
                    _chat_completion(url, followup, max_tokens=128)
                    _chat_completion(url, followup, max_tokens=128)
                    _chat_completion(url, followup, max_tokens=128)
                    stats_raw = _http_json(f"{url}/v1/stats", None, timeout_s=10.0)
                    _tot, procs = gpu_mon.sample()
                    pid = pid_box[0] if pid_box else -1
                    nvml_bytes = int(round(procs.get(pid, 0.0) * 1024.0 * 1024.0))
                    if nvml_bytes <= 0:
                        gpu_d = stats_raw.get("gpu") or {}
                        nvml_bytes = int(gpu_d.get("process_vram_bytes") or 0)
                        if nvml_bytes <= 0:
                            nvml_bytes = int(gpu_d.get("vram_used_bytes") or 0)
                    log_text = log_path.read_text(encoding="utf-8", errors="replace")
                perf = parse_perf_lines(log_text)
                sstats = parse_server_stats(stats_raw)
                recs = perf["records"]
                if not recs:
                    raise RuntimeError(f"M5 budget {b_str}gb emitted 0 [seppia:perf] lines")
                last_rec = recs[-1]
                kv_d = stats_raw.get("kv") or {}
                adm_d = stats_raw.get("admission") or {}
                fitted_ctx = int(kv_d.get("max_tokens") or 0)
                spill_d = stats_raw.get("spill") if isinstance(stats_raw.get("spill"), dict) else {}
                moe_d = stats_raw.get("moe_cache") if isinstance(stats_raw.get("moe_cache"), dict) else {}
                live_slots = int(
                    sstats.get("min_layer_live_slots")
                    or moe_d.get("live_slots")
                    or 0
                )
                static_resident = (
                    live_slots == 0
                    and spill_d.get("active") is False
                    and int(spill_d.get("spilled_layers") or 0) == 0
                    and int(moe_d.get("max_slots") or 0) == 0
                )
                timed_recs = recs[-3:] if len(recs) >= 3 else recs
                timed_speeds = sorted(float(r["decode_tok_s"]) for r in timed_recs)
                decode_tok_s = timed_speeds[len(timed_speeds) // 2]
                batch_slots = int(sstats["actual_slots"] or 0)
                warns = sorted(set(perf["perf_warns"] + sstats["perf_warns"]))
                all_warns.extend(warns)
                rung_dg = str(last_rec.get("decode_graph") or "N/A")
                if sstats.get("decode_graph") not in (None, "N/A"):
                    rung_dg = _worst_graph(rung_dg, sstats["decode_graph"], required=True)
                ladder_decode_graph = (
                    rung_dg
                    if ladder_decode_graph is None
                    else _worst_graph(ladder_decode_graph, rung_dg, required=True)
                )
                floor_collapsed = bool(
                    kv_d.get("floor_collapsed")
                    or adm_d.get("floor_collapsed")
                    or stats_raw.get("floor_collapsed")
                    or fitted_ctx <= 0
                    or (not static_resident and live_slots <= 0)
                    or decode_tok_s <= 0.0
                    or batch_slots < 1
                    or any("floor_collapse" in w or "kv_grow_oom_clamped" in w for w in warns)
                )
                rung_entry: dict[str, Any] = {
                    "budget_gb": float(b_gb),
                    "budget_bytes": int(round(b_gb * (1024 ** 3))),
                    "nvml_process_vram_bytes": nvml_bytes,
                    "kv_format": str(last_rec.get("kv_format") or kv_d.get("format") or ""),
                    "fitted_ctx_tokens": fitted_ctx,
                    "live_moe_slots": live_slots,
                    "decode_tok_s": decode_tok_s,
                    "max_batch_slots": batch_slots,
                    "decode_graph": rung_dg,
                    "floor_collapsed": floor_collapsed,
                    "perf_warns": warns,
                }
                if static_resident:
                    rung_entry["static_resident"] = True
                rungs.append(rung_entry)
        finally:
            gpu_mon.close()
        return {
            "model_id": "qwen4_iq4xs",
            "ladder_rungs": rungs,
            "decode_graph": ladder_decode_graph if ladder_decode_graph is not None else "N/A",
            "perf_warns": sorted(set(all_warns)),
        }

    if cid == "M6_1m_grow_shrink_direct_recovery":
        extra_args = [
            "--drafter", "dflash2",
            "--drafter-path", str(manifest["qwen4_dflash2"]),
            "--ctx", "auto",
            "--kv-grow", "on",
            "--quant", "kv=seal2",
        ]
        short_prompt = "State 23 * 29 as a single integer."
        mid_prompt = make_reuse_prompt(16384)
        pid_box: list[int] = []
        gpu_mon = profile_mem.GpuMonitor(None)
        try:
            with managed_server(
                seppia_bin,
                manifest["qwen4_iq4xs"],
                extra_args,
                port,
                startup_timeout_s=240.0,
                pid_out=pid_box,
            ) as (url, log_path):
                pid = pid_box[0] if pid_box else -1
                warm_sparse = make_reuse_prompt(2560)
                _chat_completion(url, warm_sparse, max_tokens=8)
                _chat_completion(url, warm_sparse + "\nConfirm.", max_tokens=8)
                _chat_completion(url, short_prompt, max_tokens=64, cache_prompt=False)
                base_stats = _http_json(f"{url}/v1/stats", None, timeout_s=10.0)
                base_vram_mib = float(gpu_mon.sample()[1].get(pid, 0.0))
                if base_vram_mib <= 0.0:
                    base_vram_mib = float((base_stats.get("gpu") or {}).get("vram_used_bytes") or 0) / (
                        1024.0 * 1024.0
                    )
                base_log = log_path.read_text(encoding="utf-8", errors="replace")
                base_recs = parse_perf_lines(base_log)["records"]
                base_dec = float(base_recs[-1]["decode_tok_s"]) if base_recs else 0.0

                probe = memory_growth.exercise_auto_max_ctx(
                    url, base_stats, _http_json, log_path=log_path, log_offset=len(base_log)
                )
                _chat_completion(url, mid_prompt, max_tokens=32, timeout_s=300.0)
                _chat_completion(url, short_prompt, max_tokens=64, cache_prompt=False)
                post_stats = _http_json(f"{url}/v1/stats", None, timeout_s=10.0)
                post_vram_mib = float(gpu_mon.sample()[1].get(pid, 0.0))
                if post_vram_mib <= 0.0:
                    post_vram_mib = float((post_stats.get("gpu") or {}).get("vram_used_bytes") or 0) / (
                        1024.0 * 1024.0
                    )
                full_log = log_path.read_text(encoding="utf-8", errors="replace")
        finally:
            gpu_mon.close()
        if base_vram_mib <= 0.0 or post_vram_mib <= 0.0:
            raise RuntimeError(
                f"M6 VRAM measurement failed closed: base_vram_mib={base_vram_mib}, post_vram_mib={post_vram_mib}"
            )
        perf = parse_perf_lines(full_log)
        s_base = parse_server_stats(base_stats)
        s_post = parse_server_stats(post_stats)
        post_dec = float(perf["records"][-1]["decode_tok_s"]) if perf["records"] else 0.0
        base_live = int(s_base.get("min_layer_live_slots") or (base_stats.get("moe_cache") or {}).get("live_slots") or 0)
        post_live = int(s_post.get("min_layer_live_slots") or (post_stats.get("moe_cache") or {}).get("live_slots") or 0)
        base_direct_raw = (base_stats.get("moe_cache") or {}).get("direct_experts")
        if base_direct_raw is None:
            base_direct_raw = (base_stats.get("spill") or {}).get("direct_experts")
        post_direct_raw = (post_stats.get("moe_cache") or {}).get("direct_experts")
        if post_direct_raw is None:
            post_direct_raw = (post_stats.get("spill") or {}).get("direct_experts")
        if type(base_direct_raw) is not int or type(post_direct_raw) is not int:
            raise RuntimeError(
                "M6 /v1/stats missing direct_experts telemetry (refusing to alias live_slots): "
                f"base={base_direct_raw!r}, post={post_direct_raw!r}"
            )
        log_delta = full_log[len(base_log):]
        live_graph_inst = _measure_live_graph_inst_count(post_stats, base_stats, log_delta)
        if live_graph_inst is None:
            raise RuntimeError(
                "M6 live_graph_inst_count unmeasured (expose "
                "perf_gates.live_graph_inst_count / live_graph_inst= telemetry)"
            )
        fitted_ctx = int(probe.get("fitted_ctx_tokens") or 0)
        base_kv = base_stats.get("kv") if isinstance(base_stats, dict) else None
        post_kv = post_stats.get("kv") if isinstance(post_stats, dict) else None
        base_mapped_pages = base_kv.get("mapped_pages") if isinstance(base_kv, dict) else None
        post_mapped_pages = post_kv.get("mapped_pages") if isinstance(post_kv, dict) else None
        base_vmm_bytes = base_kv.get("vmm_committed_bytes") if isinstance(base_kv, dict) else None
        post_vmm_bytes = post_kv.get("vmm_committed_bytes") if isinstance(post_kv, dict) else None
        base_reservoir_bytes = base_kv.get("reservoir_bytes") if isinstance(base_kv, dict) else None
        post_reservoir_bytes = post_kv.get("reservoir_bytes") if isinstance(post_kv, dict) else None
        kv_vmm_delta_mib = 0.0
        if (
            type(base_mapped_pages) is int
            and type(post_mapped_pages) is int
            and post_mapped_pages > base_mapped_pages
            and type(base_vmm_bytes) is int
            and type(post_vmm_bytes) is int
            and post_vmm_bytes > base_vmm_bytes
        ):
            kv_vmm_delta_mib = float(post_vmm_bytes - base_vmm_bytes) / (1024.0 * 1024.0)
        raw_vram_delta_mib = post_vram_mib - base_vram_mib
        vram_leak_mb = max(0.0, round(raw_vram_delta_mib - kv_vmm_delta_mib, 3))
        return {
            "model_id": "qwen4_iq4xs",
            "kv_format": "seal2",
            "near_1m_http_200": bool(probe.get("rejected_exact_max_tokens", False))
            and fitted_ctx >= M6_MIN_FITTED_CTX_TOKENS,
            "fitted_ctx_tokens": fitted_ctx,
            "min_fitted_ctx_tokens": M6_MIN_FITTED_CTX_TOKENS,
            "elastic_moe_active": bool(
                s_base.get("spill_active")
                or (s_base.get("spill_elastic_layers") or 0) > 0
                or base_live > 0
                or base_direct_raw > 0
            ),
            "baseline_live_slots": base_live,
            "post_live_slots": post_live,
            "baseline_direct_experts": base_direct_raw,
            "post_direct_experts": post_direct_raw,
            "baseline_mapped_pages": base_mapped_pages,
            "post_mapped_pages": post_mapped_pages,
            "baseline_kv_reservoir_bytes": base_reservoir_bytes,
            "post_kv_reservoir_bytes": post_reservoir_bytes,
            "kv_vmm_committed_delta_mib": round(kv_vmm_delta_mib, 3),
            "baseline_decode_tok_s": base_dec,
            "post_decode_tok_s": post_dec,
            "baseline_vram_mib": round(base_vram_mib, 3),
            "post_vram_mib": round(post_vram_mib, 3),
            "vram_leak_mb": vram_leak_mb,
            "live_graph_inst_count": live_graph_inst,
            "decode_graph": perf["records"][-1]["decode_graph"] if perf["records"] else "N/A",
            "perf_warns": sorted(set(perf["perf_warns"] + s_post["perf_warns"])),
        }

    if cid == "M7_mixed_soak_vision_abort_diskfull":
        admin_port = port + 1
        fixture_path = ROOT / "tests" / "golden" / "vision" / "fixtures" / "solid_red_40x40.png"
        if not fixture_path.is_file():
            raise RuntimeError(f"M7 required vision fixture not found: {fixture_path}")
        with tempfile.TemporaryDirectory(prefix="seppia_m7_disk_") as td:
            disk_dir = Path(td) / "kv_disk"
            disk_dir.mkdir(parents=True, exist_ok=True)
            extra_args = [
                "--drafter", "dflash2",
                "--drafter-path", str(manifest["qwen4_dflash2"]),
                "--ctx", "auto",
                "--kv-grow", "on",
                "--max-batch", "4",
                "--vision", "dynamic",
                "--admin-port", str(admin_port),
                "--model-cache", "32gb",
                "--kv-disk", str(disk_dir),
                "--kv-disk-budget", "256mb",
            ]
            mmproj = manifest.get("qwen4_mmproj")
            if mmproj is not None and Path(mmproj).exists():
                extra_args.extend(["--vision-path", str(mmproj)])
            pid_box: list[int] = []
            known_start: dict[int, int] = {}
            with managed_server(
                seppia_bin, manifest["qwen4_iq4xs"], extra_args, port, pid_out=pid_box
            ) as (url, log_path):
                server_pid = pid_box[0] if pid_box else None
                if server_pid is not None:
                    profile_mem.discover_tree(server_pid, known_start, None)
                soak_res = soak_test.run_soak(
                    url,
                    server_pid=server_pid,
                    log_path=log_path,
                    max_cycles=10,
                    concurrency=4,
                    intermediate_probe_tokens=32768,
                    admin_url=f"http://127.0.0.1:{admin_port}",
                    exercise_admin_controls=True,
                    vision_fixture=fixture_path,
                    disk_dir=disk_dir,
                    disk_quota_mib=256,
                    allowed_warn_tags=CASE_ALLOWED_WARN_TAGS["M7_mixed_soak_vision_abort_diskfull"],
                    forbidden_warn_tags=FORBIDDEN_ALWAYS_WARN_TAGS,
                )
                if server_pid is not None:
                    profile_mem.discover_tree(server_pid, known_start, None)
            orphans = _count_orphan_processes(pid_box[0] if pid_box else None, known_start)
        return {
            "model_id": "qwen4_iq4xs",
            "soak": soak_res,
            "admin_control_cycles": int(soak_res.get("admin_control_cycles") or 0),
            "disk_tmp_files_remaining": int(soak_res.get("disk_tmp_files_remaining") or 0),
            "vram_leak_mb": max(0.0, float(soak_res.get("vram_delta_mib") or 0.0)),
            "fd_leak": max(0, int(soak_res.get("fd_delta") or 0)),
            "orphans": orphans,
            "decode_graph": _soak_decode_graph(soak_res),
            "perf_warns": list(soak_res.get("forbidden_warns") or []),
        }

    if cid == "M8_wddm_wsl2_native_parity":
        hw = collect_hardware_metadata()
        host_ram_gib = float(hw.get("host_ram_gib") or 0.0)
        if host_ram_gib <= 0.0:
            raise RuntimeError(f"M8 unable to detect positive host_ram_gib (got {host_ram_gib!r})")
        host_ram_bytes = int(round(host_ram_gib * (1024 ** 3)))
        os_reserve_bytes = 2 * (1024 ** 3)
        pin_cap_bytes = compute_wddm_pin_cap_bytes(host_ram_bytes, os_reserve_bytes)
        if pin_cap_bytes <= 0:
            raise RuntimeError(
                f"M8 host_ram_bytes={host_ram_bytes} yields non-positive pin_cap_bytes={pin_cap_bytes}"
            )
        is_native_win_wsl = platform.system() == "Windows" or "microsoft" in platform.release().lower()
        run_env = dict(os.environ)
        if not is_native_win_wsl:
            run_env["SEPPIA_SIMULATE_WSL2"] = "1"
            run_env["SEPPIA_HOST_PIN_LIMIT_MB"] = str(pin_cap_bytes // (1024 * 1024))
        extra_args = [
            "--drafter", "dflash2",
            "--drafter-path", str(manifest["qwen4_dflash2"]),
            "--ctx", "auto",
            "--kv-grow", "on",
            "--spill-mode", "auto",
        ]
        plan_doc = run_seppia_plan_json(
            seppia_bin, manifest["qwen4_iq4xs"], extra_args, env=run_env, label="M8"
        )
        with managed_server(
            seppia_bin, manifest["qwen4_iq4xs"], extra_args, port, env=run_env
        ) as (url, log_path):
            initial_stats = _http_json(f"{url}/v1/stats", None, timeout_s=10.0)
            probe = memory_growth.exercise_auto_max_ctx(
                url,
                initial_stats,
                _http_json,
                log_path=log_path,
                log_offset=len(log_path.read_text(encoding="utf-8", errors="replace")),
            )
            stats_final = _http_json(f"{url}/v1/stats", None, timeout_s=10.0)
            tdr_crashes = count_tdr_or_304_crashes(log_path)
        is_wddm = _require_m8_field(plan_doc, stats_final, "is_wddm", bool, ("gpu", "is_wddm"))
        vmm_ram_parking = _require_m8_field(
            plan_doc, stats_final, "vmm_ram_parking", bool, ("kv", "vmm_ram_parking")
        )
        host_pin_limit_bytes = _require_m8_field(
            plan_doc, stats_final, "host_pin_limit_bytes", int, ("host", "pin_limit_bytes")
        )
        sstats = parse_server_stats(stats_final)
        gpu_s = stats_final.get("gpu") or {}
        phys_vram = int(gpu_s.get("vram_total_bytes") or round(float(hw.get("vram_gib") or 0.0) * (1024 ** 3)))
        ded_vram = int(gpu_s.get("vram_used_bytes") or 0)
        return {
            "model_id": "qwen4_iq4xs",
            "is_wddm": is_wddm,
            "vmm_ram_parking": vmm_ram_parking,
            "host_pin_limit_bytes": host_pin_limit_bytes,
            "host_ram_total_bytes": host_ram_bytes,
            "os_reserve_bytes": os_reserve_bytes,
            "dedicated_vram_used_bytes": ded_vram,
            "physical_vram_bytes": phys_vram,
            "tdr_or_304_crashes": tdr_crashes,
            "fitted_ctx_tokens": int(probe.get("fitted_ctx_tokens") or 0),
            "plan_stats_parity_errors": check_plan_vs_stats_parity(plan_doc, initial_stats),
            "decode_graph": probe.get("decode_graph") or sstats["decode_graph"],
            "perf_warns": sorted(set([*(probe.get("perf_warns") or []), *sstats["perf_warns"]])),
        }

    if cid == "M9_multigpu_isolation":
        base_flags = [
            "--drafter", "dflash2",
            "--drafter-path", str(manifest["qwen4_dflash2"]),
            "--vram-budget", "20gb",
            "--ctx", "auto",
            "--kv-grow", "on",
        ]
        pid0: list[int] = []
        pid1: list[int] = []
        parity_prompt = "State 31 * 37 as a single integer and nothing else."
        with (
            managed_server(
                seppia_bin, manifest["qwen4_iq4xs"], ["--device", "0", *base_flags], port, pid_out=pid0
            ) as (url0, log0),
            managed_server(
                seppia_bin, manifest["qwen4_iq4xs"], ["--device", "1", *base_flags], port + 2, pid_out=pid1
            ) as (url1, log1),
        ):
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f0 = pool.submit(
                    soak_test.run_soak,
                    url0,
                    server_pid=pid0[0] if pid0 else None,
                    log_path=log0,
                    gpu_index=0,
                    max_cycles=10,
                    allowed_warn_tags=CASE_ALLOWED_WARN_TAGS["M9_multigpu_isolation"],
                    forbidden_warn_tags=FORBIDDEN_ALWAYS_WARN_TAGS,
                )
                f1 = pool.submit(
                    soak_test.run_soak,
                    url1,
                    server_pid=pid1[0] if pid1 else None,
                    log_path=log1,
                    gpu_index=1,
                    max_cycles=10,
                    allowed_warn_tags=CASE_ALLOWED_WARN_TAGS["M9_multigpu_isolation"],
                    forbidden_warn_tags=FORBIDDEN_ALWAYS_WARN_TAGS,
                )
                soak0 = f0.result()
                soak1 = f1.result()
            out0 = _chat_completion(url0, parity_prompt, max_tokens=32)
            out1 = _chat_completion(url1, parity_prompt, max_tokens=32)
            txt0 = log0.read_text(encoding="utf-8", errors="replace")
            txt1 = log1.read_text(encoding="utf-8", errors="replace")
        exhausted_cnt = txt0.count("Exhausted") + txt1.count("Exhausted")
        return {
            "model_id": "qwen4_iq4xs",
            "soak_gpu0": soak0,
            "soak_gpu1": soak1,
            "cross_gpu_exhausted_count": exhausted_cnt,
            "bit_exact_parity": bool(out0.strip()) and out0 == out1,
            "decode_graph": _soak_decode_graph(soak0, soak1),
            "perf_warns": sorted(set([*(soak0.get("forbidden_warns") or []), *(soak1.get("forbidden_warns") or [])])),
        }

    raise ValueError(f"unknown case id: {cid}")


def collect_hardware_metadata() -> dict[str, Any]:
    hw: dict[str, Any] = {
        "gpu_name": "unknown",
        "cc": "unknown",
        "vram_gib": 0.0,
        "gpu_count": 0,
        "cuda_toolkit": "unknown",
        "driver": "unknown",
        "host_ram_gib": 0.0,
    }
    if shutil.which("nvidia-smi"):
        with contextlib.suppress(OSError, subprocess.SubprocessError, ValueError):
            r = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,compute_cap,memory.total,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5.0,
            )
            if r.returncode == 0 and r.stdout.strip():
                lines = [ln.strip() for ln in r.stdout.strip().splitlines() if ln.strip()]
                hw["gpu_count"] = len(lines)
                parts = [p.strip() for p in lines[0].split(",")]
                if len(parts) >= 4:
                    hw["gpu_name"] = parts[0]
                    hw["cc"] = "sm_" + parts[1].replace(".", "")
                    hw["vram_gib"] = round(float(parts[2]) / 1024.0, 2)
                    hw["driver"] = parts[3]
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
        m = re.search(r"MemTotal:\s+(\d+)\s+kB", meminfo)
        if m:
            hw["host_ram_gib"] = round(int(m.group(1)) / (1024.0 * 1024.0), 1)
    except OSError:
        pass
    return hw


def _build_hardware(binary: Path) -> dict[str, Any]:
    hw = collect_hardware_metadata()
    hw["os"] = "WSL" if "microsoft" in platform.release().lower() else platform.system()
    versions = set()
    for path in (binary.resolve().parent / "CMakeFiles").glob("*/CMakeCUDACompiler.cmake"):
        text = _read_optional_text(path)
        match = re.search(r'set\(CMAKE_CUDA_COMPILER_VERSION "(\d+\.\d+)', text or "")
        if match:
            versions.add(match[1])
    if len(versions) == 1:
        hw["cuda_toolkit"] = versions.pop()
    return hw


def binary_digest(binary: Path) -> str:
    digest = hashlib.sha256()
    with binary.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def current_git_sha() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5.0)
        if r.returncode == 0:
            return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def _unescape_mount_path(raw: str) -> str:
    return (
        raw.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


def _detect_mount_fstype(target_path: Path, mounts_text: str | None = None) -> tuple[str, str]:
    try:
        resolved = str(target_path.resolve()) if target_path.exists() else os.path.abspath(str(target_path))
    except OSError:
        resolved = os.path.abspath(str(target_path))

    if mounts_text is None:
        try:
            mounts_text = Path("/proc/mounts").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return "unknown", ""

    best_mp = ""
    best_fs = "unknown"
    for line in mounts_text.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mp = _unescape_mount_path(parts[1])
        fs = parts[2].lower()
        matches = (mp == "/") or (resolved == mp) or resolved.startswith(mp.rstrip("/") + "/")
        if matches and len(mp) >= len(best_mp):
            best_mp = mp
            best_fs = fs
    return best_fs, best_mp


def _measure_model_bytes(path: Path) -> int | None:
    if not path.exists():
        return None
    if path.is_file():
        m = SPLIT_GGUF_RE.match(path.name)
        if m:
            prefix, _, total_s = m.groups()
            total = 0
            found = 0
            for shard in path.parent.glob(f"{glob.escape(prefix)}-*-of-{glob.escape(total_s)}.gguf"):
                try:
                    total += shard.stat().st_size
                    found += 1
                except OSError:
                    continue
            if found > 0:
                return total
        try:
            return path.stat().st_size
        except OSError:
            return None
    if path.is_dir():
        weight_total = 0
        all_total = 0
        with contextlib.suppress(OSError):
            for entry in path.rglob("*"):
                if not entry.is_file():
                    continue
                try:
                    sz = entry.stat().st_size
                except OSError:
                    continue
                all_total += sz
                if entry.suffix.lower() in (".safetensors", ".gguf", ".bin"):
                    weight_total += sz
        return weight_total if weight_total > 0 else (all_total if all_total > 0 else 0)
    return None


def _read_mem_available_bytes(meminfo_text: str | None = None) -> int | None:
    if meminfo_text is None:
        try:
            meminfo_text = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
    m = re.search(r"MemAvailable:\s+(\d+)\s+kB", meminfo_text)
    if not m:
        m = re.search(r"MemFree:\s+(\d+)\s+kB", meminfo_text)
    return int(m.group(1)) * 1024 if m else None


def _parse_cgroup_bytes(raw: str | None, *, allow_zero: bool = False) -> int | None:
    if raw is None:
        return None
    s = raw.strip().lower()
    if not s or s == "max":
        return None
    try:
        val = int(s)
    except ValueError:
        return None
    if val < 0 or (not allow_zero and val == 0) or val >= (1 << 60):
        return None
    return val


def _reclaimable_file_bytes(stat_text: str | None) -> int:
    if not stat_text:
        return 0
    fields: dict[str, int] = {}
    keys = ("inactive_file", "active_file", "file_dirty", "file_writeback", "dirty", "writeback")
    for line in stat_text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in keys:
            with contextlib.suppress(ValueError):
                fields[parts[0]] = int(parts[1])
    total_file = fields.get("inactive_file", 0) + fields.get("active_file", 0)
    dirty = fields.get("file_dirty", fields.get("dirty", 0))
    writeback = fields.get("file_writeback", fields.get("writeback", 0))
    return max(0, total_file - dirty - writeback)


def _read_optional_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _cgroup_ancestor_dirs(base: Path, rel_path: str) -> list[Path]:
    dirs: list[Path] = [base]
    for part in rel_path.strip("/").split("/"):
        if not part or part == ".":
            continue
        if part == ".." or len(dirs) >= 64:
            return []
        dirs.append(dirs[-1] / part)
    return dirs


def _walk_cgroup_limits(
    dirs: list[Path],
    *,
    max_file: str,
    cur_file: str,
) -> tuple[int | None, int | None]:
    tightest_limit: int | None = None
    tightest_avail: int | None = None
    for d in reversed(dirs):
        lim = _parse_cgroup_bytes(_read_optional_text(d / max_file))
        if lim is None:
            continue
        cur = _parse_cgroup_bytes(_read_optional_text(d / cur_file), allow_zero=True) or 0
        reclaim = _reclaimable_file_bytes(_read_optional_text(d / "memory.stat"))
        used = max(0, cur - reclaim)
        avail = max(0, lim - used)
        tightest_limit = lim if tightest_limit is None else min(tightest_limit, lim)
        tightest_avail = avail if tightest_avail is None else min(tightest_avail, avail)
    return tightest_limit, tightest_avail


def _read_cgroup_memory(
    *,
    cgroup_max_text: str | None = None,
    cgroup_current_text: str | None = None,
    cgroup_stat_text: str | None = None,
    proc_cgroup_path: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> tuple[int | None, int | None]:
    if cgroup_max_text is not None:
        lim = _parse_cgroup_bytes(cgroup_max_text)
        if lim is None:
            return None, None
        cur = _parse_cgroup_bytes(cgroup_current_text, allow_zero=True) or 0
        reclaim = _reclaimable_file_bytes(cgroup_stat_text)
        used = max(0, cur - reclaim)
        return lim, max(0, lim - used)

    proc_text = _read_optional_text(proc_cgroup_path)
    v2_rel: str | None = None
    v1_mem_rel: str | None = None
    if proc_text:
        for line in proc_text.splitlines():
            parts = line.split(":", 2)
            if len(parts) != 3:
                continue
            hier, controllers, rel = parts[0].strip(), parts[1].strip(), parts[2].strip()
            if hier == "0" and not controllers and v2_rel is None:
                v2_rel = rel
            elif "memory" in controllers.split(",") and v1_mem_rel is None:
                v1_mem_rel = rel

    if v2_rel is not None:
        v2_dirs = _cgroup_ancestor_dirs(cgroup_root, v2_rel)
        lim, avail = _walk_cgroup_limits(v2_dirs, max_file="memory.max", cur_file="memory.current")
        if lim is not None:
            return lim, avail

    v1_base = cgroup_root / "memory"
    v1_dirs = _cgroup_ancestor_dirs(v1_base, v1_mem_rel) if v1_mem_rel is not None else [v1_base]
    return _walk_cgroup_limits(v1_dirs, max_file="memory.limit_in_bytes", cur_file="memory.usage_in_bytes")


def detect_backing_tier(
    model_path: Path,
    *,
    mounts_text: str | None = None,
    meminfo_text: str | None = None,
    cgroup_max_text: str | None = None,
    cgroup_current_text: str | None = None,
    cgroup_stat_text: str | None = None,
    proc_cgroup_path: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
    model_size_bytes: int | None = None,
) -> dict[str, Any]:
    """Classify host backing tier (ram | nvme_mmap | nfs_mmap | unknown) for a model path."""
    gib = 1024.0 ** 3
    fs_type, mount_point = _detect_mount_fstype(model_path, mounts_text=mounts_text)
    size_bytes = model_size_bytes if model_size_bytes is not None else _measure_model_bytes(model_path)
    mem_avail = _read_mem_available_bytes(meminfo_text=meminfo_text)
    cg_limit, cg_avail = _read_cgroup_memory(
        cgroup_max_text=cgroup_max_text,
        cgroup_current_text=cgroup_current_text,
        cgroup_stat_text=cgroup_stat_text,
        proc_cgroup_path=proc_cgroup_path,
        cgroup_root=cgroup_root,
    )

    if mem_avail is not None and cg_avail is not None:
        eff_ram = min(mem_avail, cg_avail)
        ram_source = "cgroup memory.max" if cg_avail < mem_avail else "host MemAvailable"
    elif cg_avail is not None:
        eff_ram = cg_avail
        ram_source = "cgroup memory.max"
    elif mem_avail is not None:
        eff_ram = mem_avail
        ram_source = "host MemAvailable"
    else:
        eff_ram = None
        ram_source = "unavailable"

    is_remote_fs = fs_type in REMOTE_FS_TYPES or fs_type.startswith("fuse.")
    if is_remote_fs:
        tier = "nfs_mmap"
        reason = f"remote/FUSE filesystem ({fs_type} on {mount_point or '?'})"
    elif size_bytes is None or eff_ram is None:
        tier = "unknown"
        reason = "missing model size or host/cgroup memory stats"
    elif size_bytes > int(eff_ram * RAM_FIT_HEADROOM):
        tier = "nvme_mmap"
        reason = (
            f"model {size_bytes / gib:.2f} GiB > {int(RAM_FIT_HEADROOM * 100)}% of "
            f"{ram_source} ({eff_ram / gib:.2f} GiB)"
        )
    else:
        tier = "ram"
        reason = (
            f"model {size_bytes / gib:.2f} GiB fits within {int(RAM_FIT_HEADROOM * 100)}% of "
            f"{ram_source} ({eff_ram / gib:.2f} GiB)"
        )

    return {
        "tier": tier,
        "fs_type": fs_type,
        "mount_point": mount_point,
        "model_size_gib": round(size_bytes / gib, 2) if size_bytes is not None else None,
        "mem_available_gib": round(mem_avail / gib, 2) if mem_avail is not None else None,
        "cgroup_limit_gib": round(cg_limit / gib, 2) if cg_limit is not None else None,
        "effective_ram_gib": round(eff_ram / gib, 2) if eff_ram is not None else None,
        "reason": reason,
    }


def _worst_backing_tier(tiers: list[str]) -> str:
    if not tiers:
        return "unknown"
    return max(tiers, key=lambda t: BACKING_TIER_RANK.get(t, 1))


def detect_manifest_backing(
    manifest: dict[str, Path],
    cases: list[dict[str, Any]],
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Detect backing tier for every manifest slot referenced by the selected cases."""
    slot_backing: dict[str, dict[str, Any]] = {}
    for spec in cases:
        for slot in (*spec.get("required_slots", ()), *spec.get("optional_slots", ())):
            if slot in slot_backing or slot not in manifest:
                continue
            slot_backing[slot] = detect_backing_tier(manifest[slot])
    overall = _worst_backing_tier([info["tier"] for info in slot_backing.values()])
    return overall, slot_backing


def _finite_num(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        f = float(val)
    except OverflowError:
        return None
    return f if math.isfinite(f) else None


def _md_cell(val: Any, default: str = "") -> str:
    s = str(val if val is not None else default).replace("\r", " ").replace("\n", " ").replace("|", "/")
    return s.strip() or default


def format_ledger_row(receipt: dict[str, Any]) -> str:
    """Format standardized markdown ledger row(s) from a release gate receipt."""
    hw = receipt.get("hardware") if isinstance(receipt.get("hardware"), dict) else {}
    gpu_name = _md_cell(hw.get("gpu_name"), "unknown")
    cc = _md_cell(hw.get("cc"), "unknown")
    vram_gib = _finite_num(hw.get("vram_gib"))
    gpu_desc = f"{gpu_name} ({cc}, {vram_gib:.0f} GiB)" if vram_gib is not None and vram_gib > 0 else gpu_name
    date_utc = _md_cell(str(receipt.get("recorded_utc") or "")[:10], "unknown")
    tag = _md_cell(receipt.get("tag"), "dev")
    sha = _md_cell(receipt.get("git_sha"), "unknown")
    default_backing = _md_cell(hw.get("backing_tier"), "unknown")
    cases = receipt.get("cases") if isinstance(receipt.get("cases"), dict) else {}
    raw_failures = receipt.get("failures")
    failures = raw_failures if isinstance(raw_failures, list) else []

    rows: list[str] = []
    for cid, cdata in cases.items():
        if not isinstance(cdata, dict):
            continue
        cid_s = _md_cell(cid, "case")
        backing = _md_cell(cdata.get("backing_tier"), default_backing)
        model_id = _md_cell(cdata.get("model_id"), "")
        case_label = f"`{cid_s}` ({model_id})" if model_id else f"`{cid_s}`"
        kv_fmt = _md_cell(cdata.get("kv_format"), "")
        quant = f"`kv={kv_fmt}`" if kv_fmt else "-"
        pf = _finite_num(cdata.get("prefill_tok_s"))
        dc = _finite_num(cdata.get("decode_tok_s"))
        pf_s = f"{pf:.1f}" if pf is not None and pf > 0 else "-"
        dc_s = f"{dc:.1f}" if dc is not None and dc > 0 else "-"
        tt_val = _finite_num(cdata.get("truetok_core_score"))
        tt_s = f"core={tt_val:.4f}" if tt_val is not None else "skipped"
        raw_status = str(cdata.get("status") or "")
        if raw_status in ("PLANNED", "SKIPPED"):
            status_s = raw_status
        elif raw_status == "ERROR" or any(str(f).startswith(f"{cid}:") for f in failures):
            status_s = "FAIL"
        else:
            status_s = "PASS"
        rows.append(
            f"| {date_utc} | `{tag}` | `{sha}` | {gpu_desc} | `backing={backing}` | "
            f"{case_label} | {quant} | {pf_s} | {dc_s} | {tt_s} | {status_s} |"
        )

    if not rows:
        status_s = "PASS" if receipt.get("passed") else "FAIL"
        rows.append(
            f"| {date_utc} | `{tag}` | `{sha}` | {gpu_desc} | `backing={default_backing}` | "
            f"`summary` | - | - | - | skipped | {status_s} |"
        )
    return "\n".join(rows)


def append_ledger(ledger_path: Path, receipt: dict[str, Any]) -> str:
    """Append standardized markdown ledger rows to ledger_path (creating header if new)."""
    rendered = format_ledger_row(receipt)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    existing = ledger_path.read_text(encoding="utf-8") if ledger_path.exists() else ""
    if not existing.strip():
        ledger_path.write_text(LEDGER_HEADER + rendered + "\n", encoding="utf-8")
    else:
        sep = "" if existing.endswith("\n") else "\n"
        with ledger_path.open("a", encoding="utf-8") as f:
            f.write(sep + rendered + "\n")
    return rendered


def _emit_ledger(args: argparse.Namespace, receipt: dict[str, Any]) -> None:
    if args.append_ledger:
        append_ledger(Path(args.append_ledger), receipt)
    if args.ledger_row:
        print(format_ledger_row(receipt))


def build_receipt(
    *,
    tag: str,
    tier: str,
    dry_run: bool,
    cases: dict[str, dict[str, Any]],
    failures: list[str],
    policy: dict[str, float] | None = None,
    backing_tier: str | None = None,
    slot_backing: dict[str, dict[str, Any]] | None = None,
    hardware: dict[str, Any] | None = None,
    hwm_reset_reason: str | None = None,
    truetok_models: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    hw = dict(hardware) if hardware is not None else collect_hardware_metadata()
    hw["backing_tier"] = backing_tier or "unknown"
    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tag": tag,
        "tier": tier,
        "dry_run": dry_run,
        "git_sha": current_git_sha(),
        "recorded_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": hw,
        "backing": slot_backing or {},
        "ratchet_policy": merge_ratchet_policy(None, policy),
        "cases": cases,
        "failures": failures,
        "passed": len(failures) == 0,
    }
    if hwm_reset_reason is not None:
        receipt["hwm_reset_reason"] = hwm_reset_reason
    if truetok_models is not None:
        receipt["truetok_models"] = truetok_models
    return receipt


def parse_l0_build_spec(spec: str) -> tuple[str | None, str]:
    raw = spec.strip()
    if ":" in raw and not (len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha()):
        host, _, path = raw.partition(":")
        if host and path:
            return host, path
    return None, raw


def build_multiarch_l0_plan(
    arch_specs: dict[str, str],
    *,
    require_base: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    if require_base:
        for req in ("sm_89", "sm_86"):
            if not str(arch_specs.get(req) or "").strip():
                errors.append(f"multi-arch L0 gate requires --l0-build-{req.replace('_', '')}")
    if errors:
        return [], errors

    ordered = ("sm_89", "sm_86", "sm_120", "sm_121")
    plan: list[dict[str, Any]] = []
    for arch in ordered:
        raw = str(arch_specs.get(arch) or "").strip()
        if not raw:
            continue
        host, build_path = parse_l0_build_spec(raw)
        ctest_args = [
            "ctest",
            "--test-dir",
            build_path,
            "-L",
            "l0",
            "--no-tests=error",
            "--output-on-failure",
        ]
        if host:
            cmd = ["ssh", host, shlex.join(ctest_args)]
        else:
            cmd = ctest_args
        plan.append({"arch": arch, "host": host, "build_dir": build_path, "cmd": cmd})
    return plan, []


def run_multiarch_l0_suite(
    plan: list[dict[str, Any]],
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    arches: dict[str, dict[str, Any]] = {}
    all_ok = True
    for item in plan:
        arch = item["arch"]
        if dry_run:
            arches[arch] = {
                "status": "PLANNED",
                "host": item["host"],
                "build_dir": item["build_dir"],
                "cmd": item["cmd"],
                "passed": True,
            }
            continue
        t0 = time.monotonic()
        proc = subprocess.run(
            item["cmd"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        dt = round(time.monotonic() - t0, 2)
        combined = proc.stdout + "\n" + proc.stderr
        passed_lines = sum(1 for ln in combined.splitlines() if re.search(r"   Passed\s+\d", ln))
        skipped_hit = bool(re.search(r"\*\*\*Skipped|Not Run|did not run", combined))
        summary_m = re.search(r"100% tests passed(?:, 0 tests failed)? out of (\d+)\b", combined)
        expected_cnt = int(summary_m.group(1)) if summary_m else 0
        ok = (
            proc.returncode == 0
            and not skipped_hit
            and expected_cnt > 0
            and passed_lines == expected_cnt
        )
        all_ok = all_ok and ok
        tail = combined.strip().splitlines()[-20:]
        arches[arch] = {
            "status": "PASS" if ok else "FAIL",
            "host": item["host"],
            "build_dir": item["build_dir"],
            "returncode": proc.returncode,
            "duration_s": dt,
            "passed": ok,
            "passed_tests": passed_lines,
            "expected_tests": expected_cnt,
            "skipped_detected": skipped_hit,
            "output_tail": tail,
        }
    return {
        "status": "PLANNED" if dry_run else "RUN",
        "l0_multiarch_pass": all_ok,
        "arches": arches,
        "perf_warns": [],
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Seppia Tier-3 pairwise real-weights pre-tag GPU gate")
    ap.add_argument("--bin", required=True, help="Path to seppia binary")
    ap.add_argument("--manifest", required=True, help="JSON mapping logical model slots to local paths")
    ap.add_argument("--tier", choices=("quick", "pr", "release"), default=None)
    ap.add_argument(
        "--allow-missing",
        action="store_true",
        help="Allow missing checkpoints (permitted in --tier quick and --tier pr only)",
    )
    ap.add_argument("--dry-run", action="store_true", help="Validate manifest/baseline and print plan without running GPU jobs")
    ap.add_argument("--build-sha", help="Source commit of a separately built artifact or source archive")
    ap.add_argument("--tag", default="dev", help="Release tag label recorded in baseline/receipt JSON")
    ap.add_argument("--record-baseline", default=None, help="Write baseline JSON to PATH")
    ap.add_argument("--compare-baseline", default=None, help="Compare current run against baseline JSON at PATH")
    ap.add_argument(
        "--baseline-dir",
        default=None,
        help="Directory holding pinned v*_release_gate_<gpu_tag>_*.json baselines (default: $SEPPIA_BASELINE_DIR)",
    )
    ap.add_argument(
        "--allow-no-baseline",
        action="store_true",
        help="Explicit opt-in to proceed without a previous-release baseline when bootstrapping a brand-new GPU",
    )
    ap.add_argument(
        "--allow-hwm-reset",
        default=None,
        metavar="REASON",
        help="Non-empty audit reason required to waive series HWM ratchet failures and persist in receipt JSON",
    )
    ap.add_argument("--out", default=None, help="Write full receipt JSON to PATH")
    ap.add_argument("--port", type=int, default=18080, help="Loopback port for seppia serve cases")
    ap.add_argument("--cases", default=None, help="Optional comma-separated subset of case IDs")
    ap.add_argument("--with-nsys", action="store_true", help="Enable check_nsys_budget.py in E1")
    ap.add_argument("--with-truetok", action="store_true", help="Enable sealed truetok evaluation")
    ap.add_argument("--require-truetok", action="store_true", help="Fail closed if truetok is unavailable")
    ap.add_argument("--truetok-models", default=None, help="Comma-separated families (qwen4,qwen36,nemochonk,muse_glimmer,inkling2) or 'all'")
    ap.add_argument("--truetok-mode", choices=("core", "fast"), default="core", help="Truetok profile: 'core' or 'fast'")
    ap.add_argument("--truetok-only", action="store_true", help="Run only the requested --truetok-models sweep")
    ap.add_argument(
        "--ledger-row",
        action="store_true",
        help="Print standardized markdown bench ledger row(s) with backing=<tier> tag",
    )
    ap.add_argument(
        "--append-ledger",
        default=None,
        help="Append standardized markdown bench ledger row(s) to PATH (creates header if new)",
    )
    ap.add_argument(
        "--l0-build-sm89",
        default=None,
        help="Build dir (or host:dir) for full ctest -L l0 execution on sm_89",
    )
    ap.add_argument(
        "--l0-build-sm86",
        default=None,
        help="Build dir (or host:dir) for full ctest -L l0 execution on sm_86",
    )
    ap.add_argument(
        "--l0-build-sm120",
        default=None,
        help="Optional build dir (or host:dir) for full ctest -L l0 execution on sm_120",
    )
    ap.add_argument(
        "--l0-build-sm121",
        default=None,
        help="Optional build dir (or host:dir) for full ctest -L l0 execution on sm_121",
    )
    ap.add_argument(
        "--require-l0-multiarch",
        action="store_true",
        help="Require both sm_89 and sm_86 ctest -L l0 build dirs and include L0_multiarch_ctest in gate",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    hwm_reset_reason: str | None = None
    if args.allow_hwm_reset is not None:
        hwm_reset_reason = args.allow_hwm_reset.strip()
        if not hwm_reset_reason:
            print("ERROR: --allow-hwm-reset requires a non-empty reason", file=sys.stderr)
            return 2

    seppia_bin = Path(args.bin)
    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        print(f"ERROR: manifest not found: {manifest_path}", file=sys.stderr)
        return 2
    if not args.dry_run and not seppia_bin.is_file():
        print(f"ERROR: seppia binary not found: {seppia_bin}", file=sys.stderr)
        return 2
    if args.build_sha and not re.fullmatch(r"[a-fA-F0-9]{7,40}", args.build_sha):
        print("ERROR: invalid --build-sha", file=sys.stderr)
        return 2
    runner_sha = current_git_sha()
    build_sha = args.build_sha or runner_sha
    before_digest = binary_digest(seppia_bin) if not args.dry_run else None
    tier = args.tier or ("quick" if args.truetok_only else "release")
    if args.truetok_mode == "fast" and tier == "release":
        print("ERROR: --truetok-mode fast is forbidden with --tier release", file=sys.stderr)
        return 2
    if args.truetok_only and args.cases:
        print("ERROR: --truetok-only cannot be combined with --cases", file=sys.stderr)
        return 2
    case_filter = args.cases.split(",") if args.cases else None
    full_release = (tier == "release" and case_filter is None and not args.truetok_only)
    effective_require_truetok = bool(args.require_truetok or full_release)
    effective_with_truetok = bool(
        args.with_truetok or effective_require_truetok or args.truetok_only or args.truetok_models is not None
    )
    try:
        tt_families, tt_select_all = parse_truetok_models(
            args.truetok_models, tier=tier, case_filter=case_filter, truetok_only=args.truetok_only,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if effective_with_truetok and not args.dry_run and not shutil.which("truetok"):
        print("ERROR: truetok is required for --tier release / --with-truetok / --require-truetok but 'truetok' is not in PATH", file=sys.stderr)
        return 2
    if args.with_nsys and not args.dry_run and not shutil.which("nsys") and not Path("/usr/local/cuda/bin/nsys").is_file():
        print("ERROR: --with-nsys set but 'nsys' is not installed", file=sys.stderr)
        return 2

    hw_meta = _build_hardware(seppia_bin)
    baseline_doc: dict[str, Any] | None = None
    baseline_path: Path | None = None
    hwm_doc: dict[str, Any] | None = None
    base_dir = resolve_baseline_dir(args.baseline_dir)
    if args.compare_baseline:
        baseline_path = Path(args.compare_baseline)
        if not baseline_path.is_file():
            print(f"ERROR: baseline file not found: {baseline_path}", file=sys.stderr)
            return 2
    elif not args.dry_run and not args.truetok_only and tier in ("quick", "release"):
        baseline_path = discover_latest_baseline(base_dir, hw_meta) if base_dir is not None else None
        if baseline_path is None:
            if not args.allow_no_baseline:
                gpu_tag = detect_gpu_tag(hw_meta)
                loc = str(base_dir) if base_dir is not None else "<unset; pass --baseline-dir or set $SEPPIA_BASELINE_DIR>"
                print(
                    f"ERROR: no previous-release baseline found for gpu_tag={gpu_tag!r} in {loc} "
                    f"(expected v*_release_gate_{gpu_tag}_*.json); pass --baseline-dir PATH, "
                    "--compare-baseline PATH, or --allow-no-baseline to bootstrap a new GPU",
                    file=sys.stderr,
                )
                return 2
            print(f"NOTE: no baseline found in {base_dir or '<unset>'}; proceeding under --allow-no-baseline", file=sys.stderr)
        else:
            print(f"==> Auto-selected previous-release baseline: {baseline_path}", flush=True)

    if baseline_path is not None:
        try:
            baseline_doc = json.loads(baseline_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"ERROR: invalid baseline JSON ({baseline_path}): {exc}", file=sys.stderr)
            return 2

        errors = _baseline_errors(baseline_doc, allow_empty_cases=bool(args.truetok_only))
        if errors:
            print(f"ERROR: {errors[0]}", file=sys.stderr)
            return 2
        expected = baseline_doc.get("hardware")
        if not isinstance(expected, dict) or detect_gpu_tag(expected) == "unknown":
            print("ERROR: missing baseline GPU identity", file=sys.stderr)
            return 2
        if detect_gpu_tag(expected) != detect_gpu_tag(hw_meta):
            print("ERROR: baseline GPU mismatch", file=sys.stderr)
            return 2
        for key in ("os", "cuda_toolkit", "cc"):
            if expected.get(key) in (None, "unknown"):
                print(f"NOTE: baseline missing {key}, unverified", file=sys.stderr)
            elif expected[key] != hw_meta.get(key):
                print(f"ERROR: baseline {key} mismatch", file=sys.stderr)
                return 2

    if not args.dry_run and not args.truetok_only and not args.allow_no_baseline and (
        args.baseline_dir is not None or tier in ("quick", "release")
    ):
        gpu_tag = detect_gpu_tag(hw_meta)
        series_prefix = extract_series_prefix(args.tag) or (
            extract_series_prefix(str(baseline_doc.get("tag") or ""))
            if isinstance(baseline_doc, dict)
            else None
        )
        hwm_dir = base_dir
        if not args.baseline_dir and baseline_path is not None and not os.environ.get("SEPPIA_BASELINE_DIR"):
            hwm_dir = baseline_path.parent
        if gpu_tag != "unknown" and series_prefix is not None and hwm_dir is not None and hwm_dir.is_dir():
            try:
                hwm_doc = discover_hwm_baseline(hwm_dir, gpu_tag, series_prefix)
            except ValueError as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 2
            if hwm_doc is None and base_dir is not None and hwm_dir != base_dir and base_dir.is_dir():
                try:
                    hwm_doc = discover_hwm_baseline(base_dir, gpu_tag, series_prefix)
                except ValueError as exc:
                    print(f"ERROR: {exc}", file=sys.stderr)
                    return 2

    try:
        manifest = load_and_resolve_manifest(manifest_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: invalid manifest ({manifest_path}): {exc}", file=sys.stderr)
        return 2

    if args.truetok_only:
        selected, runnable, skipped = [], [], {}
    else:
        selected = select_cases(tier, case_filter)
        if not selected:
            print("ERROR: 0 cases selected", file=sys.stderr)
            return 2
        runnable, skipped, config_errors = validate_manifest_for_cases(manifest, selected, tier=tier, allow_missing=args.allow_missing, check_exists=True)
        if config_errors:
            print("\n".join(f"ERROR: {e}" for e in config_errors), file=sys.stderr)
            return 2
    vram_gib, gpu_cc = float(hw_meta.get("vram_gib") or 0.0), str(hw_meta.get("cc") or "")
    tt_plans, tt_errs = (
        resolve_truetok_plans(tt_families, select_all=tt_select_all, manifest=manifest, vram_gib=vram_gib, cc=gpu_cc, mode=args.truetok_mode, check_exists=True)
        if effective_with_truetok else ([], [])
    )
    if tt_errs:
        print("\n".join(f"ERROR: {e}" for e in tt_errs), file=sys.stderr)
        return 2

    l0_specs = {
        "sm_89": args.l0_build_sm89 or "",
        "sm_86": args.l0_build_sm86 or "",
        "sm_120": args.l0_build_sm120 or "",
        "sm_121": args.l0_build_sm121 or "",
    }
    l0_enabled = args.require_l0_multiarch or any(l0_specs.values())
    l0_plan: list[dict[str, Any]] = []
    if l0_enabled:
        l0_plan, l0_errs = build_multiarch_l0_plan(l0_specs, require_base=args.require_l0_multiarch)
        if l0_errs:
            for err in l0_errs:
                print(f"ERROR: {err}", file=sys.stderr)
            return 2

    overall_backing, slot_backing = detect_manifest_backing(
        manifest, runnable or [{"required_slots": (p["slot"],)} for p in tt_plans]
    )

    def _case_backing(spec: dict[str, Any]) -> str:
        tiers = [slot_backing[s]["tier"] for s in spec.get("required_slots", ()) if s in slot_backing]
        return _worst_backing_tier(tiers) if tiers else overall_backing

    cases_out: dict[str, dict[str, Any]] = {}
    for cid, reason in skipped.items():
        cases_out[cid] = {"status": "SKIPPED", "reason": reason}

    failures: list[str] = []
    tt_models_out: dict[str, dict[str, Any]] | None = None
    if args.dry_run:
        for spec in runnable:
            cases_out[spec["id"]] = {
                "status": "PLANNED",
                "description": spec["description"],
                "required_slots": list(spec["required_slots"]),
                "backing_tier": _case_backing(spec),
            }
        if l0_plan:
            cases_out["L0_multiarch_ctest"] = run_multiarch_l0_suite(l0_plan, dry_run=True)
        if tt_plans:
            tt_models_out = {p["family"]: {"status": "PLANNED", **_truetok_meta(p)} for p in tt_plans}
            print("\n" + format_truetok_summary_table(tt_models_out))
        receipt = build_receipt(
            tag=args.tag,
            hardware=hw_meta,
            tier=tier,
            dry_run=True,
            cases=cases_out,
            failures=[],
            backing_tier=overall_backing,
            slot_backing=slot_backing,
            hwm_reset_reason=hwm_reset_reason,
            truetok_models=tt_models_out,
        )
        if args.out:
            p = Path(args.out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        _emit_ledger(args, receipt)
        print(
            f"RELEASE GATE DRY-RUN OK: {len(runnable)} planned, {len(skipped)} skipped "
            f"(tier={tier}, backing={overall_backing})"
        )
        return 0

    base_out = Path(args.out or args.record_baseline).resolve() if (args.out or args.record_baseline) else None

    executed_count = 0
    for spec in runnable:
        cid = spec["id"]
        min_gpus = int(spec.get("min_gpus", 1))
        detected_gpus = int(hw_meta.get("gpu_count") or 1)
        if min_gpus > detected_gpus:
            reason = f"requires >= {min_gpus} GPUs (detected {detected_gpus})"
            print(f"==> [{cid}] SKIPPED ({reason})", flush=True)
            cases_out[cid] = {"status": "SKIPPED", "reason": reason}
            continue
        executed_count += 1
        print(f"==> [{cid}] {spec['description']} (backing={_case_backing(spec)})", flush=True)
        try:
            res = _run_case(
                spec,
                seppia_bin=seppia_bin,
                manifest=manifest,
                port=args.port,
                with_nsys=args.with_nsys,
                with_truetok=False,
                check_growth=tier == "release",
                build_sha=build_sha,
                tier=tier,
                vram_gib=vram_gib,
                gpu_cc=gpu_cc,
                backing_tier=_case_backing(spec),
                skip_parity_families=frozenset(p["family"] for p in tt_plans),
            )
            res["status"] = "RUN"
        except Exception as exc:  # noqa: BLE001
            res = {"status": "ERROR", "error": str(exc)}
        res["backing_tier"] = _case_backing(spec)
        cases_out[cid] = res
        case_fails = evaluate_case_floors(cid, res)
        failures.extend(case_fails)
        print(f"    -> {'PASS' if not case_fails else 'FAIL'} ({len(case_fails)} floor issues)", flush=True)
        for cf in case_fails:
            print(f"       - {cf}", flush=True)

    if tt_plans:
        tt_models_out, tt_run_errs = _run_truetok_sweep(
            tt_plans, binary=seppia_bin, manifest=manifest, port=args.port,
            build_sha=build_sha, vram_gib=vram_gib, gpu_cc=gpu_cc, base_out=base_out,
        )
        failures.extend(tt_run_errs)
        print("\n" + format_truetok_summary_table(tt_models_out), flush=True)
        e1, q4 = cases_out.get("E1_mem_leak_and_quality"), tt_models_out.get("qwen4")
        if (isinstance(e1, dict) and e1.get("status") == "RUN" and isinstance(q4, dict)
                and q4.get("mode") == "core" and q4.get("truetok_pass_rates")):
            e1.update({k: v for k, v in q4.items() if k.startswith("truetok_") or k.endswith(("_tps", "_ttft_ms")) or k in ("kv_dtype", "drafter")})
            if base_out and base_out.with_suffix(".qwen4.truetok.json").is_file():
                shutil.copyfile(base_out.with_suffix(".qwen4.truetok.json"), base_out.with_suffix(".truetok.json"))

    if executed_count == 0 and not l0_plan and not tt_plans:
        if case_filter is not None:
            failures.append(
                f"explicit --cases ({args.cases}) executed 0 cases (all selected cases were skipped)"
            )
        else:
            failures.append("release gate executed 0 cases (all cases were skipped or missing)")

    if l0_plan:
        print(
            f"==> [L0_multiarch_ctest] ctest -L l0 across {[p['arch'] for p in l0_plan]}",
            flush=True,
        )
        l0_res = run_multiarch_l0_suite(l0_plan, dry_run=False)
        cases_out["L0_multiarch_ctest"] = l0_res
        l0_fails = evaluate_case_floors("L0_multiarch_ctest", l0_res)
        failures.extend(l0_fails)
        print(f"    -> {'PASS' if not l0_fails else 'FAIL'} ({len(l0_fails)} floor issues)", flush=True)

    if (baseline_doc is not None or hwm_doc is not None) and cases_out:
        if baseline_doc is not None:
            for cid, row in cases_out.items():
                prior = baseline_doc["cases"].get(cid)
                if not isinstance(prior, dict) or row.get("status") != "RUN":
                    continue
                if prior.get("backing_tier") != row.get("backing_tier"):
                    print(f"NOTE: {cid} backing tier estimate changed "
                          f"{prior.get('backing_tier')} -> {row.get('backing_tier')}", file=sys.stderr)
                for key in ("verify_rounds_s", "fitted_ctx_tokens"):
                    if key in row and key not in prior:
                        print(f"NOTE: {cid} baseline lacks {key}, unverified", file=sys.stderr)
        print("\n" + format_baseline_comparison_table(cases_out, baseline_doc, hwm_doc=hwm_doc), flush=True)
        require_all = (tier == "release" and case_filter is None)
        failures.extend(
            compare_against_baselines(
                cases_out,
                baseline_doc,
                hwm_doc,
                allow_hwm_reset_reason=hwm_reset_reason,
                require_all_baseline_cases=require_all,
                require_baseline_truetok=effective_require_truetok,
            )
        )
    if baseline_doc is not None and tt_models_out:
        base_tt = baseline_doc.get("truetok_models")
        has_base_tt = isinstance(base_tt, dict) and any(
            isinstance(v, dict) and v.get("truetok_pass_rates") for v in base_tt.values()
        )
        e1_compared = (
            isinstance(cases_out.get("E1_mem_leak_and_quality"), dict)
            and cases_out["E1_mem_leak_and_quality"].get("status") == "RUN"
            and isinstance(baseline_doc.get("cases"), dict)
            and "E1_mem_leak_and_quality" in baseline_doc["cases"]
        )
        if has_base_tt:
            failures.extend(compare_truetok_models(
                tt_models_out, base_tt, merge_ratchet_policy(baseline_doc.get("ratchet_policy")),
                require_all=full_release,
            ))
        elif not e1_compared:
            legacy_tt = _baseline_truetok_models(baseline_doc)
            if legacy_tt:
                failures.extend(compare_truetok_models(
                    tt_models_out, legacy_tt, merge_ratchet_policy(baseline_doc.get("ratchet_policy")),
                    require_all=False,
                ))
            elif effective_require_truetok:
                failures.append("truetok: baseline missing truetok_models / E1 truetok_pass_rates")

    if not seppia_bin.is_file() or binary_digest(seppia_bin) != before_digest:
        failures.append("release binary changed during measurement")
    if not args.build_sha and current_git_sha() != runner_sha:
        failures.append("source revision changed during measurement")
    if effective_with_truetok and (not tt_models_out or any(not m.get("truetok_pass_rates") for m in tt_models_out.values())):
        failures.append("missing verified truetok results")

    receipt = build_receipt(
        tag=args.tag,
        hardware=hw_meta,
        tier=tier,
        dry_run=False,
        cases=cases_out,
        failures=failures,
        backing_tier=overall_backing,
        slot_backing=slot_backing,
        hwm_reset_reason=hwm_reset_reason,
        truetok_models=tt_models_out,
    )
    receipt.update(git_sha=build_sha, runner_sha=runner_sha, binary_sha256=before_digest,
                   revision_source="declared" if args.build_sha else "checkout")
    for out_p in (args.out, args.record_baseline):
        if out_p:
            p = Path(out_p)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    _emit_ledger(args, receipt)

    if failures:
        print("\nRELEASE GATE GPU: FAIL", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1

    print("\nRELEASE GATE GPU: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
