#!/usr/bin/env python3
"""Seppia nsys (--cuda-graph-trace=node) SQLite regression & forbidden-kernel gate."""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

CATEGORIES = (
    "moe_up",
    "moe_down",
    "gdn",
    "gdp",
    "dense",
    "hc_norm",
    "qsa_attn",
    "swa_attn",
    "mla_attn",
    "lm_head",
    "dflash2",
    "dspark",
    "vision",
    "other",
)

# (rule_name, regex, reason, kind: "fallback" | "pruned_head" | "decode_prefill")
DEFAULT_RULES: tuple[tuple[str, str, str, str], ...] = (
    ("pad_bf16_n", r"pad_bf16_n", "unnecessary BF16 weight copy/pad during decode", "fallback"),
    ("dequant_decode", r"dequant_8bit_rows|dequant_s8tc_bf16", "weight dequant fallback during decode", "fallback"),
    (
        "cublaslt_decode",
        r"cublasLt::|ampere_(?:bf16_)?s168(?:16|8)gemm|ada_(?:bf16_)?s168(?:16|8)gemm"
        r"|sm(?:80|86|89|90|100|120)_.*gemm|cutlass::Kernel2|cutlass3x_.*gemm"
        r"|cutlass::device_kernel|nvjet_(?:sm\d+_)?[a-z0-9_]*gemm",
        "cuBLASLt/CUTLASS fallback in M<=32 decode",
        "fallback",
    ),
    ("unpruned_head", r"s8tc_q6k_argmax|s8tc_q6k_topk", "full-vocab LM head ran instead of pruned_unembed", "pruned_head"),
    ("decode_prefill_gdn", r"prefill_scan_wy", "mid-decode GDN WY re-prefill storm", "decode_prefill"),
    ("decode_prefill_moe", r"wgemm_q8", "mid-decode MoE prefill GEMM storm", "decode_prefill"),
)

_CAT_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("dflash2", ("seppia::dflash2::",), ("dflash2", "block_attention_", "int4_g32_gemv", "int4_gemv_swiglu", "grouped_conv", "q4_topk_mma", "q4_topk", "q6k_topk", "q4_hot_tail", "selector_tree", "selector_walk", "topk_stage2", "fused_qkv_norm_rope", "fused_kv_norm_rope_store", "gather_pred_rows", "override_draft_tokens", "set_params_kernel", "set_commit_pos_kernel", "mtp_gather_slot_hc", "mtp_gather_step", "mtp_scatter_draft", "mtp_sample_batch", "mtp_")),
    ("dspark", ("dspark::",), ("dspark", "markov_pre_", "markov_decode_", "markov_adjust_", "copy_markov_", "fill_block_tokens", "eval_conf_pre_norm", "sample_sparse_gumbel", "tree_graft_", "tree_verify_", "tree_branch_", "tree_greedy_accept", "tree_publish_", "gemv_int4_g64", "dequant_int4_g64", "quantize_int4_g64", "fold_w_", "fold_b_", "topk_hist_", "topk_collect_", "topk_gather_", "copy_tap_rows_", "copy_ring_to_linear", "add_main_hidden", "remap_expert_indices")),
    ("moe_up", (), ("moe_up", "wgemm_q8", "router_softmax", "router_", "route_smem", "topk_generic", "moe_ring", "moe_route", "moe_gate", "moe_prepare", "moe_scatter")),
    ("moe_down", (), ("moe_down", "combine_vec_", "moe_merge", "moe_combine", "moe_reduce")),
    ("lm_head", ("seppia::kernels::head::",), ("s8tc_q6k_argmax", "s8tc_q6k_topk", "s8tc_argmax_merge", "quantize_x_q8_topk_s8tc", "pruned_head", "pruned_unembed", "argmax_fast", "sample_slots", "apply_bitmask", "greedy_accept", "verify_accept", "verify_coupled", "softcap_", "logit_softcap", "lm_head", "unembed")),
    ("gdn", ("seppia::kernels::gdn::",), ("gdn_", "conv1d_", "recurrent_step_", "prefill_scan_wy", "prefill_prep_wy", "prefill_chunk32", "commit_rec_", "commit_conv_", "rms_norm_gated_sigmoid")),
    ("gdp", (), ("gdp_", "mamba2_", "strided_slice_rows", "reorder_updates_rows")),
    ("mla_attn", (), ("mla_", "sparse_indexer")),
    ("swa_attn", (), ("swa_ring_", "swa_", "ring_gather", "ring_update", "rel_logits")),
    ("qsa_attn", ("seppia::kernels::attn::",), ("qsa_", "gqa_", "pack_gqa_", "patch_block_tables", "flash_attn", "decode_tc", "decode_m1", "decode_lb", "decode_paged", "decode_seal", "seal_step", "seal_prefill", "pack_paged", "pack_lb", "pack_bf16", "pack_fp8", "kv_resident", "prefill_attn", "lb_prefill")),
    ("vision", ("seppia::vision::",), ("vit_", "patchify_", "pixel_shuffle")),
    ("hc_norm", ("seppia::kernels::norm::", "seppia::kernels::rope::", "seppia::kernels::control::"), ("hc_post_combine", "hc_pre_mix", "hc_silu_", "broadcast_hc_", "grouped_rms_norm", "row_norm", "rms_norm", "layer_norm", "post_norm_", "pre_norm_", "mhc_", "ple_dilated_conv", "ple_gate_value", "ple_uva_gather", "compact_rows_", "compact_batch_rows_", "bf16_to_f32", "f32_to_bf16", "add_inplace_", "add_f32_to_bf16", "add_bias_", "act_inplace", "swiglu_kernel", "swiglu_split_kernel", "squared_relu_", "split_qkv", "select_row_", "select_last_row_", "copy_strided_", "zero_inactive_", "apply_edit_", "add_steer_", "write_tap_slice_", "repeat_streams_", "init_pre_mix_", "engram_", "fuse_engram_", "rope_", "imrope_", "set_step_inputs")),
    ("dense", ("seppia::kernels::dense::", "seppia::kernels::blas::", "cublasLt::", "cutlass::"), ("s8tc_gemv_", "s8tc_silu_", "s8tc_gated_mix", "s8tc_swiglu_", "small_gemm_", "gemv_", "gemm_", "w8a8_gemm", "q8_tc_gemm", "fp8_gemv", "fp8_gemm", "bf16_gemv", "bf16_gemm", "nvfp4_", "mxfp4_", "exl3_", "iq4_", "q4_k_", "q6_k_", "dequant_", "quantize_x_q8", "quantize_act_", "quantize_q8", "pad_bf16_n", "ampere_", "ada_", "sm80_", "sm86_", "sm89_", "sm90_", "sm100_", "sm120_", "cutlass3x_", "nvjet_", "splitKreduce", "bf16_row1_dot", "int8_rows", "repack_s8tc", "Kernel2", "device_kernel", "embed_lookup", "embedding_")),
)
_DECODE_START = ("moe_up", "moe_down", "conv1d_recurrent", "gdp_decode", "gqa_decode", "mla_decode", "swa_ring_write", "decode_tc", "decode_m1", "decode_lb", "decode_paged")
_STEP_NVTX_RE = re.compile(r"^(?:decode_step|verify_step)$")
_FORBID_NVTX_SYNC_APIS = ("cudaEventSynchronize", "cudaStreamSynchronize", "cudaDeviceSynchronize")
_DRIVER_SYNC_APIS = ("cuCtxSynchronize", "cuStreamSynchronize")
DEFAULT_FORBID_NVTX_SYNC_REGEX = r"^(stage_ple_tree_async|decode_step|verify_step)$"
PLE_SYNC_REGEX = r"^stage_ple_tree_async$"
_VMM_REMAP_NVTX_RE = re.compile(r"(?:vmm_remap|elastic_remap|kv_grow|kv_shrink)")
_ADMIT_NVTX_RE = re.compile(r"(?:admit|kv_grow|prefill_admit|slot_admit)")


def classify_kernel(short_name: str, demangled_name: str = "") -> str:
    s, d = short_name or "", demangled_name or ""
    for cat, dem_keys, short_keys in _CAT_RULES:
        if any(k in d for k in dem_keys) or any(k in s for k in short_keys):
            return cat
    return "other"


def _has_table(con: sqlite3.Connection, name: str) -> bool:
    return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def _cols(con: sqlite3.Connection, name: str) -> set[str]:
    return {r[1] for r in con.execute(f"PRAGMA table_info({name})")}


def _detect_gpu_arch(con: sqlite3.Connection, arch_override: str | None = None) -> str:
    if arch_override and arch_override.strip():
        return arch_override.strip()
    if _has_table(con, "TARGET_INFO_GPU"):
        gcols = _cols(con, "TARGET_INFO_GPU")
        if {"computeCapabilityMajor", "computeCapabilityMinor"} <= gcols:
            row = con.execute(
                "SELECT computeCapabilityMajor, computeCapabilityMinor "
                "FROM TARGET_INFO_GPU WHERE computeCapabilityMajor IS NOT NULL LIMIT 1"
            ).fetchone()
            if row is not None and row[0] is not None and row[1] is not None:
                return f"sm_{int(row[0])}{int(row[1])}"
    return "unknown"


def _analyze_startup(
    con: sqlite3.Connection,
    decode_w0: int,
    first_prefill_or_decode_ns: int,
) -> dict[str, Any]:
    t0_candidates: list[int] = []
    for tbl in (
        "CUPTI_ACTIVITY_KIND_RUNTIME",
        "CUPTI_ACTIVITY_KIND_DRIVER",
        "CUPTI_ACTIVITY_KIND_KERNEL",
        "NVTX_EVENTS",
    ):
        if not _has_table(con, tbl):
            continue
        if "start" not in _cols(con, tbl):
            continue
        row = con.execute(f"SELECT MIN(start) FROM {tbl} WHERE start IS NOT NULL").fetchone()
        if row is not None and row[0] is not None:
            t0_candidates.append(int(row[0]))

    trace_t0 = min(t0_candidates) if t0_candidates else decode_w0
    host_register_calls = 0
    host_register_ms = 0.0
    if _has_table(con, "CUPTI_ACTIVITY_KIND_RUNTIME") and _has_table(con, "StringIds"):
        for nm, cnt, ns in con.execute(
            "SELECT s.value, COUNT(*), COALESCE(SUM(r.end - r.start), 0) "
            "FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId = s.id "
            "WHERE r.start >= ? AND r.start < ? GROUP BY s.value",
            (trace_t0, decode_w0),
        ):
            n = str(nm or "")
            if _api_match(n, "cudaHostRegister"):
                host_register_calls += int(cnt)
                host_register_ms += float(ns) / 1e6

    has_driver = _has_table(con, "CUPTI_ACTIVITY_KIND_DRIVER")
    vmm_create_calls = 0
    vmm_map_calls = 0
    vmm_set_access_calls = 0
    vmm_api_ms = 0.0
    warnings: list[str] = []
    if has_driver and _has_table(con, "StringIds"):
        for nm, cnt, ns in con.execute(
            "SELECT s.value, COUNT(*), COALESCE(SUM(d.end - d.start), 0) "
            "FROM CUPTI_ACTIVITY_KIND_DRIVER d JOIN StringIds s ON d.nameId = s.id "
            "WHERE d.start >= ? AND d.start < ? GROUP BY s.value",
            (trace_t0, decode_w0),
        ):
            n = str(nm or "")
            c, ms = int(cnt), float(ns) / 1e6
            if _api_match(n, "cuMemCreate"):
                vmm_create_calls += c
                vmm_api_ms += ms
            elif _api_match(n, "cuMemMap"):
                vmm_map_calls += c
                vmm_api_ms += ms
            elif _api_match(n, "cuMemSetAccess"):
                vmm_set_access_calls += c
                vmm_api_ms += ms
    elif not has_driver:
        warnings.append("CUPTI_ACTIVITY_KIND_DRIVER table missing (VMM ioctl counts unavailable)")

    load_end_ns = min(first_prefill_or_decode_ns, decode_w0)
    load_and_capture_ms = max(0.0, (load_end_ns - trace_t0) / 1e6)
    return {
        "trace_t0_ns": trace_t0,
        "startup_window_ms": round(max(0.0, (decode_w0 - trace_t0) / 1e6), 3),
        "load_and_capture_ms": round(load_and_capture_ms, 3),
        "host_register_calls": host_register_calls,
        "host_register_ms": round(host_register_ms, 3),
        "has_driver_table": has_driver,
        "vmm_create_calls": vmm_create_calls,
        "vmm_map_calls": vmm_map_calls,
        "vmm_set_access_calls": vmm_set_access_calls,
        "vmm_api_ms": round(vmm_api_ms, 3),
        "warnings": warnings,
    }


def detect_window(con: sqlite3.Connection, warmup_gap_ms: float, start_s: float | None, end_s: float | None, middle_pct: float, include_init_prefill: bool) -> dict[str, Any]:
    row = con.execute("SELECT MIN(start), MAX(end), COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
    if not row or row[0] is None or row[2] == 0:
        raise ValueError("CUPTI_ACTIVITY_KIND_KERNEL contains no kernel rows")
    t0, t1, total = int(row[0]), int(row[1]), int(row[2])
    prepare_end_ns: int | None = None
    nvtx_rows, _, _ = _read_nvtx_ranges(con)
    if nvtx_rows:
        prepare_ends = [e for _, e, lbl, _ in nvtx_rows if lbl == "engine_prepare"]
        if prepare_ends:
            prepare_end_ns = max(prepare_ends)

    gap_ns = int(warmup_gap_ms * 1e6)
    all_krows = con.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
    krows = all_krows
    anchored_after_prepare = False
    if start_s is None and prepare_end_ns is not None:
        post_prepare = [(s, e) for s, e in all_krows if int(s) >= prepare_end_ns]
        if post_prepare:
            krows = post_prepare
            anchored_after_prepare = True

    bursts: list[tuple[int, int, int]] = []
    bs, be, bc = int(krows[0][0]), int(krows[0][1]), 1
    for s, e in krows[1:]:
        si, ei = int(s), int(e)
        if si > be and (si - be) > gap_ns:
            bursts.append((bs, be, bc))
            bs, be, bc = si, ei, 1
        else:
            be = max(be, ei)
            bc += 1
    bursts.append((bs, be, bc))
    burst_total = len(krows)
    qual = [b for b in bursts if b[2] >= max(1, min(50, burst_total // 10))]
    auto_s, auto_e = (qual[-1] if qual else bursts[-1])[:2]

    trimmed_ms = 0.0
    if start_s is not None:
        w0 = t0 + int(start_s * 1e9)
    else:
        w0 = max(auto_s, prepare_end_ns) if anchored_after_prepare and prepare_end_ns is not None else auto_s
        if not include_init_prefill:
            kcols = _cols(con, "CUPTI_ACTIVITY_KIND_KERNEL")
            preds = (["(k.graphId IS NOT NULL AND k.graphId != 0)"] if "graphId" in kcols else []) + (
                [f"s.value LIKE '%{sub}%'" for sub in _DECODE_START] if "shortName" in kcols else []
            )
            if preds:
                join = "LEFT JOIN StringIds s ON k.shortName = s.id" if "shortName" in kcols else ""
                hit = con.execute(f"SELECT MIN(k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k {join} WHERE k.start>=? AND k.end<=? AND ({' OR '.join(preds)})", (w0, auto_e)).fetchone()
                if hit and hit[0] is not None and int(hit[0]) > w0:
                    trimmed_ms = (int(hit[0]) - w0) / 1e6
                    w0 = int(hit[0])
    w1 = t0 + int(end_s * 1e9) if end_s is not None else auto_e
    if w1 <= w0:
        raise ValueError(f"Empty analysis window: [{(w0 - t0)/1e9:.6f}s .. {(w1 - t0)/1e9:.6f}s]")
    if not (0.0 < middle_pct <= 100.0):
        raise ValueError(f"--middle-pct must be in (0, 100], got {middle_pct}")
    if middle_pct < 100.0:
        margin = int(((100.0 - middle_pct) / 200.0) * (w1 - w0))
        w0, w1 = w0 + margin, w1 - margin
    return {"window_start_ns": w0, "window_end_ns": w1, "auto_burst_start_ns": auto_s, "window_start_s": round((w0 - t0) / 1e9, 6), "window_end_s": round((w1 - t0) / 1e9, 6), "wall_ms": round((w1 - w0) / 1e6, 3), "burst_count": len(bursts), "middle_pct": middle_pct, "initial_prefill_trimmed_ms": round(trimmed_ms, 3)}


def _load_rules(extra_forbid: list[str], allow_patterns: list[str], rules_json: Path | None) -> tuple[list[tuple[str, re.Pattern[str], str, str]], list[re.Pattern[str]]]:
    raw_rules = list(DEFAULT_RULES)
    allows = [re.compile(p) for p in allow_patterns]
    if rules_json is not None:
        cfg = json.loads(rules_json.read_text(encoding="utf-8"))
        if cfg.get("replace_defaults"):
            raw_rules = []
        raw_rules += [(str(r["name"]), str(r["pattern"]), str(r.get("reason", "custom rule")), str(r.get("kind", "fallback"))) for r in cfg.get("rules", [])]
        allows += [re.compile(str(p)) for p in cfg.get("allow_patterns", [])]
    raw_rules += [(f"cli_forbid_{i}", p, f"matched --forbid-pattern /{p}/", "fallback") for i, p in enumerate(extra_forbid, 1)]
    return [(n, re.compile(p), rs, k) for n, p, rs, k in raw_rules], allows


def _api_match(name: str, base: str) -> bool:
    return name == base or name.startswith(base + "_") or name.startswith(base + "With")


def _read_nvtx_ranges(con: sqlite3.Connection) -> tuple[list[tuple[int, int, str, int | None]] | None, bool, str | None]:
    if not _has_table(con, "NVTX_EVENTS"):
        return None, False, "nvtx_events_table_missing"
    ncols = _cols(con, "NVTX_EVENTS")
    has_text = "text" in ncols
    has_text_id = "textId" in ncols
    if not ({"start", "end"} <= ncols) or not (has_text or has_text_id):
        return None, False, "nvtx_events_schema_invalid"
    if has_text and has_text_id:
        txt_expr = "COALESCE(NULLIF(n.text, ''), s.value, '')"
        nvtx_join = "LEFT JOIN StringIds s ON n.textId = s.id"
    elif has_text:
        txt_expr = "COALESCE(n.text, '')"
        nvtx_join = ""
    else:
        txt_expr = "COALESCE(s.value, '')"
        nvtx_join = "LEFT JOIN StringIds s ON n.textId = s.id"
    has_nvtx_tid = "globalTid" in ncols
    nvtx_tid_expr = "n.globalTid" if has_nvtx_tid else "NULL"
    rows: list[tuple[int, int, str, int | None]] = [
        (int(s), int(e), str(lbl or ""), None if tid is None else int(tid))
        for s, e, lbl, tid in con.execute(
            f"SELECT n.start, n.end, {txt_expr}, {nvtx_tid_expr} "
            f"FROM NVTX_EVENTS n {nvtx_join} "
            "WHERE n.start IS NOT NULL AND n.end IS NOT NULL AND n.end >= n.start"
        )
    ]
    return rows, has_nvtx_tid, None


def _read_sync_events(
    con: sqlite3.Connection,
    *,
    w0: int | None = None,
    w1: int | None = None,
    include_driver: bool = False,
) -> tuple[list[tuple[int, int, str, int | None]], bool]:
    sync_rows: list[tuple[int, int, str, int | None]] = []
    has_tid = False
    if _has_table(con, "CUPTI_ACTIVITY_KIND_RUNTIME") and _has_table(con, "StringIds"):
        rcols = _cols(con, "CUPTI_ACTIVITY_KIND_RUNTIME")
        has_rt_tid = "globalTid" in rcols
        has_tid = has_rt_tid
        rt_tid_expr = "r.globalTid" if has_rt_tid else "NULL"
        where = "WHERE r.start IS NOT NULL AND r.end IS NOT NULL"
        params: tuple[Any, ...] = ()
        if w0 is not None and w1 is not None:
            where += " AND r.start >= ? AND r.start <= ?"
            params = (w0, w1)
        for s, e, nm, tid in con.execute(
            f"SELECT r.start, r.end, s.value, {rt_tid_expr} "
            f"FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId = s.id {where}",
            params,
        ):
            api_name = str(nm or "")
            if any(_api_match(api_name, b) for b in _FORBID_NVTX_SYNC_APIS):
                sync_rows.append((int(s), int(e), api_name, None if tid is None else int(tid)))
    if include_driver and _has_table(con, "CUPTI_ACTIVITY_KIND_DRIVER") and _has_table(con, "StringIds"):
        dcols = _cols(con, "CUPTI_ACTIVITY_KIND_DRIVER")
        has_d_tid = "globalTid" in dcols
        has_tid = has_tid or has_d_tid
        d_tid_expr = "d.globalTid" if has_d_tid else "NULL"
        where = "WHERE d.start IS NOT NULL AND d.end IS NOT NULL"
        params = ()
        if w0 is not None and w1 is not None:
            where += " AND d.start >= ? AND d.start <= ?"
            params = (w0, w1)
        for s, e, nm, tid in con.execute(
            f"SELECT d.start, d.end, s.value, {d_tid_expr} "
            f"FROM CUPTI_ACTIVITY_KIND_DRIVER d JOIN StringIds s ON d.nameId = s.id {where}",
            params,
        ):
            api_name = str(nm or "")
            if any(_api_match(api_name, b) for b in _DRIVER_SYNC_APIS):
                sync_rows.append((int(s), int(e), api_name, None if tid is None else int(tid)))
    return sync_rows, has_tid


def _overlapping_event_indices(
    events: list[tuple[int, int, str, int | None]],
    ranges: list[tuple[int, int, str, int | None]],
    *,
    match_tid: bool,
) -> tuple[set[int], dict[str, int]]:
    hit_apis: dict[str, int] = {}
    hit_indices: set[int] = set()
    for r_idx, (rs, re_ns, api_name, rtid) in enumerate(events):
        for ns, ne, _lbl, ntid in ranges:
            if match_tid and ntid is not None and rtid is not None and ntid != rtid:
                continue
            if (rs < ne and re_ns > ns) or (rs == re_ns and ns <= rs <= ne):
                if r_idx not in hit_indices:
                    hit_indices.add(r_idx)
                    hit_apis[api_name] = hit_apis.get(api_name, 0) + 1
                break
    return hit_indices, hit_apis


def _count_overlapping_events(
    events: list[tuple[int, int, str, int | None]],
    ranges: list[tuple[int, int, str, int | None]],
    *,
    match_tid: bool,
) -> tuple[int, dict[str, int]]:
    hit_indices, hit_apis = _overlapping_event_indices(events, ranges, match_tid=match_tid)
    return len(hit_indices), hit_apis


def _analyze_nvtx_syncs(
    con: sqlite3.Connection,
    patterns: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    if not patterns:
        return [], []
    compiled = [(p, re.compile(p)) for p in patterns]
    nvtx_ranges, has_nvtx_tid, err_gate = _read_nvtx_ranges(con)
    if err_gate is not None or nvtx_ranges is None:
        detail = (
            "--forbid-nvtx-sync requires NVTX_EVENTS table in SQLite trace"
            if err_gate == "nvtx_events_table_missing"
            else "NVTX_EVENTS missing start/end or text/textId columns"
        )
        return (
            [{"pattern": p, "matched_ranges": 0, "sync_count": 0, "sync_apis": {}, "passed": False} for p in patterns],
            [{"gate": err_gate or "nvtx_events_table_missing", "detail": detail}],
        )
    if not _has_table(con, "CUPTI_ACTIVITY_KIND_RUNTIME"):
        return (
            [{"pattern": p, "matched_ranges": 0, "sync_count": 0, "sync_apis": {}, "passed": False} for p in patterns],
            [{"gate": "nvtx_sync_runtime_table_missing", "detail": "--forbid-nvtx-sync requires CUPTI_ACTIVITY_KIND_RUNTIME table"}],
        )

    sync_rows, has_rt_tid = _read_sync_events(con, include_driver=True)
    checks: list[dict[str, Any]] = []
    viols: list[dict[str, str]] = []
    for pat, rx in compiled:
        matched = [(ns, ne, lbl, ntid) for (ns, ne, lbl, ntid) in nvtx_ranges if rx.search(lbl)]
        if not matched:
            checks.append({"pattern": pat, "matched_ranges": 0, "sync_count": 0, "sync_apis": {}, "passed": False})
            viols.append({"gate": "nvtx_sync_no_ranges", "detail": f"--forbid-nvtx-sync /{pat}/ matched 0 NVTX_EVENTS ranges (fail-closed)"})
            continue
        sync_count, hit_apis = _count_overlapping_events(
            sync_rows, matched, match_tid=(has_nvtx_tid and has_rt_tid)
        )
        checks.append({
            "pattern": pat,
            "matched_ranges": len(matched),
            "sync_count": sync_count,
            "sync_apis": hit_apis,
            "passed": sync_count == 0,
        })
        if sync_count > 0:
            api_summary = ", ".join(f"{k}={v}" for k, v in sorted(hit_apis.items()))
            viols.append({
                "gate": "nvtx_forbidden_sync",
                "detail": f"--forbid-nvtx-sync /{pat}/ overlapped {sync_count} forbidden syncs across {len(matched)} ranges [{api_summary}]",
            })
    return checks, viols


def _analyze_vmm_syncs(
    con: sqlite3.Connection,
    w0: int,
    w1: int,
    max_vmm_sync_per_remap: float | None,
) -> tuple[dict[str, Any] | None, list[dict[str, str]]]:
    if max_vmm_sync_per_remap is None:
        return None, []
    if not math.isfinite(max_vmm_sync_per_remap) or max_vmm_sync_per_remap < 0.0:
        raise ValueError(f"--max-vmm-sync-per-remap must be finite >= 0, got {max_vmm_sync_per_remap!r}")

    nvtx_ranges, has_nvtx_tid, _ = _read_nvtx_ranges(con)
    matched_nvtx = (
        [r for r in nvtx_ranges if _VMM_REMAP_NVTX_RE.search(r[2])]
        if nvtx_ranges is not None
        else []
    )
    if matched_nvtx:
        sync_rows, has_rt_tid = _read_sync_events(con, include_driver=True)
        sync_count, hit_apis = _count_overlapping_events(
            sync_rows, matched_nvtx, match_tid=(has_nvtx_tid and has_rt_tid)
        )
        remap_count = len(matched_nvtx)
        ratio = float(sync_count) / float(remap_count)
        passed = ratio <= max_vmm_sync_per_remap
        check = {
            "enabled": True,
            "source": "nvtx",
            "remap_count": remap_count,
            "sync_count": sync_count,
            "sync_per_remap": round(ratio, 4),
            "max_vmm_sync_per_remap": max_vmm_sync_per_remap,
            "sync_apis": hit_apis,
            "passed": passed,
        }
        viols = (
            []
            if passed
            else [{
                "gate": "vmm_sync_per_remap",
                "detail": f"VMM remap syncs/remap={ratio:.2f} ({sync_count}/{remap_count}) > max {max_vmm_sync_per_remap:.2f}",
            }]
        )
        return check, viols

    if not _has_table(con, "CUPTI_ACTIVITY_KIND_DRIVER"):
        return (
            {
                "enabled": True,
                "source": "driver",
                "remap_count": 0,
                "sync_count": 0,
                "sync_per_remap": None,
                "max_vmm_sync_per_remap": max_vmm_sync_per_remap,
                "passed": False,
            },
            [{
                "gate": "vmm_sync_driver_table_missing",
                "detail": "--max-vmm-sync-per-remap requires CUPTI_ACTIVITY_KIND_DRIVER or NVTX remap ranges",
            }],
        )

    unmap_calls = 0
    map_calls = 0
    for nm, cnt in con.execute(
        "SELECT s.value, COUNT(*) FROM CUPTI_ACTIVITY_KIND_DRIVER d "
        "JOIN StringIds s ON d.nameId = s.id WHERE d.start >= ? AND d.start <= ? GROUP BY s.value",
        (w0, w1),
    ):
        api_name = str(nm or "")
        if _api_match(api_name, "cuMemUnmap"):
            unmap_calls += int(cnt)
        elif _api_match(api_name, "cuMemMap"):
            map_calls += int(cnt)
    remap_count = unmap_calls if unmap_calls > 0 else map_calls
    sync_rows, _ = _read_sync_events(con, w0=w0, w1=w1, include_driver=True)
    sync_count = len(sync_rows)
    if remap_count == 0:
        return (
            {
                "enabled": True,
                "source": "driver",
                "remap_count": 0,
                "sync_count": sync_count,
                "sync_per_remap": None,
                "max_vmm_sync_per_remap": max_vmm_sync_per_remap,
                "passed": False,
            },
            [{
                "gate": "vmm_sync_no_remaps",
                "detail": (
                    f"--max-vmm-sync-per-remap observed 0 VMM remap calls across NVTX/driver tables "
                    f"with {sync_count} sync call(s) (fail-closed)"
                ),
            }],
        )
    ratio = float(sync_count) / float(remap_count)
    passed = ratio <= max_vmm_sync_per_remap
    check = {
        "enabled": True,
        "source": "driver",
        "remap_count": remap_count,
        "sync_count": sync_count,
        "sync_per_remap": round(ratio, 4),
        "max_vmm_sync_per_remap": max_vmm_sync_per_remap,
        "passed": passed,
    }
    viols = (
        []
        if passed
        else [{
            "gate": "vmm_sync_per_remap",
            "detail": f"VMM remap syncs/remap={ratio:.2f} ({sync_count}/{remap_count}) > max {max_vmm_sync_per_remap:.2f}",
        }]
    )
    return check, viols


def _analyze_live_graph_inst_on_admit(
    con: sqlite3.Connection,
    auto_burst_start_ns: int,
    w1: int,
    enabled: bool,
) -> tuple[dict[str, Any] | None, list[dict[str, str]]]:
    if not enabled:
        return None, []
    if not _has_table(con, "CUPTI_ACTIVITY_KIND_RUNTIME"):
        return (
            {"enabled": True, "inst_count": 0, "inst_ms": 0.0, "passed": False},
            [{
                "gate": "live_graph_inst_on_admit_runtime_missing",
                "detail": "--forbid-live-graph-inst-on-admit requires CUPTI_ACTIVITY_KIND_RUNTIME table",
            }],
        )

    rcols = _cols(con, "CUPTI_ACTIVITY_KIND_RUNTIME")
    has_rt_tid = "globalTid" in rcols
    rt_tid_expr = "r.globalTid" if has_rt_tid else "NULL"
    inst_events: list[tuple[int, int, str, int | None]] = []
    window_hit_indices: set[int] = set()
    window_inst_ns = 0
    for s, e, nm, tid in con.execute(
        f"SELECT r.start, r.end, s.value, {rt_tid_expr} "
        "FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId = s.id "
        "WHERE r.start IS NOT NULL AND r.end IS NOT NULL"
    ):
        api_name = str(nm or "")
        if not _api_match(api_name, "cudaGraphInstantiate"):
            continue
        si, ei = int(s), int(e)
        idx = len(inst_events)
        inst_events.append((si, ei, api_name, None if tid is None else int(tid)))
        if auto_burst_start_ns <= si <= w1:
            window_hit_indices.add(idx)
            window_inst_ns += max(0, ei - si)

    nvtx_hit_indices: set[int] = set()
    nvtx_ranges, has_nvtx_tid, _ = _read_nvtx_ranges(con)
    if nvtx_ranges is not None:
        admit_ranges = [r for r in nvtx_ranges if _ADMIT_NVTX_RE.search(r[2])]
        if admit_ranges:
            nvtx_hit_indices, _ = _overlapping_event_indices(
                inst_events, admit_ranges, match_tid=(has_nvtx_tid and has_rt_tid)
            )

    union_hits = window_hit_indices | nvtx_hit_indices
    total_hits = len(union_hits)
    window_inst_count = len(window_hit_indices)
    nvtx_inst_count = len(nvtx_hit_indices)
    passed = total_hits == 0
    check = {
        "enabled": True,
        "inst_count": total_hits,
        "window_inst_count": window_inst_count,
        "nvtx_admit_inst_count": nvtx_inst_count,
        "inst_ms": round(window_inst_ns / 1e6, 3),
        "passed": passed,
    }
    viols = (
        []
        if passed
        else [{
            "gate": "live_graph_inst_on_admit",
            "detail": f"live cudaGraphInstantiate* on admit/decode={total_hits} (window={window_inst_count}, nvtx_admit={nvtx_inst_count}) > 0",
        }]
    )
    return check, viols


def _load_plan_geometry(plan_json: Path) -> tuple[int | None, int | None]:
    if not plan_json.is_file():
        raise FileNotFoundError(f"plan JSON file not found: {plan_json}")
    doc = json.loads(plan_json.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"plan JSON must be an object: {plan_json}")
    layers: int | None = None
    for key in ("total_layers", "num_layers", "layers"):
        val = doc.get(key)
        if type(val) is int and val > 0:
            layers = val
            break
    gdn_layers: int | None = None
    for key in ("gdn_layers", "num_gdn_layers"):
        val = doc.get(key)
        if type(val) is int and val > 0:
            gdn_layers = val
            break
    return layers, gdn_layers


def _count_window_step_nvtx(con: sqlite3.Connection, w0: int, w1: int) -> int:
    nvtx_ranges, _, _ = _read_nvtx_ranges(con)
    if not nvtx_ranges:
        return 0
    return sum(
        1
        for ns, ne, lbl, _ in nvtx_ranges
        if ns >= w0 and ns <= w1 and ne >= w0 and _STEP_NVTX_RE.match(lbl)
    )


def analyze_sqlite(sqlite_path: Path, *, layers: int | None = None, gdn_layers: int | None = None, plan_json: Path | None = None, arch: str | None = None, warmup_gap_ms: float = 200.0, window_start_s: float | None = None, window_end_s: float | None = None, middle_pct: float = 100.0, include_initial_prefill: bool = False, idle_gap_us: float = 50.0, expect_pruned_head: bool = False, expect_mega_graph: bool = False, max_graphs_per_round: float | None = None, max_live_graph_inst: int = 0, max_device_sync: int = 0, max_cuda_alloc: int = 0, max_pageable_h2d: int = 0, max_event_sync_ms: float | None = None, max_eager_per_round: float = 25.0, max_decode_prefills: int = 0, min_gpu_busy_pct: float | None = None, max_idle_gap_ms: float | None = None, max_host_register_ms: float | None = None, max_vmm_handles: int | None = None, max_load_and_capture_ms: float | None = None, strict_startup: bool = False, require_graph: bool = True, extra_forbid: list[str] | None = None, allow_patterns: list[str] | None = None, rules_json: Path | None = None, forbid_nvtx_sync: list[str] | None = None, max_vmm_sync_per_remap: float | None = None, forbid_live_graph_inst_on_admit: bool = False) -> dict[str, Any]:
    if not sqlite_path.is_file():
        raise FileNotFoundError(f"SQLite file not found: {sqlite_path}")
    if plan_json is not None:
        plan_layers, plan_gdn = _load_plan_geometry(plan_json)
        if layers is None:
            layers = plan_layers
        if gdn_layers is None:
            gdn_layers = plan_gdn
    if layers is not None and layers <= 0:
        raise ValueError("--layers must be positive")
    if gdn_layers is not None and gdn_layers <= 0:
        raise ValueError("--gdn-layers must be positive")
    rules, allow_res = _load_rules(extra_forbid or [], allow_patterns or [], rules_json)

    con = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    try:
        if not (_has_table(con, "CUPTI_ACTIVITY_KIND_KERNEL") and _has_table(con, "StringIds")):
            raise ValueError("SQLite missing required nsys tables (CUPTI_ACTIVITY_KIND_KERNEL, StringIds)")
        gpu_arch = _detect_gpu_arch(con, arch)
        win = detect_window(con, warmup_gap_ms, window_start_s, window_end_s, middle_pct, include_initial_prefill)
        w0, w1 = win["window_start_ns"], win["window_end_ns"]
        startup = _analyze_startup(con, w0, win["auto_burst_start_ns"])
        kcols = _cols(con, "CUPTI_ACTIVITY_KIND_KERNEL")
        s_expr, d_expr = ("ss.value" if "shortName" in kcols else "''"), ("sd.value" if "demangledName" in kcols else "''")
        g_expr = "COALESCE(k.graphId, 0)" if "graphId" in kcols else "0"
        joins = ("LEFT JOIN StringIds ss ON k.shortName=ss.id " if "shortName" in kcols else "") + ("LEFT JOIN StringIds sd ON k.demangledName=sd.id" if "demangledName" in kcols else "")
        krows = con.execute(f"SELECT k.start, k.end, {s_expr}, {d_expr}, {g_expr} FROM CUPTI_ACTIVITY_KIND_KERNEL k {joins} WHERE k.start>=? AND k.end<=? ORDER BY k.start", (w0, w1)).fetchall()

        cat_ms, cat_cnt = {c: 0.0 for c in CATEGORIES}, {c: 0 for c in CATEGORIES}
        kagg: dict[str, dict[str, Any]] = {}
        fhits: dict[str, dict[str, Any]] = {}
        merged: list[list[int]] = []
        moe_up_cnt = graph_k = eager_k = total_gpu_ns = 0

        for s_ns, e_ns, s_raw, d_raw, gid in krows:
            si, ei = int(s_ns), int(e_ns)
            dur_ns = max(0, ei - si)
            total_gpu_ns += dur_ns
            dur_ms = dur_ns / 1e6
            if not merged or si > merged[-1][1]:
                merged.append([si, ei])
            elif ei > merged[-1][1]:
                merged[-1][1] = ei
            sn, dn = str(s_raw or ""), str(d_raw or "")
            if not sn and dn:
                sn = dn.split("(", 1)[0].split("::")[-1].strip()
            is_g = bool(gid)
            graph_k += int(is_g)
            eager_k += int(not is_g)
            moe_up_cnt += int("moe_up" in sn)
            cat = classify_kernel(sn, dn)
            cat_ms[cat] += dur_ms
            cat_cnt[cat] += 1
            kr = kagg.setdefault(sn, {"name": sn, "category": cat, "count": 0, "graph_count": 0, "eager_count": 0, "total_ms": 0.0})
            kr["count"] += 1
            kr["graph_count"] += int(is_g)
            kr["eager_count"] += int(not is_g)
            kr["total_ms"] += dur_ms
            comb = f"{sn} {dn}"
            if not any(ar.search(comb) for ar in allow_res):
                for rname, rx, reason, kind in rules:
                    if rx.search(comb):
                        h = fhits.setdefault(rname, {"rule": rname, "kind": kind, "reason": reason, "count": 0, "total_ms": 0.0, "kernels": {}})
                        h["count"] += 1
                        h["total_ms"] += dur_ms
                        h["kernels"][sn] = h["kernels"].get(sn, 0) + 1

        api = {k: 0 for k in ("live_graph_inst", "device_sync", "event_sync", "stream_sync", "graph_launch", "eager_launch", "cuda_alloc")}
        api_ms = {f"{k}_ms": 0.0 for k in api}
        has_rt = _has_table(con, "CUPTI_ACTIVITY_KIND_RUNTIME")
        if has_rt:
            for nm, cnt, ns in con.execute("SELECT s.value, COUNT(*), COALESCE(SUM(r.end-r.start),0) FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId=s.id WHERE r.start>=? AND r.start<=? GROUP BY s.value", (w0, w1)):
                n, c, ms = str(nm or ""), int(cnt), float(ns) / 1e6
                for key, bases in (
                    ("live_graph_inst", ("cudaGraphInstantiate",)),
                    ("device_sync", ("cudaDeviceSynchronize",)),
                    ("event_sync", ("cudaEventSynchronize",)),
                    ("stream_sync", ("cudaStreamSynchronize",)),
                    ("graph_launch", ("cudaGraphLaunch",)),
                    ("eager_launch", ("cudaLaunchKernelExC", "cudaLaunchKernel")),
                    ("cuda_alloc", ("cudaMalloc", "cudaFree", "cudaMallocAsync", "cudaFreeAsync", "cudaMallocManaged")),
                ):
                    if any(_api_match(n, b) for b in bases):
                        api[key] += c
                        api_ms[f"{key}_ms"] += ms
                        break

        has_memcpy = _has_table(con, "CUPTI_ACTIVITY_KIND_MEMCPY")
        pageable_h2d_count = 0
        pageable_h2d_bytes = 0
        pageable_h2d_ms = 0.0
        if has_memcpy:
            mcols = _cols(con, "CUPTI_ACTIVITY_KIND_MEMCPY")
            if {"start", "end", "copyKind", "srcKind"} <= mcols:
                htod_kind = 1
                pageable_kind = 0
                if _has_table(con, "ENUM_CUDA_MEMCPY_OPER"):
                    hit = con.execute("SELECT id FROM ENUM_CUDA_MEMCPY_OPER WHERE name='CUDA_MEMCPY_KIND_HTOD'").fetchone()
                    if hit is not None:
                        htod_kind = int(hit[0])
                if _has_table(con, "ENUM_CUDA_MEM_KIND"):
                    hit = con.execute("SELECT id FROM ENUM_CUDA_MEM_KIND WHERE name='CUDA_MEMOPR_MEMORY_KIND_PAGEABLE'").fetchone()
                    if hit is not None:
                        pageable_kind = int(hit[0])
                b_expr = "COALESCE(SUM(bytes), 0)" if "bytes" in mcols else "0"
                row = con.execute(
                    f"SELECT COUNT(*), {b_expr}, COALESCE(SUM(end - start), 0) "
                    "FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? AND start<=? AND copyKind=? AND srcKind=?",
                    (w0, w1, htod_kind, pageable_kind),
                ).fetchone()
                if row is not None:
                    pageable_h2d_count = int(row[0] or 0)
                    pageable_h2d_bytes = int(row[1] or 0)
                    pageable_h2d_ms = float(row[2] or 0) / 1e6

        nvtx_step_cnt = _count_window_step_nvtx(con, w0, w1)
        nvtx_sync_checks, nvtx_sync_viols = _analyze_nvtx_syncs(con, list(forbid_nvtx_sync or []))
        vmm_sync_check, vmm_sync_viols = _analyze_vmm_syncs(con, w0, w1, max_vmm_sync_per_remap)
        admit_graph_inst_check, admit_graph_inst_viols = _analyze_live_graph_inst_on_admit(
            con, win["auto_burst_start_ns"], w1, forbid_live_graph_inst_on_admit
        )
    finally:
        con.close()

    wall_ms, gpu_sum_ms = (w1 - w0) / 1e6, total_gpu_ns / 1e6
    busy_ns = sum(e - s for s, e in merged)
    gpu_busy_pct = (100.0 * busy_ns / (w1 - w0)) if w1 > w0 else 0.0
    gaps_us = [(merged[i][0] - merged[i - 1][1]) / 1e3 for i in range(1, len(merged)) if merged[i][0] > merged[i - 1][1]]
    big_gaps = [g for g in gaps_us if g > idle_gap_us]
    idle_max_ms = (max(big_gaps) / 1e3) if big_gaps else 0.0
    if nvtx_step_cnt > 0:
        rounds = float(nvtx_step_cnt)
        rounds_source = "nvtx_step"
    elif layers is not None and moe_up_cnt > 0:
        rounds = moe_up_cnt / float(layers)
        rounds_source = "moe_up_per_layer"
    elif api["graph_launch"] > 0:
        rounds = float(api["graph_launch"])
        rounds_source = "cuda_graph_launch"
    elif moe_up_cnt > 0:
        rounds = moe_up_cnt / float(layers if layers is not None else 40)
        rounds_source = "moe_up_fallback"
    else:
        rounds = 0.0
        rounds_source = "none"
    denom = rounds if rounds > 0.0 else 1.0
    eager_per_rnd = api["eager_launch"] / denom
    graphs_per_rnd = api["graph_launch"] / denom

    gdn_pf, moe_pf = fhits.get("decode_prefill_gdn", {}).get("count", 0), fhits.get("decode_prefill_moe", {}).get("count", 0)
    eff_gdn_layers = gdn_layers if gdn_layers is not None else (layers if layers is not None else 1)
    eff_layers = layers if layers is not None else 1
    storms = math.ceil(gdn_pf / float(eff_gdn_layers)) if gdn_pf else (math.ceil(moe_pf / float(2 * eff_layers)) if moe_pf else 0)

    cats = {c: {"total_ms": round(cat_ms[c], 4), "ms_per_round": round(cat_ms[c] / denom, 4), "pct_gpu": round(100.0 * cat_ms[c] / gpu_sum_ms, 2) if gpu_sum_ms else 0.0, "count": cat_cnt[c]} for c in CATEGORIES}
    all_k_sorted = sorted(kagg.values(), key=lambda x: -x["total_ms"])
    hot_kernels: dict[str, dict[str, Any]] = {}
    for tk in all_k_sorted:
        ms_rnd = tk["total_ms"] / denom
        tk["total_ms"] = round(tk["total_ms"], 4)
        tk["ms_per_round"] = round(ms_rnd, 4)
        tk["pct_gpu"] = round(100.0 * tk["total_ms"] / gpu_sum_ms, 2) if gpu_sum_ms else 0.0
        if ms_rnd >= 0.05:
            hot_kernels[tk["name"]] = {
                "category": tk["category"],
                "ms_per_round": tk["ms_per_round"],
                "total_ms": tk["total_ms"],
                "count": tk["count"],
            }
    top_k = all_k_sorted[:10]
    flist = sorted(fhits.values(), key=lambda x: -x["total_ms"])
    for h in flist:
        h["total_ms"] = round(h["total_ms"], 4)

    viols: list[dict[str, str]] = []
    if strict_startup and not startup["has_driver_table"]:
        viols.append({"gate": "startup_driver_table_missing", "detail": "--strict-startup requires CUPTI_ACTIVITY_KIND_DRIVER table"})
    if max_host_register_ms is not None and startup["host_register_ms"] > max_host_register_ms:
        viols.append({"gate": "startup_host_register_ms", "detail": f"startup cudaHostRegister={startup['host_register_ms']:.2f} ms ({startup['host_register_calls']} calls) > max {max_host_register_ms:.2f} ms"})
    if max_vmm_handles is not None and startup["vmm_create_calls"] > max_vmm_handles:
        viols.append({"gate": "startup_vmm_handles", "detail": f"startup cuMemCreate={startup['vmm_create_calls']} (map={startup['vmm_map_calls']}, set_access={startup['vmm_set_access_calls']}, {startup['vmm_api_ms']:.2f} ms) > max {max_vmm_handles}"})
    if max_load_and_capture_ms is not None and startup["load_and_capture_ms"] > max_load_and_capture_ms:
        viols.append({"gate": "startup_load_and_capture_ms", "detail": f"load_and_capture={startup['load_and_capture_ms']:.2f} ms > max {max_load_and_capture_ms:.2f} ms"})
    if not has_rt and (
        require_graph
        or expect_mega_graph
        or max_live_graph_inst >= 0
        or max_device_sync >= 0
        or max_cuda_alloc >= 0
        or max_event_sync_ms is not None
    ):
        viols.append({"gate": "runtime_table_missing", "detail": "CUPTI_ACTIVITY_KIND_RUNTIME table missing from trace"})
    if not has_memcpy and max_pageable_h2d >= 0:
        viols.append({"gate": "memcpy_table_missing", "detail": "CUPTI_ACTIVITY_KIND_MEMCPY table missing from trace"})
    if not krows and (require_graph or expect_mega_graph):
        viols.append({"gate": "no_kernels", "detail": "0 GPU kernels recorded in decode window"})
    if api["live_graph_inst"] > max_live_graph_inst:
        viols.append({"gate": "live_graph_inst", "detail": f"live cudaGraphInstantiate*={api['live_graph_inst']} ({api_ms['live_graph_inst_ms']:.2f} ms) > max {max_live_graph_inst}"})
    if api["device_sync"] > max_device_sync:
        viols.append({"gate": "device_sync", "detail": f"cudaDeviceSynchronize={api['device_sync']} ({api_ms['device_sync_ms']:.2f} ms) > max {max_device_sync}"})
    if api["cuda_alloc"] > max_cuda_alloc:
        viols.append({"gate": "cuda_alloc", "detail": f"cudaMalloc/cudaFree={api['cuda_alloc']} ({api_ms['cuda_alloc_ms']:.2f} ms) > max {max_cuda_alloc}"})
    if has_memcpy and pageable_h2d_count > max_pageable_h2d:
        viols.append({"gate": "pageable_h2d", "detail": f"pageable H2D memcpy={pageable_h2d_count} ({pageable_h2d_bytes} B, {pageable_h2d_ms:.2f} ms) > max {max_pageable_h2d}"})
    if max_event_sync_ms is not None and api_ms["event_sync_ms"] > max_event_sync_ms:
        viols.append({"gate": "event_sync_ms", "detail": f"cudaEventSynchronize={api_ms['event_sync_ms']:.2f} ms > max {max_event_sync_ms:.2f} ms"})
    if has_rt and (require_graph or expect_mega_graph) and krows and api["graph_launch"] == 0:
        viols.append({"gate": "graph_inactive", "detail": f"cudaGraphLaunch=0 in decode window ({api['eager_launch']} eager launches)"})
    eff_max_graphs_per_round = max_graphs_per_round if max_graphs_per_round is not None else (1.25 if expect_mega_graph else None)
    if has_rt and eff_max_graphs_per_round is not None and rounds > 0.0 and graphs_per_rnd > eff_max_graphs_per_round:
        viols.append({"gate": "mega_graph_break", "detail": f"cudaGraphLaunch/round={graphs_per_rnd:.2f} ({api['graph_launch']} / {rounds:.1f} rnds) > max {eff_max_graphs_per_round:.2f} (fused Mega-Graph broke into multi-graph)"})
    eff_max_eager = min(max_eager_per_round, 2.0) if expect_mega_graph else max_eager_per_round
    if has_rt and eager_per_rnd > eff_max_eager:
        viols.append({"gate": "eager_per_round", "detail": f"eager_launches/round={eager_per_rnd:.1f} ({api['eager_launch']} / {rounds:.1f} rnds) > max {eff_max_eager:.1f}"})
    if min_gpu_busy_pct is not None and gpu_busy_pct < min_gpu_busy_pct:
        viols.append({"gate": "gpu_busy_pct", "detail": f"gpu_busy={gpu_busy_pct:.1f}% < min {min_gpu_busy_pct:.1f}%"})
    if max_idle_gap_ms is not None and idle_max_ms > max_idle_gap_ms:
        viols.append({"gate": "max_idle_gap_ms", "detail": f"max idle gap={idle_max_ms:.3f} ms > max {max_idle_gap_ms:.3f} ms"})
    if storms > max_decode_prefills:
        viols.append({"gate": "decode_prefills", "detail": f"mid-decode re-prefill storms={storms} (prefill_scan_wy={gdn_pf}, wgemm_q8={moe_pf}) > max {max_decode_prefills}"})
    for h in flist:
        if (h["kind"] == "pruned_head" and not expect_pruned_head) or (h["kind"] == "decode_prefill" and storms <= max_decode_prefills):
            continue
        top_names = ", ".join(f"{k}={v}" for k, v in sorted(h["kernels"].items(), key=lambda kv: -kv[1])[:3])
        viols.append({"gate": f"forbidden:{h['rule']}", "detail": f"{h['rule']}: {h['count']} launches ({h['total_ms']:.2f} ms) — {h['reason']} [{top_names}]"})
    viols.extend(nvtx_sync_viols)
    viols.extend(vmm_sync_viols)
    viols.extend(admit_graph_inst_viols)

    api_out = {**api, **{k: round(v, 3) for k, v in api_ms.items()}, "has_runtime_table": has_rt, "has_memcpy_table": has_memcpy, "pageable_h2d_count": pageable_h2d_count, "pageable_h2d_bytes": pageable_h2d_bytes, "pageable_h2d_ms": round(pageable_h2d_ms, 3)}
    return {"sqlite": str(sqlite_path), "gpu_arch": gpu_arch, "window": win, "startup": startup, "layers": layers, "gdn_layers": gdn_layers, "rounds": round(rounds, 3), "rounds_source": rounds_source, "nvtx_step_launches": nvtx_step_cnt, "moe_up_launches": moe_up_cnt, "total_kernels": len(krows), "graph_kernels": graph_k, "eager_kernels": eager_k, "wall_ms_per_round": round(wall_ms / denom, 4), "gpu_ms_per_round": round(gpu_sum_ms / denom, 4), "gpu_sum_ms": round(gpu_sum_ms, 3), "gpu_busy_ms": round(busy_ns / 1e6, 3), "gpu_busy_pct": round(gpu_busy_pct, 2), "idle_gap_threshold_us": idle_gap_us, "idle_gaps_over_threshold": len(big_gaps), "idle_gaps_total_ms": round(sum(big_gaps) / 1e3, 3), "idle_gap_max_ms": round(idle_max_ms, 3), "graphs_per_round": round(graphs_per_rnd, 2), "eager_launches_per_round": round(eager_per_rnd, 2), "eager_kernels_per_round": round(eager_k / denom, 2), "decode_prefill_storms": storms, "api": api_out, "categories": cats, "hot_kernels": hot_kernels, "top_kernels": top_k, "forbidden": flist, "nvtx_sync_checks": nvtx_sync_checks, "vmm_sync_check": vmm_sync_check, "admit_graph_inst_check": admit_graph_inst_check, "violations": viols, "passed": len(viols) == 0}


def compare_baseline(
    current: dict[str, Any],
    baseline: dict[str, Any],
    *,
    max_regress_pct: float = 1.0,
    min_regress_ms: float = 0.02,
    max_kernel_regress_pct: float = 8.0,
    min_kernel_regress_ms: float = 0.03,
    min_kernel_baseline_ms: float = 0.10,
) -> dict[str, Any]:
    base_arch = str(baseline.get("gpu_arch") or "unknown")
    cur_arch = str(current.get("gpu_arch") or "unknown")
    if base_arch != "unknown" and cur_arch != "unknown" and base_arch != cur_arch:
        raise ValueError(f"gpu_arch mismatch: baseline={base_arch!r} vs current={cur_arch!r}")
    if "layers" in baseline and "layers" in current and baseline["layers"] != current["layers"]:
        raise ValueError(f"layers mismatch: baseline={baseline['layers']} vs current={current['layers']}")
    if "gdn_layers" in baseline and "gdn_layers" in current and baseline["gdn_layers"] != current["gdn_layers"]:
        raise ValueError(f"gdn_layers mismatch: baseline={baseline['gdn_layers']} vs current={current['gdn_layers']}")

    rows, regs = [], []
    pairs = [("TOTAL_WALL", baseline.get("wall_ms_per_round", 0.0), current.get("wall_ms_per_round", 0.0)), ("TOTAL_GPU", baseline.get("gpu_ms_per_round", 0.0), current.get("gpu_ms_per_round", 0.0))] + [
        (c, baseline.get("categories", {}).get(c, {}).get("ms_per_round", 0.0), current.get("categories", {}).get(c, {}).get("ms_per_round", 0.0)) for c in CATEGORIES
    ]
    for name, b_raw, c_raw in pairs:
        b, c = float(b_raw), float(c_raw)
        d = c - b
        pct = (100.0 * d / b) if b > 0.0 else (float("inf") if c > 0.0 else 0.0)
        reg = d > min_regress_ms and pct > max_regress_pct
        st = "REGRESS" if reg else ("IMPROVE" if d < -min_regress_ms and pct < -max_regress_pct else "OK")
        row = {"name": name, "baseline_ms": round(b, 4), "current_ms": round(c, 4), "delta_ms": round(d, 4), "delta_pct": None if math.isinf(pct) else round(pct, 2), "status": st}
        rows.append(row)
        if reg:
            regs.append(row)

    kernel_rows: list[dict[str, Any]] = []
    base_hot = baseline.get("hot_kernels")
    cur_hot = current.get("hot_kernels") or {}
    if isinstance(base_hot, dict):
        for kname, binfo in sorted(base_hot.items()):
            if not isinstance(binfo, dict):
                continue
            b_ms = float(binfo.get("ms_per_round", 0.0))
            if b_ms < min_kernel_baseline_ms:
                continue
            cinfo = cur_hot.get(kname) if isinstance(cur_hot, dict) else None
            c_ms = float(cinfo.get("ms_per_round", 0.0)) if isinstance(cinfo, dict) else 0.0
            d = c_ms - b_ms
            pct = (100.0 * d / b_ms) if b_ms > 0.0 else 0.0
            reg = d > min_kernel_regress_ms and pct > max_kernel_regress_pct
            st = "REGRESS" if reg else ("IMPROVE" if d < -min_kernel_regress_ms and pct < -max_kernel_regress_pct else "OK")
            krow = {"name": f"kernel:{kname}", "kernel": kname, "baseline_ms": round(b_ms, 4), "current_ms": round(c_ms, 4), "delta_ms": round(d, 4), "delta_pct": round(pct, 2), "status": st}
            kernel_rows.append(krow)
            if reg:
                regs.append(krow)

    startup_rows: list[dict[str, Any]] = []
    base_st = baseline.get("startup")
    cur_st = current.get("startup")
    if isinstance(base_st, dict) and isinstance(cur_st, dict):
        b_hr = float(base_st.get("host_register_ms", 0.0))
        c_hr = float(cur_st.get("host_register_ms", 0.0))
        d_hr = c_hr - b_hr
        pct_hr = (100.0 * d_hr / b_hr) if b_hr > 0.0 else (float("inf") if c_hr > 0.0 else 0.0)
        reg_hr = (b_hr > 0.0 and pct_hr > 15.0 and d_hr > 5.0) or (b_hr == 0.0 and c_hr > 50.0)
        hr_row = {"name": "startup:host_register_ms", "baseline_ms": round(b_hr, 3), "current_ms": round(c_hr, 3), "delta_ms": round(d_hr, 3), "delta_pct": None if math.isinf(pct_hr) else round(pct_hr, 2), "status": "REGRESS" if reg_hr else "OK"}
        startup_rows.append(hr_row)
        if reg_hr:
            regs.append(hr_row)

        if base_st.get("has_driver_table") and not cur_st.get("has_driver_table"):
            missing_drv_row = {
                "name": "startup:driver_table_missing",
                "baseline_ms": 1.0,
                "current_ms": 0.0,
                "delta_ms": -1.0,
                "delta_pct": None,
                "status": "REGRESS",
            }
            startup_rows.append(missing_drv_row)
            regs.append(missing_drv_row)
        elif base_st.get("has_driver_table") and cur_st.get("has_driver_table"):
            for key in ("vmm_create_calls", "vmm_map_calls", "vmm_set_access_calls"):
                b_v = int(base_st.get(key, 0))
                c_v = int(cur_st.get(key, 0))
                d_v = c_v - b_v
                pct_v = (100.0 * d_v / b_v) if b_v > 0 else (float("inf") if c_v > 0 else 0.0)
                reg_v = (b_v > 0 and pct_v > 10.0 and d_v >= 2) or (b_v == 0 and c_v > 0)
                vrow = {"name": f"startup:{key}", "baseline_ms": float(b_v), "current_ms": float(c_v), "delta_ms": float(d_v), "delta_pct": None if math.isinf(pct_v) else round(pct_v, 2), "status": "REGRESS" if reg_v else "OK"}
                startup_rows.append(vrow)
                if reg_v:
                    regs.append(vrow)

    return {
        "max_regress_pct": max_regress_pct,
        "min_regress_ms": min_regress_ms,
        "max_kernel_regress_pct": max_kernel_regress_pct,
        "min_kernel_regress_ms": min_kernel_regress_ms,
        "rows": rows,
        "kernel_rows": kernel_rows,
        "startup_rows": startup_rows,
        "regressions": regs,
        "passed": len(regs) == 0,
    }


def format_report(r: dict[str, Any], diff: dict[str, Any] | None = None) -> str:
    w, a = r["window"], r["api"]
    st = r.get("startup") or {}
    layers_s = f"/{r['layers']}" if r.get("layers") is not None else ""
    out = [
        f"=== nsys Budget Gate: {Path(r['sqlite']).name} (arch={r.get('gpu_arch', 'unknown')}) ===",
        f"Window     : [{w['window_start_s']:.3f}s .. {w['window_end_s']:.3f}s] wall={w['wall_ms']:.2f} ms (middle={w['middle_pct']:.0f}%, init_prefill_trimmed={w['initial_prefill_trimmed_ms']:.2f} ms)",
        f"Startup    : load+cap={st.get('load_and_capture_ms', 0.0):.2f} ms | host_reg={st.get('host_register_calls', 0)} ({st.get('host_register_ms', 0.0):.2f} ms) | vmm create/map/access={st.get('vmm_create_calls', 0)}/{st.get('vmm_map_calls', 0)}/{st.get('vmm_set_access_calls', 0)} ({st.get('vmm_api_ms', 0.0):.2f} ms)",
        f"Rounds     : {r['rounds']:.1f} (src={r.get('rounds_source', 'auto')}, moe_up={r['moe_up_launches']}{layers_s}) | wall={r['wall_ms_per_round']:.3f} ms/rnd | gpu_sum={r['gpu_ms_per_round']:.3f} ms/rnd",
        f"GPU Busy   : {r['gpu_busy_pct']:.1f}% ({r['gpu_busy_ms']:.2f}/{w['wall_ms']:.2f} ms) | gaps>{r['idle_gap_threshold_us']:.0f}us: {r['idle_gaps_over_threshold']} (sum={r['idle_gaps_total_ms']:.2f} ms, max={r['idle_gap_max_ms']:.2f} ms)",
        f"CUDA API   : graph={a['graph_launch']} ({r['graphs_per_round']:.2f}/rnd, {a['graph_launch_ms']:.2f} ms) | eager={a['eager_launch']} ({r['eager_launches_per_round']:.1f}/rnd; eager_k={r['eager_kernels']}) | inst={a['live_graph_inst']} | alloc={a['cuda_alloc']} | pageable_h2d={a['pageable_h2d_count']} | dev_sync={a['device_sync']} | ev_sync={a['event_sync']} ({a['event_sync_ms']:.2f} ms) | storms={r['decode_prefill_storms']}",
        "\nPer-Category Budget:\n  Category       Total ms     ms/rnd    GPU %    Calls",
    ] + [f"  {c:<12} {r['categories'][c]['total_ms']:10.2f} {r['categories'][c]['ms_per_round']:10.3f} {r['categories'][c]['pct_gpu']:7.2f}% {r['categories'][c]['count']:8d}" for c in CATEGORIES]
    out.append("\nTop-10 Kernels:\n  Kernel                                                 Cat         ms/rnd   GPU%   Calls  Eager")
    out += [f"  {tk['name'][:54]:<54} {tk['category']:<9} {tk['ms_per_round']:8.3f} {tk['pct_gpu']:5.1f}% {tk['count']:7d} {tk['eager_count']:6d}" for tk in r["top_kernels"]]
    if r.get("nvtx_sync_checks"):
        out.append("\nNVTX Sync Checks:")
        for chk in r["nvtx_sync_checks"]:
            st_lbl = "PASS" if chk["passed"] else "FAIL"
            out.append(f"  [{st_lbl}] /{chk['pattern']}/ ranges={chk['matched_ranges']} syncs={chk['sync_count']}")
    vmm_chk = r.get("vmm_sync_check")
    if isinstance(vmm_chk, dict) and vmm_chk.get("enabled"):
        st_lbl = "PASS" if vmm_chk.get("passed") else "FAIL"
        spr = vmm_chk.get("sync_per_remap")
        spr_s = "N/A" if spr is None else f"{spr:.2f}"
        out.append(
            f"\nVMM Sync Check:\n  [{st_lbl}] source={vmm_chk.get('source', 'unknown')} "
            f"remaps={vmm_chk.get('remap_count', 0)} syncs={vmm_chk.get('sync_count', 0)} "
            f"syncs/remap={spr_s} (max={vmm_chk.get('max_vmm_sync_per_remap')})"
        )
    admit_chk = r.get("admit_graph_inst_check")
    if isinstance(admit_chk, dict) and admit_chk.get("enabled"):
        st_lbl = "PASS" if admit_chk.get("passed") else "FAIL"
        out.append(
            f"\nAdmit Graph Inst Check:\n  [{st_lbl}] inst={admit_chk.get('inst_count', 0)} "
            f"(window={admit_chk.get('window_inst_count', 0)}, "
            f"nvtx_admit={admit_chk.get('nvtx_admit_inst_count', 0)}, "
            f"{admit_chk.get('inst_ms', 0.0):.2f} ms)"
        )
    if diff is not None:
        out.append(f"\nBaseline Diff (max_regress={diff['max_regress_pct']:.1f}%):\n  Metric         Baseline    Current   Δ ms/rnd       Δ %  Status")
        for x in diff["rows"]:
            pct_s = "   +inf%" if x["delta_pct"] is None else f"{x['delta_pct']:+8.2f}%"
            out.append(f"  {x['name']:<12} {x['baseline_ms']:10.3f} {x['current_ms']:10.3f} {x['delta_ms']:+10.3f} {pct_s}  {x['status']}")
        extra_regs = [x for x in (*diff.get("kernel_rows", ()), *diff.get("startup_rows", ())) if x.get("status") != "OK"]
        if extra_regs:
            out.append("  Kernel/Startup Deltas:")
            for x in extra_regs:
                pct_s = "   +inf%" if x["delta_pct"] is None else f"{x['delta_pct']:+8.2f}%"
                out.append(f"    {x['name']:<48} {x['baseline_ms']:8.3f} -> {x['current_ms']:8.3f} ({x['delta_ms']:+8.3f}, {pct_s}) {x['status']}")
    out.append("\nHYGIENE & FORBIDDEN: PASS" if not r["violations"] else "\nVIOLATIONS:\n" + "\n".join(f"  FAIL [{v['gate']}] {v['detail']}" for v in r["violations"]))
    if diff is not None:
        out.append("BASELINE REGRESSION: PASS" if diff["passed"] else f"BASELINE REGRESSION: FAIL ({len(diff['regressions'])} regressed)")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Seppia nsys SQLite budget & forbidden-kernel gate")
    ap.add_argument("--sqlite", required=True)
    ap.add_argument("--layers", type=int, default=None, help="Optional layer count override (auto-derived from NVTX/cudaGraphLaunch/--plan-json)")
    ap.add_argument("--gdn-layers", type=int, default=None, help="Optional GDN layer count override")
    ap.add_argument("--plan-json", default=None, help="Optional `seppia plan --json` path for layer geometry")
    ap.add_argument("--arch", default=None, help="Override detected gpu_arch (e.g. sm_120 vs sm_120a)")
    ap.add_argument("--warmup-gap-ms", type=float, default=200.0)
    ap.add_argument("--window-start-s", type=float, default=None)
    ap.add_argument("--window-end-s", type=float, default=None)
    ap.add_argument("--middle-pct", type=float, default=100.0)
    ap.add_argument("--include-initial-prefill", action="store_true")
    ap.add_argument("--idle-gap-us", type=float, default=50.0)
    ap.add_argument("--expect-pruned-head", action="store_true")
    ap.add_argument("--expect-mega-graph", action="store_true")
    ap.add_argument("--max-graphs-per-round", type=float, default=None)
    ap.add_argument("--max-live-graph-inst", type=int, default=0)
    ap.add_argument("--max-device-sync", type=int, default=0)
    ap.add_argument("--max-cuda-alloc", type=int, default=0)
    ap.add_argument("--max-pageable-h2d", type=int, default=0)
    ap.add_argument("--max-event-sync-ms", type=float, default=None)
    ap.add_argument("--max-eager-per-round", type=float, default=25.0)
    ap.add_argument("--max-decode-prefills", type=int, default=0)
    ap.add_argument("--min-gpu-busy-pct", type=float, default=None)
    ap.add_argument("--max-idle-gap-ms", type=float, default=None)
    ap.add_argument("--max-host-register-ms", type=float, default=None)
    ap.add_argument("--max-vmm-handles", type=int, default=None)
    ap.add_argument("--max-load-and-capture-ms", type=float, default=None)
    ap.add_argument("--strict-startup", action="store_true")
    ap.add_argument("--no-require-graph", action="store_true")
    ap.add_argument("--forbid-pattern", action="append", default=[])
    ap.add_argument(
        "--forbid-nvtx-sync",
        nargs="?",
        const=DEFAULT_FORBID_NVTX_SYNC_REGEX,
        action="append",
        default=[],
        metavar="REGEX",
        help="Repeatable: fail closed if matching NVTX range is missing or overlaps runtime sync on same globalTid (default regex if omitted)",
    )
    ap.add_argument("--forbid-ple-sync", action="store_true", help="Alias for --forbid-nvtx-sync '^stage_ple_tree_async$'")
    ap.add_argument("--max-vmm-sync-per-remap", type=float, default=None, help="Fail closed if VMM sync calls per remap exceed threshold (e.g. 2)")
    ap.add_argument("--forbid-live-graph-inst-on-admit", action="store_true", help="Fail closed if any live cudaGraphInstantiate* occurs on admit or decode")
    ap.add_argument("--allow-pattern", action="append", default=[])
    ap.add_argument("--rules-json", default=None)
    ap.add_argument("--save-baseline", default=None)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--max-regress-pct", type=float, default=1.0)
    ap.add_argument("--min-regress-ms", type=float, default=0.02)
    ap.add_argument("--json", default=None)
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args(argv)
    forbid_nvtx_sync = list(a.forbid_nvtx_sync)
    if a.forbid_ple_sync:
        forbid_nvtx_sync.append(PLE_SYNC_REGEX)
    try:
        rep = analyze_sqlite(Path(a.sqlite), layers=a.layers, gdn_layers=a.gdn_layers, plan_json=Path(a.plan_json) if a.plan_json else None, arch=a.arch, warmup_gap_ms=a.warmup_gap_ms, window_start_s=a.window_start_s, window_end_s=a.window_end_s, middle_pct=a.middle_pct, include_initial_prefill=a.include_initial_prefill, idle_gap_us=a.idle_gap_us, expect_pruned_head=a.expect_pruned_head, expect_mega_graph=a.expect_mega_graph, max_graphs_per_round=a.max_graphs_per_round, max_live_graph_inst=a.max_live_graph_inst, max_device_sync=a.max_device_sync, max_cuda_alloc=a.max_cuda_alloc, max_pageable_h2d=a.max_pageable_h2d, max_event_sync_ms=a.max_event_sync_ms, max_eager_per_round=a.max_eager_per_round, max_decode_prefills=a.max_decode_prefills, min_gpu_busy_pct=a.min_gpu_busy_pct, max_idle_gap_ms=a.max_idle_gap_ms, max_host_register_ms=a.max_host_register_ms, max_vmm_handles=a.max_vmm_handles, max_load_and_capture_ms=a.max_load_and_capture_ms, strict_startup=a.strict_startup, require_graph=not a.no_require_graph, extra_forbid=a.forbid_pattern, allow_patterns=a.allow_pattern, rules_json=Path(a.rules_json) if a.rules_json else None, forbid_nvtx_sync=forbid_nvtx_sync, max_vmm_sync_per_remap=a.max_vmm_sync_per_remap, forbid_live_graph_inst_on_admit=a.forbid_live_graph_inst_on_admit)
    except (FileNotFoundError, ValueError, sqlite3.Error, json.JSONDecodeError, re.error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    diff = None
    if a.baseline:
        try:
            diff = compare_baseline(rep, json.loads(Path(a.baseline).read_text(encoding="utf-8")), max_regress_pct=a.max_regress_pct, min_regress_ms=a.min_regress_ms)
            rep["baseline_diff"] = diff
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"error reading baseline {a.baseline}: {exc}", file=sys.stderr)
            return 2
    for out_p in (a.save_baseline, a.json):
        if out_p:
            p = Path(out_p)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(format_report(rep, diff))
    nvtx_sync_failed = any(not c["passed"] for c in rep.get("nvtx_sync_checks", ()))
    vmm_sync_failed = isinstance(rep.get("vmm_sync_check"), dict) and not rep["vmm_sync_check"]["passed"]
    admit_inst_failed = isinstance(rep.get("admit_graph_inst_check"), dict) and not rep["admit_graph_inst_check"]["passed"]
    return 1 if ((a.strict and not rep["passed"]) or nvtx_sync_failed or vmm_sync_failed or admit_inst_failed or (diff is not None and not diff["passed"])) else 0


if __name__ == "__main__":
    raise SystemExit(main())
