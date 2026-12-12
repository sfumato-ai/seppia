#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _plot_style import annotate_bars, save_figure, style_axes


def short_val(run: dict, key: str) -> float:
    if key == "all":
        return float(run.get("short_all_decode_tok_s") or 0.0)
    if key == "agent":
        return float(run.get("agent_decode_tok_s") or 0.0)
    if key == "224K":
        v = run.get("long", {}).get("224K")
        return float(v.get("decode_at_depth_tok_s") or 0.0) if isinstance(v, dict) else 0.0
    s = run.get("short", {})
    if key == "code":
        entry = s.get("code (HumanEval)", s.get("code", {}))
    else:
        entry = s.get(key, {})
    return float(entry.get("decode_tok_s") or 0.0)


def prefill_val(run: dict, win: str) -> float:
    v = run.get("long", {}).get(win)
    return float(v.get("prefill_tok_s") or 0.0) if isinstance(v, dict) else 0.0


def plot_gpu_two_panel(
    gpu_title: str,
    runs: dict,
    decode_series: list[tuple[str, str]],
    prefill_series: list[tuple[str, str]],
    footer: str,
    out_path: Path,
    dpi: int,
    prefill_title: str = "B. Cold Prefill Speed vs. Context Length (8-bit KV Parity)",
) -> None:
    plt.style.use("default")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.18})

    dec_keys = [
        ("all", "All Short\n+Code"),
        ("mt_bench", "MT-Bench"),
        ("translation", "Translation"),
        ("code", "Code\n(HE)"),
        ("math_reasoning", "Math"),
        ("agent", "Agent"),
        ("224K", "224K\nDepth"),
    ]
    x1 = np.arange(len(dec_keys))
    n1 = len(decode_series)
    w1 = min(0.82 / max(n1, 1), 0.24)
    max_dec = 0.0
    dec_bars = []
    for i, (run_key, label) in enumerate(decode_series):
        vals = [short_val(runs[run_key], k) for k, _ in dec_keys]
        max_dec = max(max_dec, max(vals, default=0.0))
        offset = (i - (n1 - 1) * 0.5) * w1
        bars = ax1.bar(x1 + offset, vals, width=w1 * 0.94, label=label)
        dec_bars.append(bars)

    ax1.set_ylim(0, max_dec * 1.24 if max_dec > 0 else 100)
    for bars in dec_bars:
        annotate_bars(ax1, bars, fmt="{:.0f}", fontsize=7.6 if n1 <= 4 else 6.8, y_pad=0.015)

    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in dec_keys], fontsize=9)
    ax1.set_ylabel("Decode Throughput (tok/s, higher is better)", fontsize=10)
    ax1.set_title("A. Decode Speed Across Tasks & 224K Context Depth", fontsize=11, fontweight="bold")
    style_axes(ax1, grid_color=None, grid_alpha=0.35, hide_top_right=False)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True)

    wins = ["4K", "8K", "16K", "32K", "224K"]
    x2 = np.arange(len(wins))
    n2 = len(prefill_series)
    w2 = min(0.80 / max(n2, 1), 0.26)
    max_pre = 0.0
    pre_bars = []
    for i, (run_key, label) in enumerate(prefill_series):
        vals = [prefill_val(runs[run_key], w) for w in wins]
        max_pre = max(max_pre, max(vals, default=0.0))
        offset = (i - (n2 - 1) * 0.5) * w2
        bars = ax2.bar(x2 + offset, vals, width=w2 * 0.94, label=label)
        pre_bars.append(bars)

    ax2.set_ylim(0, max_pre * 1.32 if max_pre > 0 else 1000)
    for bars in pre_bars:
        annotate_bars(ax2, bars, fmt="{:,.0f}", fontsize=7.6 if n2 <= 3 else 7.0, y_pad=0.015)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(wins, fontsize=9.5)
    ax2.set_xlabel("Cold Prompt Length (0% Prefix Cache Reuse)", fontsize=9.5)
    ax2.set_ylabel("Cold Prefill Throughput (tok/s, higher is better)", fontsize=10)
    ax2.set_title(prefill_title, fontsize=11, fontweight="bold")
    style_axes(ax2, grid_color=None, grid_alpha=0.35, hide_top_right=False)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True)

    fig.suptitle(gpu_title, fontsize=13, fontweight="bold", y=0.97)
    fig.text(0.5, 0.015, footer, ha="center", va="bottom", fontsize=8.3)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.14)
    save_figure(fig, out_path, dpi)


def plot_drafter_tiers_3090(runs3090: dict, out_path: Path, dpi: int) -> None:
    plt.style.use("default")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6), gridspec_kw={"wspace": 0.18})

    tiers = ["No Drafter\n(Plain)", "Native MTP\n(Built-in)", "DFlash2\n(External Drafter)"]
    engines = [
        (
            "seppia (kv=int8, 262K)",
            ["seppia-int8-plain-3090", "seppia-int8-mtp-3090", "seppia-int8-dflash2-3090"],
        ),
        (
            "seppia (kv=seal2, 512K)",
            ["seppia-plain-3090", "seppia-mtp-3090", "seppia-dflash2-3090"],
        ),
        (
            "Strata 0.1.76 (int8, 262K)",
            [None, "strata-3090", None],
        ),
        (
            "llama.cpp b12977 (q8_0, 262K)",
            ["llamacpp-3090", None, None],
        ),
    ]

    x = np.arange(len(tiers))
    n = len(engines)
    w = 0.19

    for ax, metric_key, title in [
        (ax1, "all", "A. All Short + Code Mean Decode (tok/s)"),
        (ax2, "code", "B. Code (HumanEval) Decode (tok/s)"),
    ]:
        max_v = 0.0
        for i, (label, keys) in enumerate(engines):
            vals = [short_val(runs3090[k], metric_key) if k and k in runs3090 else 0.0 for k in keys]
            max_v = max(max_v, max(vals, default=0.0))
            offset = (i - (n - 1) * 0.5) * w
            bars = ax.bar(x + offset, vals, width=w * 0.92, label=label)
            for b, k, v in zip(bars, keys, vals):
                cx = b.get_x() + b.get_width() * 0.5
                if k is None:
                    ax.text(cx, 8, "N/A", ha="center", va="bottom", fontsize=7.5, color="#666666", rotation=90)
                else:
                    ax.text(cx, v + 8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

        ax.set_ylim(0, max_v * 1.18)
        ax.set_xticks(x)
        ax.set_xticklabels(tiers, fontsize=9.5)
        ax.set_ylabel("Decode Throughput (tok/s, higher is better)", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        style_axes(ax, grid_color=None, grid_alpha=0.35, hide_top_right=False)
        ax.legend(loc="upper left", fontsize=8.2, frameon=True)

    fig.suptitle(
        "Qwen4-35B-A3B (UD-IQ4_XS) on RTX 3090 (24 GiB) — Drafter-Tier Comparison (Plain | MTP | DFlash2)",
        fontsize=12.5,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.012,
        "Exact same GGUF, vision=off, temp=0.0, identical warmup via benchmark/bench.py (llm-serving-bench v3.3).\n"
        "Strata --mtp off retains suffix/n-gram speculation (199–268 tok/s > 160 tok/s 1-tok HBM floor) so Plain is marked N/A; "
        "vLLM 0.34.0 & SGLang 1.0.0: N/A on 24 GiB.",
        ha="center",
        va="bottom",
        fontsize=8.2,
    )
    fig.subplots_adjust(left=0.06, right=0.985, top=0.86, bottom=0.165)
    save_figure(fig, out_path, dpi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", type=Path, default=Path("benchmark/metrics.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("docs/assets"))
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    data = json.loads(args.metrics.read_text())
    r3090 = data["runs"]["rtx_3090"]
    r4090 = data["runs"]["rtx_4090"]

    dec_3090 = [
        ("seppia-int8-dflash2-3090", "seppia DFlash2 (kv=int8, 262K)"),
        ("seppia-dflash2-3090", "seppia DFlash2 (kv=seal2, 512K)"),
        ("strata-3090", "Strata 0.1.76 MTP (int8, 262K)"),
        ("seppia-int8-mtp-3090", "seppia MTP (kv=int8, 262K)"),
        ("seppia-int8-plain-3090", "seppia Plain (kv=int8, 262K)"),
        ("llamacpp-3090", "llama.cpp b12977 Plain (q8_0, 262K)"),
    ]
    pre_3090 = [
        ("seppia-int8-plain-3090", "seppia (kv=int8, 262K)"),
        ("seppia-dflash2-3090", "seppia (kv=seal2, 512K)"),
        ("strata-3090", "Strata 0.1.76 (int8, 262K)"),
        ("llamacpp-3090", "llama.cpp b12977 (q8_0, 262K)"),
    ]
    plot_gpu_two_panel(
        "Qwen4-35B-A3B (UD-IQ4_XS) — RTX 3090 (24 GiB) Apples-to-Apples Engine Comparison",
        r3090,
        [(k, l) for k, l in dec_3090 if k in r3090],
        [(k, l) for k, l in pre_3090 if k in r3090],
        "Harness: benchmark/bench.py (llm-serving-bench v3.3) · vision=off · temp=0.0 · identical warmup · "
        "seppia max ctx=1M (seal2), Strata 0.1.76 & llama.cpp b12977=262K (8-bit KV) · vLLM 0.34.0 & SGLang 1.0.0: N/A (OOM on 24 GiB)",
        args.out_dir / "fig_qwen4_3090_competitors.png",
        args.dpi,
    )

    plot_drafter_tiers_3090(r3090, args.out_dir / "fig_qwen4_3090_drafters.png", args.dpi)

    dec_4090 = [
        ("seppia-int8-dflash2-4090", "seppia DFlash2 (kv=int8, 262K)"),
        ("seppia-dflash2-4090", "seppia DFlash2 (kv=seal2, 512K)"),
        ("seppia-int8-mtp-4090", "seppia MTP (kv=int8, 262K)"),
        ("strata-4090", "Strata 0.1.75.1 MTP (int8, 262K)"),
        ("seppia-int8-plain-4090", "seppia Plain (kv=int8, 262K)"),
        ("llamacpp-4090", "llama.cpp b12977 Plain (q8_0, 262K)"),
    ]
    pre_4090 = [
        ("seppia-int8-dflash2-4090", "seppia (kv=int8, 262K)"),
        ("seppia-dflash2-4090", "seppia (kv=seal2, 512K)"),
        ("strata-4090", "Strata 0.1.75.1 (int8, 262K)"),
        ("llamacpp-4090", "llama.cpp b12977 (q8_0, 262K)"),
    ]
    has_comp_4090 = "strata-4090" in r4090 or "llamacpp-4090" in r4090
    footer_4090 = (
        "Harness: benchmark/bench.py (llm-serving-bench v3.3) · vision=off · temp=0.0 · identical warmup · "
        "seppia max ctx=1M (seal2) · Strata 0.1.75.1 & seppia matched at 262K int8 KV · vLLM 0.34.0 & SGLang 1.0.0: N/A (OOM on 24 GiB)"
    )
    plot_gpu_two_panel(
        "Qwen4-35B-A3B (UD-IQ4_XS) — RTX 4090 (24 GiB) Decode & Cold Prefill Benchmark",
        r4090,
        [(k, l) for k, l in dec_4090 if k in r4090],
        [(k, l) for k, l in pre_4090 if k in r4090],
        footer_4090,
        args.out_dir / "fig_qwen4_4090_competitors.png",
        args.dpi,
    )

    r6000 = data["runs"].get("rtx_pro_6000")
    if r6000:
        dec_6000 = [
            ("seppia-dflash2-6000pro", "seppia DFlash2 (kv=seal2, 589K)"),
            ("seppia-mtp-6000pro", "seppia MTP (kv=seal2, 589K)"),
            ("seppia-plain-6000pro", "seppia Plain (kv=seal2, 512K)"),
        ]
        pre_6000 = [
            ("seppia-dflash2-6000pro", "seppia DFlash2 (kv=seal2, 589K)"),
            ("seppia-mtp-6000pro", "seppia MTP (kv=seal2, 589K)"),
            ("seppia-plain-6000pro", "seppia Plain (kv=seal2, 512K)"),
        ]
        plot_gpu_two_panel(
            "Qwen4-35B-A3B (UD-IQ4_XS) — RTX PRO 6000 Blackwell (96 GiB) Decode & Cold Prefill",
            r6000,
            [(k, l) for k, l in dec_6000 if k in r6000],
            [(k, l) for k, l in pre_6000 if k in r6000],
            "Harness: benchmark/bench.py (llm-serving-bench v3.3) · vision=off · temp=0.0 · identical warmup · sm_120a CUDA 12.8",
            args.out_dir / "fig_qwen4_6000pro.png",
            args.dpi,
            prefill_title="B. Cold Prefill Speed vs. Context Length (SealKV 2-bit)",
        )


if __name__ == "__main__":
    main()
