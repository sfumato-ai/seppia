#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _plot_style import (
    C_ACCENT,
    C_GRAY as C_STATIC,
    C_PRIMARY as C_LRU,
    C_SECONDARY as C_PLAIN,
    apply_paper_style,
    save_figure,
    style_axes,
)


def render_chart(out_path: Path, dpi: int) -> None:
    apply_paper_style()

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(15.6, 5.8),
        gridspec_kw={"width_ratios": [1.15, 1.15], "wspace": 0.22},
    )

    vram = np.array([12, 16, 24])
    lru_dflash = np.array([280.9, 470.9, 593.2])
    static_dflash = np.array([59.0, 89.1, 593.2])
    lru_plain = np.array([125.3, 149.0, 159.8])
    static_plain = np.array([24.4, 39.9, 159.8])

    ax1.fill_between(vram, static_dflash, lru_dflash, color=C_LRU, alpha=0.08, zorder=1)

    ax1.plot(
        vram, lru_dflash,
        color=C_LRU, linewidth=2.8, marker="o", markersize=8.5,
        markeredgecolor="#ffffff", markeredgewidth=1.2,
        label="seppia GPU LRU Cache + DFlash2", zorder=5,
    )
    ax1.plot(
        vram, static_dflash,
        color=C_STATIC, linewidth=2.0, linestyle="--", marker="s", markersize=7.0,
        markeredgecolor="#ffffff", markeredgewidth=1.0,
        label="Static Layer Offload + DFlash2 (baseline)", zorder=4,
    )
    ax1.plot(
        vram, lru_plain,
        color=C_PLAIN, linewidth=2.2, marker="^", markersize=7.5,
        markeredgecolor="#ffffff", markeredgewidth=1.0,
        label="seppia GPU LRU Cache — Plain (no drafter)", zorder=4,
    )
    ax1.plot(
        vram, static_plain,
        color="#bbbbbb", linewidth=1.5, linestyle=":", marker="v", markersize=6.0,
        label="Static Layer Offload — Plain (baseline)", zorder=3,
    )

    hit_notes = {
        12: ("280.9\n(83.4% hit)", (-8, 14), "center"),
        16: ("470.9\n(95.3% hit)", (0, 13), "center"),
        24: ("593.2\n(100% VRAM)", (-8, 12), "right"),
    }
    for x, y in zip(vram, lru_dflash):
        txt, off, ha = hit_notes[int(x)]
        ax1.annotate(
            txt, xy=(x, y), xytext=off, textcoords="offset points",
            ha=ha, va="bottom", fontsize=8.8, fontweight="bold", color=C_ACCENT,
        )

    for x, y in zip(vram[:2], static_dflash[:2]):
        ax1.annotate(
            f"{y:.1f}", xy=(x, y), xytext=(8, -3), textcoords="offset points",
            ha="left", va="center", fontsize=8.2, color="#555555",
        )

    for x, y, off in [(12, 125.3, (-12, 9)), (16, 149.0, (-14, 9)), (24, 159.8, (0, 9))]:
        ax1.annotate(
            f"{y:.1f}", xy=(x, y), xytext=off, textcoords="offset points",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#2d6d9b",
        )

    for x, y_lo, y_hi, mult in [(12, 59.0, 280.9, "4.76×"), (16, 89.1, 470.9, "5.29×")]:
        ax1.annotate(
            "", xy=(x + 0.38, y_hi - 14), xytext=(x + 0.38, y_lo + 14),
            arrowprops=dict(arrowstyle="<->", color=C_ACCENT, lw=1.2, ls="-"),
        )
        ax1.text(
            x + 0.62, 0.5 * (y_lo + y_hi) + 12, mult,
            ha="left", va="center", fontsize=9.2, fontweight="bold", color=C_ACCENT,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#eef5fb", edgecolor=C_LRU, lw=0.7),
        )

    ax1.set_xticks([12, 16, 24])
    ax1.set_xticklabels([
        "12 GiB\n(e.g. RTX 4070 / 3060)",
        "16 GiB\n(e.g. RTX 4080 / 5080)",
        "24 GiB\n(Full RTX 3090)",
    ], fontsize=8.8)
    ax1.set_xlim(10.4, 25.3)
    ax1.set_ylim(0, 710)
    ax1.set_ylabel("Decode Throughput (tok/s, higher is better)", fontsize=9.8, fontweight="bold")
    ax1.set_title(
        "A. Decode Speed vs. GPU VRAM Budget (128K Context)",
        fontsize=10.8, fontweight="bold", pad=11, loc="left",
    )
    style_axes(ax1)
    ax1.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#dddddd", fontsize=8.2)

    labels = [
        "12 GiB\nPlain",
        "12 GiB\nNative MTP",
        "12 GiB\nDFlash2",
        "12 GiB\n32K Depth",
        "16 GiB\nPlain",
        "16 GiB\nDFlash2",
    ]
    before = np.array([24.4, 50.3, 59.0, 40.9, 39.9, 89.1])
    after = np.array([125.3, 162.1, 280.9, 224.2, 149.0, 470.9])

    x2 = np.arange(len(labels))
    w = 0.36
    b_old = ax2.bar(
        x2 - w / 2 - 0.02, before, width=w,
        color=C_STATIC, edgecolor="#ffffff", linewidth=0.6,
        label="Static Layer Offload (before)", zorder=3,
    )
    b_new = ax2.bar(
        x2 + w / 2 + 0.02, after, width=w,
        color=C_LRU, edgecolor="#ffffff", linewidth=0.6,
        label="GPU LRU Slot Cache (after)", zorder=3,
    )

    ax2.axvline(3.5, color="#dddddd", linewidth=1.0, zorder=0)
    ax2.text(1.75, 420, "12 GiB Budget\n(120–129 / 256 slots)", ha="center", va="center",
             fontsize=8.6, fontweight="bold", color="#444444")
    ax2.text(4.5, 565, "16 GiB Budget\n(183–192 / 256 slots)", ha="center", va="center",
             fontsize=8.6, fontweight="bold", color="#444444")

    for r_old, r_new, v_old, v_new in zip(b_old, b_new, before, after):
        ax2.text(
            r_old.get_x() + r_old.get_width() / 2, v_old + 6, f"{v_old:.1f}",
            ha="center", va="bottom", fontsize=7.8, color="#555555",
        )
        speedup = v_new / v_old
        ax2.text(
            r_new.get_x() + r_new.get_width() / 2, v_new + 6,
            f"{v_new:.1f}\n({speedup:.1f}×)",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_ACCENT,
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, 615)
    ax2.set_ylabel("Decode Throughput (tok/s, higher is better)", fontsize=9.8, fontweight="bold")
    ax2.set_title(
        "B. Speedup Across Decode Modes & 32K Prompt Depth (128K Context)",
        fontsize=10.8, fontweight="bold", pad=11, loc="left",
    )
    style_axes(ax2)
    ax2.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#dddddd", fontsize=8.2)

    fig.suptitle(
        "seppia — On-Device GPU Per-Expert LRU Cache Scaling (Qwen4-35B-A3B UD-IQ4_XS, RTX 3090)",
        fontsize=12.6, fontweight="bold", y=0.98,
    )
    fig.text(
        0.5, 0.014,
        "Measured via hardware VRAM caps (tools/vram_balloon.cu) on RTX 3090 300 W · ctx=131,072 · kv=seal2 · "
        "CUDA graphs 100% ON · 5.4 s load · bit-exact logits (18/18 top-1, KL = 0.000e+00)",
        ha="center", va="bottom", fontsize=8.3, color="#555555",
    )

    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.145)
    save_figure(fig, out_path, dpi)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("docs/assets/fig_vram_lru_scaling.png"))
    parser.add_argument("--dpi", type=int, default=220)
    args = parser.parse_args()
    render_chart(args.out, args.dpi)


if __name__ == "__main__":
    main()
