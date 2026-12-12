#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _plot_style import (
    C_GRAY as C_SGLANG,
    C_LIGHT_BLUE as C_3090,
    C_PRIMARY as C_4090,
    apply_paper_style,
    save_figure,
    style_axes,
)

C_6000 = "#0f2c59"

DEFAULT_DATA = {
    "inkling_2_mini": {
        "p6000_label": "seppia — 1× RTX PRO 6000 Blackwell (96 GiB, kv=seal2, dense=int8)",
        "r4090_label": "seppia — 1× RTX 4090 (24 GiB, $1.6k, kv=seal2, dense=int8)",
        "sglang_label": "SGLang — 1× H200 (141 GB, $30k, incoai/Inkling-2-Mini-DFlash2 card)",
        "groups": [
            {
                "name": "Plain (AR)",
                "items": [
                    {"task": "MT-Bench", "p6000": 287.6, "r4090": 208.9, "sglang": 190.7},
                    {"task": "Code / HE", "p6000": 288.5, "r4090": 207.8, "sglang": 190.2},
                    {"task": "Math / M500", "p6000": 291.4, "r4090": 209.1, "sglang": 190.5},
                ],
            },
            {
                "name": "DSpark",
                "items": [
                    {"task": "MT-Bench", "p6000": 354.3, "r4090": 260.9, "sglang": 297.6},
                    {"task": "Code / HE", "p6000": 448.1, "r4090": 319.4, "sglang": 374.7},
                    {"task": "Math / M500", "p6000": 479.2, "r4090": 338.2, "sglang": 375.7},
                ],
            },
            {
                "name": "DFlash2",
                "items": [
                    {"task": "MT-Bench", "p6000": 410.2, "r4090": 300.3, "sglang": 387.3},
                    {"task": "Code / HE", "p6000": 496.6, "r4090": 368.8, "sglang": 475.9},
                    {"task": "Math / M500", "p6000": 597.9, "r4090": 436.5, "sglang": 525.8},
                ],
            },
        ],
    },
    "qwen4_35b_a3b": {
        "p6000_label": "seppia — 1× RTX PRO 6000 Blackwell (96 GiB)",
        "r4090_label": "seppia — 1× RTX 4090 (24 GiB)",
        "r3090_label": "seppia — 1× RTX 3090 (24 GiB, 300 W)",
        "categories": [
            {"label": "Plain\nCode", "p6000": 320.1, "r4090": 256.7, "r3090": 210.4},
            {"label": "Native MTP\nCode", "p6000": 951.6, "r4090": 858.9, "r3090": 574.4},
            {"label": "DFlash2\nAll Tasks", "p6000": 698.0, "r4090": 588.2, "r3090": 419.2},
            {"label": "DFlash2\nCode", "p6000": 1099.0, "r4090": 929.1, "r3090": 657.1},
            {"label": "224K Ctx\nDecode", "p6000": 630.8, "r4090": 547.1, "r3090": 361.3},
        ],
    },
}


def merge_dict(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_dict(out[k], v)
        else:
            out[k] = v
    return out


def render_chart(data: dict, out_path: Path, dpi: int) -> None:
    apply_paper_style()

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(17.2, 6.2),
        gridspec_kw={"width_ratios": [1.55, 1.05], "wspace": 0.18},
    )

    p1 = data["inkling_2_mini"]
    x_pos, tick_labels, vals_6000, vals_4090, vals_sgl, group_centers = [], [], [], [], [], []
    cur_x, bar_step, group_gap = 0.0, 1.32, 0.72

    for g_idx, grp in enumerate(p1["groups"]):
        start_x = cur_x
        for item in grp["items"]:
            x_pos.append(cur_x)
            tick_labels.append(item["task"])
            vals_6000.append(float(item["p6000"]))
            vals_4090.append(float(item["r4090"]))
            vals_sgl.append(float(item["sglang"]))
            cur_x += bar_step
        end_x = cur_x - bar_step
        group_centers.append((grp["name"], 0.5 * (start_x + end_x)))
        if g_idx < len(p1["groups"]) - 1:
            ax1.axvline(end_x + 0.5 * (bar_step + group_gap), color="#dddddd", linewidth=0.9, zorder=0)
        cur_x += group_gap

    x_arr = np.array(x_pos)
    w1 = 0.34
    bars_6000 = ax1.bar(
        x_arr - w1, vals_6000, width=w1 * 0.94, color=C_6000,
        edgecolor="#091b38", linewidth=0.5, zorder=3, label=p1["p6000_label"],
    )
    bars_4090 = ax1.bar(
        x_arr, vals_4090, width=w1 * 0.94, color=C_4090,
        edgecolor="#155a8a", linewidth=0.5, zorder=3, label=p1["r4090_label"],
    )
    bars_sgl = ax1.bar(
        x_arr + w1, vals_sgl, width=w1 * 0.94, color=C_SGLANG,
        edgecolor="#666666", linewidth=0.5, zorder=3, label=p1["sglang_label"],
    )

    p1_max = max(max(vals_6000), max(vals_4090), max(vals_sgl))
    p1_ylim = float(np.ceil((p1_max * 1.18) / 50.0) * 50.0)

    for bars, col in ((bars_6000, "#0f2c59"), (bars_4090, "#111111"), (bars_sgl, "#555555")):
        for rect in bars:
            h = rect.get_height()
            ax1.text(
                rect.get_x() + rect.get_width() / 2,
                h + p1_ylim * 0.012,
                f"{h:.0f}",
                ha="center", va="bottom", fontsize=7.0, color=col, fontweight="bold" if col == "#0f2c59" else "normal",
            )

    ax1.set_xticks(x_arr)
    ax1.set_xticklabels(tick_labels, fontsize=8.4, rotation=16, ha="right")
    ax1.set_xlim(x_arr[0] - 0.75, x_arr[-1] + 0.75)
    ax1.set_ylim(0, p1_ylim)
    ax1.set_ylabel("Decode throughput (tok/s)", fontsize=9.5)
    style_axes(ax1, grid_color="#cccccc", grid_linewidth=0.6, grid_alpha=0.55, grid_zorder=1)

    for g_name, gx in group_centers:
        ax1.text(gx, p1_ylim * 0.96, g_name, ha="center", va="top",
                 fontsize=9.5, fontweight="bold", color="#222222")

    ax1.set_title(
        "Inkling-2-Mini — RTX PRO 6000 & RTX 4090 vs H200 SGLang",
        fontsize=10.8, fontweight="bold", pad=10, loc="left",
    )
    ax1.legend(
        loc="upper left", bbox_to_anchor=(0.0, -0.17), frameon=True,
        facecolor="#ffffff", edgecolor="#d0d0d0", fontsize=8.0, ncol=1,
    )

    p2 = data["qwen4_35b_a3b"]
    cats = p2["categories"]
    x2 = np.arange(len(cats)) * 1.32
    w2 = 0.34
    p2_vals = [float(c[k]) for c in cats for k in ("p6000", "r4090", "r3090")]
    p2_ylim = float(np.ceil((max(p2_vals) * 1.18) / 100.0) * 100.0)

    b6 = ax2.bar(x2 - w2, [c["p6000"] for c in cats], width=w2 * 0.94, color=C_6000, edgecolor="#091b38", linewidth=0.5, zorder=3)
    b4 = ax2.bar(x2, [c["r4090"] for c in cats], width=w2 * 0.94, color=C_4090, edgecolor="#155a8a", linewidth=0.5, zorder=3)
    b3 = ax2.bar(x2 + w2, [c["r3090"] for c in cats], width=w2 * 0.94, color=C_3090, edgecolor="#6f8fb0", linewidth=0.5, zorder=3)

    for bars, col in ((b6, "#0f2c59"), (b4, "#111111"), (b3, "#333333")):
        for rect in bars:
            h = rect.get_height()
            ax2.text(
                rect.get_x() + rect.get_width() / 2,
                h + p2_ylim * 0.012,
                f"{h:.0f}",
                ha="center", va="bottom", fontsize=7.3, color=col, fontweight="bold" if col == "#0f2c59" else "normal",
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([c["label"] for c in cats], fontsize=8.5)
    ax2.set_xlim(x2[0] - 0.72, x2[-1] + 0.72)
    ax2.set_ylim(0, p2_ylim)
    ax2.set_ylabel("Decode throughput (tok/s)", fontsize=9.5)
    style_axes(ax2, grid_color="#cccccc", grid_linewidth=0.6, grid_alpha=0.55, grid_zorder=1)

    ax2.set_title(
        "Qwen4-35B-A3B — RTX PRO 6000, RTX 4090 & RTX 3090",
        fontsize=10.8, fontweight="bold", pad=10, loc="left",
    )
    ax2.legend(
        handles=[
            Patch(facecolor=C_6000, edgecolor="#091b38", linewidth=0.5, label=p2["p6000_label"]),
            Patch(facecolor=C_4090, edgecolor="#155a8a", linewidth=0.5, label=p2["r4090_label"]),
            Patch(facecolor=C_3090, edgecolor="#6f8fb0", linewidth=0.5, label=p2["r3090_label"]),
        ],
        loc="upper left", bbox_to_anchor=(0.0, -0.17),
        frameon=True, facecolor="#ffffff", edgecolor="#d0d0d0", fontsize=8.0, ncol=1,
    )

    plt.subplots_adjust(left=0.048, right=0.985, top=0.89, bottom=0.255, wspace=0.18)
    save_figure(fig, out_path, dpi)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot seppia 3-GPU vs SGLang comparison chart.")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON override matching DEFAULT_DATA.")
    parser.add_argument("--out", type=Path, default=Path("docs/assets/fig_seppia_vs_sglang.png"))
    parser.add_argument("--dpi", type=int, default=220)
    args = parser.parse_args()

    data = DEFAULT_DATA
    if args.json is not None:
        data = merge_dict(DEFAULT_DATA, json.loads(args.json.read_text()))
    render_chart(data, args.out, args.dpi)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
