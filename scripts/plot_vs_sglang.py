#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

DEFAULT_DATA = {
    "inkling_2_mini": {
        "seppia_label": "seppia — 1× RTX 4090 (24 GiB, $1.6k, 1.0 TB/s, kv=seal2, dense=int8)",
        "sglang_label": "SGLang — 1× H200 (141 GB, $30k, 4.8 TB/s, incoai/Inkling-2-Mini-DFlash2 card)",
        "groups": [
            {
                "name": "Plain (AR)",
                "items": [
                    {"task": "MT-Bench", "seppia": 210.7, "sglang": 190.7},
                    {"task": "Code / HE", "seppia": 206.3, "sglang": 190.2},
                    {"task": "Math / M500", "seppia": 211.0, "sglang": 190.5},
                ],
            },
            {
                "name": "DSpark",
                "items": [
                    {"task": "MT-Bench", "seppia": 252.2, "sglang": 297.6},
                    {"task": "Code / HE", "seppia": 310.6, "sglang": 374.7},
                    {"task": "Math / M500", "seppia": 352.9, "sglang": 375.7},
                ],
            },
            {
                "name": "DFlash2",
                "items": [
                    {"task": "MT-Bench", "seppia": 247.5, "sglang": 387.3},
                    {"task": "Code / HE", "seppia": 328.5, "sglang": 475.9},
                    {"task": "Math / M500", "seppia": 430.5, "sglang": 525.8},
                ],
            },
        ],
    },
    "qwen4_35b_a3b": {
        "rtx4090_label": "seppia — 1× RTX 4090 (24 GiB)",
        "rtx3090_label": "seppia — 1× RTX 3090 (24 GiB, 300 W)",
        "categories": [
            {"label": "Plain\nCode", "rtx4090": 232.0, "rtx3090": 159.8},
            {"label": "Native MTP\n(Zero DL)", "rtx4090": 394.6, "rtx3090": 229.0},
            {"label": "DFlash2\nCode", "rtx4090": 807.9, "rtx3090": 598.3},
            {"label": "Hybrid\nDFlash2", "rtx4090": 854.3, "rtx3090": 580.5},
            {"label": "512K Ctx\nDecode", "rtx4090": 476.7, "rtx3090": 326.2},
        ],
        "sglang_note": (
            "SGLang (RadixArk/Qwen4-35B-A3B-Dflash2):\n"
            "• Card reports GB300 (cc=64) accept len 4.93–5.80 only\n"
            "• Needs ≥32 GB VRAM at 40K ctx (RTX 5090 / PRO 6000 / GB300)\n"
            "• seppia fits 1M ctx + DFlash2 + Vision on ONE 24 GiB GPU"
        ),
    },
}

C_4090 = "#1f77b4"
C_3090 = "#aec7e8"
C_SGLANG = "#8c8c8c"


def merge_dict(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_dict(out[k], v)
        else:
            out[k] = v
    return out


def render_chart(data: dict, out_path: Path, dpi: int) -> None:
    mpl.rcParams.update(mpl.rcParamsDefault)
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "savefig.facecolor": "#ffffff",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "text.color": "#111111",
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(16.2, 6.0),
        gridspec_kw={"width_ratios": [1.65, 1.0], "wspace": 0.21},
    )

    p1 = data["inkling_2_mini"]
    x_pos, tick_labels, vals_sep, vals_sgl, group_centers = [], [], [], [], []
    cur_x, bar_step, group_gap = 0.0, 1.15, 0.75

    for g_idx, grp in enumerate(p1["groups"]):
        start_x = cur_x
        for item in grp["items"]:
            x_pos.append(cur_x)
            tick_labels.append(item["task"])
            vals_sep.append(float(item["seppia"]))
            vals_sgl.append(float(item["sglang"]))
            cur_x += bar_step
        end_x = cur_x - bar_step
        group_centers.append((grp["name"], 0.5 * (start_x + end_x)))
        if g_idx < len(p1["groups"]) - 1:
            ax1.axvline(end_x + 0.5 * (bar_step + group_gap), color="#dddddd", linewidth=0.9, zorder=0)
        cur_x += group_gap

    x_arr = np.array(x_pos)
    w1, pair_gap = 0.39, 0.04
    bars_sep = ax1.bar(
        x_arr - (w1 / 2 + pair_gap / 2), vals_sep, width=w1, color=C_4090,
        edgecolor="#155a8a", linewidth=0.5, zorder=3, label=p1["seppia_label"],
    )
    bars_sgl = ax1.bar(
        x_arr + (w1 / 2 + pair_gap / 2), vals_sgl, width=w1, color=C_SGLANG,
        edgecolor="#666666", linewidth=0.5, zorder=3, label=p1["sglang_label"],
    )

    p1_max = max(max(vals_sep), max(vals_sgl))
    p1_ylim = max(615.0, float(np.ceil((p1_max * 1.17) / 50.0) * 50.0))

    for rect in bars_sep:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2 - 0.02, h + p1_ylim * 0.011, f"{h:.1f}",
                 ha="center", va="bottom", fontsize=7.2, color="#111111")
    for rect in bars_sgl:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2 + 0.02, h + p1_ylim * 0.011, f"{h:.1f}",
                 ha="center", va="bottom", fontsize=7.2, color="#444444")

    ax1.set_xticks(x_arr)
    ax1.set_xticklabels(tick_labels, fontsize=8.4, rotation=18, ha="right")
    ax1.set_xlim(x_arr[0] - 0.7, x_arr[-1] + 0.7)
    ax1.set_ylim(0, p1_ylim)
    ax1.set_ylabel("Decode throughput (tok/s, cc=1)", fontsize=9.5)
    ax1.yaxis.grid(True, linestyle="-", linewidth=0.6, color="#cccccc", alpha=0.55, zorder=1)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for g_name, gx in group_centers:
        ax1.text(gx, p1_ylim * 0.951, g_name, ha="center", va="top",
                 fontsize=9.5, fontweight="bold", color="#222222")

    plain_avg = np.mean([float(it["seppia"]) for it in p1["groups"][0]["items"]])
    ax1.text(group_centers[0][1], p1_ylim * 0.894, f"seppia Plain avg: {plain_avg:.1f} tok/s",
             ha="center", va="top", fontsize=7.8, color=C_4090)

    ax1.set_title(
        "Inkling-2-Mini (cc=1 Decode tok/s)\nseppia (1× RTX 4090, 24 GB) vs SGLang (1× H200, 141 GB)",
        fontsize=10.5, fontweight="bold", pad=10, loc="left",
    )
    ax1.legend(
        loc="upper left", bbox_to_anchor=(0.0, -0.17), frameon=True,
        facecolor="#ffffff", edgecolor="#d0d0d0", fontsize=8.0, ncol=1,
    )

    p2 = data["qwen4_35b_a3b"]
    cats = p2["categories"]
    x2 = np.arange(len(cats)) * 1.15
    w2, pair_gap2 = 0.38, 0.06
    p2_vals = [float(c["rtx4090"]) for c in cats if c.get("rtx4090") is not None] + [
        float(c["rtx3090"]) for c in cats if c.get("rtx3090") is not None
    ]
    p2_ylim = max(480.0, float(np.ceil((max(p2_vals) * 1.40) / 40.0) * 40.0))

    for i, cat in enumerate(cats):
        x_left = x2[i] - (w2 / 2 + pair_gap2 / 2)
        x_right = x2[i] + (w2 / 2 + pair_gap2 / 2)

        if cat.get("rtx4090") is not None:
            v4 = float(cat["rtx4090"])
            r4 = ax2.bar(x_left, v4, width=w2, color=C_4090, edgecolor="#155a8a", linewidth=0.5, zorder=3)[0]
            ax2.text(r4.get_x() + r4.get_width() / 2, v4 + p2_ylim * 0.012, f"{v4:.1f}",
                     ha="center", va="bottom", fontsize=7.8, color="#111111")
            if cat.get("rtx4090_note"):
                ax2.text(r4.get_x() + r4.get_width() / 2, v4 * 0.52, cat["rtx4090_note"],
                         ha="center", va="center", fontsize=7.2, color="#ffffff", fontweight="bold")
        else:
            ax2.text(x_left, p2_ylim * 0.016, "n/m", ha="center", va="bottom", fontsize=7.5, color="#777777")

        if cat.get("rtx3090") is not None:
            v3 = float(cat["rtx3090"])
            r3 = ax2.bar(x_right, v3, width=w2, color=C_3090, edgecolor="#6f8fb0", linewidth=0.5, zorder=3)[0]
            ax2.text(r3.get_x() + r3.get_width() / 2, v3 + p2_ylim * 0.012, f"{v3:.1f}",
                     ha="center", va="bottom", fontsize=7.8, color="#333333")
            if cat.get("rtx3090_note"):
                ax2.text(r3.get_x() + r3.get_width() / 2, v3 * 0.52, cat["rtx3090_note"],
                         ha="center", va="center", fontsize=7.2, color="#1a2f45", fontweight="bold")
        else:
            ax2.text(x_right, p2_ylim * 0.016, "n/m", ha="center", va="bottom", fontsize=7.5, color="#777777")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([c["label"] for c in cats], fontsize=8.5)
    ax2.set_xlim(x2[0] - 0.65, x2[-1] + 0.65)
    ax2.set_ylim(0, p2_ylim)
    ax2.set_ylabel("Decode throughput (tok/s, cc=1)", fontsize=9.5)
    ax2.yaxis.grid(True, linestyle="-", linewidth=0.6, color="#cccccc", alpha=0.55, zorder=1)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax2.text(
        0.02, 0.97, p2["sglang_note"], transform=ax2.transAxes,
        ha="left", va="top", fontsize=7.4, color="#333333",
        bbox=dict(boxstyle="square,pad=0.45", facecolor="#f8f8f8", edgecolor="#cccccc", linewidth=0.8),
    )
    ax2.set_title(
        "Qwen4-35B-A3B (cc=1 Decode & 1M Native Context)\nseppia on Single 24 GB GPUs (RTX 4090 / RTX 3090)",
        fontsize=10.5, fontweight="bold", pad=10, loc="left",
    )
    ax2.legend(
        handles=[
            Patch(facecolor=C_4090, edgecolor="#155a8a", linewidth=0.5, label=p2["rtx4090_label"]),
            Patch(facecolor=C_3090, edgecolor="#6f8fb0", linewidth=0.5, label=p2["rtx3090_label"]),
        ],
        loc="upper left", bbox_to_anchor=(0.0, -0.17),
        frameon=True, facecolor="#ffffff", edgecolor="#d0d0d0", fontsize=8.0, ncol=1,
    )

    fig.text(
        0.01, 0.012,
        "Note: HE = HumanEval (SGLang) / Code (seppia); M500 = MATH-500 (SGLang) / Math (seppia); Zero unmeasured bars.",
        fontsize=7.6, color="#555555",
    )
    plt.subplots_adjust(left=0.052, right=0.985, top=0.86, bottom=0.255, wspace=0.21)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot seppia vs SGLang comparison chart.")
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
