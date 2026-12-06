from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

C_PRIMARY = "#1f77b4"
C_SECONDARY = "#5fa2ce"
C_LIGHT_BLUE = "#aec7e8"
C_GRAY = "#8c8c8c"
C_ACCENT = "#0b4f8a"


def apply_paper_style() -> None:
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


def style_axes(
    ax,
    *,
    grid_color: str | None = "#e5e5e5",
    grid_linewidth: float = 0.7,
    grid_alpha: float | None = None,
    grid_zorder: float = 0,
    hide_top_right: bool = True,
) -> None:
    grid_kwargs = {"axis": "y", "zorder": grid_zorder}
    if grid_color is not None:
        grid_kwargs["color"] = grid_color
        grid_kwargs["linewidth"] = grid_linewidth
    if grid_alpha is not None:
        grid_kwargs["alpha"] = grid_alpha
    ax.grid(**grid_kwargs)
    ax.set_axisbelow(True)
    if hide_top_right:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)


def annotate_bars(ax, bars, fmt: str = "{:.0f}", fontsize: float = 7.5, y_pad: float = 0.012) -> None:
    ymax = ax.get_ylim()[1]
    for b in bars:
        h = b.get_height()
        if h <= 0:
            continue
        ax.text(
            b.get_x() + b.get_width() * 0.5,
            h + ymax * y_pad,
            fmt.format(h),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            rotation=90 if len(bars) >= 5 else 0,
        )


def save_figure(fig, out_path: Path, dpi: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
