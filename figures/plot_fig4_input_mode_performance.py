#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle


# ============================================================
# Fig. 4 revised
# Inversion performance for 5–10 layer models
# Raw / Level-1 / Hybrid input comparison
# ============================================================

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "summary" / "input_mode"
OUT_DIR = REPO_ROOT / "figures" / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)
INPUT_CSV_CANDIDATES = [
    DATA_DIR / "D2_5_10_summary.csv",
]

OUT_PDF = OUT_DIR / "Figure_4_input_mode_performance.pdf"
OUT_PNG = OUT_DIR / "Figure_4_input_mode_performance.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 1.0,
})


MODE_ORDER = ["raw", "ratio", "hybrid"]

MODE_LABELS = {
    "raw": "Raw",
    "ratio": "Level-1",
    "hybrid": "Hybrid",
}

LINE_STYLES = {
    "raw": {"marker": "o", "linestyle": "-",  "linewidth": 1.8, "markersize": 5.5},
    "ratio": {"marker": "s", "linestyle": "--", "linewidth": 1.8, "markersize": 5.5},
    "hybrid": {"marker": "^", "linestyle": "-.", "linewidth": 1.8, "markersize": 5.8},
}


# ============================================================
# Helpers
# ============================================================
def find_input_csv():
    for p in INPUT_CSV_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Cannot find D2_5_10_summary.csv in data/summary/input_mode/."
    )


def to_success_numeric(x):
    if isinstance(x, (bool, np.bool_)):
        return int(x)

    s = str(x).strip().lower()

    if s in ["1", "true", "yes", "y", "pass", "passed", "success", "ok"]:
        return 1

    if s in ["0", "false", "no", "n", "fail", "failed"]:
        return 0

    try:
        return int(float(s) > 0)
    except Exception:
        return 0


def panel_label(ax, label, x=-0.12, y=1.08):
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=13,
        fontweight="bold",
    )


def style_axis(ax):
    ax.grid(True, alpha=0.25, linewidth=0.8)
    ax.tick_params(direction="out", length=3, width=0.8)


def load_and_prepare(csv_path: Path):
    df = pd.read_csv(csv_path)

    required = [
        "layer_count",
        "data_mode",
        "success",
        "rhoh_mape_pct",
        "a_mape_pct",
        "zb_mae_m",
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {missing}")

    df = df.copy()
    df["data_mode"] = df["data_mode"].astype(str).str.strip().str.lower()
    df = df[df["data_mode"].isin(MODE_ORDER)].copy()

    df["mode_label"] = df["data_mode"].map(MODE_LABELS)
    df["mode_rank"] = df["data_mode"].map({m: i for i, m in enumerate(MODE_ORDER)})
    df["success_numeric"] = df["success"].apply(to_success_numeric)

    df["layer_count"] = df["layer_count"].astype(int)

    df = df.sort_values(["layer_count", "mode_rank"]).reset_index(drop=True)

    return df


# ============================================================
# Panel (a): white success table
# ============================================================
def plot_success_table(ax, df):
    layers = sorted(df["layer_count"].unique())
    modes = MODE_ORDER

    ax.set_xlim(0, len(layers))
    ax.set_ylim(0, len(modes))
    ax.invert_yaxis()

    # Draw table cells
    for iy, mode in enumerate(modes):
        for ix, layer in enumerate(layers):
            sub = df[(df["data_mode"] == mode) & (df["layer_count"] == layer)]
            success = int(sub["success_numeric"].iloc[0]) if len(sub) else 0

            facecolor = "white" if success else "0.92"
            edgecolor = "0.70"

            rect = Rectangle(
                (ix, iy),
                1,
                1,
                facecolor=facecolor,
                edgecolor=edgecolor,
                linewidth=0.9
            )
            ax.add_patch(rect)

            if success:
                txt = "✓"
                color = "black"
            else:
                txt = "×"
                color = "0.35"

            ax.text(
                ix + 0.5,
                iy + 0.5,
                txt,
                ha="center",
                va="center",
                fontsize=15,
                fontweight="bold",
                color=color
            )

    # Ticks centered on cells
    ax.set_xticks(np.arange(len(layers)) + 0.5)
    ax.set_xticklabels([str(l) for l in layers])

    ax.set_yticks(np.arange(len(modes)) + 0.5)
    ax.set_yticklabels([MODE_LABELS[m] for m in modes])

    ax.set_xlabel("Number of layers")
    ax.set_ylabel("Input data")
    ax.set_title("Successful inversions")

    # Clean outer frame
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.tick_params(length=0)
    panel_label(ax, "(a)")

    # Short note inside panel
    ax.text(
        0.5,
        -0.18,
        "All tested input forms converged for 5–10 layer models.",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=9.2
    )


# ============================================================
# Panels (b)–(d): metric curves
# ============================================================
def plot_metric_lines(ax, df, metric, ylabel, title, panel, show_legend=False):
    for mode in MODE_ORDER:
        sub = df[df["data_mode"] == mode].sort_values("layer_count")

        style = LINE_STYLES[mode]

        ax.plot(
            sub["layer_count"],
            sub[metric],
            label=MODE_LABELS[mode],
            **style
        )

    ax.set_xlabel("Number of layers")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(sorted(df["layer_count"].unique()))

    style_axis(ax)
    panel_label(ax, panel)

    if show_legend:
        ax.legend(frameon=False, loc="best")


# ============================================================
# Main
# ============================================================
def main():
    csv_path = find_input_csv()
    df = load_and_prepare(csv_path)

    fig = plt.figure(figsize=(11.8, 8.4))

    gs = GridSpec(
        2,
        2,
        figure=fig,
        hspace=0.36,
        wspace=0.30,
        height_ratios=[1.0, 1.0],
        width_ratios=[1.0, 1.0],
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    plot_success_table(ax_a, df)

    plot_metric_lines(
        ax_b,
        df,
        metric="rhoh_mape_pct",
        ylabel="Mean resistivity error (%)",
        title="Resistivity recovery",
        panel="(b)",
        show_legend=True,
    )

    plot_metric_lines(
        ax_c,
        df,
        metric="a_mape_pct",
        ylabel="Mean anisotropy error (%)",
        title="Anisotropy recovery",
        panel="(c)",
        show_legend=False,
    )

    plot_metric_lines(
        ax_d,
        df,
        metric="zb_mae_m",
        ylabel="Mean interface-depth error (m)",
        title="Interface-depth recovery",
        panel="(d)",
        show_legend=False,
    )

    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Wrote: {OUT_PDF}")
    print(f"Wrote: {OUT_PNG}")


if __name__ == "__main__":
    main()