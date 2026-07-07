#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


# ============================================================
# Fig. 7 final v2
# Local refinement tests
# Keep the same 2x2 style; only refine panel (d)
# ============================================================

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT / "data" / "summary" / "local_refinement"
OUT_DIR = REPO_ROOT / "figures" / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

INPUT_CSV_CANDIDATES = [
    ROOT / "L_local_strategy_summary.csv",
]

OUT_PDF = OUT_DIR / "Figure_7_local_refinement.pdf"
OUT_PNG = OUT_DIR / "Figure_7_local_refinement.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 1.0,
})


# ============================================================
# Orders and labels
# ============================================================
STRATEGY_ORDER = [
    "global_all_parameters",
    "local_selected_interval",
    "two_stage_local_refinement",
]

STRATEGY_LABELS = {
    "global_all_parameters": "Full",
    "local_selected_interval": "Local",
    "two_stage_local_refinement": "Two-stage",
}

WINDOW_ORDER = [
    "narrow_core",
    "recommended_interval",
    "wide_interval",
]

WINDOW_LABELS = {
    "narrow_core": "Narrow\n4 params",
    "recommended_interval": "Recommended\n10 params",
    "wide_interval": "Wide\n16 params",
}

STATUS_COLORS = {
    "PASS": "#4C78A8",
    "CHECK": "#F58518",
}


# ============================================================
# Helpers
# ============================================================
def require_file(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return path


def find_input_csv():
    for p in INPUT_CSV_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError("Cannot find L_local_strategy_summary.csv.")


def panel_label(ax, label, x=-0.10, y=1.06):
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=13,
        fontweight="bold",
    )


def style_axis(ax):
    ax.grid(True, alpha=0.22, linewidth=0.8)
    ax.tick_params(direction="out", length=3, width=0.8)


def load_summary(csv_path: Path):
    df = pd.read_csv(require_file(csv_path)).copy()

    required = [
        "scenario",
        "strategy",
        "active_params",
        "elapsed_s",
        "phi_drop_pct",
        "local_rho_mape_pct",
        "local_zb_mae_m",
        "status",
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {missing}")

    df["scenario"] = df["scenario"].astype(str)
    df["strategy"] = df["strategy"].astype(str)
    df["status"] = df["status"].astype(str).str.upper()

    return df


def add_status_labels(ax, x, y, statuses, dy):
    for xi, yi, st in zip(x, y, statuses):
        ax.text(
            xi,
            yi + dy,
            st,
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=STATUS_COLORS.get(st, "0.25"),
            fontweight="bold",
        )


# ============================================================
# Panel (a)(b): local error + objective reduction
# ============================================================
def plot_local_strategy_panel(ax, df, scenario, title, panel, show_legend=False):
    sub = df[df["scenario"] == scenario].copy()
    sub = sub[sub["strategy"].isin(STRATEGY_ORDER)].copy()
    sub["rank"] = sub["strategy"].map({s: i for i, s in enumerate(STRATEGY_ORDER)})
    sub = sub.sort_values("rank")

    x = np.arange(len(sub))
    local_rho = sub["local_rho_mape_pct"].to_numpy(float)
    phi_drop = sub["phi_drop_pct"].to_numpy(float)
    statuses = sub["status"].to_numpy(str)

    bar_face = "#9BBCE0"
    bar_edge = "#2F4F6F"

    bars = ax.bar(
        x,
        local_rho,
        width=0.56,
        color=bar_face,
        edgecolor=bar_edge,
        linewidth=1.0,
        label="Local resistivity error",
        zorder=2,
    )

    for b, st in zip(bars, statuses):
        if st == "CHECK":
            b.set_hatch("//")
            b.set_edgecolor("#F58518")
            b.set_linewidth(1.2)

    ax.set_xticks(x)
    ax.set_xticklabels([STRATEGY_LABELS[s] for s in sub["strategy"]])
    ax.set_ylabel("Local resistivity error (%)", color="#1F77B4")
    ax.tick_params(axis="y", labelcolor="#1F77B4")
    ax.set_title(title)
    ax.set_ylim(bottom=0, top=max(local_rho) * 1.35)
    style_axis(ax)
    panel_label(ax, panel)

    dy = 0.04 * max(local_rho)
    add_status_labels(ax, x, local_rho, statuses, dy)

    ax2 = ax.twinx()
    line, = ax2.plot(
        x,
        phi_drop,
        marker="o",
        linewidth=2.0,
        markersize=5.8,
        color="#D95F02",
        label="Objective reduction",
        zorder=4,
    )

    ax2.set_ylabel("Objective reduction (%)", color="#D95F02")
    ax2.tick_params(axis="y", labelcolor="#D95F02", direction="out", length=3, width=0.8)
    ax2.set_ylim(0, 105)

    if show_legend:
        ax.legend(
            [bars, line],
            ["Local resistivity error", "Objective reduction"],
            frameon=False,
            loc="upper right",
            fontsize=8.8,
        )

    return ax2


# ============================================================
# Panel (c): local interface-depth error for L1 and L2
# ============================================================
def plot_interface_depth_summary(ax, df):
    scenarios = ["thin_interbed", "lens_equivalent_layer"]
    scenario_labels = ["Thin interbed", "Lens-equivalent"]
    colors = ["#4C78A8", "#F58518"]

    strategies = STRATEGY_ORDER
    x = np.arange(len(strategies))
    width = 0.34

    for i, scenario in enumerate(scenarios):
        sub = df[(df["scenario"] == scenario) & (df["strategy"].isin(strategies))].copy()
        sub["rank"] = sub["strategy"].map({s: j for j, s in enumerate(strategies)})
        sub = sub.sort_values("rank")

        offset = (i - 0.5) * width

        ax.bar(
            x + offset,
            sub["local_zb_mae_m"],
            width=width,
            color=colors[i],
            edgecolor="black",
            linewidth=0.9,
            alpha=0.85,
            label=scenario_labels[i],
        )

    ax.set_xticks(x)
    ax.set_xticklabels([STRATEGY_LABELS[s] for s in strategies])
    ax.set_ylabel("Local interface-depth error (m)")
    ax.set_title("Interface-depth error")
    ax.set_ylim(bottom=0)
    style_axis(ax)
    panel_label(ax, "(c)")
    ax.legend(frameon=False, loc="best", fontsize=9)


# ============================================================
# Panel (d): high-noise window sensitivity
# Same style as before, but refined y-limits and annotation
# ============================================================
def plot_window_sensitivity(ax, df):
    sub = df[df["scenario"] == "local_window_sensitivity_high_noise"].copy()
    sub = sub[sub["strategy"].isin(WINDOW_ORDER)].copy()
    sub["rank"] = sub["strategy"].map({s: i for i, s in enumerate(WINDOW_ORDER)})
    sub = sub.sort_values("rank")

    x = np.arange(len(sub))

    rho = sub["local_rho_mape_pct"].to_numpy(float)
    zb = sub["local_zb_mae_m"].to_numpy(float)
    elapsed = sub["elapsed_s"].to_numpy(float)

    # Left axis: local resistivity error
    l1, = ax.plot(
        x,
        rho,
        marker="o",
        linewidth=2.0,
        markersize=5.8,
        color="#1F77B4",
        label="Local resistivity error",
        zorder=3,
    )

    ax.set_xticks(x)
    ax.set_xticklabels([WINDOW_LABELS[s] for s in sub["strategy"]])
    ax.set_ylabel("Local resistivity error (%)", color="#1F77B4")
    ax.tick_params(axis="y", labelcolor="#1F77B4")
    ax.set_title("High-noise window sensitivity")

    # Do not force this panel to start from zero.
    # Otherwise all values are compressed into the upper part.
    rho_range = np.nanmax(rho) - np.nanmin(rho)
    rho_pad = max(1.5, 0.20 * rho_range)
    ax.set_ylim(np.nanmin(rho) - rho_pad, np.nanmax(rho) + rho_pad)

    style_axis(ax)
    panel_label(ax, "(d)")

    # Right axis: local interface-depth error
    ax2 = ax.twinx()
    l2, = ax2.plot(
        x,
        zb,
        marker="s",
        linewidth=2.0,
        markersize=5.8,
        linestyle="--",
        color="#D95F02",
        label="Local interface-depth error",
        zorder=4,
    )

    ax2.set_ylabel("Local interface-depth error (m)", color="#D95F02")
    ax2.tick_params(axis="y", labelcolor="#D95F02", direction="out", length=3, width=0.8)

    zb_range = np.nanmax(zb) - np.nanmin(zb)
    zb_pad = max(0.025, 0.22 * zb_range)
    ax2.set_ylim(np.nanmin(zb) - zb_pad, np.nanmax(zb) + zb_pad)

    # Keep the note in the bottom-left blank area.
    ax.text(
        0.03,
        0.07,
        "All windows: CHECK\nRuntime: {:.1f}–{:.1f} s".format(
            np.nanmin(elapsed),
            np.nanmax(elapsed),
        ),
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.0,
        color="#F58518",
        fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=2.2),
    )

    ax.legend(
        [l1, l2],
        ["Local resistivity error", "Local interface-depth error"],
        frameon=False,
        loc="upper right",
        fontsize=8.8,
    )


# ============================================================
# Main
# ============================================================
def main():
    csv_path = find_input_csv()
    df = load_summary(csv_path)

    fig = plt.figure(figsize=(12.2, 8.5))

    gs = GridSpec(
        2,
        2,
        figure=fig,
        hspace=0.38,
        wspace=0.34,
        height_ratios=[1.0, 1.0],
        width_ratios=[1.0, 1.0],
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    plot_local_strategy_panel(
        ax_a,
        df,
        scenario="thin_interbed",
        title="Thin-interbed test",
        panel="(a)",
        show_legend=True,
    )

    plot_local_strategy_panel(
        ax_b,
        df,
        scenario="lens_equivalent_layer",
        title="Lens-equivalent test",
        panel="(b)",
        show_legend=False,
    )

    plot_interface_depth_summary(ax_c, df)

    plot_window_sensitivity(ax_d, df)

    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Wrote: {OUT_PDF}")
    print(f"Wrote: {OUT_PNG}")


if __name__ == "__main__":
    main()