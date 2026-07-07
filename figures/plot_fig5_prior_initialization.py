#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


# ============================================================
# Fig. 5 final
# Effect of prior-constrained initialization
# ============================================================

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT / "data" / "summary" / "prior_initialization"
OUT_DIR = REPO_ROOT / "figures" / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "wide_10L_agg": ROOT / "D3_10L_0050_aggregate.csv",
    "wide_10L_runs": ROOT / "D3_10L_0050_runs.csv",
    "prior_5L_agg": ROOT / "D3_5L_prior_0050_aggregate.csv",
    "prior_5L_runs": ROOT / "D3_5L_prior_0050_runs.csv",
    "prior_10L_agg": ROOT / "D3_10L_prior_0050_aggregate.csv",
    "prior_10L_runs": ROOT / "D3_10L_prior_0050_runs.csv",
}

OUT_PDF = OUT_DIR / "Figure_5_prior_initialization.pdf"
OUT_PNG = OUT_DIR / "Figure_5_prior_initialization.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 1.0,
})


# ============================================================
# Helpers
# ============================================================
def require_file(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return path


def load_data():
    data = {}
    for key, path in FILES.items():
        data[key] = pd.read_csv(require_file(path))
    return data


def success_to_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin(
        ["yes", "true", "1", "pass", "passed", "success", "ok"]
    )


def get_success_rate(agg_df: pd.DataFrame) -> float:
    if "success_rate_pct" not in agg_df.columns:
        raise ValueError("Missing column: success_rate_pct")
    return float(agg_df["success_rate_pct"].iloc[0])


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
    ax.grid(True, alpha=0.22, linewidth=0.8)
    ax.tick_params(direction="out", length=3, width=0.8)


def prepare_prior_runs(df: pd.DataFrame, label: str) -> pd.DataFrame:
    out = df.copy()
    out["case_label"] = label
    out["success_bool"] = success_to_bool(out["success"])
    return out


# ============================================================
# Panel (a): success rate
# ============================================================
def plot_success_rate(ax, data):
    labels = [
        "10L wide\nrandom",
        "5L prior\nconstrained",
        "10L prior\nconstrained",
    ]

    rates = [
        get_success_rate(data["wide_10L_agg"]),
        get_success_rate(data["prior_5L_agg"]),
        get_success_rate(data["prior_10L_agg"]),
    ]

    x = np.arange(len(labels))

    colors = ["0.78", "#4C78A8", "#4C78A8"]

    bars = ax.bar(
        x,
        rates,
        width=0.58,
        color=colors,
        edgecolor="black",
        linewidth=0.9,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Success rate")
    style_axis(ax)
    panel_label(ax, "(a)")

    for bar, rate in zip(bars, rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            rate + 3.0,
            f"{rate:.0f}%",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

    ax.text(
        0.02,
        0.05,
        "50 starts per case",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.2,
    )


# ============================================================
# Distribution panels
# ============================================================
def box_scatter_panel(ax, df, metric, ylabel, title, panel, ylim_bottom=0.0):
    """
    Plot successful prior-constrained runs only.
    Failed prior runs are represented in panel (a) through the success rate.
    """
    cases = ["5L prior-constrained", "10L prior-constrained"]
    xtick_labels = ["5L prior", "10L prior"]
    positions = np.arange(len(cases)) + 1

    rng = np.random.default_rng(20260706)

    all_values = []

    for case in cases:
        sub = df[(df["case_label"] == case) & (df["success_bool"])].copy()
        all_values.append(sub[metric].to_numpy(float))

    ax.boxplot(
        all_values,
        positions=positions,
        widths=0.42,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", linewidth=1.4),
        boxprops=dict(facecolor="white", edgecolor="black", linewidth=1.1),
        whiskerprops=dict(color="black", linewidth=1.1),
        capprops=dict(color="black", linewidth=1.1),
    )

    scatter_colors = ["#4C78A8", "#F58518"]

    for pos, vals, color in zip(positions, all_values, scatter_colors):
        jitter = rng.normal(0.0, 0.045, size=len(vals))
        ax.scatter(
            np.full(len(vals), pos) + jitter,
            vals,
            s=18,
            alpha=0.45,
            color=color,
            edgecolor="none",
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(xtick_labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(bottom=ylim_bottom)

    style_axis(ax)
    panel_label(ax, panel)


# ============================================================
# Main
# ============================================================
def main():
    data = load_data()

    prior5 = prepare_prior_runs(
        data["prior_5L_runs"],
        "5L prior-constrained"
    )

    prior10 = prepare_prior_runs(
        data["prior_10L_runs"],
        "10L prior-constrained"
    )

    prior_runs = pd.concat([prior5, prior10], ignore_index=True)

    fig = plt.figure(figsize=(11.8, 8.4))

    gs = GridSpec(
        2,
        2,
        figure=fig,
        hspace=0.36,
        wspace=0.32,
        height_ratios=[1.0, 1.0],
        width_ratios=[1.0, 1.0],
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    plot_success_rate(ax_a, data)

    box_scatter_panel(
        ax_b,
        prior_runs,
        metric="rhoh_mape_pct",
        ylabel="Resistivity error (%)",
        title="Resistivity error",
        panel="(b)",
        ylim_bottom=0.0,
    )

    box_scatter_panel(
        ax_c,
        prior_runs,
        metric="zb_mae_m",
        ylabel="Interface-depth error (m)",
        title="Interface-depth error",
        panel="(c)",
        ylim_bottom=0.0,
    )

    box_scatter_panel(
        ax_d,
        prior_runs,
        metric="elapsed_s",
        ylabel="Runtime (s)",
        title="Runtime",
        panel="(d)",
        ylim_bottom=0.0,
    )

    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Wrote: {OUT_PDF}")
    print(f"Wrote: {OUT_PNG}")


if __name__ == "__main__":
    main()