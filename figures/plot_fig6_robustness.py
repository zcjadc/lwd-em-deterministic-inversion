#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


# ============================================================
# Fig. 6 final revised
# Robustness tests: noise, channel group, and frequency band
# ============================================================

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT / "data" / "summary" / "robustness"
OUT_DIR = REPO_ROOT / "figures" / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "noise": ROOT / "noise" / "D5_noise_10L_0020_aggregate.csv",
    "channel": ROOT / "channel" / "D5_channel_10L_0020_aggregate.csv",
    "band": ROOT / "band" / "D5_band_10L_0020_aggregate.csv",
}

OUT_PDF = OUT_DIR / "Figure_6_robustness.pdf"
OUT_PNG = OUT_DIR / "Figure_6_robustness.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 1.0,
})


# ============================================================
# Label order and display names
# ============================================================
NOISE_ORDER = ["noise_clean", "noise_low", "noise_mid", "noise_high"]
NOISE_LABELS = {
    "noise_clean": "Clean",
    "noise_low": "Low",
    "noise_mid": "Middle",
    "noise_high": "High",
}

CHANNEL_ORDER = ["ch_all9", "ch_lookahead5", "ch_diag3", "ch_zcouple3"]
CHANNEL_LABELS = {
    "ch_all9": "All 9",
    "ch_lookahead5": "Look-\nahead 5",
    "ch_diag3": "Diagonal\n3",
    "ch_zcouple3": "Z-coupling\n3",
}

BAND_ORDER = ["band_all", "band_high", "band_mid", "band_low"]
BAND_LABELS = {
    "band_all": "Full",
    "band_high": "High",
    "band_mid": "Middle",
    "band_low": "Low",
}


# ============================================================
# Helpers
# ============================================================
def require_file(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return path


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


def load_aggregate(path: Path, order, label_map):
    df = pd.read_csv(require_file(path)).copy()

    required = [
        "label",
        "success_pct",
        "rho_med_pct",
        "zb_med_m",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {path}: {missing}")

    df["label"] = df["label"].astype(str)
    df = df[df["label"].isin(order)].copy()

    rank = {k: i for i, k in enumerate(order)}
    df["rank"] = df["label"].map(rank)
    df["display_label"] = df["label"].map(label_map)

    df = df.sort_values("rank").reset_index(drop=True)
    return df


def load_all():
    noise = load_aggregate(FILES["noise"], NOISE_ORDER, NOISE_LABELS)
    channel = load_aggregate(FILES["channel"], CHANNEL_ORDER, CHANNEL_LABELS)
    band = load_aggregate(FILES["band"], BAND_ORDER, BAND_LABELS)
    return noise, channel, band


# ============================================================
# Plotting functions
# ============================================================
def plot_success_bar(ax, df, title, panel, highlight_label=None):
    x = np.arange(len(df))

    colors = []
    for lab in df["label"]:
        if highlight_label is not None and lab == highlight_label:
            colors.append("#D62728")
        else:
            colors.append("#4C78A8")

    bars = ax.bar(
        x,
        df["success_pct"],
        width=0.62,
        color=colors,
        edgecolor="black",
        linewidth=0.9,
    )

    ax.set_ylim(0, 110)
    ax.set_xticks(x)
    ax.set_xticklabels(df["display_label"])
    ax.set_ylabel("Success rate (%)")
    ax.set_title(title)

    style_axis(ax)
    panel_label(ax, panel)

    for bar, val in zip(bars, df["success_pct"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 3,
            f"{val:.0f}%",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )


def plot_error_dual_axis(
    ax,
    df,
    title,
    panel,
    highlight_label=None,
    show_legend=False,
    show_right_ylabel=False,
    low_band_annotation=False,
):
    x = np.arange(len(df))

    rho = df["rho_med_pct"].to_numpy(float)
    zb = df["zb_med_m"].to_numpy(float)

    # Highlight risk category if requested
    if highlight_label is not None:
        idx = df.index[df["label"] == highlight_label].tolist()
        if idx:
            i = idx[0]
            ax.axvspan(i - 0.38, i + 0.38, color="0.92", zorder=0)

    # Left axis: resistivity error
    l1, = ax.plot(
        x,
        rho,
        marker="o",
        linewidth=1.9,
        markersize=5.6,
        color="#1F77B4",
        label="Resistivity error",
        zorder=3,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(df["display_label"])
    ax.set_ylabel("Resistivity error (%)", color="#1F77B4")
    ax.tick_params(axis="y", labelcolor="#1F77B4")
    ax.set_title(title)
    ax.set_ylim(bottom=0)
    style_axis(ax)
    panel_label(ax, panel)

    # Right axis: interface-depth error
    ax2 = ax.twinx()
    l2, = ax2.plot(
        x,
        zb,
        marker="s",
        linewidth=1.9,
        markersize=5.6,
        linestyle="--",
        color="#D95F02",
        label="Interface-depth error",
        zorder=4,
    )

    if show_right_ylabel:
        ax2.set_ylabel("Interface-depth error (m)", color="#D95F02")
    else:
        ax2.set_ylabel("")

    ax2.tick_params(axis="y", labelcolor="#D95F02", direction="out", length=3, width=0.8)
    ax2.set_ylim(bottom=0)

    if show_legend:
        ax.legend(
            [l1, l2],
            ["Resistivity error", "Interface-depth error"],
            frameon=False,
            loc="upper left",
            fontsize=9,
        )

    if low_band_annotation:
        low_row = df[df["label"] == "band_low"]
        if len(low_row):
            low_rho = float(low_row["rho_med_pct"].iloc[0])
            low_zb = float(low_row["zb_med_m"].iloc[0])

            ax.text(
                0.96,
                0.93,
                f"Low-band only:\nρ error {low_rho:.2f}%\nz error {low_zb:.2f} m",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=9.2,
                bbox=dict(
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.82,
                    pad=2.2
                ),
            )

    return ax2


# ============================================================
# Main
# ============================================================
def main():
    noise, channel, band = load_all()

    fig = plt.figure(figsize=(14.2, 8.0))

    gs = GridSpec(
        2,
        3,
        figure=fig,
        hspace=0.43,
        wspace=0.38,
        height_ratios=[0.88, 1.12],
        width_ratios=[1.0, 1.0, 1.0],
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    ax_d = fig.add_subplot(gs[1, 0])
    ax_e = fig.add_subplot(gs[1, 1])
    ax_f = fig.add_subplot(gs[1, 2])

    # Top row: success rates
    plot_success_bar(
        ax_a,
        noise,
        title="Noise-level tests",
        panel="(a)",
    )

    plot_success_bar(
        ax_b,
        channel,
        title="Channel-group tests",
        panel="(b)",
    )

    plot_success_bar(
        ax_c,
        band,
        title="Frequency-band tests",
        panel="(c)",
        highlight_label="band_low",
    )

    # Bottom row: median errors
    plot_error_dual_axis(
        ax_d,
        noise,
        title="Noise-level errors",
        panel="(d)",
        show_legend=True,
        show_right_ylabel=False,
    )

    plot_error_dual_axis(
        ax_e,
        channel,
        title="Channel-group errors",
        panel="(e)",
        show_legend=False,
        show_right_ylabel=False,
    )

    plot_error_dual_axis(
        ax_f,
        band,
        title="Frequency-band errors",
        panel="(f)",
        highlight_label="band_low",
        show_legend=False,
        show_right_ylabel=True,
        low_band_annotation=True,
    )

    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Wrote: {OUT_PDF}")
    print(f"Wrote: {OUT_PNG}")


if __name__ == "__main__":
    main()