import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import LogFormatterMathtext, LogLocator

# =========================================================
# Fig. 2. Forward-validation tests
# Clean journal-style layout
# =========================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 1.0
})

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = REPO_ROOT / "data" / "summary" / "forward_validation"
OUT_DIR = REPO_ROOT / "figures" / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PNG = OUT_DIR / "Figure_2_forward_validation.png"
OUT_PDF = OUT_DIR / "Figure_2_forward_validation.pdf"


def require_file(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return path


def floor_positive(values, floor=1e-16):
    values = np.asarray(values, dtype=float)
    return np.where(values <= 0, floor, values)


def add_panel_label(ax, label, x=-0.10, y=1.10):
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=13,
        fontweight="bold"
    )


def apply_log_ticks(ax, axis="y"):
    formatter = LogFormatterMathtext(base=10)
    locator = LogLocator(base=10)

    if axis in ("x", "both"):
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)

    if axis in ("y", "both"):
        ax.yaxis.set_major_locator(locator)
        ax.yaxis.set_major_formatter(formatter)


def style_axes(ax, grid=True):
    ax.tick_params(direction="out", length=3, width=0.8)
    if grid:
        ax.grid(True, which="major", linestyle=":", linewidth=0.6, alpha=0.65)


# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------
summary = pd.read_csv(require_file(BASE_DIR / "F_forward_tests_summary.csv"))
f2 = pd.read_csv(require_file(BASE_DIR / "F2_local_coefficients_curves.csv"))
f3 = pd.read_csv(require_file(BASE_DIR / "F3_global_coefficients_curves.csv"))
f4 = pd.read_csv(require_file(BASE_DIR / "F4_sommerfeld_acceleration_summary.csv"))
f5 = pd.read_csv(require_file(BASE_DIR / "F5_layer_angle_forward_summary.csv"))


# ---------------------------------------------------------
# Panel (a): key forward-validation error metrics
# ---------------------------------------------------------
summary_values = {
    "F1": float(summary.loc[summary["test_id"] == "F1", "value_1"].iloc[0]),
    "F2": float(summary.loc[summary["test_id"] == "F2", "value_1"].iloc[0]),
    "F3": float(summary.loc[summary["test_id"] == "F3", "value_1"].iloc[0]),
    "F4": float(summary.loc[summary["test_id"] == "F4", "value_2"].iloc[0]),
    "F5": float(summary.loc[summary["test_id"] == "F5", "value_1"].iloc[0]),
}

summary_labels = list(summary_values.keys())
summary_names = [
    "Uniform\nequivalence",
    "Local\ncontinuity",
    "Recursive\nvs matrix",
    "Accelerated\nintegration",
    "Single\nvs batch"
]
summary_raw = np.array(list(summary_values.values()), dtype=float)
summary_plot = floor_positive(summary_raw, floor=1e-16)


# ---------------------------------------------------------
# Panel (b): F2 local-interface continuity residual
# ---------------------------------------------------------
f2_plot = (
    f2.groupby(["mode", "freq_hz"], as_index=False)["residual_k0p2"]
    .max()
    .sort_values(["mode", "freq_hz"])
)

# ---------------------------------------------------------
# Panel (c): F3 recursive-vs-matrix relative error
# ---------------------------------------------------------
f3_plot = (
    f3.groupby(["mode", "freq_hz"], as_index=False)["max_rel"]
    .max()
    .sort_values(["mode", "freq_hz"])
)

# ---------------------------------------------------------
# Panel (d): F4 Sommerfeld convergence
# ---------------------------------------------------------
f4_plot = (
    f4.groupby("n_nodes", as_index=False)[["direct_rel_error", "accelerated_rel_error"]]
    .max()
    .sort_values("n_nodes")
)

# ---------------------------------------------------------
# Panel (e): F5 response norm heatmap
# ---------------------------------------------------------
f5_pivot = f5.pivot(
    index="nlayer",
    columns="well_incl_deg",
    values="response_rms_norm"
).sort_index()

f5_heat = np.log10(f5_pivot.values)
f5_layers = f5_pivot.index.values
f5_angles = f5_pivot.columns.values


# =========================================================
# Draw figure
# =========================================================
fig = plt.figure(figsize=(11.8, 10.0))
gs = GridSpec(
    3, 2,
    figure=fig,
    height_ratios=[0.85, 1.0, 1.20],
    width_ratios=[1, 1],
    hspace=0.52,
    wspace=0.34
)

ax_a = fig.add_subplot(gs[0, :])
ax_b = fig.add_subplot(gs[1, 0])
ax_c = fig.add_subplot(gs[1, 1])
ax_d = fig.add_subplot(gs[2, 0])
ax_e = fig.add_subplot(gs[2, 1])


# ---------------------------------------------------------
# (a) Summary of validation errors
# ---------------------------------------------------------
x = np.arange(len(summary_labels))

ax_a.scatter(x, summary_plot, s=65, zorder=4)
ax_a.plot(x, summary_plot, linewidth=1.0, alpha=0.5, zorder=3)

for xi, val, raw in zip(x, summary_plot, summary_raw):
    text = "0" if raw == 0 else f"{raw:.1e}"
    ax_a.text(
        xi, val * 1.55,
        text,
        ha="center", va="bottom",
        fontsize=9
    )

ax_a.set_yscale("log")
ax_a.set_ylim(5e-17, 2e-11)
ax_a.set_xticks(x)
ax_a.set_xticklabels(summary_names)
ax_a.set_ylabel("Key error metric")
ax_a.set_title("Summary of forward-validation errors", fontsize=12)
apply_log_ticks(ax_a, axis="y")
style_axes(ax_a)
add_panel_label(ax_a, "(a)", x=-0.055, y=1.12)

ax_a.text(
    0.99, 0.06,
    "Zero error is plotted at $10^{-16}$ for display.",
    transform=ax_a.transAxes,
    ha="right", va="bottom",
    fontsize=8.8
)


# ---------------------------------------------------------
# (b) Local-interface continuity residual
# ---------------------------------------------------------
for mode, df_mode in f2_plot.groupby("mode"):
    ax_b.plot(
        df_mode["freq_hz"] / 1000.0,
        floor_positive(df_mode["residual_k0p2"], floor=1e-18),
        marker="o",
        markersize=5,
        linewidth=1.5,
        label=mode
    )

ax_b.set_xscale("log")
ax_b.set_yscale("log")
ax_b.set_xlim(1.7, 120)
ax_b.set_xticks([2, 6, 12, 24, 48, 96])
ax_b.set_xticklabels(["2", "6", "12", "24", "48", "96"])
ax_b.set_xlabel("Frequency (kHz)")
ax_b.set_ylabel("Continuity residual")
ax_b.set_title("Local interface coefficients", fontsize=12)
ax_b.legend(frameon=False, fontsize=9, loc="best")
apply_log_ticks(ax_b, axis="y")
style_axes(ax_b)
add_panel_label(ax_b, "(b)")


# ---------------------------------------------------------
# (c) Recursive-vs-matrix global-coefficient error
# ---------------------------------------------------------
for mode, df_mode in f3_plot.groupby("mode"):
    ax_c.plot(
        df_mode["freq_hz"] / 1000.0,
        floor_positive(df_mode["max_rel"], floor=1e-18),
        marker="o",
        markersize=5,
        linewidth=1.5,
        label=mode
    )

ax_c.set_xscale("log")
ax_c.set_xlim(1.7, 120)
ax_c.set_xticks([2, 6, 12, 24, 48, 96])
ax_c.set_xticklabels(["2", "6", "12", "24", "48", "96"])
ax_c.set_xlabel("Frequency (kHz)")
ax_c.set_ylabel("Relative error")
ax_c.set_title("Global recursive coefficients", fontsize=12)
ax_c.legend(frameon=False, fontsize=9, loc="best")
style_axes(ax_c)
add_panel_label(ax_c, "(c)")


# ---------------------------------------------------------
# (d) Sommerfeld-type integration convergence
# ---------------------------------------------------------
ax_d.plot(
    f4_plot["n_nodes"],
    floor_positive(f4_plot["direct_rel_error"], floor=1e-16),
    marker="o",
    markersize=5,
    linewidth=1.6,
    label="Direct integration"
)

ax_d.plot(
    f4_plot["n_nodes"],
    floor_positive(f4_plot["accelerated_rel_error"], floor=1e-16),
    marker="s",
    markersize=5,
    linewidth=1.6,
    label="Accelerated integration"
)

ax_d.set_xscale("log", base=2)
ax_d.set_yscale("log")
ax_d.set_xlabel("Number of integration nodes")
ax_d.set_ylabel("Worst-case relative error")
ax_d.set_title("Sommerfeld-type integration convergence", fontsize=12)
ax_d.legend(frameon=False, fontsize=9, loc="lower left")
style_axes(ax_d)
apply_log_ticks(ax_d, axis="y")
add_panel_label(ax_d, "(d)")


# ---------------------------------------------------------
# (e) 5–10 layer and inclination-angle forward responses
# ---------------------------------------------------------
im = ax_e.imshow(
    f5_heat,
    origin="lower",
    aspect="auto",
    interpolation="nearest"
)

ax_e.set_xticks(np.arange(len(f5_angles)))
ax_e.set_xticklabels([f"{int(a)}" for a in f5_angles])
ax_e.set_yticks(np.arange(len(f5_layers)))
ax_e.set_yticklabels([f"{int(l)}" for l in f5_layers])

ax_e.set_xlabel("Well inclination (°)")
ax_e.set_ylabel("Number of layers")
ax_e.set_title("Finite forward responses", fontsize=12)
add_panel_label(ax_e, "(e)")

# Annotate heatmap values lightly
for iy in range(f5_heat.shape[0]):
    for ix in range(f5_heat.shape[1]):
        ax_e.text(
            ix, iy,
            f"{f5_heat[iy, ix]:.2f}",
            ha="center", va="center",
            fontsize=7.8,
            color="white" if f5_heat[iy, ix] < np.nanmean(f5_heat) else "black"
        )

# Colorbar with clean placement
cbar = fig.colorbar(im, ax=ax_e, fraction=0.045, pad=0.035)
cbar.set_label(r"$\log_{10}$ response RMS norm", fontsize=9)
cbar.ax.tick_params(labelsize=8)

# Move consistency note inside panel, not below axis
ax_e.text(
    0.03, 0.03,
    "single-vs-batch error = 0\nfinite-response ratio = 1",
    transform=ax_e.transAxes,
    ha="left", va="bottom",
    fontsize=8.5,
    bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2.5)
)


# ---------------------------------------------------------
# Save
# ---------------------------------------------------------
fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
fig.savefig(OUT_PDF, bbox_inches="tight")
plt.show()