#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import shlex
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ============================================================
# Fig. 3 revised
# Representative hybrid-inversion results
# 2 rows x 4 columns
# ============================================================

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT / "data" / "summary" / "representative"
OUT_DIR = REPO_ROOT / "figures" / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PDF = OUT_DIR / "Figure_3_representative_inversion.pdf"
OUT_PNG = OUT_DIR / "Figure_3_representative_inversion.png"

MANIFEST = ROOT / "D1_instrument_cases_manifest.csv"

CASES = {
    "5L": {
        "model": ROOT / "D1_5L_hybrid_model.dat",
        "fit": ROOT / "D1_5L_hybrid_fit.dat",
    },
    "10L": {
        "model": ROOT / "D1_10L_hybrid_model.dat",
        "fit": ROOT / "D1_10L_hybrid_fit.dat",
    },
}

F_TARGET = 48000.0
R_TARGET = 20.0
RAW_CHANNEL = "TzRz"
LEVEL1_FEATURE = "UHR"

REQ_RATIO_CH = ["TxRx", "TyRy", "TxRz", "TzRx", "TzRz"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 1.0
})


# ============================================================
# Readers
# ============================================================
def parse_cmd_value(cmd: str, key: str):
    toks = shlex.split(cmd)
    for i, tok in enumerate(toks):
        if tok.startswith(f"--{key}="):
            return tok.split("=", 1)[1]
        if tok == f"--{key}" and i + 1 < len(toks):
            return toks[i + 1]
    return None


def parse_float_list(s):
    if s is None or str(s).strip() == "":
        return np.array([], dtype=float)
    return np.array([float(x) for x in str(s).split(",")], dtype=float)


def get_true_prior_from_manifest(manifest_df: pd.DataFrame, layer_label: str):
    row = manifest_df.loc[manifest_df["case"] == layer_label].iloc[0]
    cmd = row["command"]

    return {
        "rho_true": parse_float_list(parse_cmd_value(cmd, "rhoh_true")),
        "a_true": parse_float_list(parse_cmd_value(cmd, "a_true")),
        "zb_true": parse_float_list(parse_cmd_value(cmd, "zb_true")),
        "theta_true_deg": float(parse_cmd_value(cmd, "theta_true_deg")),
        "rho_prior": parse_float_list(parse_cmd_value(cmd, "rhoh_prior")),
        "a_prior": parse_float_list(parse_cmd_value(cmd, "a_prior")),
        "zb_prior": parse_float_list(parse_cmd_value(cmd, "zb_prior")),
        "theta_prior_deg": float(parse_cmd_value(cmd, "theta_prior_deg")),
    }


def read_final_model(model_path: Path):
    rho, a, zb = [], [], []
    theta = np.nan
    state = None

    with open(model_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue

            if s.startswith("# layer"):
                state = "layer"
                continue
            if s.startswith("# interface"):
                state = "interface"
                continue
            if s.startswith("# theta_deg"):
                theta = float(s.split()[-1])
                continue
            if s.startswith("#"):
                continue

            parts = s.split()
            if state == "layer":
                rho.append(float(parts[1]))
                a.append(float(parts[2]))
            elif state == "interface":
                zb.append(float(parts[1]))

    return {
        "rho": np.array(rho, dtype=float),
        "a": np.array(a, dtype=float),
        "zb": np.array(zb, dtype=float),
        "theta_deg": theta,
    }


def read_fit(fit_path: Path) -> pd.DataFrame:
    cols = [
        "iz", "jf", "ir", "ic", "z_m", "f_hz", "offset_m", "ch",
        "Hobs_re", "Hobs_im", "Hpred_re", "Hpred_im", "sigma_abs", "sigma_rel"
    ]

    df = pd.read_csv(
        fit_path,
        sep=r"\s+",
        comment="#",
        header=None,
        names=cols,
        engine="python"
    )

    df["Hobs"] = df["Hobs_re"].to_numpy() + 1j * df["Hobs_im"].to_numpy()
    df["Hpred"] = df["Hpred_re"].to_numpy() + 1j * df["Hpred_im"].to_numpy()
    return df


# ============================================================
# Utilities
# ============================================================
def phase_deg_unwrapped(z):
    return np.rad2deg(np.unwrap(np.angle(np.asarray(z))))


def nearest_value(arr, target):
    arr = np.asarray(arr, dtype=float)
    return arr[np.argmin(np.abs(arr - target))]


def select_fit_slice(df: pd.DataFrame, f_target=48000.0, r_target=20.0):
    f0 = nearest_value(np.sort(df["f_hz"].unique()), f_target)
    r0 = nearest_value(np.sort(df["offset_m"].unique()), r_target)
    sub = df[(np.isclose(df["f_hz"], f0)) & (np.isclose(df["offset_m"], r0))].copy()
    return sub, f0, r0


def step_xy(values, zb, z_top=None, z_bottom=None):
    values = np.asarray(values, dtype=float)
    zb = np.asarray(zb, dtype=float)
    L = len(values)

    if L == 0:
        return np.array([]), np.array([])

    if L == 1:
        if z_top is None:
            z_top = 0.0
        if z_bottom is None:
            z_bottom = z_top + 1.0
        return np.array([values[0], values[0]]), np.array([z_top, z_bottom])

    if z_top is None:
        z_top = zb[0] - max(1.0, 0.35 * (zb[1] - zb[0]) if len(zb) > 1 else 5.0)
    if z_bottom is None:
        last_thk = (zb[-1] - zb[-2]) if len(zb) > 1 else max(5.0, zb[-1] - z_top)
        z_bottom = zb[-1] + max(3.0, last_thk)

    depths = [z_top] + list(zb) + [z_bottom]

    x, y = [], []
    for i in range(L):
        x.extend([values[i], values[i]])
        y.extend([depths[i], depths[i + 1]])
        if i < L - 1:
            x.append(values[i + 1])
            y.append(depths[i + 1])

    return np.array(x), np.array(y)


def compute_ratios_from_slice(sub: pd.DataFrame, field="Hobs") -> pd.DataFrame:
    rows = []
    if sub.empty:
        return pd.DataFrame()

    eps = 1e-30 + 0j

    for z, g in sub.groupby("z_m"):
        mp = {str(r.ch): getattr(r, field) for r in g.itertuples()}
        if any(ch not in mp for ch in REQ_RATIO_CH):
            continue

        XX = mp["TxRx"]
        YY = mp["TyRy"]
        XZ = mp["TxRz"]
        ZX = mp["TzRx"]
        ZZ = mp["TzRz"]

        def div(num, den):
            return num / (den if abs(den) > 1e-30 else eps)

        vals = {
            "USD": div(ZZ + XZ, ZZ - XZ) * div(ZZ - ZX, ZZ + ZX),
            "UAD": div(ZZ + XZ, ZZ - XZ) * div(ZZ + ZX, ZZ - ZX),
            "UHR": div(-2.0 * ZZ, XX + YY),
            "UHA": div(XX, YY),
        }

        for name, v in vals.items():
            rows.append({"z_m": float(z), "feature": name, "value": v})

    return pd.DataFrame(rows)


def panel_label(ax, label, x=-0.18, y=1.08):
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        ha="left",
        va="bottom"
    )


# ============================================================
# Plotting functions
# ============================================================
def plot_model_panel(
    ax,
    true_vals,
    prior_vals,
    est_vals,
    true_zb,
    prior_zb,
    est_zb,
    xlabel,
    title,
    show_legend=False
):
    z_candidates = []
    for zz in [np.asarray(true_zb), np.asarray(prior_zb), np.asarray(est_zb)]:
        if zz.size:
            z_candidates.extend(zz.tolist())

    if len(z_candidates) == 0:
        z_top, z_bottom = 0.0, 35.0
    else:
        zmin = min(z_candidates)
        zmax = max(z_candidates)
        z_top = min(-10.0, zmin - 4.0)
        z_bottom = max(35.0, zmax + 4.0)

    xt, yt = step_xy(true_vals, true_zb, z_top=z_top, z_bottom=z_bottom)
    xp, yp = step_xy(prior_vals, prior_zb, z_top=z_top, z_bottom=z_bottom)
    xe, ye = step_xy(est_vals, est_zb, z_top=z_top, z_bottom=z_bottom)

    ax.plot(xt, yt, lw=2.0, color="black", label="True")
    ax.plot(xp, yp, lw=1.5, ls="--", color="0.45", label="Prior")
    ax.plot(xe, ye, lw=2.0, color="#d95f02", label="Estimated")

    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Depth z (m)")
    ax.set_title(title, pad=6)
    ax.grid(True, alpha=0.22)

    if show_legend:
        ax.legend(loc="best", frameon=False)


def plot_raw_fit_pair(
    ax_amp,
    ax_phs,
    fit_df,
    channel="TzRz",
    f_target=48000.0,
    r_target=20.0,
    show_legend=False
):
    sub, f0, r0 = select_fit_slice(fit_df, f_target=f_target, r_target=r_target)
    g = sub[sub["ch"] == channel].sort_values("z_m").copy()

    z = g["z_m"].to_numpy(float)
    ho = g["Hobs"].to_numpy()
    hp = g["Hpred"].to_numpy()

    ax_amp.plot(z, np.log(np.maximum(np.abs(ho), 1e-30)),
                lw=1.6, color="black", label="Observed")
    ax_amp.plot(z, np.log(np.maximum(np.abs(hp), 1e-30)),
                lw=1.6, ls="--", color="#d95f02", label="Predicted")
    ax_amp.set_ylabel(r"$\ln |H|$")
    ax_amp.set_title(f"Raw response: {channel}", pad=4)
    ax_amp.grid(True, alpha=0.22)

    if show_legend:
        ax_amp.legend(loc="best", frameon=False)

    ax_phs.plot(z, phase_deg_unwrapped(ho), lw=1.6, color="black")
    ax_phs.plot(z, phase_deg_unwrapped(hp), lw=1.6, ls="--", color="#d95f02")
    ax_phs.set_xlabel("Tool depth z (m)")
    ax_phs.set_ylabel("Phase (deg)")
    ax_phs.grid(True, alpha=0.22)

    return f0, r0


def plot_level1_pair(
    ax_amp,
    ax_phs,
    fit_df,
    feature="UHR",
    f_target=48000.0,
    r_target=20.0,
    show_legend=False
):
    sub, f0, r0 = select_fit_slice(fit_df, f_target=f_target, r_target=r_target)

    obs = compute_ratios_from_slice(sub, field="Hobs")
    pred = compute_ratios_from_slice(sub, field="Hpred")

    go = obs[obs["feature"] == feature].sort_values("z_m").copy()
    gp = pred[pred["feature"] == feature].sort_values("z_m").copy()

    z = go["z_m"].to_numpy(float)
    vo = go["value"].to_numpy()
    vp = gp["value"].to_numpy()

    ax_amp.plot(z, np.log(np.maximum(np.abs(vo), 1e-30)),
                lw=1.6, color="black", label="Observed")
    ax_amp.plot(z, np.log(np.maximum(np.abs(vp), 1e-30)),
                lw=1.6, ls="--", color="#d95f02", label="Predicted")
    ax_amp.set_ylabel(r"$\ln |R|$")
    ax_amp.set_title(f"Level-1 ratio: {feature}", pad=4)
    ax_amp.grid(True, alpha=0.22)

    if show_legend:
        ax_amp.legend(loc="best", frameon=False)

    ax_phs.plot(z, phase_deg_unwrapped(vo), lw=1.6, color="black")
    ax_phs.plot(z, phase_deg_unwrapped(vp), lw=1.6, ls="--", color="#d95f02")
    ax_phs.set_xlabel("Tool depth z (m)")
    ax_phs.set_ylabel("Phase (deg)")
    ax_phs.grid(True, alpha=0.22)

    return f0, r0


# ============================================================
# Main
# ============================================================
def main():
    manifest_df = pd.read_csv(MANIFEST)

    fig = plt.figure(figsize=(15.5, 9.0))
    gs = GridSpec(
        2, 4,
        figure=fig,
        width_ratios=[1.05, 1.00, 1.25, 1.25],
        height_ratios=[1, 1],
        wspace=0.42,
        hspace=0.42
    )

    panel_names = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)", "(h)"]
    panel_i = 0

    for row, case_label in enumerate(["5L", "10L"]):
        case = CASES[case_label]

        true_prior = get_true_prior_from_manifest(manifest_df, case_label)
        final_model = read_final_model(case["model"])
        fit_df = read_fit(case["fit"])

        # Resistivity
        ax_rho = fig.add_subplot(gs[row, 0])
        plot_model_panel(
            ax_rho,
            true_vals=true_prior["rho_true"],
            prior_vals=true_prior["rho_prior"],
            est_vals=final_model["rho"],
            true_zb=true_prior["zb_true"],
            prior_zb=true_prior["zb_prior"],
            est_zb=final_model["zb"],
            xlabel=r"Horizontal resistivity $\rho_h$ (ohm m)",
            title=f"{case_label}: resistivity",
            show_legend=(row == 0)
        )
        panel_label(ax_rho, panel_names[panel_i])
        panel_i += 1

        # Anisotropy
        ax_a = fig.add_subplot(gs[row, 1])
        plot_model_panel(
            ax_a,
            true_vals=true_prior["a_true"],
            prior_vals=true_prior["a_prior"],
            est_vals=final_model["a"],
            true_zb=true_prior["zb_true"],
            prior_zb=true_prior["zb_prior"],
            est_zb=final_model["zb"],
            xlabel=r"Anisotropy ratio $a$",
            title=f"{case_label}: anisotropy",
            show_legend=False
        )
        panel_label(ax_a, panel_names[panel_i])
        panel_i += 1

        # Raw response fit
        subgs_raw = gs[row, 2].subgridspec(2, 1, hspace=0.10)
        ax_raw_amp = fig.add_subplot(subgs_raw[0, 0])
        ax_raw_phs = fig.add_subplot(subgs_raw[1, 0], sharex=ax_raw_amp)
        f0, r0 = plot_raw_fit_pair(
            ax_raw_amp,
            ax_raw_phs,
            fit_df,
            channel=RAW_CHANNEL,
            f_target=F_TARGET,
            r_target=R_TARGET,
            show_legend=(row == 0)
        )
        if row == 0:
            ax_raw_amp.text(
                0.00, 1.16,
                f"Response fits at {f0/1000:.0f} kHz and {r0:.0f} m",
                transform=ax_raw_amp.transAxes,
                fontsize=10.5,
                fontweight="bold",
                ha="left"
            )
        panel_label(ax_raw_amp, panel_names[panel_i], x=-0.15, y=1.14)
        plt.setp(ax_raw_amp.get_xticklabels(), visible=False)
        panel_i += 1

        # Level-1 fit
        subgs_l1 = gs[row, 3].subgridspec(2, 1, hspace=0.10)
        ax_l1_amp = fig.add_subplot(subgs_l1[0, 0])
        ax_l1_phs = fig.add_subplot(subgs_l1[1, 0], sharex=ax_l1_amp)
        plot_level1_pair(
            ax_l1_amp,
            ax_l1_phs,
            fit_df,
            feature=LEVEL1_FEATURE,
            f_target=F_TARGET,
            r_target=R_TARGET,
            show_legend=False
        )
        panel_label(ax_l1_amp, panel_names[panel_i], x=-0.15, y=1.14)
        plt.setp(ax_l1_amp.get_xticklabels(), visible=False)
        panel_i += 1

    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()