#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""F2: TI layered-medium local reflection/transmission coefficient test.

This is an interface-level numerical test. Coefficients are computed from
TE-like and TM-like admittances of two uniaxial TI half-spaces, and then checked
against the tangential-field continuity equations at the interface.
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from F_forward_common import (
    admittance_te, admittance_tm, ensure_dir, load_instrument,
    local_continuity_residual, local_rt_from_admittance, write_rows_csv,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="results/F_forward")
    ap.add_argument("--fig_dir", default="figures/F_forward")
    ap.add_argument("--instrument_config", default="configs/instrument_config.json")
    ap.add_argument("--k_min", type=float, default=1e-3)
    ap.add_argument("--k_max", type=float, default=5.0)
    ap.add_argument("--nk", type=int, default=160)
    args = ap.parse_args()

    out_dir = ensure_dir(args.out_dir)
    fig_dir = ensure_dir(args.fig_dir)
    freqs, _, _ = load_instrument(args.instrument_config)
    k = np.logspace(np.log10(args.k_min), np.log10(args.k_max), args.nk)

    # Two-layer TI contrast cases: rhoh1/a1 -> rhoh2/a2.
    cases = [
        ("weak", 10.0, 1.0, 15.0, 1.2),
        ("moderate", 10.0, 1.0, 30.0, 2.0),
        ("strong", 5.0, 1.0, 60.0, 3.0),
    ]
    rows = []
    curve_rows = []
    for name, rho1, a1, rho2, a2 in cases:
        sh1, sv1 = 1.0 / rho1, a1 / rho1
        sh2, sv2 = 1.0 / rho2, a2 / rho2
        for f in freqs:
            for mode in ("TE", "TM"):
                if mode == "TE":
                    Y1 = admittance_te(f, k, sh1)
                    Y2 = admittance_te(f, k, sh2)
                else:
                    Y1 = admittance_tm(f, k, sh1, sv1)
                    Y2 = admittance_tm(f, k, sh2, sv2)
                R, T = local_rt_from_admittance(Y1, Y2)
                resid = local_continuity_residual(Y1, Y2, R, T)
                rows.append({
                    "test": "F2_local_RT_coefficients",
                    "contrast_case": name,
                    "mode": mode,
                    "freq_hz": float(f),
                    "rho1_ohmm": rho1,
                    "a1": a1,
                    "rho2_ohmm": rho2,
                    "a2": a2,
                    "max_continuity_residual": float(np.max(resid)),
                    "median_continuity_residual": float(np.median(resid)),
                    "max_abs_R": float(np.max(np.abs(R))),
                    "median_abs_R": float(np.median(np.abs(R))),
                    "pass_continuity": bool(np.max(resid) < 1e-10),
                })
                # Track a representative k around 0.2 1/m.
                ik = int(np.argmin(np.abs(k - 0.2)))
                curve_rows.append({
                    "contrast_case": name,
                    "mode": mode,
                    "freq_hz": float(f),
                    "abs_R_k0p2": float(np.abs(R[ik])),
                    "residual_k0p2": float(resid[ik]),
                })

    write_rows_csv(out_dir / "F2_local_coefficients_summary.csv", rows)
    write_rows_csv(out_dir / "F2_local_coefficients_curves.csv", curve_rows)

    # Figure 1: |R| vs frequency at k≈0.2.
    for mode in ("TE", "TM"):
        plt.figure(figsize=(7, 4.5))
        for name, *_ in cases:
            sub = [r for r in curve_rows if r["contrast_case"] == name and r["mode"] == mode]
            xs = [r["freq_hz"] / 1000.0 for r in sub]
            ys = [r["abs_R_k0p2"] for r in sub]
            plt.plot(xs, ys, marker="o", label=name)
        plt.xlabel("Frequency (kHz)")
        plt.ylabel("|R|")
        plt.title(f"F2 local reflection coefficient ({mode}, k≈0.2 1/m)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(fig_dir / f"F2_01_local_R_vs_frequency_{mode}.png", dpi=220)
        plt.close()

    # Figure 2: continuity residual distribution.
    plt.figure(figsize=(7, 4.5))
    vals = [float(r["max_continuity_residual"]) for r in rows]
    plt.hist(np.log10(np.maximum(vals, 1e-30)), bins=30)
    plt.xlabel("log10(max continuity residual)")
    plt.ylabel("Count")
    plt.title("F2 local coefficient continuity residual")
    plt.tight_layout()
    plt.savefig(fig_dir / "F2_02_local_continuity_residual.png", dpi=220)
    plt.close()

    print("Wrote", out_dir / "F2_local_coefficients_summary.csv")
    print("F2 max continuity residual:", max(float(r["max_continuity_residual"]) for r in rows))


if __name__ == "__main__":
    main()
