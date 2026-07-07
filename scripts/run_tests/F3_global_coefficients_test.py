#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""F3: horizontal layered-medium global reflection/transmission coefficient test.

The test compares a stable recursive input-admittance calculation with a direct
transfer-matrix calculation for representative 3-, 5- and 10-layer models. The
comparison validates the algebraic consistency of global reflection/transmission
coefficient propagation in layered TI media.
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from F_forward_common import (
    ensure_dir, load_instrument, local_rt_from_admittance, matrix_input_admittance,
    stable_input_admittance, admittance_te, admittance_tm, write_rows_csv,
)


def model_stack(nlayer: int):
    if nlayer == 3:
        rho = np.array([8.0, 25.0, 12.0])
        a = np.array([1.0, 1.8, 1.0])
        th = np.array([6.0, 8.0])
    elif nlayer == 5:
        rho = np.array([5.0, 12.0, 30.0, 18.0, 40.0])
        a = np.array([1.0, 1.2, 2.0, 1.5, 1.0])
        th = np.array([4.0, 6.0, 5.0, 8.0])
    elif nlayer == 10:
        rho = np.array([4, 6, 8, 12, 17, 24, 34, 26, 36, 42], dtype=float)
        a = np.array([1.0, 1.1, 1.2, 1.5, 1.8, 2.0, 2.4, 1.6, 1.2, 1.0])
        th = np.array([5, 5, 5, 5, 5, 5, 5, 5, 5], dtype=float)
    else:
        raise ValueError(nlayer)
    sh = 1.0 / rho
    sv = a / rho
    return sh, sv, th


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="results/F_forward")
    ap.add_argument("--fig_dir", default="figures/F_forward")
    ap.add_argument("--instrument_config", default="configs/instrument_config.json")
    ap.add_argument("--k", type=float, default=0.2)
    ap.add_argument("--nk", type=int, default=120)
    args = ap.parse_args()

    out_dir = ensure_dir(args.out_dir)
    fig_dir = ensure_dir(args.fig_dir)
    freqs, _, _ = load_instrument(args.instrument_config)
    k = np.logspace(-3, 0.7, args.nk)
    k_rep = np.asarray([args.k], dtype=float)

    rows = []
    curve_rows = []
    for nl in (3, 5, 10):
        sh, sv, th = model_stack(nl)
        for f in freqs:
            for mode in ("TE", "TM"):
                Yin_rec = stable_input_admittance(f, k, sh, sv, th, mode=mode)
                Yin_mat = matrix_input_admittance(f, k, sh, sv, th, mode=mode)
                rel = np.abs(Yin_rec - Yin_mat) / np.maximum(np.abs(Yin_mat), 1e-30)

                # Reflection coefficient relative to an upper reference half-space.
                if mode == "TE":
                    Y0 = admittance_te(f, k_rep, sh[0])
                    Yin_rep = stable_input_admittance(f, k_rep, sh, sv, th, mode=mode)
                else:
                    Y0 = admittance_tm(f, k_rep, sh[0], sv[0])
                    Yin_rep = stable_input_admittance(f, k_rep, sh, sv, th, mode=mode)
                R, _ = local_rt_from_admittance(Y0, Yin_rep)

                rows.append({
                    "test": "F3_global_layered_coefficients",
                    "nlayer": nl,
                    "mode": mode,
                    "freq_hz": float(f),
                    "max_recursive_vs_matrix_rel": float(np.max(rel)),
                    "median_recursive_vs_matrix_rel": float(np.median(rel)),
                    "abs_R_k0p2": float(np.abs(R[0])),
                    "pass_recursive_matrix": bool(np.max(rel) < 1e-8),
                })
                curve_rows.append({
                    "nlayer": nl,
                    "mode": mode,
                    "freq_hz": float(f),
                    "abs_R_k0p2": float(np.abs(R[0])),
                    "max_rel": float(np.max(rel)),
                })

    write_rows_csv(out_dir / "F3_global_coefficients_summary.csv", rows)
    write_rows_csv(out_dir / "F3_global_coefficients_curves.csv", curve_rows)

    for mode in ("TE", "TM"):
        plt.figure(figsize=(7, 4.5))
        for nl in (3, 5, 10):
            sub = [r for r in curve_rows if r["nlayer"] == nl and r["mode"] == mode]
            plt.plot([r["freq_hz"] / 1000.0 for r in sub], [r["abs_R_k0p2"] for r in sub], marker="o", label=f"{nl}-layer")
        plt.xlabel("Frequency (kHz)")
        plt.ylabel("|global R|")
        plt.title(f"F3 global reflection coefficient ({mode}, k≈0.2 1/m)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(fig_dir / f"F3_01_global_R_vs_frequency_{mode}.png", dpi=220)
        plt.close()

    plt.figure(figsize=(7, 4.5))
    vals = [float(r["max_recursive_vs_matrix_rel"]) for r in rows]
    labels = [f"{r['nlayer']}L-{r['mode']}-{int(r['freq_hz']/1000)}k" for r in rows]
    x = np.arange(len(vals))
    plt.bar(x, np.log10(np.maximum(vals, 1e-30)))
    plt.xticks(x, labels, rotation=90, fontsize=7)
    plt.ylabel("log10(max relative difference)")
    plt.title("F3 recursive vs transfer-matrix consistency")
    plt.tight_layout()
    plt.savefig(fig_dir / "F3_02_recursive_matrix_error.png", dpi=220)
    plt.close()

    print("Wrote", out_dir / "F3_global_coefficients_summary.csv")
    print("F3 max recursive-matrix relative difference:", max(float(r["max_recursive_vs_matrix_rel"]) for r in rows))


if __name__ == "__main__":
    main()
