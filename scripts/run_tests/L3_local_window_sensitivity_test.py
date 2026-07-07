#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from L_local_strategy_common import (
    active_mask_from_sets, build_geometry, ensure_dir, load_instrument, make_observation,
    masked_lm_invert, two_stage_local_invert, model_metrics, scenario_thin_interbed, write_csv,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="results/L_local")
    ap.add_argument("--fig_dir", default="figures/L_local")
    ap.add_argument("--noise_ln_sigma", type=float, default=0.03)
    ap.add_argument("--noise_phase_deg", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=3303)
    ap.add_argument("--max_iter", type=int, default=4)
    ap.add_argument("--nz", type=int, default=81)
    args = ap.parse_args()

    out_dir = ensure_dir(args.out_dir)
    fig_dir = ensure_dir(args.fig_dir)
    freqs, offsets, mask = load_instrument()
    geom = build_geometry(offsets, nz=args.nz, well_incl_deg=60.0)
    true, prior, target_layers, target_zb = scenario_thin_interbed()
    L = len(true["rhoh"])
    obs = make_observation(freqs, offsets, geom, mask, true, noise_ln_sigma=args.noise_ln_sigma, noise_phase_deg=args.noise_phase_deg, seed=args.seed)

    windows = {
        "narrow_core": ([5], [4, 5]),
        "recommended_interval": ([4, 5, 6], [3, 4, 5, 6]),
        "wide_interval": ([3, 4, 5, 6, 7], [2, 3, 4, 5, 6, 7]),
    }
    rows = []
    for label, (layers, zbs) in windows.items():
        amask = active_mask_from_sets(L, rho_layers=layers, a_layers=layers, zb_indices=zbs, theta=False)
        est = two_stage_local_invert(prior, amask, freqs, offsets, geom, mask, obs, coarse_iter=2, local_iter=max(args.max_iter, 6), lam0=1.0)
        met = model_metrics(est, true, local_layers=target_layers, local_zb=target_zb)
        row = {
            "test_id": "L3",
            "scenario": "local_window_sensitivity_high_noise",
            "strategy": label,
            "active_layers": ",".join(map(str, layers)),
            "active_zb": ",".join(map(str, zbs)),
            "active_params": est["n_active"],
            "n_forward": est["n_forward"],
            "elapsed_s": est["elapsed_s"],
            "phi_initial": est["phi_initial"],
            "phi_final": est["phi_final"],
            "phi_drop_pct": est["phi_drop_pct"],
            **met,
        }
        row["status"] = "PASS" if (row["local_rho_mape_pct"] < 20.0 and row["local_zb_mae_m"] < 2.0 and row["phi_drop_pct"] > 15.0) else "CHECK"
        rows.append(row)
    write_csv(out_dir / "L3_local_window_summary.csv", rows)

    x = np.arange(len(rows))
    labels = [r["strategy"].replace("_", "\n") for r in rows]
    plt.figure(figsize=(7.0, 4.2))
    plt.bar(x - 0.25, [r["local_rho_mape_pct"] for r in rows], width=0.25, label="Local rho MAPE (%)")
    plt.bar(x, [r["local_zb_mae_m"] for r in rows], width=0.25, label="Local zb MAE (m)")
    plt.bar(x + 0.25, [r["elapsed_s"] for r in rows], width=0.25, label="Elapsed (s)")
    plt.xticks(x, labels, fontsize=8)
    plt.ylabel("Value")
    plt.title("L3 active-window sensitivity")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "L3_01_window_sensitivity_metrics.png", dpi=220)
    plt.close()

    plt.figure(figsize=(6.2, 4.2))
    plt.plot([r["active_params"] for r in rows], [r["local_rho_mape_pct"] for r in rows], marker="o", label="Local rho MAPE (%)")
    plt.plot([r["active_params"] for r in rows], [r["local_zb_mae_m"] for r in rows], marker="o", label="Local zb MAE (m)")
    plt.xlabel("Number of active parameters")
    plt.ylabel("Error")
    plt.title("L3 error versus active-parameter number")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "L3_02_error_vs_active_params.png", dpi=220)
    plt.close()

    print("Wrote", out_dir / "L3_local_window_summary.csv")
    for r in rows:
        print("L3", r["strategy"], "active=", r["active_params"], "local_rho=", r["local_rho_mape_pct"], "local_zb=", r["local_zb_mae_m"], "elapsed=", r["elapsed_s"], r["status"])


if __name__ == "__main__":
    main()
