#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from L_local_strategy_common import (
    active_mask_from_sets, active_mask_global, build_geometry, ensure_dir, load_instrument,
    make_observation, masked_lm_invert, two_stage_local_invert, model_metrics, scenario_thin_interbed, step_xy_from_interfaces, write_csv,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="results/L_local")
    ap.add_argument("--fig_dir", default="figures/L_local")
    ap.add_argument("--noise_ln_sigma", type=float, default=0.01)
    ap.add_argument("--noise_phase_deg", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1101)
    ap.add_argument("--max_iter", type=int, default=4)
    ap.add_argument("--nz", type=int, default=81)
    args = ap.parse_args()

    out_dir = ensure_dir(args.out_dir)
    fig_dir = ensure_dir(args.fig_dir)
    freqs, offsets, mask = load_instrument()
    geom = build_geometry(offsets, nz=args.nz, well_incl_deg=60.0)
    true, prior, local_layers, local_zb = scenario_thin_interbed()
    L = len(true["rhoh"])
    obs = make_observation(freqs, offsets, geom, mask, true, noise_ln_sigma=args.noise_ln_sigma, noise_phase_deg=args.noise_phase_deg, seed=args.seed)

    local_mask = active_mask_from_sets(L, rho_layers=local_layers, a_layers=local_layers, zb_indices=local_zb, theta=False)
    strategies = {
        "global_all_parameters": ("single", active_mask_global(L)),
        "local_selected_interval": ("single", local_mask),
        "two_stage_local_refinement": ("two_stage", local_mask),
    }
    rows = []
    outputs = {}
    for name, (stype, amask) in strategies.items():
        if stype == "two_stage":
            est = two_stage_local_invert(prior, amask, freqs, offsets, geom, mask, obs, coarse_iter=2, local_iter=max(args.max_iter, 6), lam0=1.0)
        else:
            est = masked_lm_invert(prior, amask, freqs, offsets, geom, mask, obs, max_iter=args.max_iter, lam0=1.0)
        met = model_metrics(est, true, local_layers=local_layers, local_zb=local_zb)
        row = {
            "test_id": "L1",
            "scenario": "thin_interbed",
            "strategy": name,
            "active_params": est["n_active"],
            "n_forward": est["n_forward"],
            "elapsed_s": est["elapsed_s"],
            "phi_initial": est["phi_initial"],
            "phi_final": est["phi_final"],
            "phi_drop_pct": est["phi_drop_pct"],
            **met,
        }
        row["status"] = "PASS" if (row["local_rho_mape_pct"] < 15.0 and row["local_zb_mae_m"] < 1.5 and row["phi_drop_pct"] > 20.0) else "CHECK"
        rows.append(row)
        outputs[name] = est
    write_csv(out_dir / "L1_thin_interbed_summary.csv", rows)

    # Figure 1: rho model comparison.
    plt.figure(figsize=(6.2, 5.0))
    for label, model, ls in [("True", true, "-"), ("Prior", prior, "--")]:
        x, y = step_xy_from_interfaces(model["zb"], model["rhoh"])
        plt.plot(x, y, ls, label=label)
    for name, est in outputs.items():
        x, y = step_xy_from_interfaces(est["zb"], est["rhoh"])
        plt.plot(x, y, label=name.replace("_", " "))
    plt.gca().invert_yaxis()
    plt.xlabel("Horizontal resistivity (ohm m)")
    plt.ylabel("Depth coordinate (m)")
    plt.title("L1 thin-interbed model recovery")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "L1_01_thin_interbed_rho_recovery.png", dpi=220)
    plt.close()

    # Figure 2: objective histories.
    plt.figure(figsize=(6.2, 4.2))
    for name, est in outputs.items():
        plt.plot(np.arange(len(est["history"])), est["history"], marker="o", label=name.replace("_", " "))
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("Objective function")
    plt.title("L1 objective reduction")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "L1_02_thin_interbed_objective.png", dpi=220)
    plt.close()

    # Figure 3: strategy metrics.
    labels = [r["strategy"].replace("_", "\n") for r in rows]
    x = np.arange(len(rows))
    plt.figure(figsize=(6.2, 4.2))
    plt.bar(x - 0.2, [r["local_rho_mape_pct"] for r in rows], width=0.4, label="Local rho MAPE (%)")
    plt.bar(x + 0.2, [r["local_zb_mae_m"] for r in rows], width=0.4, label="Local zb MAE (m)")
    plt.xticks(x, labels, fontsize=8)
    plt.ylabel("Error")
    plt.title("L1 local-interval recovery error")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "L1_03_thin_interbed_error_compare.png", dpi=220)
    plt.close()

    print("Wrote", out_dir / "L1_thin_interbed_summary.csv")
    for r in rows:
        print("L1", r["strategy"], "local_rho=", r["local_rho_mape_pct"], "local_zb=", r["local_zb_mae_m"], "elapsed=", r["elapsed_s"], r["status"])


if __name__ == "__main__":
    main()
