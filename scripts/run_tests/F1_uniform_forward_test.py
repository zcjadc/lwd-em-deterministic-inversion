#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""F1: uniform uniaxial anisotropic medium forward validation.

Test design:
1) A true one-layer uniform anisotropic model is compared with an artificially
   layered model in which all layers have identical conductivities. The two
   responses should be numerically identical up to floating-point differences.
2) The same artificial layered model is evaluated through single-model and
   batch-model GPU forward paths to verify consistency of the calculation path
   used by finite-difference sensitivity construction.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from F_forward_common import (
    CHANNELS, build_geometry, conductivity_from_rho_a, ensure_dir, load_instrument,
    max_rel_abs, rel_error, select_valid, write_rows_csv,
)
from lwdem.GRC_H_3nd_cuda_numba import forward_3t3r_cuda, forward_3t3r_cuda_model_batch


def nearest_pair(freqs, offsets, valid_mask, f_target, r_target):
    valid = np.argwhere(valid_mask)
    score = [(abs(freqs[i] - f_target) / max(f_target, 1.0) + abs(offsets[j] - r_target) / max(r_target, 1.0), i, j) for i, j in valid]
    _, i, j = sorted(score)[0]
    return int(i), int(j)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="results/F_forward")
    ap.add_argument("--fig_dir", default="figures/F_forward")
    ap.add_argument("--instrument_config", default="configs/instrument_config.json")
    ap.add_argument("--rhoh", type=float, default=20.0)
    ap.add_argument("--anisotropy", type=float, default=1.8)
    ap.add_argument("--well_incl_deg", type=float, default=60.0)
    ap.add_argument("--theta_deg", type=float, default=10.0)
    ap.add_argument("--threads_per_block", type=int, default=128)
    args = ap.parse_args()

    out_dir = ensure_dir(args.out_dir)
    fig_dir = ensure_dir(args.fig_dir)
    freqs, offsets, valid_mask = load_instrument(args.instrument_config)
    geom = build_geometry(freqs, offsets, well_incl_deg=args.well_incl_deg)

    # One-layer reference and equivalent five-layer model.
    sigma_h_1, sigma_v_1 = conductivity_from_rho_a([args.rhoh], [args.anisotropy])
    sigma_h_5, sigma_v_5 = conductivity_from_rho_a([args.rhoh] * 5, [args.anisotropy] * 5)
    zb_1 = np.asarray([], dtype=float)
    zb_5 = np.asarray([-16.0, -8.0, 0.0, 12.0], dtype=float)

    t0 = time.perf_counter()
    H1 = forward_3t3r_cuda(
        freqs_hz=freqs, zT_user=geom["z_meas"], xR_user=geom["xR"], zR_user=geom["zR"], well_incl_rad=geom["well_incl_rad"],
        sigma_h=sigma_h_1, sigma_v=sigma_v_1, interfaces_z_user=zb_1, theta_form_rad=np.deg2rad(args.theta_deg),
        threads_per_block=args.threads_per_block,
    )
    t1 = time.perf_counter()
    H5 = forward_3t3r_cuda(
        freqs_hz=freqs, zT_user=geom["z_meas"], xR_user=geom["xR"], zR_user=geom["zR"], well_incl_rad=geom["well_incl_rad"],
        sigma_h=sigma_h_5, sigma_v=sigma_v_5, interfaces_z_user=zb_5, theta_form_rad=np.deg2rad(args.theta_deg),
        threads_per_block=args.threads_per_block,
    )
    t2 = time.perf_counter()
    Hb = forward_3t3r_cuda_model_batch(
        freqs_hz=freqs, zT_user=geom["z_meas"], xR_user=geom["xR"], zR_user=geom["zR"], well_incl_rad=geom["well_incl_rad"],
        sigma_h_batch=sigma_h_5.reshape(1, -1), sigma_v_batch=sigma_v_5.reshape(1, -1), interfaces_z_user_batch=zb_5.reshape(1, -1),
        theta_form_rad_batch=[np.deg2rad(args.theta_deg)], threads_per_block=args.threads_per_block,
    )[0]
    t3 = time.perf_counter()

    H1v = select_valid(H1, valid_mask)
    H5v = select_valid(H5, valid_mask)
    Hbv = select_valid(Hb, valid_mask)
    max_rel_eq, med_rel_eq, max_abs_eq = max_rel_abs(H5v, H1v)
    max_rel_batch, med_rel_batch, max_abs_batch = max_rel_abs(Hbv, H5v)

    rows = [{
        "test": "F1_uniform_equivalent_and_batch_forward",
        "rhoh_ohmm": args.rhoh,
        "anisotropy": args.anisotropy,
        "well_incl_deg": args.well_incl_deg,
        "theta_deg": args.theta_deg,
        "valid_pairs": int(valid_mask.sum()),
        "uniform_1L_vs_artificial_5L_max_rel": max_rel_eq,
        "uniform_1L_vs_artificial_5L_median_rel": med_rel_eq,
        "uniform_1L_vs_artificial_5L_max_abs": max_abs_eq,
        "single_vs_batch_5L_max_rel": max_rel_batch,
        "single_vs_batch_5L_median_rel": med_rel_batch,
        "single_vs_batch_5L_max_abs": max_abs_batch,
        "time_1L_s": t1 - t0,
        "time_5L_single_s": t2 - t1,
        "time_5L_batch_s": t3 - t2,
        "pass_equivalent": max_rel_eq < 1e-8,
        "pass_single_batch": max_rel_batch < 1e-10,
    }]
    write_rows_csv(out_dir / "F1_uniform_forward_summary.csv", rows)

    # Figure 1: relative error histogram.
    err = rel_error(H5v, H1v).ravel()
    plt.figure(figsize=(7, 4.5))
    plt.hist(np.log10(np.maximum(err, 1e-30)), bins=50)
    plt.xlabel("log10(relative error)")
    plt.ylabel("Count")
    plt.title("F1 uniform equivalent-layer forward error")
    plt.tight_layout()
    plt.savefig(fig_dir / "F1_01_uniform_equivalent_error_hist.png", dpi=220)
    plt.close()

    # Figure 2: representative TzRz ln|H| curve for 1L vs equivalent 5L.
    jf, ir = nearest_pair(freqs, offsets, valid_mask, 24000.0, 20.0)
    ch = CHANNELS.index("TzRz")
    plt.figure(figsize=(7, 4.5))
    plt.plot(geom["z_meas"], np.log(np.abs(H1[:, jf, ir, ch])), label="1-layer uniform")
    plt.plot(geom["z_meas"], np.log(np.abs(H5[:, jf, ir, ch])), "--", label="equivalent 5-layer")
    plt.xlabel("Tool depth z (m)")
    plt.ylabel("ln|H|")
    plt.title(f"F1 TzRz response, {freqs[jf]/1000:.0f} kHz, {offsets[ir]:.0f} m")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "F1_02_uniform_TzRz_response.png", dpi=220)
    plt.close()

    print("Wrote", out_dir / "F1_uniform_forward_summary.csv")
    print("F1 max relative error, equivalent 1L vs 5L:", max_rel_eq)
    print("F1 max relative error, single vs batch:", max_rel_batch)


if __name__ == "__main__":
    main()
