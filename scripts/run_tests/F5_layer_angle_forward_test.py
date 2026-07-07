#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""F5: 5--10 layer and 0--90 degree angle forward validation.

This test directly addresses the contract forward-validation requirement for
multiple layer numbers and borehole/formation angle conditions. For each 5--10
layer model and each inclination angle, it computes the actual instrument
frequency-offset forward response and checks single-model vs batch-model GPU
consistency, finite response ratio and response continuity along the tool path.
"""
from __future__ import annotations

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np

from F_forward_common import (
    CHANNELS, build_geometry, conductivity_from_rho_a, ensure_dir, load_instrument,
    load_layer_model, max_rel_abs, select_valid, write_rows_csv,
)
from lwdem.GRC_H_3nd_cuda_numba import forward_3t3r_cuda, forward_3t3r_cuda_model_batch


def continuity_metric_lnamp(H_valid: np.ndarray) -> float:
    # H_valid shape: Nz, Nvalid, Nc
    ln = np.log(np.maximum(np.abs(H_valid), 1e-300))
    d1 = np.diff(ln, axis=0)
    return float(np.nanpercentile(np.abs(d1), 99.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="results/F_forward")
    ap.add_argument("--fig_dir", default="figures/F_forward")
    ap.add_argument("--instrument_config", default="configs/instrument_config.json")
    ap.add_argument("--layers", default="5,6,7,8,9,10")
    ap.add_argument("--angles", default="0,30,60,90")
    ap.add_argument("--formation_theta_deg", type=float, default=10.0)
    ap.add_argument("--threads_per_block", type=int, default=128)
    args = ap.parse_args()

    out_dir = ensure_dir(args.out_dir)
    fig_dir = ensure_dir(args.fig_dir)
    freqs, offsets, valid_mask = load_instrument(args.instrument_config)
    layers = [int(x.strip().replace("L", "")) for x in args.layers.split(",") if x.strip()]
    angles = [float(x.strip()) for x in args.angles.split(",") if x.strip()]

    rows = []
    response_norm = {}
    saved_curves = {}
    for L in layers:
        m = load_layer_model(L)
        sigma_h, sigma_v = conductivity_from_rho_a(m["rhoh_true"], m["a_true"])
        zb = np.asarray(m["zb_true"], dtype=float)
        for ang in angles:
            geom = build_geometry(freqs, offsets, well_incl_deg=ang)
            t0 = time.perf_counter()
            Hs = forward_3t3r_cuda(
                freqs_hz=freqs, zT_user=geom["z_meas"], xR_user=geom["xR"], zR_user=geom["zR"], well_incl_rad=geom["well_incl_rad"],
                sigma_h=sigma_h, sigma_v=sigma_v, interfaces_z_user=zb, theta_form_rad=np.deg2rad(args.formation_theta_deg),
                threads_per_block=args.threads_per_block,
            )
            ts = time.perf_counter() - t0
            t1 = time.perf_counter()
            Hb = forward_3t3r_cuda_model_batch(
                freqs_hz=freqs, zT_user=geom["z_meas"], xR_user=geom["xR"], zR_user=geom["zR"], well_incl_rad=geom["well_incl_rad"],
                sigma_h_batch=sigma_h.reshape(1, -1), sigma_v_batch=sigma_v.reshape(1, -1), interfaces_z_user_batch=zb.reshape(1, -1),
                theta_form_rad_batch=[np.deg2rad(args.formation_theta_deg)], threads_per_block=args.threads_per_block,
            )[0]
            tb = time.perf_counter() - t1
            Hsv = select_valid(Hs, valid_mask)
            Hbv = select_valid(Hb, valid_mask)
            max_rel, med_rel, max_abs = max_rel_abs(Hbv, Hsv)
            finite_ratio = float(np.isfinite(Hsv.real).mean() * np.isfinite(Hsv.imag).mean())
            cont = continuity_metric_lnamp(Hsv)
            norm = float(np.sqrt(np.mean(np.abs(Hsv) ** 2)))
            response_norm[(L, ang)] = norm
            rows.append({
                "test": "F5_layer_angle_forward_validation",
                "nlayer": L,
                "well_incl_deg": ang,
                "formation_theta_deg": args.formation_theta_deg,
                "valid_pairs": int(valid_mask.sum()),
                "single_batch_max_rel": max_rel,
                "single_batch_median_rel": med_rel,
                "single_batch_max_abs": max_abs,
                "finite_ratio": finite_ratio,
                "lnamp_continuity_p99": cont,
                "response_rms_norm": norm,
                "single_time_s": ts,
                "batch_time_s": tb,
                "pass_single_batch": bool(max_rel < 1e-10),
                "pass_finite": bool(finite_ratio > 0.999999),
            })
            if L == max(layers) and ang in (0.0, 30.0, 60.0, 90.0):
                saved_curves[ang] = (geom["z_meas"].copy(), Hs.copy())

    write_rows_csv(out_dir / "F5_layer_angle_forward_summary.csv", rows)

    # Figure 1: single-vs-batch max relative error heatmap.
    mat = np.full((len(layers), len(angles)), np.nan)
    for r in rows:
        i = layers.index(int(r["nlayer"]))
        j = angles.index(float(r["well_incl_deg"]))
        mat[i, j] = np.log10(max(float(r["single_batch_max_rel"]), 1e-30))
    plt.figure(figsize=(7, 4.8))
    im = plt.imshow(mat, aspect="auto")
    plt.colorbar(im, label="log10(max relative difference)")
    plt.xticks(np.arange(len(angles)), [f"{a:.0f}°" for a in angles])
    plt.yticks(np.arange(len(layers)), [f"{L}L" for L in layers])
    plt.xlabel("Well inclination")
    plt.ylabel("Layer number")
    plt.title("F5 single-batch forward consistency")
    plt.tight_layout()
    plt.savefig(fig_dir / "F5_01_layer_angle_consistency_heatmap.png", dpi=220)
    plt.close()

    # Figure 2: response norm versus angle.
    plt.figure(figsize=(7, 4.5))
    for L in layers:
        plt.plot(angles, [response_norm[(L, a)] for a in angles], marker="o", label=f"{L}L")
    plt.xlabel("Well inclination (degree)")
    plt.ylabel("RMS response norm")
    plt.title("F5 response norm by layer number and angle")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "F5_02_response_norm_vs_angle.png", dpi=220)
    plt.close()

    # Figure 3: representative TzRz curves for 10L at four angles.
    jf = int(np.argmin(np.abs(freqs - 24000.0)))
    ir = int(np.argmin(np.abs(offsets - 20.0)))
    ch = CHANNELS.index("TzRz")
    plt.figure(figsize=(7, 4.5))
    for ang, (z, H) in saved_curves.items():
        plt.plot(z, np.log(np.maximum(np.abs(H[:, jf, ir, ch]), 1e-300)), label=f"{ang:.0f}°")
    plt.xlabel("Tool depth z (m)")
    plt.ylabel("ln|H|")
    plt.title("F5 representative 10L TzRz response by angle")
    plt.legend(title="Inclination")
    plt.tight_layout()
    plt.savefig(fig_dir / "F5_03_10L_TzRz_by_angle.png", dpi=220)
    plt.close()

    print("Wrote", out_dir / "F5_layer_angle_forward_summary.csv")
    print("F5 max single-batch relative difference:", max(float(r["single_batch_max_rel"]) for r in rows))
    print("F5 min finite ratio:", min(float(r["finite_ratio"]) for r in rows))


if __name__ == "__main__":
    main()
