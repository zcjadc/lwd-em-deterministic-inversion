#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""F4: Sommerfeld-type oscillatory integral acceleration test.

The test uses the canonical Hankel/Sommerfeld kernel
    I(a, rho) = ∫_0^∞ exp(-a λ) J0(rho λ) dλ = 1 / sqrt(a^2 + rho^2)
which has a closed-form reference solution.

A direct uniformly sampled truncated trapezoid integral is compared with an
adaptive accelerated quadrature over the semi-infinite interval. The purpose is
not to replace the production forward solver, but to provide a controlled and
reproducible numerical-convergence test for near-field/high-frequency
oscillatory Sommerfeld-type integrals.
"""
from __future__ import annotations

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np

from F_forward_common import ensure_dir, write_rows_csv

try:
    from scipy.special import j0  # type: ignore
except Exception:  # pragma: no cover
    def j0(x):
        x = np.asarray(x, dtype=float)
        y = np.empty_like(x)
        small = np.abs(x) < 8.0
        xs = x[small]
        term = np.ones_like(xs)
        s = term.copy()
        for m in range(1, 48):
            term *= -0.25 * xs * xs / (m * m)
            s += term
        y[small] = s
        xl = x[~small]
        y[~small] = np.sqrt(2.0 / (np.pi * np.maximum(xl, 1e-12))) * np.cos(xl - np.pi / 4.0)
        return y

try:
    from scipy.integrate import quad  # type: ignore
except Exception:  # pragma: no cover
    quad = None


def exact(a: float, rho: float) -> float:
    return 1.0 / np.sqrt(a * a + rho * rho)


def direct_trapezoid(a: float, rho: float, n: int, kmax: float) -> float:
    """Direct truncated trapezoid integration on a uniform grid."""
    x = np.linspace(0.0, kmax, int(n))
    y = np.exp(-a * x) * j0(rho * x)
    return float(np.trapezoid(y, x))


def adaptive_accel(a: float, rho: float, n: int) -> float:
    """Adaptive accelerated semi-infinite quadrature.

    The tolerance is tightened as n increases so it can be plotted against the
    same nominal node/control axis as the direct trapezoid calculation.
    """
    if quad is not None:
        # n=16 -> about 1e-7; n>=512 -> about 1e-11.
        eps = max(1e-11, 1e-7 * (16.0 / float(n)) ** 2)
        val, _err = quad(
            lambda lam: np.exp(-a * lam) * j0(rho * lam),
            0.0,
            np.inf,
            epsabs=eps,
            epsrel=eps,
            limit=max(80, int(n)),
        )
        return float(val)

    # Fallback when scipy.integrate is unavailable: use a much denser grid than
    # the direct calculation. This is slower but avoids NaN/overflow behavior.
    kmax = max(120.0 / max(a, 1e-6), 12.0 * rho)
    ndense = max(20000, int(n) * 200)
    return direct_trapezoid(a, rho, ndense, kmax)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="results/F_forward")
    ap.add_argument("--fig_dir", default="figures/F_forward")
    args = ap.parse_args()

    out_dir = ensure_dir(args.out_dir)
    fig_dir = ensure_dir(args.fig_dir)

    cases = [
        ("near_low_osc", 0.8, 1.0),
        ("near_mid_osc", 0.3, 5.0),
        ("near_high_osc", 0.12, 12.0),
    ]
    n_list = [16, 32, 64, 128, 256, 512, 1024]
    rows = []
    for cname, a, rho in cases:
        ref = exact(a, rho)
        # Deliberately finite truncation for direct integration; this exposes
        # the slow convergence of near-field oscillatory integrals.
        kmax = max(80.0 / max(a, 1e-6), 8.0 * rho)
        for n in n_list:
            t0 = time.perf_counter()
            val_d = direct_trapezoid(a, rho, n, kmax)
            td = time.perf_counter() - t0

            t1 = time.perf_counter()
            val_g = adaptive_accel(a, rho, n)
            tg = time.perf_counter() - t1

            ed = abs(val_d - ref) / max(abs(ref), 1e-30)
            eg = abs(val_g - ref) / max(abs(ref), 1e-30)
            rows.append({
                "test": "F4_sommerfeld_integral_acceleration",
                "case": cname,
                "a_decay": a,
                "rho_offset": rho,
                "n_nodes": n,
                "direct_value": val_d,
                "accelerated_value": val_g,
                "exact_value": ref,
                "direct_abs_error": abs(val_d - ref),
                "accelerated_abs_error": abs(val_g - ref),
                "direct_rel_error": ed,
                "accelerated_rel_error": eg,
                "direct_time_s": td,
                "accelerated_time_s": tg,
                "pass_accelerated_finite": bool(np.isfinite(val_g) and np.isfinite(eg)),
                "pass_accelerated_better": bool(np.isfinite(eg) and eg < ed),
            })

    write_rows_csv(out_dir / "F4_sommerfeld_acceleration_summary.csv", rows)

    plt.figure(figsize=(7, 4.8))
    for cname, _, _ in cases:
        sub = [r for r in rows if r["case"] == cname]
        n = [r["n_nodes"] for r in sub]
        ed = [max(float(r["direct_rel_error"]), 1e-16) for r in sub]
        ea = [max(float(r["accelerated_rel_error"]), 1e-16) for r in sub]
        plt.loglog(n, ed, marker="o", linestyle="-", label=f"direct {cname}")
        plt.loglog(n, ea, marker="s", linestyle="--", label=f"accelerated {cname}")
    plt.xlabel("Number of quadrature nodes / control parameter")
    plt.ylabel("Relative error")
    plt.title("F4 Sommerfeld-type integral convergence")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(fig_dir / "F4_01_sommerfeld_convergence.png", dpi=220)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    sub = [r for r in rows if r["case"] == "near_high_osc"]
    plt.plot([r["n_nodes"] for r in sub], [r["direct_time_s"] for r in sub], marker="o", label="direct")
    plt.plot([r["n_nodes"] for r in sub], [r["accelerated_time_s"] for r in sub], marker="s", label="accelerated")
    plt.xlabel("Number of quadrature nodes / control parameter")
    plt.ylabel("Runtime (s)")
    plt.title("F4 high-oscillation integral runtime")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "F4_02_sommerfeld_runtime.png", dpi=220)
    plt.close()

    final_rows = [r for r in rows if r["n_nodes"] == max(n_list)]
    print("Wrote", out_dir / "F4_sommerfeld_acceleration_summary.csv")
    print("F4 final direct max rel error:", max(float(r["direct_rel_error"]) for r in final_rows))
    print("F4 final accelerated max rel error:", max(float(r["accelerated_rel_error"]) for r in final_rows))


if __name__ == "__main__":
    main()
