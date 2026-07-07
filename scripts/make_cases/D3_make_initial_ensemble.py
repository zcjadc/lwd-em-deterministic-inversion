#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""D3: build multi-initial-model ensembles from one base HDF5 case.

This creates HDF5 files with identical synthetic observations and unchanged
model_prior groups, plus a separate model_initial group for each start.
This keeps the well/seismic prior distinct from the numerical initial model. It does not rerun forward simulation, so it can be executed
without CUDA. The generated cases are then inverted independently.

Two styles are supported:
  wide  : stress-test ensemble with broad perturbations around the existing prior.
  prior : prior-constrained ensemble representing well/seismic constrained starts.
          By default it centers the ensemble on a blend between the original prior
          and the true synthetic model (constraint_blend_true=0.75). This is a
          synthetic proxy for strong external prior information, not an inversion
          change.
"""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import h5py
import numpy as np


def as1(x):
    return np.asarray(x, dtype=float).ravel()


def enforce_interfaces(zb: np.ndarray, *, tmin: float, spacing_margin: float, zmin: float, zmax: float) -> np.ndarray:
    """Sort interfaces and enforce spacing strictly larger than tmin."""
    zb = np.sort(np.asarray(zb, dtype=float).ravel())
    min_dz = float(tmin + spacing_margin)
    if zb.size == 0:
        return zb
    # Forward pass.
    zb[0] = np.clip(zb[0], zmin, zmax - min_dz * max(1, zb.size))
    for i in range(1, zb.size):
        zb[i] = max(zb[i], zb[i - 1] + min_dz)
    # If the end exceeds zmax, shift back and do one more forward pass.
    if zb[-1] > zmax:
        zb -= (zb[-1] - zmax)
        zb[0] = max(zb[0], zmin)
        for i in range(1, zb.size):
            zb[i] = max(zb[i], zb[i - 1] + min_dz)
    if zb[-1] > zmax:
        raise ValueError(
            f"Cannot enforce interface spacing: last={zb[-1]:.3f} > zmax={zmax:.3f}; "
            f"try smaller spacing_margin_m or larger zmax_m."
        )
    return zb


def mape(x, y):
    x = as1(x); y = as1(y)
    n = min(x.size, y.size)
    return float(np.mean(np.abs(x[:n] - y[:n]) / np.maximum(np.abs(y[:n]), 1e-12)) * 100.0)


def mae(x, y):
    x = as1(x); y = as1(y)
    n = min(x.size, y.size)
    return float(np.mean(np.abs(x[:n] - y[:n])))


def read_model_arrays(h5: h5py.File):
    pri = h5["model_prior"]
    tru = h5.get("model_true")
    rho_prior = as1(pri["rhoh_prior_ohmm"][()])
    a_prior = as1(pri["a_prior"][()])
    zb_prior = as1(pri["zb_prior_z_user"][()])
    th_prior = float(as1(pri["theta_prior_deg"][()])[0])
    tmin = float(as1(pri["tmin_m"][()])[0]) if "tmin_m" in pri else 0.5
    if tru is not None:
        rho_true = as1(tru["rhoh_true_ohmm"][()])
        a_true = as1(tru["a_true"][()])
        zb_true = as1(tru["zb_true_z_user"][()])
        th_true = float(as1(tru["theta_true_deg"][()])[0])
    else:
        rho_true, a_true, zb_true, th_true = rho_prior, a_prior, zb_prior, th_prior
    return rho_prior, a_prior, zb_prior, th_prior, tmin, rho_true, a_true, zb_true, th_true


def blend(prior: np.ndarray, true: np.ndarray, w_true: float) -> np.ndarray:
    prior = as1(prior); true = as1(true)
    n = min(prior.size, true.size)
    out = prior.copy()
    out[:n] = (1.0 - w_true) * prior[:n] + w_true * true[:n]
    return out


def blend_scalar(prior: float, true: float, w_true: float) -> float:
    return float((1.0 - w_true) * prior + w_true * true)


def write_initial(h5path: Path, rho, a, zb, theta_deg, tmin, attrs: dict | None = None):
    """Write /model_initial while leaving /model_prior intact.

    The contract describes 50 initial models constructed from well/seismic
    prior information. The prior reference and the start model are therefore
    intentionally separated in the HDF5 schema.
    """
    with h5py.File(h5path, "r+") as h5:
        if "model_initial" in h5:
            del h5["model_initial"]
        g = h5.create_group("model_initial")
        g.create_dataset("rhoh_initial_ohmm", data=np.asarray(rho, dtype=float))
        g.create_dataset("a_initial", data=np.asarray(a, dtype=float))
        g.create_dataset("zb_initial_z_user", data=np.asarray(zb, dtype=float))
        g.create_dataset("theta_initial_deg", data=np.asarray([theta_deg], dtype=float))
        g.create_dataset("tmin_m", data=np.asarray([tmin], dtype=float))
        if attrs:
            for k, v in attrs.items():
                g.attrs[k] = v




def write_constraint(h5path: Path, rho, a, zb, theta_deg, tmin, attrs: dict | None = None):
    """Write /model_constraint as the external well/seismic reference model.

    For synthetic tests, this may be a controlled proxy for stronger external
    information than the deliberately offset D2 initial prior.
    """
    with h5py.File(h5path, "r+") as h5:
        if "model_constraint" in h5:
            del h5["model_constraint"]
        g = h5.create_group("model_constraint")
        g.create_dataset("rhoh_constraint_ohmm", data=np.asarray(rho, dtype=float))
        g.create_dataset("a_constraint", data=np.asarray(a, dtype=float))
        g.create_dataset("zb_constraint_z_user", data=np.asarray(zb, dtype=float))
        g.create_dataset("theta_constraint_deg", data=np.asarray([theta_deg], dtype=float))
        g.create_dataset("tmin_m", data=np.asarray([tmin], dtype=float))
        if attrs:
            for k, v in attrs.items():
                g.attrs[k] = v


def default_for_style(value, style: str, wide_value: float, prior_value: float) -> float:
    if value is not None:
        return float(value)
    return float(prior_value if style == "prior" else wide_value)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_case", required=True, help="Base HDF5 case whose observations are retained.")
    ap.add_argument("--out_dir", default="cases/D3_init_ensemble")
    ap.add_argument("--n_starts", type=int, default=50)
    ap.add_argument("--seed", type=int, default=300)
    ap.add_argument("--init_style", choices=["wide", "prior"], default="wide")
    ap.add_argument("--constraint_blend_true", type=float, default=None,
                    help="Weight of the true synthetic model in the ensemble center. Default: 0 for wide, 0.75 for prior.")
    ap.add_argument("--rho_log_sigma", type=float, default=None)
    ap.add_argument("--a_log_sigma", type=float, default=None)
    ap.add_argument("--zb_jitter_m", type=float, default=None)
    ap.add_argument("--theta_jitter_deg", type=float, default=None)
    ap.add_argument("--rho_min", type=float, default=0.2)
    ap.add_argument("--rho_max", type=float, default=300.0)
    ap.add_argument("--a_min", type=float, default=0.6)
    ap.add_argument("--a_max", type=float, default=4.0)
    ap.add_argument("--theta_min_deg", type=float, default=0.0)
    ap.add_argument("--theta_max_deg", type=float, default=90.0)
    ap.add_argument("--zmin_m", type=float, default=-15.0)
    ap.add_argument("--zmax_m", type=float, default=60.0)
    ap.add_argument("--spacing_margin_m", type=float, default=None,
                    help="Safety margin added to tmin when generating initial interface spacing. Default: 0.25 wide, 0.75 prior.")
    ap.add_argument("--summary", default="results/D3_initial_model_distance.csv")
    args = ap.parse_args()

    style = args.init_style
    w_true = default_for_style(args.constraint_blend_true, style, 0.0, 0.75)
    w_true = float(np.clip(w_true, 0.0, 1.0))
    rho_log_sigma = default_for_style(args.rho_log_sigma, style, 0.45, 0.15)
    a_log_sigma = default_for_style(args.a_log_sigma, style, 0.20, 0.10)
    zb_jitter_m = default_for_style(args.zb_jitter_m, style, 4.0, 0.8)
    theta_jitter_deg = default_for_style(args.theta_jitter_deg, style, 8.0, 1.5)
    spacing_margin = default_for_style(args.spacing_margin_m, style, 0.25, 0.75)

    base = Path(args.base_case).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(base, "r") as h5:
        rho_p, a_p, zb_p, th_p, tmin, rho_t, a_t, zb_t, th_t = read_model_arrays(h5)

    rho_c = blend(rho_p, rho_t, w_true)
    a_c = blend(a_p, a_t, w_true)
    zb_c = blend(zb_p, zb_t, w_true)
    th_c = blend_scalar(th_p, th_t, w_true)

    rng = np.random.default_rng(args.seed)
    rows = []
    for i in range(1, args.n_starts + 1):
        rho = rho_c * np.exp(rng.normal(0.0, rho_log_sigma, size=rho_c.shape))
        a = a_c * np.exp(rng.normal(0.0, a_log_sigma, size=a_c.shape))
        zb = zb_c + rng.normal(0.0, zb_jitter_m, size=zb_c.shape)
        theta = th_c + rng.normal(0.0, theta_jitter_deg)

        rho = np.clip(rho, args.rho_min, args.rho_max)
        a = np.clip(a, args.a_min, args.a_max)
        theta = float(np.clip(theta, args.theta_min_deg, args.theta_max_deg))
        zb = enforce_interfaces(zb, tmin=tmin, spacing_margin=spacing_margin, zmin=args.zmin_m, zmax=args.zmax_m)

        out_h5 = out_dir / f"D3_start_{i:04d}.h5"
        shutil.copy2(base, out_h5)
        attrs = {
            "init_style": style,
            "constraint_blend_true": w_true,
            "rho_log_sigma": rho_log_sigma,
            "a_log_sigma": a_log_sigma,
            "zb_jitter_m": zb_jitter_m,
            "theta_jitter_deg": theta_jitter_deg,
            "spacing_margin_m": spacing_margin,
        }
        write_constraint(out_h5, rho_c, a_c, zb_c, th_c, tmin, attrs=attrs)
        write_initial(out_h5, rho, a, zb, theta, tmin, attrs=attrs)

        rows.append({
            "case": out_h5.name,
            "h5": str(out_h5),
            "init_style": style,
            "constraint_blend_true": w_true,
            "rho_log_sigma": rho_log_sigma,
            "a_log_sigma": a_log_sigma,
            "zb_jitter_m": zb_jitter_m,
            "theta_jitter_deg": theta_jitter_deg,
            "spacing_margin_m": spacing_margin,
            "rho_mape_to_true_percent": mape(rho, rho_t),
            "a_mape_to_true_percent": mape(a, a_t),
            "zb_mae_to_true_m": mae(zb, zb_t),
            "theta_abs_error_to_true_deg": abs(theta - th_t),
            "min_layer_thickness_m": float(np.min(np.diff(zb))) if zb.size > 1 else np.nan,
            "rho_min": float(np.min(rho)),
            "rho_max": float(np.max(rho)),
            "a_min": float(np.min(a)),
            "a_max": float(np.max(a)),
            "theta_deg": theta,
        })

    with open(args.summary, "w", newline="", encoding="utf-8") as f:
        fieldnames = list(rows[0].keys()) if rows else []
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} initial-model cases to {out_dir}")
    print(f"Wrote {args.summary}")
    print(
        f"D3 init style={style}, constraint_blend_true={w_true:.2f}, "
        f"rho_log_sigma={rho_log_sigma:.3f}, a_log_sigma={a_log_sigma:.3f}, "
        f"zb_jitter_m={zb_jitter_m:.3f}, theta_jitter_deg={theta_jitter_deg:.3f}, "
        f"spacing_margin_m={spacing_margin:.3f}"
    )


if __name__ == "__main__":
    main()
