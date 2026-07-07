#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Contract-upgrade GPU synthetic generator for fixed-N EM-LWD inversion.

New features relative to the earlier A/B/C scripts:
  1) instrument_config.json for 2--96 kHz and 10--40 m effective combinations;
  2) valid_freq_offset_mask saved in HDF5 geometry;
  3) optional ratio observables (USD/UAD/UHR/UHA; USDA/USDP/... names);
  4) unchanged CUDA forward kernel interface.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .dataset import (
    CaseMeta,
    write_case_h5,
    complex_to_reim,
    complex_to_lnamp_phase,
    lnamp_phase_to_complex,
    compute_ratio_lnamp_phase,
    ratio_sigma_from_raw,
    build_valid_freq_offset_mask,
)
from .GRC_H_3nd_cuda_numba import forward_3t3r_cuda


CHANNELS = [
    "TxRx", "TxRy", "TxRz",
    "TyRx", "TyRy", "TyRz",
    "TzRx", "TzRy", "TzRz",
]


def parse_csv_float(text: str, name: str, *, positive: bool = False) -> np.ndarray:
    arr = np.asarray([float(v.strip()) for v in text.split(",") if v.strip()], dtype=float)
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    if positive and np.any(arr <= 0.0):
        raise ValueError(f"{name} must be positive.")
    return arr


def validate_model(rhoh: np.ndarray, a: np.ndarray, interfaces: np.ndarray, *, tmin: float, name: str) -> None:
    if rhoh.ndim != 1 or a.ndim != 1 or interfaces.ndim != 1:
        raise ValueError(f"{name}: arrays must be one-dimensional.")
    if rhoh.size != a.size:
        raise ValueError(f"{name}: rhoh and a lengths must match.")
    if interfaces.size != rhoh.size - 1:
        raise ValueError(f"{name}: interfaces length must be L-1.")
    if np.any(rhoh <= 0.0) or np.any(a <= 0.0):
        raise ValueError(f"{name}: rhoh and a must be positive.")
    if interfaces.size >= 2 and np.any(np.diff(interfaces) < tmin):
        raise ValueError(f"{name}: interface spacing must be >= tmin={tmin} m.")


def load_instrument_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    for key in ("frequency_hz", "receiver_offsets_m", "valid_pairs"):
        if key not in cfg:
            raise KeyError(f"instrument config missing key: {key}")
    return cfg


def default_valid_mask(freqs: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    return np.ones((freqs.size, offsets.size), dtype=bool)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate a contract-upgrade GPU synthetic HDF5 case.")
    ap.add_argument("--out", default="case_synth_gpu.h5")
    ap.add_argument("--seed", type=int, default=0)

    # Acquisition geometry. If --instrument_config is supplied, it overrides --freqs/--offsets.
    ap.add_argument("--instrument_config", default="", help="JSON config with frequency_hz, receiver_offsets_m, valid_pairs.")
    ap.add_argument("--freqs", default="24000,48000,96000", help="Frequency list in Hz.")
    ap.add_argument("--offsets", default="10,20", help="Receiver offsets in m.")
    ap.add_argument("--z_min", type=float, default=-30.0)
    ap.add_argument("--z_max", type=float, default=30.0)
    ap.add_argument("--nz", type=int, default=121)
    ap.add_argument("--well_incl_deg", type=float, default=60.0)

    # True/prior model.
    ap.add_argument("--rhoh_true", default="2,10,20,30,35")
    ap.add_argument("--a_true", default="1,1,2,2.5,1")
    ap.add_argument("--zb_true", default="0,8,12,18")
    ap.add_argument("--theta_true_deg", type=float, default=10.0)

    ap.add_argument("--rhoh_prior", default="4,12,18,25,25")
    ap.add_argument("--a_prior", default="1,1,1,1,1")
    ap.add_argument("--zb_prior", default="1,10,13,22")
    ap.add_argument("--theta_prior_deg", type=float, default=0.0)
    ap.add_argument("--tmin_m", type=float, default=0.5)

    # Level-0 observation noise in ln-amplitude and phase(deg).
    ap.add_argument("--sigma_lnamp", type=float, default=0.02)
    ap.add_argument("--sigma_phase", type=float, default=2.0)

    # Ratio observables.
    ap.add_argument("--write_ratio", type=int, default=1, help="1=write USD/UAD/UHR/UHA ratio observables.")
    ap.add_argument("--ratio_sigma_lnamp", type=float, default=float("nan"))
    ap.add_argument("--ratio_sigma_phase", type=float, default=float("nan"))

    ap.add_argument("--threads_per_block", type=int, default=128)
    args = ap.parse_args()

    instrument_cfg: Dict[str, Any] | None = None
    if args.instrument_config.strip():
        instrument_cfg = load_instrument_config(args.instrument_config.strip())
        freqs = np.asarray(instrument_cfg["frequency_hz"], dtype=float)
        offsets = np.asarray(instrument_cfg["receiver_offsets_m"], dtype=float)
        valid_mask = build_valid_freq_offset_mask(freqs, offsets, instrument_cfg["valid_pairs"])
        if not np.any(valid_mask):
            raise ValueError("valid_freq_offset_mask is empty; check instrument_config valid_pairs.")
    else:
        freqs = parse_csv_float(args.freqs, "freqs", positive=True)
        offsets = parse_csv_float(args.offsets, "offsets", positive=True)
        valid_mask = default_valid_mask(freqs, offsets)

    rhoh_true = parse_csv_float(args.rhoh_true, "rhoh_true", positive=True)
    a_true = parse_csv_float(args.a_true, "a_true", positive=True)
    zb_true = parse_csv_float(args.zb_true, "zb_true")
    rhoh_prior = parse_csv_float(args.rhoh_prior, "rhoh_prior", positive=True)
    a_prior = parse_csv_float(args.a_prior, "a_prior", positive=True)
    zb_prior = parse_csv_float(args.zb_prior, "zb_prior")

    validate_model(rhoh_true, a_true, zb_true, tmin=args.tmin_m, name="true model")
    validate_model(rhoh_prior, a_prior, zb_prior, tmin=args.tmin_m, name="prior model")
    if rhoh_prior.size != rhoh_true.size:
        raise ValueError("prior and true models must have the same number of layers.")

    z_meas = np.linspace(float(args.z_min), float(args.z_max), int(args.nz), dtype=float)
    well_incl_deg = np.full(z_meas.shape, float(args.well_incl_deg), dtype=float)
    well_incl_rad = np.deg2rad(well_incl_deg)

    nz, nf, nr, nc = z_meas.size, freqs.size, offsets.size, len(CHANNELS)
    xR_user = np.zeros((nz, nr), dtype=float)
    zR_user = np.zeros((nz, nr), dtype=float)
    for ir, offset in enumerate(offsets):
        xR_user[:, ir] = offset * np.sin(well_incl_rad)
        zR_user[:, ir] = z_meas + offset * np.cos(well_incl_rad)

    sigma_h = 1.0 / rhoh_true
    sigma_v = a_true / rhoh_true

    print("### Contract-upgrade GPU synthetic forward")
    print(f"  output: {args.out}")
    print(f"  grid: Nz={nz}, Nf={nf}, Nr={nr}, Nc={nc}")
    print(f"  valid frequency-offset pairs: {int(np.sum(valid_mask))}/{valid_mask.size}")
    print(f"  rhoh_true: {rhoh_true}")
    print(f"  a_true   : {a_true}")
    print(f"  zb_true  : {zb_true}")
    print(f"  theta_true_deg: {float(args.theta_true_deg)}")

    H_true = forward_3t3r_cuda(
        freqs_hz=freqs,
        zT_user=z_meas,
        xR_user=xR_user,
        zR_user=zR_user,
        well_incl_rad=well_incl_rad,
        sigma_h=sigma_h,
        sigma_v=sigma_v,
        interfaces_z_user=zb_true,
        theta_form_rad=np.deg2rad(float(args.theta_true_deg)),
        yR_user=0.0,
        eps_rho=1e-6,
        use_tool_rotation=True,
        threads_per_block=int(args.threads_per_block),
    )
    H_true = np.asarray(H_true, dtype=np.complex128)
    if H_true.shape != (nz, nf, nr, nc):
        raise RuntimeError(f"Unexpected H_true shape {H_true.shape}; expected {(nz, nf, nr, nc)}")

    rng = np.random.default_rng(int(args.seed))
    H_true_lp = complex_to_lnamp_phase(H_true, unwrap_axis=0)
    H_obs_lp = H_true_lp.copy()
    H_obs_lp[..., 0] += rng.normal(0.0, float(args.sigma_lnamp), size=H_obs_lp[..., 0].shape)
    H_obs_lp[..., 1] += rng.normal(0.0, float(args.sigma_phase), size=H_obs_lp[..., 1].shape)
    H_obs = lnamp_phase_to_complex(H_obs_lp)

    sigma_lp = np.zeros_like(H_obs_lp, dtype=np.float64)
    sigma_lp[..., 0] = float(args.sigma_lnamp)
    sigma_lp[..., 1] = float(args.sigma_phase)

    t2b_interfaces_true = np.stack([zb - z_meas for zb in zb_true], axis=1)
    t2b_interfaces_prior = np.stack([zb - z_meas for zb in zb_prior], axis=1)

    geometry = {
        "z_meas": z_meas,
        "well_incl_deg": well_incl_deg,
        "freqs_hz": freqs,
        "receiver_offsets_m": offsets,
        "valid_freq_offset_mask": valid_mask.astype(np.int8),
        "xR_user": xR_user,
        "zR_user": zR_user,
        "interfaces_z_user": zb_true,
        "interfaces_true_z_user": zb_true,
        "interfaces_prior_z_user": zb_prior,
        "t2b": zb_true[0] - z_meas,
        "t2b_interfaces": t2b_interfaces_true,
        "t2b_interfaces_true": t2b_interfaces_true,
        "t2b_interfaces_prior": t2b_interfaces_prior,
        "theta_form_deg": np.array([float(args.theta_true_deg)], dtype=float),
    }
    model_prior = {
        "rhoh_prior_ohmm": rhoh_prior,
        "a_prior": a_prior,
        "zb_prior_z_user": zb_prior,
        "theta_prior_deg": np.array([float(args.theta_prior_deg)], dtype=float),
        "tmin_m": np.array([float(args.tmin_m)], dtype=float),
    }
    model_true = {
        "rhoh_true_ohmm": rhoh_true,
        "a_true": a_true,
        "zb_true_z_user": zb_true,
        "theta_true_deg": np.array([float(args.theta_true_deg)], dtype=float),
    }
    data_obs: Dict[str, Any] = {
        "channels": CHANNELS,
        "H_reim": complex_to_reim(H_obs),
        "H_lnamp_phase": H_obs_lp,
        "sigma_lnamp_phase": sigma_lp,
        "H_true_lnamp_phase": H_true_lp,
    }

    if int(args.write_ratio) == 1:
        Y_ratio_lp, ratio_names, ratio_obs_names = compute_ratio_lnamp_phase(H_obs, CHANNELS, unwrap_axis=0)
        Y_ratio_true_lp, _, _ = compute_ratio_lnamp_phase(H_true, CHANNELS, unwrap_axis=0)
        r_sig_ln = None if not np.isfinite(args.ratio_sigma_lnamp) else float(args.ratio_sigma_lnamp)
        r_sig_ph = None if not np.isfinite(args.ratio_sigma_phase) else float(args.ratio_sigma_phase)
        sigma_ratio_lp = ratio_sigma_from_raw(
            sigma_lp,
            ratio_sigma_lnamp=r_sig_ln,
            ratio_sigma_phase_deg=r_sig_ph,
            ratio_count=len(ratio_names),
        )
        data_obs.update({
            "ratio_feature_names": ratio_names,
            "ratio_observable_names": ratio_obs_names,
            "Y_ratio_lnamp_phase": Y_ratio_lp,
            "Y_ratio_true_lnamp_phase": Y_ratio_true_lp,
            "sigma_ratio_lnamp_phase": sigma_ratio_lp,
        })

    out = Path(args.out).expanduser().resolve()
    write_case_h5(str(out), meta=CaseMeta(schema_version="1.2-contract"), geometry=geometry, model_prior=model_prior, model_true=model_true, data_obs=data_obs, overwrite=True)
    print(f"### Saved: {out}")
    print(f"  H_reim shape: {data_obs['H_reim'].shape}")
    print(f"  sigma_lnamp_phase shape: {data_obs['sigma_lnamp_phase'].shape}")
    if int(args.write_ratio) == 1:
        print(f"  Y_ratio_lnamp_phase shape: {data_obs['Y_ratio_lnamp_phase'].shape}")


if __name__ == "__main__":
    main()
