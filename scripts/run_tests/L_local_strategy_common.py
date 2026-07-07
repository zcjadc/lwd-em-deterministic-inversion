#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Utilities for L1--L3 local selective-inversion strategy tests.

The tests use the same CUDA forward response as the main contract tests, but
perform a small masked Gauss--Newton/LM inversion so that the active parameter
set can be explicitly controlled. This keeps the L-tests focused on the
contract item for local abnormal intervals and parameter-selective optimization.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

from lwdem.GRC_H_3nd_cuda_numba import forward_3t3r_cuda

CHANNELS = [
    "TxRx", "TxRy", "TxRz",
    "TyRx", "TyRy", "TyRz",
    "TzRx", "TzRy", "TzRz",
]

DEFAULT_CHANNELS = ["TxRx", "TyRy", "TxRz", "TzRx", "TzRz"]


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_json(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_instrument(path: str | Path = "configs/instrument_config.json") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cfg = load_json(path)
    freqs = np.asarray(cfg["frequency_hz"], dtype=float)
    offsets = np.asarray(cfg["receiver_offsets_m"], dtype=float)
    mask = np.zeros((freqs.size, offsets.size), dtype=bool)
    for item in cfg["valid_pairs"]:
        r = float(item["offset_m"])
        ir = int(np.argmin(np.abs(offsets - r)))
        for f in item["freq_hz"]:
            jf = int(np.argmin(np.abs(freqs - float(f))))
            mask[jf, ir] = True
    return freqs, offsets, mask


def load_layer_model(layer: int | str, path: str | Path = "configs/layer_models_5_10.json") -> Dict[str, np.ndarray | float]:
    key = f"{int(str(layer).replace('L',''))}L"
    models = load_json(path)["models"]
    m = models[key]
    return {
        "rhoh_true": np.asarray(m["rhoh_true"], dtype=float),
        "a_true": np.asarray(m["a_true"], dtype=float),
        "zb_true": np.asarray(m["zb_true"], dtype=float),
        "theta_true_deg": float(m.get("theta_true_deg", 10.0)),
        "rhoh_prior": np.asarray(m["rhoh_prior"], dtype=float),
        "a_prior": np.asarray(m["a_prior"], dtype=float),
        "zb_prior": np.asarray(m["zb_prior"], dtype=float),
        "theta_prior_deg": float(m.get("theta_prior_deg", 2.0)),
    }


def build_geometry(offsets: np.ndarray, *, nz: int = 81, z_min: float = -30.0, z_max: float = 30.0, well_incl_deg: float = 60.0) -> Dict[str, np.ndarray]:
    z_meas = np.linspace(float(z_min), float(z_max), int(nz), dtype=float)
    well_incl_rad = np.deg2rad(np.full(z_meas.shape, float(well_incl_deg), dtype=float))
    xR = np.zeros((z_meas.size, offsets.size), dtype=float)
    zR = np.zeros_like(xR)
    for ir, off in enumerate(offsets):
        xR[:, ir] = float(off) * np.sin(well_incl_rad)
        zR[:, ir] = z_meas + float(off) * np.cos(well_incl_rad)
    return {"z_meas": z_meas, "well_incl_rad": well_incl_rad, "xR": xR, "zR": zR}


def pack_model(rhoh: np.ndarray, a: np.ndarray, zb: np.ndarray, theta_deg: float) -> np.ndarray:
    return np.r_[np.log(np.asarray(rhoh, float)), np.log(np.asarray(a, float)), np.asarray(zb, float), float(theta_deg)]


def unpack_model(q: np.ndarray, L: int, *, min_spacing: float = 0.75) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    q = np.asarray(q, float).copy()
    log_rho = np.clip(q[:L], np.log(1.0), np.log(500.0))
    log_a = np.clip(q[L:2*L], np.log(0.5), np.log(5.0))
    zb = np.asarray(q[2*L:2*L+L-1], float).copy()
    theta = float(np.clip(q[-1], 0.0, 90.0))
    # Keep the layer order physically valid. Sorting is acceptable here because
    # these tests evaluate parameter-selection strategy, not layer relabeling.
    zb = np.sort(np.clip(zb, -20.0, 40.0))
    if zb.size:
        for i in range(1, zb.size):
            if zb[i] - zb[i-1] < min_spacing:
                zb[i] = zb[i-1] + min_spacing
        if zb[-1] > 40.0:
            shift = zb[-1] - 40.0
            zb -= shift
            for i in range(zb.size - 2, -1, -1):
                if zb[i+1] - zb[i] < min_spacing:
                    zb[i] = zb[i+1] - min_spacing
    return np.exp(log_rho), np.exp(log_a), zb, theta


def repaired_q(q: np.ndarray, L: int, *, min_spacing: float = 0.75) -> np.ndarray:
    rho, a, zb, theta = unpack_model(q, L, min_spacing=min_spacing)
    return pack_model(rho, a, zb, theta)


def response_forward(
    freqs: np.ndarray,
    offsets: np.ndarray,
    geom: Dict[str, np.ndarray],
    rhoh: np.ndarray,
    a: np.ndarray,
    zb: np.ndarray,
    theta_deg: float,
    *,
    threads_per_block: int = 128,
) -> np.ndarray:
    sigma_h = 1.0 / np.asarray(rhoh, float)
    sigma_v = np.asarray(a, float) / np.asarray(rhoh, float)
    H = forward_3t3r_cuda(
        freqs_hz=freqs,
        zT_user=geom["z_meas"],
        xR_user=geom["xR"],
        zR_user=geom["zR"],
        well_incl_rad=geom["well_incl_rad"],
        sigma_h=sigma_h,
        sigma_v=sigma_v,
        interfaces_z_user=np.asarray(zb, float),
        theta_form_rad=np.deg2rad(float(theta_deg)),
        threads_per_block=int(threads_per_block),
    )
    return np.asarray(H, dtype=np.complex128)


def lnamp_phase_features(H: np.ndarray, valid_mask: np.ndarray, channel_names: Sequence[str]) -> np.ndarray:
    # H shape Nz,Nf,Nr,Nc. Select valid f-r pairs and selected channels, then return 1D lnamp+phase.
    idx = [CHANNELS.index(ch) for ch in channel_names]
    Hv = H[:, valid_mask, :][:, :, idx]
    lnamp = np.log(np.maximum(np.abs(Hv), 1e-300))
    phase = np.rad2deg(np.angle(Hv))
    return np.stack([lnamp, phase], axis=-1)


def wrap_phase_deg(dphi: np.ndarray) -> np.ndarray:
    return (dphi + 180.0) % 360.0 - 180.0


def make_observation(
    freqs: np.ndarray,
    offsets: np.ndarray,
    geom: Dict[str, np.ndarray],
    valid_mask: np.ndarray,
    true_model: Dict[str, Any],
    *,
    channel_names: Sequence[str] = DEFAULT_CHANNELS,
    noise_ln_sigma: float = 0.01,
    noise_phase_deg: float = 0.5,
    seed: int = 0,
    threads_per_block: int = 128,
) -> Dict[str, Any]:
    H = response_forward(freqs, offsets, geom, true_model["rhoh"], true_model["a"], true_model["zb"], true_model["theta_deg"], threads_per_block=threads_per_block)
    feat = lnamp_phase_features(H, valid_mask, channel_names)
    rng = np.random.default_rng(seed)
    obs = feat.copy()
    if noise_ln_sigma > 0:
        obs[..., 0] += rng.normal(0.0, noise_ln_sigma, size=obs[..., 0].shape)
    if noise_phase_deg > 0:
        obs[..., 1] += rng.normal(0.0, noise_phase_deg, size=obs[..., 1].shape)
    sigma = np.zeros_like(obs)
    sigma[..., 0] = max(noise_ln_sigma, 0.01)
    sigma[..., 1] = max(noise_phase_deg, 0.5)
    return {"obs": obs, "sigma": sigma, "H_true": H, "features_true": feat, "channels": list(channel_names)}


def residual_vector(
    q: np.ndarray,
    L: int,
    freqs: np.ndarray,
    offsets: np.ndarray,
    geom: Dict[str, np.ndarray],
    valid_mask: np.ndarray,
    obs_pack: Dict[str, Any],
    *,
    threads_per_block: int = 128,
) -> np.ndarray:
    rhoh, a, zb, theta = unpack_model(q, L)
    H = response_forward(freqs, offsets, geom, rhoh, a, zb, theta, threads_per_block=threads_per_block)
    pred = lnamp_phase_features(H, valid_mask, obs_pack["channels"])
    diff = pred - obs_pack["obs"]
    diff[..., 1] = wrap_phase_deg(diff[..., 1])
    return (diff / obs_pack["sigma"]).ravel()


def active_mask_from_sets(L: int, *, rho_layers: Iterable[int], a_layers: Iterable[int], zb_indices: Iterable[int], theta: bool = False) -> np.ndarray:
    n = 2 * L + (L - 1) + 1
    mask = np.zeros(n, dtype=bool)
    for i in rho_layers:
        if 0 <= int(i) < L:
            mask[int(i)] = True
    for i in a_layers:
        if 0 <= int(i) < L:
            mask[L + int(i)] = True
    for j in zb_indices:
        if 0 <= int(j) < L - 1:
            mask[2 * L + int(j)] = True
    if theta:
        mask[-1] = True
    return mask


def active_mask_global(L: int) -> np.ndarray:
    return np.ones(2 * L + (L - 1) + 1, dtype=bool)


def finite_difference_step(q: np.ndarray, idx: int, L: int) -> float:
    if idx < 2 * L:
        return 1.0e-3
    if idx < 2 * L + L - 1:
        return 0.05
    return 0.1


def masked_lm_invert(
    prior_model: Dict[str, Any],
    active_mask: np.ndarray,
    freqs: np.ndarray,
    offsets: np.ndarray,
    geom: Dict[str, np.ndarray],
    valid_mask: np.ndarray,
    obs_pack: Dict[str, Any],
    *,
    max_iter: int = 4,
    lam0: float = 1.0,
    threads_per_block: int = 128,
) -> Dict[str, Any]:
    L = len(prior_model["rhoh"])
    q = repaired_q(pack_model(prior_model["rhoh"], prior_model["a"], prior_model["zb"], prior_model["theta_deg"]), L)
    active_idx = np.where(np.asarray(active_mask, bool))[0]
    lam = float(lam0)
    t0 = time.perf_counter()
    history: List[float] = []
    n_forward = 0

    r = residual_vector(q, L, freqs, offsets, geom, valid_mask, obs_pack, threads_per_block=threads_per_block)
    n_forward += 1
    phi = 0.5 * float(np.dot(r, r))
    history.append(phi)

    for _it in range(int(max_iter)):
        # Build finite-difference Jacobian for active parameters only.
        J = np.empty((r.size, active_idx.size), dtype=float)
        for jj, idx in enumerate(active_idx):
            h = finite_difference_step(q, int(idx), L)
            qp = q.copy()
            qp[int(idx)] += h
            qp = repaired_q(qp, L)
            rp = residual_vector(qp, L, freqs, offsets, geom, valid_mask, obs_pack, threads_per_block=threads_per_block)
            n_forward += 1
            J[:, jj] = (rp - r) / h

        A = J.T @ J
        g = J.T @ r
        scale = np.maximum(np.diag(A), 1.0)
        accepted = False
        best = (phi, q, r)
        for trial_lam in [lam, lam * 3.0, lam * 10.0, lam * 30.0]:
            try:
                dq_active = -np.linalg.solve(A + trial_lam * np.diag(scale), g)
            except np.linalg.LinAlgError:
                dq_active = -np.linalg.lstsq(A + trial_lam * np.diag(scale), g, rcond=None)[0]
            for alpha in [1.0, 0.5, 0.25, 0.1]:
                qn = q.copy()
                qn[active_idx] += alpha * dq_active
                qn = repaired_q(qn, L)
                rn = residual_vector(qn, L, freqs, offsets, geom, valid_mask, obs_pack, threads_per_block=threads_per_block)
                n_forward += 1
                phin = 0.5 * float(np.dot(rn, rn))
                if phin < best[0]:
                    best = (phin, qn, rn)
                if phin < phi:
                    q, r, phi = qn, rn, phin
                    lam = max(trial_lam * 0.5, 1.0e-6)
                    accepted = True
                    break
            if accepted:
                break
        if not accepted:
            # Keep the best candidate if it made any improvement; otherwise stop.
            if best[0] < phi:
                phi, q, r = best
                lam *= 2.0
            else:
                lam *= 10.0
                history.append(phi)
                break
        history.append(phi)
        if len(history) >= 2 and abs(history[-2] - history[-1]) / max(history[-2], 1.0) < 1e-5:
            break

    elapsed = time.perf_counter() - t0
    rhoh, a, zb, theta = unpack_model(q, L)
    return {
        "rhoh": rhoh,
        "a": a,
        "zb": zb,
        "theta_deg": theta,
        "history": np.asarray(history, float),
        "phi_initial": float(history[0]),
        "phi_final": float(history[-1]),
        "phi_drop_pct": float((history[0] - history[-1]) / max(history[0], 1.0e-30) * 100.0),
        "elapsed_s": float(elapsed),
        "n_forward": int(n_forward),
        "n_active": int(active_idx.size),
    }



def model_to_prior_dict(est: Dict[str, Any]) -> Dict[str, Any]:
    """Convert an inversion result into a model dictionary that can be used as a restart model."""
    return {
        "rhoh": np.asarray(est["rhoh"], float).copy(),
        "a": np.asarray(est["a"], float).copy(),
        "zb": np.asarray(est["zb"], float).copy(),
        "theta_deg": float(est["theta_deg"]),
    }


def two_stage_local_invert(
    prior_model: Dict[str, Any],
    local_mask: np.ndarray,
    freqs: np.ndarray,
    offsets: np.ndarray,
    geom: Dict[str, np.ndarray],
    valid_mask: np.ndarray,
    obs_pack: Dict[str, Any],
    *,
    coarse_iter: int = 2,
    local_iter: int = 6,
    lam0: float = 1.0,
    threads_per_block: int = 128,
) -> Dict[str, Any]:
    """Two-stage selective inversion.

    The first stage performs a short full-parameter coarse update to absorb
    background and geometric mismatch. The second stage fixes the background and
    re-optimizes only the selected local interval. This is the practical
    workflow used to test local abnormal intervals: local selection is a
    refinement strategy, not a blind replacement of the global inversion.
    """
    L = len(prior_model["rhoh"])
    coarse = masked_lm_invert(
        prior_model, active_mask_global(L), freqs, offsets, geom, valid_mask, obs_pack,
        max_iter=int(coarse_iter), lam0=lam0, threads_per_block=threads_per_block,
    )
    restart = model_to_prior_dict(coarse)
    local = masked_lm_invert(
        restart, local_mask, freqs, offsets, geom, valid_mask, obs_pack,
        max_iter=int(local_iter), lam0=lam0, threads_per_block=threads_per_block,
    )
    # Keep a combined history and time accounting for reporting.
    local["history"] = np.r_[coarse["history"], local["history"][1:]]
    local["phi_initial"] = float(coarse["phi_initial"])
    local["phi_final"] = float(local["history"][-1])
    local["phi_drop_pct"] = float((local["phi_initial"] - local["phi_final"]) / max(local["phi_initial"], 1.0e-30) * 100.0)
    local["elapsed_s"] = float(coarse["elapsed_s"] + local["elapsed_s"])
    local["n_forward"] = int(coarse["n_forward"] + local["n_forward"])
    local["n_active"] = int(np.sum(local_mask))
    local["coarse_elapsed_s"] = float(coarse["elapsed_s"])
    local["local_elapsed_s"] = float(local["elapsed_s"] - coarse["elapsed_s"])
    return local


def mape(x: np.ndarray, y: np.ndarray, eps: float = 1e-30) -> float:
    return float(np.mean(np.abs(np.asarray(x) - np.asarray(y)) / np.maximum(np.abs(y), eps)) * 100.0)


def mae(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) == 0:
        return float("nan")
    return float(np.mean(np.abs(np.asarray(x, float) - np.asarray(y, float))))


def model_metrics(est: Dict[str, Any], true: Dict[str, Any], *, local_layers: Sequence[int], local_zb: Sequence[int]) -> Dict[str, float]:
    layers = np.asarray(list(local_layers), dtype=int)
    zidx = np.asarray(list(local_zb), dtype=int)
    out = {
        "rho_mape_pct": mape(est["rhoh"], true["rhoh"]),
        "a_mape_pct": mape(est["a"], true["a"]),
        "zb_mae_m": mae(est["zb"], true["zb"]),
        "theta_abs_err_deg": float(abs(float(est["theta_deg"]) - float(true["theta_deg"]))),
        "local_rho_mape_pct": mape(est["rhoh"][layers], true["rhoh"][layers]) if layers.size else float("nan"),
        "local_a_mape_pct": mape(est["a"][layers], true["a"][layers]) if layers.size else float("nan"),
        "local_zb_mae_m": mae(est["zb"][zidx], true["zb"][zidx]) if zidx.size else float("nan"),
    }
    return out


def write_csv(path: str | Path, rows: List[Dict[str, Any]]) -> None:
    import csv
    p = Path(path)
    ensure_dir(p.parent)
    if not rows:
        p.write_text("", encoding="utf-8")
        return
    keys: List[str] = []
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def step_xy_from_interfaces(zb: Sequence[float], values: Sequence[float], *, zmin: float = -20.0, zmax: float = 40.0) -> Tuple[np.ndarray, np.ndarray]:
    zb = list(map(float, zb))
    vals = list(map(float, values))
    edges = [zmin] + zb + [zmax]
    xs: List[float] = []
    ys: List[float] = []
    for i, val in enumerate(vals):
        xs.extend([val, val])
        ys.extend([edges[i], edges[i+1]])
    return np.asarray(xs), np.asarray(ys)


def scenario_thin_interbed() -> Tuple[Dict[str, Any], Dict[str, Any], List[int], List[int]]:
    base = load_layer_model("10L")
    true = {
        "rhoh": np.asarray(base["rhoh_true"], float).copy(),
        "a": np.asarray(base["a_true"], float).copy(),
        "zb": np.asarray(base["zb_true"], float).copy(),
        "theta_deg": 10.0,
    }
    # Make a local thin-interbed interval around the central layers.
    true["rhoh"][[4, 5, 6]] = [12.0, 65.0, 14.0]
    true["a"][[4, 5, 6]] = [1.4, 2.8, 1.5]
    true["zb"][[3, 4, 5, 6]] = [6.5, 10.0, 12.0, 17.5]
    prior = {
        "rhoh": np.asarray(base["rhoh_prior"], float).copy(),
        "a": np.asarray(base["a_prior"], float).copy(),
        "zb": np.asarray(base["zb_prior"], float).copy(),
        "theta_deg": 5.0,
    }
    # Background is assumed constrained by regional/lateral information; the anomaly interval is imperfect.
    prior["rhoh"] = 0.7 * true["rhoh"] + 0.3 * prior["rhoh"]
    prior["a"] = 0.7 * true["a"] + 0.3 * prior["a"]
    prior["zb"] = 0.7 * true["zb"] + 0.3 * prior["zb"]
    prior["rhoh"][[4, 5, 6]] = [18.0, 34.0, 20.0]
    prior["a"][[4, 5, 6]] = [1.2, 1.9, 1.3]
    prior["zb"][[3, 4, 5, 6]] = [7.2, 10.7, 13.1, 18.8]
    prior["theta_deg"] = 6.0
    local_layers = [4, 5, 6]
    local_zb = [3, 4, 5, 6]
    return true, prior, local_layers, local_zb


def scenario_lens_equivalent() -> Tuple[Dict[str, Any], Dict[str, Any], List[int], List[int]]:
    base = load_layer_model("10L")
    true = {
        "rhoh": np.asarray(base["rhoh_true"], float).copy(),
        "a": np.asarray(base["a_true"], float).copy(),
        "zb": np.asarray(base["zb_true"], float).copy(),
        "theta_deg": 10.0,
    }
    # A localized resistive lens is represented by an equivalent anomalous layer interval.
    true["rhoh"][[5, 6, 7]] = [22.0, 85.0, 24.0]
    true["a"][[5, 6, 7]] = [1.7, 2.7, 1.6]
    true["zb"][[4, 5, 6, 7]] = [11.5, 16.0, 20.0, 26.5]
    prior = {
        "rhoh": np.asarray(base["rhoh_prior"], float).copy(),
        "a": np.asarray(base["a_prior"], float).copy(),
        "zb": np.asarray(base["zb_prior"], float).copy(),
        "theta_deg": 5.0,
    }
    prior["rhoh"] = 0.75 * true["rhoh"] + 0.25 * prior["rhoh"]
    prior["a"] = 0.75 * true["a"] + 0.25 * prior["a"]
    prior["zb"] = 0.75 * true["zb"] + 0.25 * prior["zb"]
    prior["rhoh"][[5, 6, 7]] = [24.0, 48.0, 27.0]
    prior["a"][[5, 6, 7]] = [1.5, 2.0, 1.4]
    prior["zb"][[4, 5, 6, 7]] = [12.6, 17.2, 21.4, 27.7]
    prior["theta_deg"] = 6.0
    local_layers = [5, 6, 7]
    local_zb = [4, 5, 6, 7]
    return true, prior, local_layers, local_zb
