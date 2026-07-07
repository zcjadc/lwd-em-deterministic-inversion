#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Common utilities for F1--F5 forward-validation tests.

These utilities intentionally keep the report-facing tests at the level of
physical/numerical validation rather than code-path documentation.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

CHANNELS = [
    "TxRx", "TxRy", "TxRz",
    "TyRx", "TyRy", "TyRz",
    "TzRx", "TzRy", "TzRz",
]

MU0 = 4.0e-7 * math.pi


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
            if abs(offsets[ir] - r) > 1e-9 or abs(freqs[jf] - float(f)) > 1e-9:
                raise ValueError(f"valid pair not found in instrument grid: f={f}, r={r}")
            mask[jf, ir] = True
    return freqs, offsets, mask


def load_layer_model(layer: int | str, path: str | Path = "configs/layer_models_5_10.json") -> Dict[str, np.ndarray | float]:
    key = f"{int(str(layer).replace('L',''))}L"
    models = load_json(path)["models"]
    if key not in models:
        raise KeyError(f"No model {key} in {path}")
    m = models[key]
    return {
        "rhoh_true": np.asarray(m["rhoh_true"], dtype=float),
        "a_true": np.asarray(m["a_true"], dtype=float),
        "zb_true": np.asarray(m["zb_true"], dtype=float),
        "theta_true_deg": float(m.get("theta_true_deg", 10.0)),
    }


def build_geometry(freqs: np.ndarray, offsets: np.ndarray, *, nz: int = 121, z_min: float = -30.0, z_max: float = 30.0, well_incl_deg: float = 60.0) -> Dict[str, np.ndarray]:
    z_meas = np.linspace(float(z_min), float(z_max), int(nz), dtype=float)
    inc_rad = np.deg2rad(np.full(z_meas.shape, float(well_incl_deg), dtype=float))
    xR = np.zeros((z_meas.size, offsets.size), dtype=float)
    zR = np.zeros_like(xR)
    for ir, off in enumerate(offsets):
        xR[:, ir] = float(off) * np.sin(inc_rad)
        zR[:, ir] = z_meas + float(off) * np.cos(inc_rad)
    return {"z_meas": z_meas, "well_incl_rad": inc_rad, "xR": xR, "zR": zR}


def select_valid(H: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Select valid frequency-offset pairs from H[Nz,Nf,Nr,Nc]."""
    return H[:, valid_mask, :]


def rel_error(a: np.ndarray, b: np.ndarray, eps: float = 1e-30) -> np.ndarray:
    return np.abs(a - b) / np.maximum(np.abs(b), eps)


def max_rel_abs(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float]:
    r = rel_error(a, b)
    return float(np.nanmax(r)), float(np.nanmedian(r)), float(np.nanmax(np.abs(a - b)))


def write_rows_csv(path: str | Path, rows: List[Dict[str, Any]]) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    if not rows:
        p.write_text("", encoding="utf-8")
        return
    keys: List[str] = []
    for row in rows:
        for k in row.keys():
            if k not in keys:
                keys.append(k)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def conductivity_from_rho_a(rhoh_ohmm: Iterable[float], a: Iterable[float]) -> Tuple[np.ndarray, np.ndarray]:
    rhoh = np.asarray(list(rhoh_ohmm), dtype=float)
    aa = np.asarray(list(a), dtype=float)
    if rhoh.shape != aa.shape:
        raise ValueError("rhoh and a must have same shape")
    sigma_h = 1.0 / rhoh
    sigma_v = aa / rhoh
    return sigma_h, sigma_v


# ---------- Lightweight spectral-coefficient utilities for F2/F3 ----------

def vertical_wavenumber_te(freq_hz: float, k: np.ndarray, sigma_h: float) -> np.ndarray:
    """Diffusive TE-like vertical wavenumber used for coefficient consistency tests."""
    omega = 2.0 * np.pi * float(freq_hz)
    return np.sqrt(k * k + 1j * omega * MU0 * float(sigma_h))


def vertical_wavenumber_tm(freq_hz: float, k: np.ndarray, sigma_h: float, sigma_v: float) -> np.ndarray:
    """Diffusive TM-like anisotropic vertical wavenumber used for coefficient consistency tests."""
    omega = 2.0 * np.pi * float(freq_hz)
    return np.sqrt((float(sigma_h) / float(sigma_v)) * k * k + 1j * omega * MU0 * float(sigma_h))


def admittance_te(freq_hz: float, k: np.ndarray, sigma_h: float) -> np.ndarray:
    omega = 2.0 * np.pi * float(freq_hz)
    gamma = vertical_wavenumber_te(freq_hz, k, sigma_h)
    return gamma / (1j * omega * MU0)


def admittance_tm(freq_hz: float, k: np.ndarray, sigma_h: float, sigma_v: float) -> np.ndarray:
    gamma = vertical_wavenumber_tm(freq_hz, k, sigma_h, sigma_v)
    return float(sigma_h) / gamma


def local_rt_from_admittance(Y1: np.ndarray, Y2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    R = (Y1 - Y2) / (Y1 + Y2)
    T = 2.0 * Y1 / (Y1 + Y2)
    return R, T


def local_continuity_residual(Y1: np.ndarray, Y2: np.ndarray, R: np.ndarray, T: np.ndarray) -> np.ndarray:
    res_e = 1.0 + R - T
    res_h = Y1 * (1.0 - R) - Y2 * T
    scale = 1.0 + np.abs(Y1) + np.abs(Y2) + np.abs(R) + np.abs(T)
    return (np.abs(res_e) + np.abs(res_h)) / np.maximum(scale, 1e-30)


def stable_input_admittance(freq_hz: float, k: np.ndarray, sigma_h: np.ndarray, sigma_v: np.ndarray, thickness: np.ndarray, mode: str = "TE") -> np.ndarray:
    """Recursive input admittance for a finite stack over a half-space.

    sigma arrays have length L. thickness has length L-1 and corresponds to layers 0..L-2;
    the last layer is a half-space. The result is the input admittance at the top of layer 0.
    """
    L = len(sigma_h)
    if L == 1:
        return admittance_te(freq_hz, k, sigma_h[0]) if mode.upper() == "TE" else admittance_tm(freq_hz, k, sigma_h[0], sigma_v[0])
    def Y(j: int) -> np.ndarray:
        return admittance_te(freq_hz, k, sigma_h[j]) if mode.upper() == "TE" else admittance_tm(freq_hz, k, sigma_h[j], sigma_v[j])
    def G(j: int) -> np.ndarray:
        return vertical_wavenumber_te(freq_hz, k, sigma_h[j]) if mode.upper() == "TE" else vertical_wavenumber_tm(freq_hz, k, sigma_h[j], sigma_v[j])
    Yin = Y(L - 1)
    for j in range(L - 2, -1, -1):
        Yj = Y(j)
        th = float(thickness[j])
        t = np.tanh(G(j) * th)
        Yin = Yj * (Yin + Yj * t) / (Yj + Yin * t)
    return Yin


def matrix_input_admittance(freq_hz: float, k: np.ndarray, sigma_h: np.ndarray, sigma_v: np.ndarray, thickness: np.ndarray, mode: str = "TE") -> np.ndarray:
    """Direct transfer-matrix input admittance for the same stack as stable_input_admittance."""
    L = len(sigma_h)
    def Y(j: int) -> np.ndarray:
        return admittance_te(freq_hz, k, sigma_h[j]) if mode.upper() == "TE" else admittance_tm(freq_hz, k, sigma_h[j], sigma_v[j])
    def G(j: int) -> np.ndarray:
        return vertical_wavenumber_te(freq_hz, k, sigma_h[j]) if mode.upper() == "TE" else vertical_wavenumber_tm(freq_hz, k, sigma_h[j], sigma_v[j])
    if L == 1:
        return Y(0)
    # Work pointwise over k to avoid constructing object arrays.
    out = np.empty_like(k, dtype=np.complex128)
    for ii in range(k.size):
        M = np.eye(2, dtype=np.complex128)
        for j in range(L - 1):
            gj = G(j)[ii]
            yj = Y(j)[ii]
            x = gj * float(thickness[j])
            Mj = np.array([[np.cosh(x), np.sinh(x) / yj], [yj * np.sinh(x), np.cosh(x)]], dtype=np.complex128)
            M = M @ Mj
        yL = Y(L - 1)[ii]
        out[ii] = (M[1, 0] + M[1, 1] * yL) / (M[0, 0] + M[0, 1] * yL)
    return out
