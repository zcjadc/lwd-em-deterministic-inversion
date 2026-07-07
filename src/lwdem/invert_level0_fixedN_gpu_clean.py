#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Clean single-run GPU inversion for fixed-N Level-0 EM-LWD data.

Required local files:
  - dataset.py
  - GRC_H_3nd_cuda_numba.py

Input:
  HDF5 case created by make_synthetic.py / make_synthetic_gpu.py with groups:
  geometry, model_prior, data_obs, optional model_true.

Main feature:
  finite-difference Jacobian is evaluated by one CUDA batch forward:
      q, q+h e1, ..., q+h eP
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .dataset import read_case_h5, read_model_initial_h5, read_model_constraint_h5, compute_ratio_lnamp_phase, wrap_phase_deg
from .GRC_H_3nd_cuda_numba import forward_3t3r_cuda, forward_3t3r_cuda_model_batch


GPU_CHANNELS = ["TxRx", "TxRy", "TxRz", "TyRx", "TyRy", "TyRz", "TzRx", "TzRy", "TzRz"]


# -----------------------------------------------------------------------------
# Small utilities
# -----------------------------------------------------------------------------
def reim_to_complex(reim: np.ndarray) -> np.ndarray:
    return reim[..., 0] + 1j * reim[..., 1]


def as_1d(x: Any, name: str) -> np.ndarray:
    a = np.asarray(x).ravel()
    if a.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    return a


def fmt_arr(x: np.ndarray, prec: int = 6) -> str:
    return np.array2string(np.asarray(x, float), precision=prec, floatmode="fixed")


def _split_npz_path(base_npz: str) -> Tuple[str, str]:
    root, ext = os.path.splitext(base_npz)
    if ext.lower() != ".npz":
        ext = ".npz"
    return root, ext


def _safe_float(x: Any, default: float) -> float:
    try:
        v = float(x)
        if np.isfinite(v):
            return v
    except Exception:
        pass
    return float(default)


# -----------------------------------------------------------------------------
# Parameterization
# -----------------------------------------------------------------------------
@dataclass
class ModelSpec:
    L: int
    Nb: int
    tmin: float


@dataclass
class ForwardConfig:
    eps_rho: float = 1e-6
    use_tool_rotation: bool = True


@dataclass
class PriorRegConfig:
    enabled: bool = False
    q_prior: Optional[np.ndarray] = None
    w_rho: float = 1.0
    w_a: float = 1.0
    w_zb: float = 1.0
    w_theta: float = 1.0
    sigma_log_rho: float = 0.25
    sigma_log_a: float = 0.20
    sigma_zb_m: float = 1.0
    sigma_theta_deg: float = 2.0


@dataclass
class HardBounds:
    rho_min: float = 0.1
    rho_max: float = 500.0
    a_min: float = 0.5
    a_max: float = 5.0
    theta_min: float = 0.0
    theta_max: float = np.deg2rad(90.0)
    zb0_min: float = -10.0
    zb0_max: float = 200.0
    zb_max: float = 200.0
    thk_max: float = 100.0
    thk_eps: float = 1e-6

    def log_rho_bounds(self) -> Tuple[float, float]:
        return float(np.log(self.rho_min)), float(np.log(self.rho_max))

    def log_a_bounds(self) -> Tuple[float, float]:
        return float(np.log(self.a_min)), float(np.log(self.a_max))


def _q_slices(spec: ModelSpec) -> Tuple[int, int, int, int, int]:
    L, Nb = spec.L, spec.Nb
    n1 = L
    n2 = n1 + L
    n3 = n2 + 1
    n4 = n3 + max(Nb - 1, 0)
    n5 = n4 + 1
    return n1, n2, n3, n4, n5


def pack_q(log_rho: np.ndarray, log_a: np.ndarray, zb0: float, s_thk: np.ndarray, theta_rad: float) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(log_rho, float).ravel(),
            np.asarray(log_a, float).ravel(),
            np.array([zb0], float),
            np.asarray(s_thk, float).ravel(),
            np.array([theta_rad], float),
        ]
    )


def model_arrays_to_q(rhoh: np.ndarray, a: np.ndarray, zb: np.ndarray, theta_rad: float, spec: ModelSpec) -> np.ndarray:
    rhoh = as_1d(rhoh, "rhoh")
    a = as_1d(a, "a")
    zb = as_1d(zb, "zb")

    if rhoh.size != spec.L or a.size != spec.L or zb.size != spec.Nb:
        raise ValueError(
            f"model size mismatch: rhoh={rhoh.size}, a={a.size}, zb={zb.size}; expected L={spec.L}, Nb={spec.Nb}"
        )
    if np.any(rhoh <= 0.0) or np.any(a <= 0.0):
        raise ValueError("rhoh and a must be positive.")

    if spec.Nb == 0:
        zb0 = 0.0
        s_thk = np.zeros(0, float)
    elif spec.Nb == 1:
        zb0 = float(zb[0])
        s_thk = np.zeros(0, float)
    else:
        if not np.all(np.diff(zb) > 0.0):
            raise ValueError(f"zb must be strictly increasing; got {zb}")
        dz = np.diff(zb)
        if np.any(dz <= spec.tmin):
            raise ValueError(f"zb spacing must be > tmin={spec.tmin}; dz={dz}")
        zb0 = float(zb[0])
        s_thk = np.log(dz - spec.tmin)

    return pack_q(np.log(rhoh), np.log(a), zb0, s_thk, float(theta_rad))


def bounds_from_args_and_geometry(args: argparse.Namespace, z_meas_full: np.ndarray, spec: ModelSpec) -> HardBounds:
    z = np.asarray(z_meas_full, float).ravel()
    zmin = float(np.min(z)) if z.size else 0.0
    zmax = float(np.max(z)) if z.size else 1.0
    zspan = max(1.0, zmax - zmin)
    margin = max(2.0, 0.2 * zspan)

    zb0_min = _safe_float(getattr(args, "zb0_min_m", np.nan), zmin - margin)
    zb0_max = _safe_float(getattr(args, "zb0_max_m", np.nan), zmax + margin)
    zb_max = _safe_float(getattr(args, "zb_max_m", np.nan), zmax + margin)

    if zb0_max <= zb0_min:
        zb0_max = zb0_min + zspan + margin
    if zb_max < zb0_max:
        zb_max = zb0_max

    thk_max = _safe_float(
        getattr(args, "thk_max_m", np.nan),
        0.8 * (zb_max - zb0_min) / max(1, spec.Nb - 1),
    )
    thk_max = max(thk_max, 5.0 * float(spec.tmin))

    rho_min = max(float(args.rho_min), 1e-6)
    rho_max = max(float(args.rho_max), rho_min * 1.01)
    a_min = max(float(args.a_min), 1e-6)
    a_max = max(float(args.a_max), a_min * 1.01)
    theta_min = float(np.deg2rad(args.theta_min_deg))
    theta_max = max(float(np.deg2rad(args.theta_max_deg)), theta_min)

    return HardBounds(
        rho_min=rho_min,
        rho_max=rho_max,
        a_min=a_min,
        a_max=a_max,
        theta_min=theta_min,
        theta_max=theta_max,
        zb0_min=zb0_min,
        zb0_max=zb0_max,
        zb_max=zb_max,
        thk_max=thk_max,
    )


def project_q(q: np.ndarray, spec: ModelSpec, bnd: HardBounds) -> np.ndarray:
    q = np.asarray(q, float).ravel().copy()
    n1, n2, n3, n4, n5 = _q_slices(spec)
    if q.size != n5:
        raise ValueError(f"q size mismatch: got {q.size}, expected {n5}")

    lr_lo, lr_hi = bnd.log_rho_bounds()
    la_lo, la_hi = bnd.log_a_bounds()
    q[:n1] = np.clip(q[:n1], lr_lo, lr_hi)
    q[n1:n2] = np.clip(q[n1:n2], la_lo, la_hi)
    q[n4] = float(np.clip(q[n4], bnd.theta_min, bnd.theta_max))

    if spec.Nb <= 0:
        q[n2] = 0.0
        return q

    tmin = float(spec.tmin)
    min_sum = max(0, spec.Nb - 1) * (tmin + bnd.thk_eps)
    zb0_hi_room = min(bnd.zb0_max, bnd.zb_max - min_sum)
    zb0_hi_room = max(zb0_hi_room, bnd.zb0_min)
    q[n2] = float(np.clip(q[n2], bnd.zb0_min, zb0_hi_room))

    if spec.Nb == 1:
        q[n2] = float(np.clip(q[n2], bnd.zb0_min, min(bnd.zb0_max, bnd.zb_max)))
        return q

    dz_lo = tmin + bnd.thk_eps
    dz_hi = max(dz_lo * 1.001, float(bnd.thk_max))
    s_lo = float(np.log(max(dz_lo - tmin, bnd.thk_eps)))
    s_hi = float(np.log(max(dz_hi - tmin, bnd.thk_eps)))

    s = np.clip(q[n3:n4], s_lo, s_hi)
    dz = np.clip(tmin + np.exp(s), dz_lo, dz_hi)

    zb0 = float(q[n2])
    allow = float(bnd.zb_max - zb0)
    if allow < min_sum:
        zb0 = float(np.clip(bnd.zb_max - min_sum, bnd.zb0_min, zb0_hi_room))
        q[n2] = zb0
        allow = float(bnd.zb_max - zb0)

    sum_dz = float(np.sum(dz))
    if sum_dz > allow and allow > 0:
        dz *= allow / max(sum_dz, 1e-30)
        dz = np.maximum(dz, dz_lo)
        if float(np.sum(dz)) > allow:
            extra = float(np.sum(dz) - allow)
            headroom = dz - dz_lo
            hsum = float(np.sum(headroom))
            if hsum > 0:
                dz = dz_lo + headroom * (1.0 - extra / hsum)
                dz = np.maximum(dz, dz_lo)

    q[n3:n4] = np.log(np.maximum(dz - tmin, bnd.thk_eps))
    return q


def unpack_q(
    q: np.ndarray,
    spec: ModelSpec,
    bnd: Optional[HardBounds] = None,
    do_project: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    q = np.asarray(q, float).ravel()
    n1, n2, n3, n4, n5 = _q_slices(spec)
    if q.size != n5:
        raise ValueError(f"q size mismatch: got {q.size}, expected {n5}")

    if bnd is not None and do_project:
        q = project_q(q, spec, bnd)

    rhoh = np.exp(q[:n1])
    a = np.exp(q[n1:n2])
    zb0 = float(q[n2])
    theta = float(q[n4])

    if spec.Nb == 0:
        zb = np.zeros(0, float)
    elif spec.Nb == 1:
        zb = np.array([zb0], float)
    else:
        dz = spec.tmin + np.exp(q[n3:n4])
        zb = zb0 + np.concatenate([[0.0], np.cumsum(dz)]).astype(float)

    return rhoh, a, zb, theta


def prior_to_q0(model_prior: Dict[str, Any], spec: ModelSpec) -> np.ndarray:
    rho = as_1d(model_prior["rhoh_prior_ohmm"], "rhoh_prior_ohmm")
    a = as_1d(model_prior.get("a_prior", np.ones(spec.L)), "a_prior")
    zb = as_1d(model_prior.get("zb_prior_z_user", np.zeros(spec.Nb)), "zb_prior_z_user")
    theta_deg = float(np.asarray(model_prior.get("theta_prior_deg", [0.0])).ravel()[0])
    return model_arrays_to_q(rho, a, zb, np.deg2rad(theta_deg), spec)


def initial_to_q0(model_initial: Dict[str, Any], spec: ModelSpec) -> np.ndarray:
    """Convert optional /model_initial group to q0.

    The group intentionally uses *_initial_* names to keep it separate from the
    well/seismic prior reference stored in /model_prior. For robustness, this
    function also accepts prior-style names in legacy files.
    """
    rho = as_1d(model_initial.get("rhoh_initial_ohmm", model_initial.get("rhoh_prior_ohmm")), "rhoh_initial_ohmm")
    a = as_1d(model_initial.get("a_initial", model_initial.get("a_prior", np.ones(spec.L))), "a_initial")
    zb = as_1d(model_initial.get("zb_initial_z_user", model_initial.get("zb_prior_z_user", np.zeros(spec.Nb))), "zb_initial_z_user")
    theta_deg = float(np.asarray(model_initial.get("theta_initial_deg", model_initial.get("theta_prior_deg", [0.0]))).ravel()[0])
    return model_arrays_to_q(rho, a, zb, np.deg2rad(theta_deg), spec)


def constraint_to_qprior(model_constraint: Dict[str, Any], spec: ModelSpec) -> np.ndarray:
    """Convert optional /model_constraint group to prior-reference q.

    Accepts constraint-style names and prior-style names for compatibility.
    """
    rho = as_1d(model_constraint.get("rhoh_constraint_ohmm", model_constraint.get("rhoh_prior_ohmm")), "rhoh_constraint_ohmm")
    a = as_1d(model_constraint.get("a_constraint", model_constraint.get("a_prior", np.ones(spec.L))), "a_constraint")
    zb = as_1d(model_constraint.get("zb_constraint_z_user", model_constraint.get("zb_prior_z_user", np.zeros(spec.Nb))), "zb_constraint_z_user")
    theta_deg = float(np.asarray(model_constraint.get("theta_constraint_deg", model_constraint.get("theta_prior_deg", [0.0]))).ravel()[0])
    return model_arrays_to_q(rho, a, zb, np.deg2rad(theta_deg), spec)


def true_to_qtrue(model_true: Optional[Dict[str, Any]], spec: ModelSpec) -> Optional[np.ndarray]:
    if model_true is None or "rhoh_true_ohmm" not in model_true:
        return None
    rho = as_1d(model_true["rhoh_true_ohmm"], "rhoh_true_ohmm")
    a = as_1d(model_true.get("a_true", np.ones(spec.L)), "a_true")
    zb = as_1d(model_true.get("zb_true_z_user", np.zeros(spec.Nb)), "zb_true_z_user")
    theta_deg = float(np.asarray(model_true.get("theta_true_deg", [0.0])).ravel()[0])
    return model_arrays_to_q(rho, a, zb, np.deg2rad(theta_deg), spec)


# -----------------------------------------------------------------------------
# Inversion object
# -----------------------------------------------------------------------------
class FixedNLevel0Inversion:
    def __init__(
        self,
        case: Dict[str, Any],
        spec: ModelSpec,
        *,
        z_stride: int = 1,
        f_stride: int = 1,
        r_stride: int = 1,
        cfg: ForwardConfig = ForwardConfig(),
        eps: float = 1e-30,
        sigma_floor: float = 1e-8,
        hard_bounds: Optional[HardBounds] = None,
        project_bounds: bool = True,
        nan_penalty: float = 1e6,
        data_mode: str = "raw",
        prior_reg: Optional[PriorRegConfig] = None,
    ):
        self.case = case
        self.spec = spec
        self.fc = cfg
        self.eps = float(eps)
        self.sigma_floor = float(sigma_floor)
        self.hard_bounds = hard_bounds
        self.project_bounds = bool(project_bounds)
        self.nan_penalty = float(nan_penalty)
        self.data_mode = str(data_mode).lower().strip()
        if self.data_mode not in ("raw", "ratio", "hybrid"):
            raise ValueError("data_mode must be raw, ratio, or hybrid.")
        self.prior_reg = prior_reg if prior_reg is not None else PriorRegConfig(enabled=False)

        geo = case["geometry"]
        obs = case["data_obs"]

        self.z_meas_full = as_1d(geo["z_meas"], "geometry/z_meas")
        self.freqs_full = as_1d(geo["freqs_hz"], "geometry/freqs_hz")
        self.offsets_full = as_1d(geo["receiver_offsets_m"], "geometry/receiver_offsets_m")

        inc_deg = np.asarray(geo["well_incl_deg"], float).ravel()
        if inc_deg.size == self.z_meas_full.size:
            self.well_incl_rad_full = np.deg2rad(inc_deg)
        else:
            self.well_incl_rad_full = np.full_like(self.z_meas_full, np.deg2rad(float(inc_deg[0])))

        self.xR_full = np.asarray(geo["xR_user"], float)
        self.zR_full = np.asarray(geo["zR_user"], float)

        self.channels = list(obs["channels"])
        self.Nc = len(self.channels)
        self.H_obs_cplx_full = reim_to_complex(np.asarray(obs["H_reim"], float))

        vm = np.asarray(geo.get("valid_freq_offset_mask", np.ones((self.freqs_full.size, self.offsets_full.size), dtype=bool))).astype(bool)
        if vm.shape != (self.freqs_full.size, self.offsets_full.size):
            raise ValueError(f"geometry/valid_freq_offset_mask shape {vm.shape} does not match (Nf,Nr)={(self.freqs_full.size,self.offsets_full.size)}")
        self.valid_mask_full = vm

        sig_lp = np.asarray(obs["sigma_lnamp_phase"], float)
        sigma_lnamp = sig_lp[..., 0]
        sigma_phase_rad = np.deg2rad(sig_lp[..., 1])
        self.sigma_rel_full = np.sqrt(sigma_lnamp**2 + sigma_phase_rad**2)

        self.Y_ratio_obs_full = None
        self.sigma_ratio_full = None
        self.ratio_feature_names = []
        if self.data_mode in ("ratio", "hybrid"):
            if "Y_ratio_lnamp_phase" not in obs or "sigma_ratio_lnamp_phase" not in obs:
                raise KeyError("data_mode ratio/hybrid requires data_obs/Y_ratio_lnamp_phase and sigma_ratio_lnamp_phase. Run D4_make_ratio_cases.py or regenerate with --write_ratio 1.")
            self.Y_ratio_obs_full = np.asarray(obs["Y_ratio_lnamp_phase"], float)
            self.sigma_ratio_full = np.asarray(obs["sigma_ratio_lnamp_phase"], float)
            self.ratio_feature_names = list(obs.get("ratio_feature_names", []))

        self.iz_use = np.arange(0, self.z_meas_full.size, max(1, int(z_stride)), dtype=int)
        self.jf_use = np.arange(0, self.freqs_full.size, max(1, int(f_stride)), dtype=int)
        self.ir_use = np.arange(0, self.offsets_full.size, max(1, int(r_stride)), dtype=int)

        self.Nz_inv = int(self.iz_use.size)
        self.Nf_inv = int(self.jf_use.size)
        self.Nr_inv = int(self.ir_use.size)

    def _valid_mask_selected(self) -> np.ndarray:
        return self.valid_mask_full[np.ix_(self.jf_use, self.ir_use)]

    @staticmethod
    def _apply_fr_mask(arr: np.ndarray, mask_fr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr)
        if arr.ndim == 4:  # Nz,Nf,Nr,Nx
            return arr[:, mask_fr, :]
        if arr.ndim == 5:  # Nz,Nf,Nr,Nx,2 or Nm,Nz,Nf,Nr,Nx
            if arr.shape[-1] == 2:
                return arr[:, mask_fr, :, :]
            return arr[:, :, mask_fr, :]
        if arr.ndim == 6:  # Nm,Nz,Nf,Nr,Nx,2
            return arr[:, :, mask_fr, :, :]
        raise ValueError(f"Unsupported array shape for frequency-offset mask: {arr.shape}")

    def _select_obs_raw(self):
        iz, jf, ir = self.iz_use, self.jf_use, self.ir_use
        H_obs = self.H_obs_cplx_full[np.ix_(iz, jf, ir, np.arange(self.Nc))]
        sigma_rel = self.sigma_rel_full[np.ix_(iz, jf, ir, np.arange(self.Nc))]
        mask = self._valid_mask_selected()
        return self._apply_fr_mask(H_obs, mask), self._apply_fr_mask(sigma_rel, mask), mask

    def _select_obs_ratio(self):
        if self.Y_ratio_obs_full is None or self.sigma_ratio_full is None:
            raise RuntimeError("ratio observations are not loaded.")
        iz, jf, ir = self.iz_use, self.jf_use, self.ir_use
        Y_obs = self.Y_ratio_obs_full[np.ix_(iz, jf, ir)]
        sig = self.sigma_ratio_full[np.ix_(iz, jf, ir)]
        mask = self._valid_mask_selected()
        return self._apply_fr_mask(Y_obs, mask), self._apply_fr_mask(sig, mask), mask

    def _project(self, q: np.ndarray) -> np.ndarray:
        if self.hard_bounds is None or not self.project_bounds:
            return np.asarray(q, float).ravel()
        return project_q(q, self.spec, self.hard_bounds)

    def _grid_selected(self):
        iz, jf, ir = self.iz_use, self.jf_use, self.ir_use
        return (
            self.z_meas_full[iz],
            self.freqs_full[jf],
            self.xR_full[np.ix_(iz, ir)],
            self.zR_full[np.ix_(iz, ir)],
            self.well_incl_rad_full[iz],
        )

    def forward_complex9(self, rhoh: np.ndarray, a: np.ndarray, zb: np.ndarray, theta_rad: float) -> np.ndarray:
        zT, freqs, xR, zR, inc = self._grid_selected()
        return forward_3t3r_cuda(
            freqs_hz=freqs,
            zT_user=zT,
            xR_user=xR,
            zR_user=zR,
            well_incl_rad=inc,
            sigma_h=1.0 / np.asarray(rhoh, float),
            sigma_v=np.asarray(a, float) / np.asarray(rhoh, float),
            interfaces_z_user=np.asarray(zb, float),
            theta_form_rad=float(theta_rad),
            yR_user=0.0,
            eps_rho=float(self.fc.eps_rho),
            use_tool_rotation=bool(self.fc.use_tool_rotation),
        )

    def forward_complex(self, rhoh: np.ndarray, a: np.ndarray, zb: np.ndarray, theta_rad: float) -> np.ndarray:
        zT, freqs, xR, zR, inc = self._grid_selected()
        H9 = forward_3t3r_cuda(
            freqs_hz=freqs,
            zT_user=zT,
            xR_user=xR,
            zR_user=zR,
            well_incl_rad=inc,
            sigma_h=1.0 / np.asarray(rhoh, float),
            sigma_v=np.asarray(a, float) / np.asarray(rhoh, float),
            interfaces_z_user=np.asarray(zb, float),
            theta_form_rad=float(theta_rad),
            yR_user=0.0,
            eps_rho=float(self.fc.eps_rho),
            use_tool_rotation=bool(self.fc.use_tool_rotation),
        )
        if self.channels == GPU_CHANNELS:
            return H9
        H = np.zeros((self.Nz_inv, self.Nf_inv, self.Nr_inv, self.Nc), dtype=np.complex128)
        for ic, ch in enumerate(self.channels):
            if ch not in GPU_CHANNELS:
                raise KeyError(f"GPU forward missing requested channel '{ch}'.")
            H[..., ic] = H9[..., GPU_CHANNELS.index(ch)]
        return H

    def _raw_residual_from_pred(self, H_pred: np.ndarray) -> np.ndarray:
        H_obs, sigma_rel, mask = self._select_obs_raw()
        sigma_rel = np.maximum(sigma_rel, self.sigma_floor)
        H_pred_m = self._apply_fr_mask(H_pred, mask)
        sigma_c = np.maximum(np.abs(H_obs), self.eps) * sigma_rel + self.eps
        R = (H_pred_m - H_obs) / sigma_c
        return np.concatenate([R.real.ravel(), R.imag.ravel()])

    def _ratio_residual_from_H9(self, H9: np.ndarray) -> np.ndarray:
        Y_pred, _, _ = compute_ratio_lnamp_phase(H9, GPU_CHANNELS, unwrap_axis=None)
        Y_obs, sig, mask = self._select_obs_ratio()
        Y_pred_m = self._apply_fr_mask(Y_pred, mask)
        sig = np.maximum(sig, self.sigma_floor)
        r_ln = (Y_pred_m[..., 0] - Y_obs[..., 0]) / sig[..., 0]
        r_ph = wrap_phase_deg(Y_pred_m[..., 1] - Y_obs[..., 1]) / np.maximum(sig[..., 1], self.sigma_floor)
        return np.concatenate([r_ln.ravel(), r_ph.ravel()])

    def _residual_from_H9(self, H9: np.ndarray) -> np.ndarray:
        parts = []
        if self.data_mode in ("raw", "hybrid"):
            if self.channels == GPU_CHANNELS:
                H_pred = H9
            else:
                H_pred = np.zeros((self.Nz_inv, self.Nf_inv, self.Nr_inv, self.Nc), dtype=np.complex128)
                for ic, ch in enumerate(self.channels):
                    if ch not in GPU_CHANNELS:
                        raise KeyError(f"GPU forward missing requested channel '{ch}'.")
                    H_pred[..., ic] = H9[..., GPU_CHANNELS.index(ch)]
            parts.append(self._raw_residual_from_pred(H_pred))
        if self.data_mode in ("ratio", "hybrid"):
            parts.append(self._ratio_residual_from_H9(H9))
        if not parts:
            raise RuntimeError("No residual components were selected.")
        r = np.concatenate(parts)
        return np.where(np.isfinite(r), r, self.nan_penalty)

    def _prior_residual(self, q: np.ndarray) -> np.ndarray:
        pr = self.prior_reg
        if (not pr.enabled) or pr.q_prior is None:
            return np.zeros(0, dtype=float)
        q = self._project(q)
        qpr = self._project(pr.q_prior)
        rho, a, zb, th = unpack_q(q, self.spec, bnd=None, do_project=False)
        rho_p, a_p, zb_p, th_p = unpack_q(qpr, self.spec, bnd=None, do_project=False)
        parts = []
        if pr.w_rho > 0:
            parts.append(np.sqrt(pr.w_rho) * (np.log(rho) - np.log(rho_p)) / max(pr.sigma_log_rho, 1e-12))
        if pr.w_a > 0:
            parts.append(np.sqrt(pr.w_a) * (np.log(a) - np.log(a_p)) / max(pr.sigma_log_a, 1e-12))
        if pr.w_zb > 0 and zb.size:
            n = min(zb.size, zb_p.size)
            parts.append(np.sqrt(pr.w_zb) * (zb[:n] - zb_p[:n]) / max(pr.sigma_zb_m, 1e-12))
        if pr.w_theta > 0:
            parts.append(np.sqrt(pr.w_theta) * np.array([(np.rad2deg(th) - np.rad2deg(th_p)) / max(pr.sigma_theta_deg, 1e-12)]))
        if not parts:
            return np.zeros(0, dtype=float)
        r = np.concatenate([np.asarray(x, float).ravel() for x in parts])
        return np.where(np.isfinite(r), r, self.nan_penalty)

    def _prior_residual_batch(self, q_batch: np.ndarray) -> np.ndarray:
        q_batch = np.asarray(q_batch, float)
        if q_batch.ndim == 1:
            q_batch = q_batch[None, :]
        parts = [self._prior_residual(q) for q in q_batch]
        if not parts or parts[0].size == 0:
            return np.zeros((q_batch.shape[0], 0), dtype=float)
        return np.vstack(parts)

    def residual(self, q: np.ndarray) -> Tuple[np.ndarray, float]:
        q = self._project(q)
        rhoh, a, zb, theta = unpack_q(q, self.spec, bnd=None, do_project=False)

        try:
            H9 = self.forward_complex9(rhoh, a, zb, theta)
        except Exception:
            # Conservative fallback size based on raw data; exact size is not essential for rejected steps.
            nvalid = int(np.sum(self._valid_mask_selected()))
            nraw = 2 * self.Nz_inv * nvalid * (self.Nc if self.data_mode in ("raw", "hybrid") else 0)
            nratio = 2 * self.Nz_inv * nvalid * (4 if self.data_mode in ("ratio", "hybrid") else 0)
            r = np.full(max(1, nraw + nratio), self.nan_penalty, float)
            return r, 0.5 * float(r @ r)

        if (not np.all(np.isfinite(H9.real))) or (not np.all(np.isfinite(H9.imag))):
            nvalid = int(np.sum(self._valid_mask_selected()))
            nraw = 2 * self.Nz_inv * nvalid * (self.Nc if self.data_mode in ("raw", "hybrid") else 0)
            nratio = 2 * self.Nz_inv * nvalid * (4 if self.data_mode in ("ratio", "hybrid") else 0)
            r = np.full(max(1, nraw + nratio), self.nan_penalty, float)
            return r, 0.5 * float(r @ r)

        try:
            r = self._residual_from_H9(np.asarray(H9, dtype=np.complex128))
        except Exception:
            nvalid = int(np.sum(self._valid_mask_selected()))
            nraw = 2 * self.Nz_inv * nvalid * (self.Nc if self.data_mode in ("raw", "hybrid") else 0)
            nratio = 2 * self.Nz_inv * nvalid * (4 if self.data_mode in ("ratio", "hybrid") else 0)
            r = np.full(max(1, nraw + nratio), self.nan_penalty, float)
        r_prior = self._prior_residual(q)
        if r_prior.size:
            r = np.concatenate([r, r_prior])
        return r, 0.5 * float(r @ r)


# -----------------------------------------------------------------------------
# Batch residual and finite-difference Jacobian
# -----------------------------------------------------------------------------
@dataclass
class FDSteps:
    fd_rel: float = 1e-3
    fd_abs_zb: float = 1e-3
    fd_abs_theta_deg: float = 1e-2


def fd_step_for_param(q: np.ndarray, i: int, spec: ModelSpec, steps: FDSteps) -> float:
    L, Nb = spec.L, spec.Nb
    i1 = L
    i2 = i1 + L
    i3 = i2 + 1
    i4 = i3 + max(Nb - 1, 0)

    if i < i2:
        return steps.fd_rel * max(abs(float(q[i])), 1.0)
    if i == i2 or (i3 <= i < i4):
        return float(steps.fd_abs_zb)
    if i == i4:
        return np.deg2rad(float(steps.fd_abs_theta_deg))
    return steps.fd_rel


def _raw_residual_batch_from_Hpred(inv: FixedNLevel0Inversion, H_pred_b: np.ndarray) -> np.ndarray:
    nm = H_pred_b.shape[0]
    H_obs, sigma_rel, mask = inv._select_obs_raw()
    sigma_rel = np.maximum(sigma_rel, inv.sigma_floor)
    H_pred_m = inv._apply_fr_mask(H_pred_b, mask)
    sigma_c = np.maximum(np.abs(H_obs), inv.eps) * sigma_rel + inv.eps
    R = (H_pred_m - H_obs[None, ...]) / sigma_c[None, ...]
    return np.concatenate([R.real.reshape(nm, -1), R.imag.reshape(nm, -1)], axis=1)


def _ratio_residual_batch_from_H9(inv: FixedNLevel0Inversion, H9_b: np.ndarray) -> np.ndarray:
    nm = H9_b.shape[0]
    Y_pred_b, _, _ = compute_ratio_lnamp_phase(H9_b, GPU_CHANNELS, unwrap_axis=None)
    Y_obs, sig, mask = inv._select_obs_ratio()
    sig = np.maximum(sig, inv.sigma_floor)
    Y_pred_m = inv._apply_fr_mask(Y_pred_b, mask)
    r_ln = (Y_pred_m[..., 0] - Y_obs[None, ..., 0]) / sig[None, ..., 0]
    r_ph = wrap_phase_deg(Y_pred_m[..., 1] - Y_obs[None, ..., 1]) / np.maximum(sig[None, ..., 1], inv.sigma_floor)
    return np.concatenate([r_ln.reshape(nm, -1), r_ph.reshape(nm, -1)], axis=1)


def residual_batch_from_H9(inv: FixedNLevel0Inversion, H9_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    nm = H9_b.shape[0]
    parts = []
    if inv.data_mode in ("raw", "hybrid"):
        if inv.channels == GPU_CHANNELS:
            H_pred_b = H9_b
        else:
            H_pred_b = np.zeros((nm, inv.Nz_inv, inv.Nf_inv, inv.Nr_inv, inv.Nc), dtype=np.complex128)
            for ic, ch in enumerate(inv.channels):
                if ch not in GPU_CHANNELS:
                    raise KeyError(f"GPU batch forward missing requested channel '{ch}'.")
                H_pred_b[..., ic] = H9_b[..., GPU_CHANNELS.index(ch)]
        parts.append(_raw_residual_batch_from_Hpred(inv, H_pred_b))
    if inv.data_mode in ("ratio", "hybrid"):
        parts.append(_ratio_residual_batch_from_H9(inv, H9_b))
    if not parts:
        raise RuntimeError("No residual components were selected.")
    r_batch = np.concatenate(parts, axis=1)
    r_batch = np.where(np.isfinite(r_batch), r_batch, inv.nan_penalty)
    phi_batch = 0.5 * np.sum(r_batch * r_batch, axis=1)
    return r_batch, phi_batch


def residual_batch_gpu(inv: FixedNLevel0Inversion, q_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    q_batch = np.asarray(q_batch, float)
    if q_batch.ndim == 1:
        q_batch = q_batch[None, :]
    nm = int(q_batch.shape[0])

    rho_list, a_list, zb_list, theta_list = [], [], [], []
    for im in range(nm):
        q_proj = inv._project(q_batch[im])
        rhoh, a, zb, theta = unpack_q(q_proj, inv.spec, bnd=None, do_project=False)
        rho_list.append(rhoh)
        a_list.append(a)
        zb_list.append(zb)
        theta_list.append(theta)

    rho_b = np.asarray(rho_list, dtype=np.float64)
    a_b = np.asarray(a_list, dtype=np.float64)
    zb_b = np.asarray(zb_list, dtype=np.float64)
    theta_b = np.asarray(theta_list, dtype=np.float64)

    zT, freqs, xR, zR, inc = inv._grid_selected()
    H9_b = forward_3t3r_cuda_model_batch(
        freqs_hz=freqs,
        zT_user=zT,
        xR_user=xR,
        zR_user=zR,
        well_incl_rad=inc,
        sigma_h_batch=1.0 / rho_b,
        sigma_v_batch=a_b / rho_b,
        interfaces_z_user_batch=zb_b,
        theta_form_rad_batch=theta_b,
        yR_user=0.0,
        eps_rho=float(inv.fc.eps_rho),
        use_tool_rotation=bool(inv.fc.use_tool_rotation),
    )

    try:
        r_batch, phi_batch = residual_batch_from_H9(inv, H9_b)
        r_prior = inv._prior_residual_batch(q_batch)
        if r_prior.shape[1] > 0:
            r_batch = np.concatenate([r_batch, r_prior], axis=1)
            phi_batch = 0.5 * np.sum(r_batch * r_batch, axis=1)
        return r_batch, phi_batch
    except Exception:
        nvalid = int(np.sum(inv._valid_mask_selected()))
        nraw = 2 * inv.Nz_inv * nvalid * (inv.Nc if inv.data_mode in ("raw", "hybrid") else 0)
        nratio = 2 * inv.Nz_inv * nvalid * (4 if inv.data_mode in ("ratio", "hybrid") else 0)
        m = max(1, nraw + nratio)
        r_bad = np.full((nm, m), inv.nan_penalty, float)
        return r_bad, 0.5 * np.sum(r_bad * r_bad, axis=1)


def jacobian_fd_gpu_batch(inv: FixedNLevel0Inversion, q: np.ndarray, steps: FDSteps) -> Tuple[np.ndarray, np.ndarray, float]:
    q = inv._project(np.asarray(q, float).ravel())
    p = q.size

    q_batch = np.tile(q[None, :], (p + 1, 1))
    h_list = np.zeros(p, dtype=float)
    for i in range(p):
        h_list[i] = fd_step_for_param(q, i, inv.spec, steps)
        q_batch[i + 1, i] += h_list[i]

    r_batch, phi_batch = residual_batch_gpu(inv, q_batch)
    r0 = r_batch[0].copy()
    J = np.empty((r0.size, p), dtype=float)
    for i in range(p):
        col = (r_batch[i + 1] - r0) / h_list[i]
        J[:, i] = np.where(np.isfinite(col), col, 0.0)
    return J, r0, float(phi_batch[0])


# -----------------------------------------------------------------------------
# Levenberg-Marquardt
# -----------------------------------------------------------------------------
@dataclass
class LMOptions:
    lam0: float = 10.0
    max_iter: int = 8
    max_trials: int = 10
    lam_up: float = 2.0
    lam_down: float = 3.0
    tol_phi_rel: float = 1e-6
    tol_dq: float = 1e-8
    patience: int = 5
    J_every: int = 1
    stalled_refresh: bool = True


def lm_solve(
    inv: FixedNLevel0Inversion,
    q0: np.ndarray,
    steps: FDSteps,
    opt: LMOptions,
    *,
    error_path: str = "",
    verbose: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    q = inv._project(np.asarray(q0, float).ravel().copy())
    lam = float(opt.lam0)
    t_start = time.perf_counter()

    f_err = None
    if error_path:
        f_err = open(error_path, "w", encoding="utf-8")
        f_err.write("# it phi lam dq_norm rel_drop tJ t_it refresh\n")

    def log(s: str) -> None:
        if verbose:
            print(s)

    def write_err(it: int, phi: float, lamv: float, dq: float, rel: float, tJ: float, tit: float, refresh: int) -> None:
        if f_err is not None:
            f_err.write(f"{it:4d} {phi:.6e} {lamv:.6e} {dq:.6e} {rel:.6e} {tJ:.6e} {tit:.6e} {refresh:d}\n")

    r, phi = inv.residual(q)
    log(
        f"[s00]     init phi={phi:.6e}, |r|={np.linalg.norm(r):.6e}, P={q.size}, "
        f"Nz_inv={inv.Nz_inv}, Nf_inv={inv.Nf_inv}, Nr_inv={inv.Nr_inv}"
    )
    write_err(0, float(phi), lam, 0.0, 0.0, 0.0, 0.0, 0)

    if opt.max_iter <= 0:
        if f_err is not None:
            f_err.close()
        return q, {
            "hist": {"phi": [float(phi)], "lam": [lam], "tJ": [0.0], "tit": []},
            "elapsed": time.perf_counter() - t_start,
            "q_final": q.copy(),
            "phi_final": float(phi),
            "stopped_reason": "max_iter<=0",
        }

    t0 = time.perf_counter()
    J, r, phi = jacobian_fd_gpu_batch(inv, q, steps)
    tJ_init = time.perf_counter() - t0
    log(f"[s00]     (J) built in {tJ_init:.2f}s  phi={phi:.6e}, |r|={np.linalg.norm(r):.6e}")

    hist = {"phi": [float(phi)], "lam": [float(lam)], "tJ": [float(tJ_init)], "tit": []}
    small_drop_count = 0
    stopped_reason = "max_iter reached"

    for it in range(opt.max_iter):
        it_t0 = time.perf_counter()

        JTJ = J.T @ J
        g = J.T @ r
        diag = np.diag(JTJ).copy()
        diag = np.where(diag <= 0.0, 1.0, diag)

        best_phi = float(phi)
        best_q = q.copy()
        best_r = r.copy()
        improved = False
        lam_try = float(lam)
        dq_norm_try = 0.0

        for _ in range(opt.max_trials):
            A = JTJ + lam_try * np.diag(diag)
            try:
                dq = -np.linalg.solve(A, g)
            except np.linalg.LinAlgError:
                dq = -np.linalg.lstsq(A, g, rcond=None)[0]

            q_try = inv._project(q + dq)
            r_try, phi_try = inv.residual(q_try)
            if np.isfinite(phi_try) and phi_try < best_phi:
                best_q = q_try
                best_r = r_try
                best_phi = float(phi_try)
                improved = True
                dq_norm_try = float(np.linalg.norm(dq))
                break
            lam_try *= opt.lam_up

        if (not improved) and opt.stalled_refresh:
            t0 = time.perf_counter()
            J, r, phi = jacobian_fd_gpu_batch(inv, q, steps)
            tJ_refresh = time.perf_counter() - t0
            JTJ = J.T @ J
            g = J.T @ r
            diag = np.diag(JTJ).copy()
            diag = np.where(diag <= 0.0, 1.0, diag)

            lam_try = max(lam, 1.0)
            for _ in range(opt.max_trials):
                A = JTJ + lam_try * np.diag(diag)
                try:
                    dq = -np.linalg.solve(A, g)
                except np.linalg.LinAlgError:
                    dq = -np.linalg.lstsq(A, g, rcond=None)[0]

                q_try = inv._project(q + dq)
                r_try, phi_try = inv.residual(q_try)
                if np.isfinite(phi_try) and phi_try < float(phi):
                    best_q = q_try
                    best_r = r_try
                    best_phi = float(phi_try)
                    improved = True
                    dq_norm_try = float(np.linalg.norm(dq))
                    break
                lam_try *= opt.lam_up
            log(f"[s00]     [stall_refresh] refreshed J in {tJ_refresh:.2f}s, retry improved={int(improved)}")

        if not improved:
            tit = time.perf_counter() - it_t0
            stopped_reason = "STALLED (no trial improved)"
            log(f"[s00]    it={it:02d} STALLED phi={phi:.3e}, lam={lam_try:.2e}, t(it)={tit:.2f}s")
            write_err(it + 1, float(phi), float(lam_try), 0.0, 0.0, 0.0, tit, 0)
            break

        q_old = q
        phi_old = float(phi)

        q = best_q
        r = best_r
        phi = best_phi
        lam = max(float(lam_try) / opt.lam_down, 1e-15)

        dq_norm = float(np.linalg.norm(q - q_old))
        rel_drop = (phi_old - phi) / max(phi_old, 1e-30)

        small_drop_count = small_drop_count + 1 if rel_drop < opt.tol_phi_rel else 0

        refresh = (opt.J_every <= 1) or ((it + 1) % int(opt.J_every) == 0)
        if it == opt.max_iter - 1:
            refresh = False

        tJ_used = 0.0
        if refresh:
            t0 = time.perf_counter()
            J, r, phi = jacobian_fd_gpu_batch(inv, q, steps)
            tJ_used = time.perf_counter() - t0

        tit = time.perf_counter() - it_t0
        hist["phi"].append(float(phi))
        hist["lam"].append(float(lam))
        hist["tJ"].append(float(tJ_used))
        hist["tit"].append(float(tit))

        log(
            f"[s00]    it={it:02d} phi={phi_old:.3e} -> {phi:.3e}, "
            f"lam={lam:.2e}, |dq|={dq_norm:.3e}, rel_drop={rel_drop:.3e}, "
            f"t(J)={tJ_used:.2f}s, t(it)={tit:.2f}s, refresh={int(refresh)}"
        )
        write_err(it + 1, float(phi), float(lam), dq_norm, rel_drop, tJ_used, tit, int(refresh))

        if dq_norm < opt.tol_dq:
            stopped_reason = f"|dq|<{opt.tol_dq:g}"
            log(f"[s00]    stop: |dq| {dq_norm:.3e} < {opt.tol_dq:.3e}")
            break
        if small_drop_count >= int(max(1, opt.patience)):
            stopped_reason = f"patience reached (rel_drop<{opt.tol_phi_rel:g} for {opt.patience} steps)"
            log(f"[s00]    stop: patience {opt.patience} reached")
            break

    if f_err is not None:
        f_err.close()

    return q, {
        "hist": hist,
        "elapsed": time.perf_counter() - t_start,
        "q_final": q.copy(),
        "phi_final": float(phi),
        "stopped_reason": stopped_reason,
    }


# -----------------------------------------------------------------------------
# Output
# -----------------------------------------------------------------------------
def save_npz(path: str, q: np.ndarray, spec: ModelSpec, inv: FixedNLevel0Inversion, info: Dict[str, Any], q_init=None):
    q = inv._project(q)
    rhoh, a, zb, theta = unpack_q(q, spec, bnd=inv.hard_bounds, do_project=True)
    np.savez(
        path,
        q=np.asarray(q, float),
        q_init=np.asarray(q_init, float) if q_init is not None else np.array([]),
        L=np.array([spec.L], int),
        Nb=np.array([spec.Nb], int),
        tmin=np.array([spec.tmin], float),
        rhoh=rhoh,
        a=a,
        zb=zb,
        theta_rad=np.array([theta], float),
        iz_use=inv.iz_use,
        jf_use=inv.jf_use,
        ir_use=inv.ir_use,
        data_mode=np.array([inv.data_mode], dtype=object),
        phi_final=np.array([info.get("phi_final", np.nan)], float),
        elapsed=np.array([info.get("elapsed", np.nan)], float),
        stopped_reason=np.array([str(info.get("stopped_reason", ""))], dtype=object),
        prior_reg_enabled=np.array([bool(inv.prior_reg.enabled)]),
        prior_reg_weights=np.array([inv.prior_reg.w_rho, inv.prior_reg.w_a, inv.prior_reg.w_zb, inv.prior_reg.w_theta], float),
    )


def load_npz_init(path: str, spec: ModelSpec) -> np.ndarray:
    d = np.load(path, allow_pickle=True)
    q = np.asarray(d["q"], float).ravel()
    expected = spec.L + spec.L + 1 + max(spec.Nb - 1, 0) + 1
    if q.size != expected:
        raise ValueError(f"--init_npz q size mismatch: got {q.size}, expected {expected}")
    return q


def save_model_dat(path: str, rhoh: np.ndarray, a: np.ndarray, zb: np.ndarray, theta_rad: float) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Final model parameters\n")
        f.write("# layer: i rhoh_ohmm a\n")
        for i in range(np.asarray(rhoh).size):
            f.write(f"{i:4d} {rhoh[i]:.10e} {a[i]:.10e}\n")
        f.write("# interface: j zb_m(+down)\n")
        for j in range(np.asarray(zb).size):
            f.write(f"{j:4d} {zb[j]:.10e}\n")
        f.write(f"# theta_deg {np.rad2deg(theta_rad):.10e}\n")


def save_fit_dat(path: str, inv: FixedNLevel0Inversion, q_est: np.ndarray) -> None:
    q_est = inv._project(np.asarray(q_est, float).ravel())
    rhoh, a, zb, theta = unpack_q(q_est, inv.spec, bnd=inv.hard_bounds, do_project=True)
    H_pred = inv.forward_complex(rhoh, a, zb, theta)

    iz, jf, ir = inv.iz_use, inv.jf_use, inv.ir_use
    H_obs = inv.H_obs_cplx_full[np.ix_(iz, jf, ir, np.arange(inv.Nc))]
    sigma_rel = inv.sigma_rel_full[np.ix_(iz, jf, ir, np.arange(inv.Nc))]
    sigma_rel = np.maximum(sigma_rel, inv.sigma_floor)
    sigma_abs = np.maximum(np.abs(H_obs), inv.eps) * sigma_rel + inv.eps

    z_use = inv.z_meas_full[iz]
    f_use = inv.freqs_full[jf]
    r_use = inv.offsets_full[ir]

    with open(path, "w", encoding="utf-8") as f:
        f.write("# iz jf ir ic z_m f_hz offset_m ch Hobs_re Hobs_im Hpred_re Hpred_im sigma_abs sigma_rel\n")
        for iz0 in range(len(iz)):
            for jf0 in range(len(jf)):
                for ir0 in range(len(ir)):
                    for ic, ch in enumerate(inv.channels):
                        ho = H_obs[iz0, jf0, ir0, ic]
                        hp = H_pred[iz0, jf0, ir0, ic]
                        f.write(
                            f"{iz0:4d} {jf0:3d} {ir0:3d} {ic:3d} "
                            f"{z_use[iz0]:.10e} {f_use[jf0]:.10e} {r_use[ir0]:.10e} {ch} "
                            f"{ho.real:.10e} {ho.imag:.10e} {hp.real:.10e} {hp.imag:.10e} "
                            f"{sigma_abs[iz0, jf0, ir0, ic]:.10e} {sigma_rel[iz0, jf0, ir0, ic]:.10e}\n"
                        )


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Clean fixed-N Level-0 GPU inversion with batch CUDA Jacobian.")
    ap.add_argument("--case", required=True, help="Input HDF5 case file.")
    ap.add_argument("--save_npz", default="gpu_result.npz", help="Output NPZ path.")
    ap.add_argument("--init_npz", default="", help="Optional continuation from previous NPZ q.")

    ap.add_argument("--data_mode", choices=["raw", "ratio", "hybrid"], default="raw", help="raw=complex 9-channel residual; ratio=USDA/USDP/... lnamp/phase; hybrid=both.")
    ap.add_argument("--use_model_initial", type=int, default=1, help="1=use optional /model_initial as q0 when present; otherwise use /model_prior.")
    ap.add_argument("--use_prior_reg", type=int, default=0, help="1=append well/seismic prior-similarity residuals based on /model_prior.")
    ap.add_argument("--w_rho_prior", type=float, default=1.0)
    ap.add_argument("--w_a_prior", type=float, default=1.0)
    ap.add_argument("--w_zb_prior", type=float, default=1.0)
    ap.add_argument("--w_theta_prior", type=float, default=1.0)
    ap.add_argument("--sigma_log_rho_prior", type=float, default=0.25)
    ap.add_argument("--sigma_log_a_prior", type=float, default=0.20)
    ap.add_argument("--sigma_zb_prior_m", type=float, default=1.0)
    ap.add_argument("--sigma_theta_prior_deg", type=float, default=2.0)
    ap.add_argument("--max_iter", type=int, default=8)
    ap.add_argument("--lam0", type=float, default=10.0)
    ap.add_argument("--max_trials", type=int, default=10)
    ap.add_argument("--J_every", type=int, default=1)
    ap.add_argument("--tol_phi_rel", type=float, default=1e-6)
    ap.add_argument("--tol_dq", type=float, default=1e-8)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--stalled_refresh", type=int, default=1)

    ap.add_argument("--z_stride", type=int, default=1)
    ap.add_argument("--f_stride", type=int, default=1)
    ap.add_argument("--r_stride", type=int, default=1)

    ap.add_argument("--fd_rel", type=float, default=1e-3)
    ap.add_argument("--fd_abs_zb", type=float, default=1e-3)
    ap.add_argument("--fd_abs_theta_deg", type=float, default=1e-2)

    ap.add_argument("--rho_min", type=float, default=0.1)
    ap.add_argument("--rho_max", type=float, default=500.0)
    ap.add_argument("--a_min", type=float, default=0.5)
    ap.add_argument("--a_max", type=float, default=5.0)
    ap.add_argument("--theta_min_deg", type=float, default=0.0)
    ap.add_argument("--theta_max_deg", type=float, default=90.0)
    ap.add_argument("--zb0_min_m", type=float, default=float("nan"))
    ap.add_argument("--zb0_max_m", type=float, default=float("nan"))
    ap.add_argument("--zb_max_m", type=float, default=float("nan"))
    ap.add_argument("--thk_max_m", type=float, default=float("nan"))
    ap.add_argument("--project_bounds", type=int, default=1)
    ap.add_argument("--nan_penalty", type=float, default=1e6)

    ap.add_argument("--screen", type=int, default=1)
    ap.add_argument("--save_fit", type=int, default=1, help="1=save *_model.dat and *_fit.dat.")
    # Compatibility placeholders: accepted but intentionally unused.
    ap.add_argument("--n_jobs", type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument("--jac_chunksize", type=int, default=1, help=argparse.SUPPRESS)

    args = ap.parse_args()

    meta, geometry, model_prior, model_true, data_obs = read_case_h5(args.case)
    model_initial = read_model_initial_h5(args.case)
    model_constraint = read_model_constraint_h5(args.case)

    rho_prior = as_1d(model_prior["rhoh_prior_ohmm"], "rhoh_prior_ohmm")
    L = int(rho_prior.size)
    Nb = max(L - 1, 0)
    tmin = float(np.asarray(model_prior.get("tmin_m", [0.5])).ravel()[0])
    spec = ModelSpec(L=L, Nb=Nb, tmin=tmin)
    bnd = bounds_from_args_and_geometry(args, geometry["z_meas"], spec)

    H_reim = np.asarray(data_obs["H_reim"])
    Nz, Nf, Nr, Nc, _ = H_reim.shape

    print("### Fixed-N GPU inversion (clean)")
    print(f"  L={L} layers, Nb={Nb}, tmin={tmin:g} m")
    print(f"  data(full): Nz={Nz}, Nf={Nf}, Nr={Nr}, Nc={Nc}")
    print(
        f"  data(used): Nz_inv={np.arange(0, Nz, max(1,args.z_stride)).size} "
        f"(z_stride={args.z_stride}), Nf_inv={np.arange(0, Nf, max(1,args.f_stride)).size} "
        f"(f_stride={args.f_stride}), Nr_inv={np.arange(0, Nr, max(1,args.r_stride)).size} "
        f"(r_stride={args.r_stride})"
    )
    valid_mask = np.asarray(geometry.get("valid_freq_offset_mask", np.ones((Nf, Nr), dtype=bool))).astype(bool)
    print(f"  channels: {list(data_obs['channels'])}")
    print(f"  data_mode: {args.data_mode}")
    print(f"  q0 source: {'model_initial' if (model_initial is not None and int(args.use_model_initial)==1) else 'model_prior'}")
    print(f"  prior/constraint source: {'model_constraint' if model_constraint is not None else 'model_prior'}")
    print(f"  prior regularization: {bool(int(args.use_prior_reg))}")
    print(f"  valid frequency-offset pairs: {int(np.sum(valid_mask))}/{valid_mask.size}\n")

    if model_constraint is not None:
        q_prior_ref = project_q(constraint_to_qprior(model_constraint, spec), spec, bnd)
    else:
        q_prior_ref = project_q(prior_to_q0(model_prior, spec), spec, bnd)
    prior_reg = PriorRegConfig(
        enabled=bool(int(args.use_prior_reg)),
        q_prior=q_prior_ref,
        w_rho=float(args.w_rho_prior),
        w_a=float(args.w_a_prior),
        w_zb=float(args.w_zb_prior),
        w_theta=float(args.w_theta_prior),
        sigma_log_rho=float(args.sigma_log_rho_prior),
        sigma_log_a=float(args.sigma_log_a_prior),
        sigma_zb_m=float(args.sigma_zb_prior_m),
        sigma_theta_deg=float(args.sigma_theta_prior_deg),
    )

    inv = FixedNLevel0Inversion(
        case={"meta": meta, "geometry": geometry, "model_prior": model_prior, "model_true": model_true, "data_obs": data_obs},
        spec=spec,
        z_stride=args.z_stride,
        f_stride=args.f_stride,
        r_stride=args.r_stride,
        cfg=ForwardConfig(eps_rho=1e-6, use_tool_rotation=True),
        hard_bounds=bnd,
        project_bounds=bool(int(args.project_bounds)),
        nan_penalty=float(args.nan_penalty),
        data_mode=args.data_mode,
        prior_reg=prior_reg,
    )

    if model_initial is not None and int(args.use_model_initial) == 1:
        q0 = project_q(initial_to_q0(model_initial, spec), spec, bnd)
    else:
        q0 = project_q(prior_to_q0(model_prior, spec), spec, bnd)
    if args.init_npz.strip():
        q0 = project_q(load_npz_init(args.init_npz.strip(), spec), spec, bnd)

    rho0, a0, zb0, th0 = unpack_q(q0, spec, bnd=bnd, do_project=True)
    print("### Initial model")
    print("rhoh0:", fmt_arr(rho0))
    print("a0   :", fmt_arr(a0))
    print("zb0  :", fmt_arr(zb0))
    print("theta0 (deg):", float(np.rad2deg(th0)))
    print("")

    q_true = true_to_qtrue(model_true, spec)
    if q_true is not None:
        q_true = project_q(q_true, spec, bnd)
        rhoT, aT, zbT, thT = unpack_q(q_true, spec, bnd=bnd, do_project=True)
        print("### True model")
        print("rhoh_true:", fmt_arr(rhoT))
        print("a_true   :", fmt_arr(aT))
        print("zb_true  :", fmt_arr(zbT))
        print("theta_true (deg):", float(np.rad2deg(thT)))
        print("")

    steps = FDSteps(fd_rel=args.fd_rel, fd_abs_zb=args.fd_abs_zb, fd_abs_theta_deg=args.fd_abs_theta_deg)
    opt = LMOptions(
        lam0=args.lam0,
        max_iter=args.max_iter,
        max_trials=args.max_trials,
        J_every=max(1, args.J_every),
        tol_phi_rel=float(args.tol_phi_rel),
        tol_dq=float(args.tol_dq),
        patience=int(max(1, args.patience)),
        stalled_refresh=bool(int(args.stalled_refresh)),
    )

    root, _ = _split_npz_path(args.save_npz)
    error_path = f"{root}_error.dat"

    q_est, info = lm_solve(inv, q0, steps, opt, error_path=error_path, verbose=bool(int(args.screen)))

    rhoh, a, zb, theta = unpack_q(q_est, spec, bnd=bnd, do_project=True)
    print("\n### Estimated model")
    print("rhoh:", fmt_arr(rhoh))
    print("a   :", fmt_arr(a))
    print("zb  :", fmt_arr(zb))
    print("theta (deg):", float(np.rad2deg(theta)))
    print(f"### Total elapsed: {info['elapsed']:.2f} s")
    print("### Stopped reason:", info.get("stopped_reason", ""))

    save_npz(args.save_npz, q_est, spec, inv, info, q_init=q0)
    print(f"### Saved npz: {args.save_npz}")
    print(f"### Saved error trace: {error_path}")

    if int(args.save_fit) == 1:
        model_dat = f"{root}_model.dat"
        fit_dat = f"{root}_fit.dat"
        save_model_dat(model_dat, rhoh, a, zb, theta)
        save_fit_dat(fit_dat, inv, q_est)
        print(f"### Saved model dat: {model_dat}")
        print(f"### Saved fit dat  : {fit_dat}")


if __name__ == "__main__":
    main()
