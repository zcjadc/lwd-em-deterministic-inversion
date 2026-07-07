#!/usr/bin/env python3
"""Create D5 robustness/ablation case variants from an existing HDF5 inversion case.

This script is intentionally conservative: it copies the whole input case first,
then edits only observation-related fields and/or the valid frequency-offset mask.
Thus /model_initial, /model_constraint, /model_prior and /model_true are preserved.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import List, Sequence

# Allow running as `python scripts/D5_make_case_variant.py` from the project root.
# Python otherwise puts only the scripts/ directory on sys.path, so dataset.py
# located in the project root cannot be imported.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import h5py
import numpy as np

from lwdem.dataset import (
    complex_to_reim,
    reim_to_complex,
    complex_to_lnamp_phase,
    compute_ratio_lnamp_phase,
)


def _decode_str_list(arr) -> List[str]:
    arr = np.asarray(arr)
    out: List[str] = []
    for x in arr.ravel():
        if isinstance(x, (bytes, np.bytes_)):
            out.append(x.decode("utf-8"))
        else:
            out.append(str(x))
    return out


def _write_str_dataset(group: h5py.Group, name: str, values: Sequence[str]) -> None:
    if name in group:
        del group[name]
    dt = h5py.string_dtype(encoding="utf-8")
    group.create_dataset(name, data=np.array(list(values), dtype=dt))


def _replace_dataset(group: h5py.Group, name: str, data) -> None:
    if name in group:
        del group[name]
    group.create_dataset(name, data=np.asarray(data))


def _parse_csv(s: str) -> List[str]:
    return [x.strip() for x in str(s).split(",") if x.strip()]


def _select_channels(channels: List[str], mode: str, custom: str = "") -> List[str]:
    mode = mode.lower().strip()
    presets = {
        "all9": ["TxRx", "TxRy", "TxRz", "TyRx", "TyRy", "TyRz", "TzRx", "TzRy", "TzRz"],
        # Three coaxial/diagonal components.
        "diag3": ["TxRx", "TyRy", "TzRz"],
        # Components directly used by the standard Level-1 ratio formulas.
        "lookahead5": ["TxRx", "TyRy", "TxRz", "TzRx", "TzRz"],
        # Vertical-coupling subset; useful for look-ahead / boundary-sensitive response checks.
        "zcouple3": ["TxRz", "TzRx", "TzRz"],
        # Horizontal-only subset.
        "horiz4": ["TxRx", "TxRy", "TyRx", "TyRy"],
    }
    if mode == "custom":
        wanted = _parse_csv(custom)
    else:
        if mode not in presets:
            raise ValueError(f"unknown channel_mode={mode}; use {sorted(presets)} or custom")
        wanted = presets[mode]
    missing = [ch for ch in wanted if ch not in channels]
    if missing:
        raise ValueError(f"requested channels not found: {missing}; available={channels}")
    return wanted


def _band_mask(freqs: np.ndarray, offsets: np.ndarray, old_mask: np.ndarray, freq_band: str, offset_band: str) -> np.ndarray:
    freq_band = freq_band.lower().strip()
    offset_band = offset_band.lower().strip()
    freqs = np.asarray(freqs, float).ravel()
    offsets = np.asarray(offsets, float).ravel()
    old_mask = np.asarray(old_mask, bool)

    # Frequency presets are tuned for the contract instrument frequencies:
    # 2, 6, 12, 24, 48, 96 kHz. They also work with nearby values.
    if freq_band in ("all", "allfreq", "full"):
        fm = np.ones_like(freqs, dtype=bool)
    elif freq_band == "low":
        fm = freqs <= 12_000.0
    elif freq_band == "mid":
        fm = (freqs >= 12_000.0) & (freqs <= 48_000.0)
    elif freq_band == "high":
        fm = freqs >= 24_000.0
    elif freq_band == "low_mid":
        fm = freqs <= 48_000.0
    elif freq_band == "mid_high":
        fm = freqs >= 12_000.0
    else:
        raise ValueError("freq_band must be all, low, mid, high, low_mid, or mid_high")

    # Offset presets for 10--40 m source-receiver spacings.
    if offset_band in ("all", "alloffset", "full"):
        om = np.ones_like(offsets, dtype=bool)
    elif offset_band == "short":
        om = offsets <= 20.0
    elif offset_band == "mid":
        om = (offsets >= 15.0) & (offsets <= 30.0)
    elif offset_band == "long":
        om = offsets >= 25.0
    elif offset_band == "short_mid":
        om = offsets <= 30.0
    elif offset_band == "mid_long":
        om = offsets >= 15.0
    else:
        raise ValueError("offset_band must be all, short, mid, long, short_mid, or mid_long")

    new_mask = old_mask & fm[:, None] & om[None, :]
    if not np.any(new_mask):
        raise ValueError(f"empty valid frequency-offset mask for freq_band={freq_band}, offset_band={offset_band}")
    return new_mask


def _update_level1_from_H(obs: h5py.Group, H: np.ndarray, channels: List[str], *,
                          ln_sigma: float, phase_sigma_deg: float, ratio_sigma_factor: float) -> None:
    # Ratio formulas require all standard channels. If a raw-channel ablation case removed
    # some channels, keep existing Level-1 datasets because D5 channel suite runs raw mode.
    required = {"TxRx", "TyRy", "TxRz", "TzRx", "TzRz"}
    if not required.issubset(set(channels)):
        return
    Y, ratio_names, ratio_obs_names = compute_ratio_lnamp_phase(H, channels, unwrap_axis=None)
    _replace_dataset(obs, "Y_ratio_lnamp_phase", Y)
    _write_str_dataset(obs, "ratio_feature_names", ratio_names)
    _write_str_dataset(obs, "ratio_observable_names", ratio_obs_names)

    if "sigma_ratio_lnamp_phase" in obs:
        sig_old = np.asarray(obs["sigma_ratio_lnamp_phase"], float)
        sig = np.array(sig_old, copy=True)
    else:
        sig = np.zeros_like(Y, dtype=float)
    # Conservative propagated sigma for Level-1 ratios. Ratio observables combine two to
    # four raw components; using a factor of 2 is a safe default and avoids over-weighting.
    if ln_sigma > 0:
        sig[..., 0] = np.maximum(sig[..., 0], ratio_sigma_factor * ln_sigma)
    if phase_sigma_deg > 0:
        sig[..., 1] = np.maximum(sig[..., 1], ratio_sigma_factor * phase_sigma_deg)
    _replace_dataset(obs, "sigma_ratio_lnamp_phase", sig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_case", required=True)
    ap.add_argument("--out_case", required=True)

    # Noise perturbation in ln-amplitude and phase degrees. A zero value leaves the data unchanged.
    ap.add_argument("--noise_ln_sigma", type=float, default=0.0)
    ap.add_argument("--noise_phase_deg", type=float, default=0.0)
    ap.add_argument("--noise_seed", type=int, default=0)
    ap.add_argument("--sigma_mode", choices=["max", "quadrature", "replace"], default="max")
    ap.add_argument("--ratio_sigma_factor", type=float, default=2.0)

    # Channel and band ablation.
    ap.add_argument("--channel_mode", default="all9", help="all9, diag3, lookahead5, zcouple3, horiz4, custom")
    ap.add_argument("--custom_channels", default="")
    ap.add_argument("--freq_band", default="all", help="all, low, mid, high, low_mid, mid_high")
    ap.add_argument("--offset_band", default="all", help="all, short, mid, long, short_mid, mid_long")

    ap.add_argument("--force", type=int, default=1)
    args = ap.parse_args()

    base = Path(args.base_case)
    out = Path(args.out_case)
    if not base.exists():
        raise FileNotFoundError(base)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        if args.force:
            out.unlink()
        else:
            raise FileExistsError(out)
    shutil.copy2(base, out)

    with h5py.File(out, "r+") as h5:
        obs = h5["data_obs"]
        geo = h5["geometry"]
        channels = _decode_str_list(obs["channels"][()])
        H = reim_to_complex(np.asarray(obs["H_reim"], float))

        # 1) Optional noise perturbation on raw complex data.
        ln_sigma = float(args.noise_ln_sigma)
        phase_sigma_deg = float(args.noise_phase_deg)
        if ln_sigma > 0 or phase_sigma_deg > 0:
            rng = np.random.default_rng(int(args.noise_seed))
            ln_noise = rng.normal(0.0, ln_sigma, size=H.shape) if ln_sigma > 0 else 0.0
            ph_noise = rng.normal(0.0, np.deg2rad(phase_sigma_deg), size=H.shape) if phase_sigma_deg > 0 else 0.0
            H = H * np.exp(ln_noise + 1j * ph_noise)
            _replace_dataset(obs, "H_reim", complex_to_reim(H))
            _replace_dataset(obs, "H_lnamp_phase", complex_to_lnamp_phase(H, unwrap_axis=None))

            sig = np.asarray(obs["sigma_lnamp_phase"], float) if "sigma_lnamp_phase" in obs else np.zeros(H.shape + (2,), dtype=float)
            if args.sigma_mode == "replace":
                sig[..., 0] = ln_sigma
                sig[..., 1] = phase_sigma_deg
            elif args.sigma_mode == "quadrature":
                sig[..., 0] = np.sqrt(sig[..., 0] ** 2 + ln_sigma ** 2)
                sig[..., 1] = np.sqrt(sig[..., 1] ** 2 + phase_sigma_deg ** 2)
            else:  # max
                sig[..., 0] = np.maximum(sig[..., 0], ln_sigma)
                sig[..., 1] = np.maximum(sig[..., 1], phase_sigma_deg)
            _replace_dataset(obs, "sigma_lnamp_phase", sig)
            _update_level1_from_H(obs, H, channels, ln_sigma=ln_sigma, phase_sigma_deg=phase_sigma_deg, ratio_sigma_factor=float(args.ratio_sigma_factor))

        # 2) Optional channel subset for raw-component ablation.
        wanted = _select_channels(channels, args.channel_mode, args.custom_channels)
        if wanted != channels:
            idx = [channels.index(ch) for ch in wanted]
            _write_str_dataset(obs, "channels", wanted)
            for key in ["H_reim", "H_lnamp_phase", "sigma_lnamp_phase"]:
                if key in obs:
                    arr = np.asarray(obs[key])
                    _replace_dataset(obs, key, arr[..., idx, :])
            channels = wanted

        # 3) Optional frequency/offset mask ablation.
        freqs = np.asarray(geo["freqs_hz"], float).ravel()
        offsets = np.asarray(geo["receiver_offsets_m"], float).ravel()
        if "valid_freq_offset_mask" in geo:
            old_mask = np.asarray(geo["valid_freq_offset_mask"], bool)
        else:
            old_mask = np.ones((freqs.size, offsets.size), dtype=bool)
        new_mask = _band_mask(freqs, offsets, old_mask, args.freq_band, args.offset_band)
        _replace_dataset(geo, "valid_freq_offset_mask", new_mask.astype(np.int8))

        # Lightweight provenance.
        if "d5_variant" in h5:
            del h5["d5_variant"]
        g = h5.create_group("d5_variant")
        g.attrs["base_case"] = str(base)
        g.attrs["noise_ln_sigma"] = ln_sigma
        g.attrs["noise_phase_deg"] = phase_sigma_deg
        g.attrs["noise_seed"] = int(args.noise_seed)
        g.attrs["sigma_mode"] = args.sigma_mode
        g.attrs["channel_mode"] = args.channel_mode
        g.attrs["channels"] = ",".join(channels)
        g.attrs["freq_band"] = args.freq_band
        g.attrs["offset_band"] = args.offset_band
        g.attrs["n_valid_pairs"] = int(np.sum(new_mask))

    print(f"Wrote D5 variant: {out}")


if __name__ == "__main__":
    main()
