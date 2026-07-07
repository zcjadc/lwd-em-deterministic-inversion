# dataset.py
# HDF5 storage schema for EM LWD (Level-0 + optional Level-1), NumPy 2.0 compatible
#
# Level-0:
#   - H_reim:            (Nz,Nf,Nr,Nc,2)  real/imag
#   - H_lnamp_phase:     (Nz,Nf,Nr,Nc,2)  ln|H| , phase(deg)
#   - sigma_lnamp_phase: same shape
#   - channels: list[str] length Nc
#
# Optional Level-1 (derived):
#   - level1_names: list[str] e.g. ["USD","UAD","UHR","UHA"]
#   - Y_level1_lnamp_phase:     (Nz,Nf,Nr,Nl1,2)  ln|U| , phase(deg)
#   - sigma_level1_lnamp_phase: same shape
#   - (optional QC) Y_level1_true_lnamp_phase

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple, List, Any

import numpy as np
import h5py


# ----------------------------
# Basic complex/feature transforms
# ----------------------------
def complex_to_reim(H: np.ndarray) -> np.ndarray:
    reim = np.zeros(H.shape + (2,), dtype=np.float64)
    reim[..., 0] = np.real(H)
    reim[..., 1] = np.imag(H)
    return reim


def reim_to_complex(reim: np.ndarray) -> np.ndarray:
    return reim[..., 0] + 1j * reim[..., 1]


def complex_to_lnamp_phase(H: np.ndarray, eps: float = 1e-30, unwrap_axis: Optional[int] = None) -> np.ndarray:
    amp = np.maximum(np.abs(H), eps)
    lnamp = np.log(amp)
    phase = np.angle(H)  # rad
    if unwrap_axis is not None:
        phase = np.unwrap(phase, axis=unwrap_axis)
    out = np.zeros(H.shape + (2,), dtype=np.float64)
    out[..., 0] = lnamp
    out[..., 1] = np.degrees(phase)
    return out


def lnamp_phase_to_complex(lnamp_phase: np.ndarray) -> np.ndarray:
    lnamp = lnamp_phase[..., 0]
    phase_deg = lnamp_phase[..., 1]
    return np.exp(lnamp) * np.exp(1j * np.deg2rad(phase_deg))


def wrap_phase_deg(dphi_deg: np.ndarray) -> np.ndarray:
    """Wrap degrees to [-180, 180)."""
    return (dphi_deg + 180.0) % 360.0 - 180.0


# ----------------------------
# HDF5 schema metadata
# ----------------------------
@dataclass
class CaseMeta:
    schema_version: str = "1.1"
    coord_system: str = "storage z +down; internal GRC uses z_grc=-z_user; d_grc=-zb_user"
    TR_convention: str = "T_first_R_second"
    units: str = "z[m], x[m], L[m], f[Hz], sigma[S/m]"


def _write_str_dataset(h5: h5py.File, path: str, values: Sequence[str]) -> None:
    dt = h5py.string_dtype(encoding="utf-8")
    h5.create_dataset(path, data=np.array(list(values), dtype=dt))


def _as_h5_attr_str(s: str) -> str:
    return str(s)


def _maybe_write_dataset(g: h5py.Group, h5: h5py.File, base_path: str, key: str, val: Any) -> None:
    """
    Write either numeric dataset or string list dataset.
    """
    if isinstance(val, (list, tuple)) and (len(val) == 0 or isinstance(val[0], str)):
        _write_str_dataset(h5, f"{base_path}/{key}", val)
    else:
        g.create_dataset(key, data=np.asarray(val))


# ----------------------------
# Write / Read
# ----------------------------
def write_case_h5(
    filepath: str,
    *,
    meta: CaseMeta,
    geometry: Dict[str, np.ndarray],
    model_prior: Dict[str, np.ndarray],
    model_true: Optional[Dict[str, np.ndarray]],
    data_obs: Dict[str, Any],
    overwrite: bool = True,
) -> None:
    """
    data_obs can include BOTH level-0 and optional level-1 fields.
    String lists supported: "channels", "level1_names", ...
    """
    mode = "w" if overwrite else "x"
    with h5py.File(filepath, mode) as h5:
        g_meta = h5.create_group("meta")
        g_meta.attrs["schema_version"] = _as_h5_attr_str(meta.schema_version)
        g_meta.attrs["created_utc"] = _as_h5_attr_str(str(np.datetime64("now")))
        g_meta.attrs["coord_system"] = _as_h5_attr_str(meta.coord_system)
        g_meta.attrs["TR_convention"] = _as_h5_attr_str(meta.TR_convention)
        g_meta.attrs["units"] = _as_h5_attr_str(meta.units)

        g_geo = h5.create_group("geometry")
        for k, v in geometry.items():
            g_geo.create_dataset(k, data=np.asarray(v))

        g_pri = h5.create_group("model_prior")
        for k, v in model_prior.items():
            g_pri.create_dataset(k, data=np.asarray(v))

        if model_true is not None:
            g_true = h5.create_group("model_true")
            for k, v in model_true.items():
                g_true.create_dataset(k, data=np.asarray(v))

        g_obs = h5.create_group("data_obs")
        for k, v in data_obs.items():
            _maybe_write_dataset(g_obs, h5, "data_obs", k, v)


def read_case_h5(
    filepath: str,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]], Dict[str, Any]]:
    """
    Return:
      meta_attrs, geometry, model_prior, model_true_or_None, data_obs
    Automatically decodes string datasets to list[str].
    """
    def _read_group(g: h5py.Group) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k in g.keys():
            obj = g[k]
            if isinstance(obj, h5py.Dataset):
                arr = obj[()]
                # string dataset
                if isinstance(arr, (bytes, np.bytes_)):
                    out[k] = [arr.decode("utf-8")]
                elif hasattr(arr, "dtype") and arr.dtype.kind in ("S", "O", "U"):
                    if np.array(arr).ndim == 0:
                        out[k] = str(arr)
                    else:
                        vals = []
                        for x in np.array(arr).ravel():
                            if isinstance(x, (bytes, np.bytes_)):
                                vals.append(x.decode("utf-8"))
                            else:
                                vals.append(str(x))
                        out[k] = vals
                else:
                    out[k] = np.array(arr)
        return out

    with h5py.File(filepath, "r") as h5:
        meta_attrs = dict(h5["meta"].attrs.items())
        geometry = _read_group(h5["geometry"])
        model_prior = _read_group(h5["model_prior"])
        model_true = _read_group(h5["model_true"]) if "model_true" in h5 else None
        data_obs = _read_group(h5["data_obs"])

    return meta_attrs, geometry, model_prior, model_true, data_obs

# ----------------------------
# Contract-upgrade helpers: instrument masks and ratio observables
# ----------------------------
DEFAULT_RATIO_FEATURES = ["USD", "UAD", "UHR", "UHA"]
DEFAULT_RATIO_OBSERVABLES = ["USDA", "USDP", "UADA", "UADP", "UHRA", "UHRP", "UHAA", "UHAP"]
DEFAULT_GPU_CHANNELS = [
    "TxRx", "TxRy", "TxRz",
    "TyRx", "TyRy", "TyRz",
    "TzRx", "TzRy", "TzRz",
]


def channel_index_map(channels: Sequence[str]) -> Dict[str, int]:
    return {str(ch): i for i, ch in enumerate(channels)}


def compute_ratio_complex(
    H: np.ndarray,
    channels: Sequence[str] = DEFAULT_GPU_CHANNELS,
    *,
    eps: float = 1e-30,
) -> Tuple[np.ndarray, List[str], List[str]]:
    """Compute ultradeep-style complex ratio observables from 9-channel H.

    Parameters
    ----------
    H:
        Complex response array with the channel dimension last. Supported shapes
        include (Nz,Nf,Nr,Nc) and (Nm,Nz,Nf,Nr,Nc).
    channels:
        Channel names corresponding to the last axis of H.

    Returns
    -------
    ratios:
        Complex array with last dimension [USD, UAD, UHR, UHA].
        The attenuation/phase observables are then ln|ratio| and phase(ratio).
    ratio_feature_names:
        ["USD", "UAD", "UHR", "UHA"].
    ratio_observable_names:
        ["USDA", "USDP", "UADA", "UADP", "UHRA", "UHRP", "UHAA", "UHAP"].

    Formula convention follows the combinations in the review note:
      USD = ((ZZ+XZ)/(ZZ-XZ)) * ((ZZ-ZX)/(ZZ+ZX))
      UAD = ((ZZ+XZ)/(ZZ-XZ)) * ((ZZ+ZX)/(ZZ-ZX))
      UHR = -2*ZZ/(XX+YY)
      UHA = XX/YY
    where XZ means TxRz, ZX means TzRx, XX means TxRx, YY means TyRy,
    and ZZ means TzRz under the T-first/R-second channel convention.
    """
    H = np.asarray(H, dtype=np.complex128)
    cmap = channel_index_map(channels)
    required = ["TxRx", "TyRy", "TxRz", "TzRx", "TzRz"]
    missing = [ch for ch in required if ch not in cmap]
    if missing:
        raise KeyError(f"Cannot compute ratio observables; missing channels: {missing}")

    XX = H[..., cmap["TxRx"]]
    YY = H[..., cmap["TyRy"]]
    XZ = H[..., cmap["TxRz"]]
    ZX = H[..., cmap["TzRx"]]
    ZZ = H[..., cmap["TzRz"]]

    def div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        den_safe = np.where(np.abs(den) < eps, eps + 0j, den)
        return num / den_safe

    usd = div(ZZ + XZ, ZZ - XZ) * div(ZZ - ZX, ZZ + ZX)
    uad = div(ZZ + XZ, ZZ - XZ) * div(ZZ + ZX, ZZ - ZX)
    uhr = div(-2.0 * ZZ, XX + YY)
    uha = div(XX, YY)
    ratios = np.stack([usd, uad, uhr, uha], axis=-1)
    return ratios, list(DEFAULT_RATIO_FEATURES), list(DEFAULT_RATIO_OBSERVABLES)


def compute_ratio_lnamp_phase(
    H: np.ndarray,
    channels: Sequence[str] = DEFAULT_GPU_CHANNELS,
    *,
    eps: float = 1e-30,
    unwrap_axis: Optional[int] = None,
) -> Tuple[np.ndarray, List[str], List[str]]:
    ratios, names, obs_names = compute_ratio_complex(H, channels, eps=eps)
    return complex_to_lnamp_phase(ratios, eps=eps, unwrap_axis=unwrap_axis), names, obs_names


def build_valid_freq_offset_mask(
    freqs_hz: Sequence[float],
    offsets_m: Sequence[float],
    valid_pairs: Sequence[Dict[str, Any]],
    *,
    atol_freq: float = 1e-6,
    atol_offset: float = 1e-6,
) -> np.ndarray:
    """Build a boolean mask of valid frequency-offset combinations.

    valid_pairs format:
        [{"offset_m": 10, "freq_hz": [24000,48000,96000]}, ...]
    """
    freqs = np.asarray(freqs_hz, dtype=float).ravel()
    offsets = np.asarray(offsets_m, dtype=float).ravel()
    mask = np.zeros((freqs.size, offsets.size), dtype=bool)
    for item in valid_pairs:
        off = float(item["offset_m"])
        allowed_freqs = np.asarray(item["freq_hz"], dtype=float).ravel()
        ir = np.where(np.isclose(offsets, off, atol=atol_offset, rtol=0.0))[0]
        if ir.size == 0:
            continue
        for ff in allowed_freqs:
            jf = np.where(np.isclose(freqs, float(ff), atol=atol_freq, rtol=0.0))[0]
            if jf.size:
                mask[jf[:, None], ir[None, :]] = True
    return mask


def ratio_sigma_from_raw(
    H_lp_sigma: np.ndarray,
    *,
    ratio_sigma_lnamp: Optional[float] = None,
    ratio_sigma_phase_deg: Optional[float] = None,
    ratio_count: int = 4,
) -> np.ndarray:
    """Create a simple ratio-observable uncertainty array.

    The formula ratios combine several channels, so the exact covariance depends on
    channel covariance. For contract testing we use a conservative independent-error
    approximation: if not explicitly supplied, ratio ln-amplitude and phase errors
    are doubled relative to the median raw ln-amplitude and phase errors.
    """
    sig = np.asarray(H_lp_sigma, dtype=float)
    if ratio_sigma_lnamp is None:
        ratio_sigma_lnamp = 2.0 * float(np.nanmedian(sig[..., 0]))
    if ratio_sigma_phase_deg is None:
        ratio_sigma_phase_deg = 2.0 * float(np.nanmedian(sig[..., 1]))
    out_shape = sig.shape[:-2] + (ratio_count, 2) if sig.ndim >= 5 else sig.shape[:-1] + (ratio_count, 2)
    # raw sigma shape is normally (Nz,Nf,Nr,Nc,2), so target is (Nz,Nf,Nr,Nratio,2)
    if sig.ndim == 5:
        out_shape = sig.shape[:3] + (ratio_count, 2)
    arr = np.zeros(out_shape, dtype=np.float64)
    arr[..., 0] = float(ratio_sigma_lnamp)
    arr[..., 1] = float(ratio_sigma_phase_deg)
    return arr

# ----------------------------
# Optional model_initial group support
# ----------------------------
def _read_group_to_dict(g: h5py.Group) -> Dict[str, Any]:
    """Read one flat HDF5 group into a dict, decoding string datasets."""
    out: Dict[str, Any] = {}
    for k in g.keys():
        obj = g[k]
        if isinstance(obj, h5py.Dataset):
            arr = obj[()]
            if isinstance(arr, (bytes, np.bytes_)):
                out[k] = [arr.decode("utf-8")]
            elif hasattr(arr, "dtype") and arr.dtype.kind in ("S", "O", "U"):
                vals = []
                for x in np.array(arr).ravel():
                    if isinstance(x, (bytes, np.bytes_)):
                        vals.append(x.decode("utf-8"))
                    else:
                        vals.append(str(x))
                out[k] = vals if np.array(arr).ndim != 0 else (vals[0] if vals else "")
            else:
                out[k] = np.array(arr)
    out["_attrs"] = dict(g.attrs.items())
    return out


def read_model_initial_h5(filepath: str) -> Optional[Dict[str, Any]]:
    """Read optional /model_initial group from a case HDF5 file.

    Returns None when the group is absent. This preserves backward compatibility
    with older D1/D2 cases that only contain /model_prior.
    """
    with h5py.File(filepath, "r") as h5:
        if "model_initial" not in h5:
            return None
        return _read_group_to_dict(h5["model_initial"])


def read_model_constraint_h5(filepath: str) -> Optional[Dict[str, Any]]:
    """Read optional /model_constraint group from a case HDF5 file.

    This group stores the well/seismic reference model used for similarity or
    prior-consistency terms. If absent, callers should fall back to /model_prior.
    """
    with h5py.File(filepath, "r") as h5:
        if "model_constraint" not in h5:
            return None
        return _read_group_to_dict(h5["model_constraint"])
