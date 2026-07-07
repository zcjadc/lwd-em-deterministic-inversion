#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Collect D2 fixed-layer inversion results into CSV/Markdown tables.

Expected files:
  cases/D2_true_{L}L.h5
  results/D2_{L}L_{mode}.npz
  results/D2_{L}L_{mode}_error.dat

Example:
  python scripts/collect_results/collect_D2_summary.py \
    --cases_dir cases \
    --results_dir results \
    --out_csv results/D2_5_10_summary.csv \
    --out_md results/D2_5_10_summary.md
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import h5py
import numpy as np


def _read_h5_array(h5: h5py.File, path: str) -> Optional[np.ndarray]:
    if path not in h5:
        return None
    return np.asarray(h5[path][()]).ravel()


def _read_case_truth_and_prior(case_path: Path) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    with h5py.File(case_path, "r") as h5:
        # True model
        out["rhoh_true"] = _read_h5_array(h5, "model_true/rhoh_true_ohmm")
        out["a_true"] = _read_h5_array(h5, "model_true/a_true")
        out["zb_true"] = _read_h5_array(h5, "model_true/zb_true_z_user")
        out["theta_true_deg"] = _read_h5_array(h5, "model_true/theta_true_deg")

        # Initial / prior model
        out["rhoh_prior"] = _read_h5_array(h5, "model_prior/rhoh_prior_ohmm")
        out["a_prior"] = _read_h5_array(h5, "model_prior/a_prior")
        out["zb_prior"] = _read_h5_array(h5, "model_prior/zb_prior_z_user")
        out["theta_prior_deg"] = _read_h5_array(h5, "model_prior/theta_prior_deg")

        # Geometry / data dimensions for traceability
        z = _read_h5_array(h5, "geometry/z_meas_user")
        f = _read_h5_array(h5, "geometry/frequencies_hz")
        r = _read_h5_array(h5, "geometry/receiver_offsets_m")
        mask = None
        if "geometry/valid_freq_offset_mask" in h5:
            mask = np.asarray(h5["geometry/valid_freq_offset_mask"][()]).astype(bool)
        out["Nz"] = np.array([0 if z is None else z.size], dtype=float)
        out["Nf"] = np.array([0 if f is None else f.size], dtype=float)
        out["Nr"] = np.array([0 if r is None else r.size], dtype=float)
        out["valid_pairs"] = np.array([np.nan if mask is None else int(mask.sum())], dtype=float)
        out["all_pairs"] = np.array([np.nan if mask is None else int(mask.size)], dtype=float)
    return out


def _read_npz_result(npz_path: Path) -> Dict[str, object]:
    d = np.load(npz_path, allow_pickle=True)
    out: Dict[str, object] = {}
    out["rhoh_est"] = np.asarray(d["rhoh"], dtype=float).ravel() if "rhoh" in d else None
    out["a_est"] = np.asarray(d["a"], dtype=float).ravel() if "a" in d else None
    out["zb_est"] = np.asarray(d["zb"], dtype=float).ravel() if "zb" in d else None
    if "theta_rad" in d:
        out["theta_est_deg"] = float(np.degrees(np.asarray(d["theta_rad"], dtype=float).ravel()[0]))
    elif "theta_deg" in d:
        out["theta_est_deg"] = float(np.asarray(d["theta_deg"], dtype=float).ravel()[0])
    else:
        out["theta_est_deg"] = math.nan
    out["phi_final"] = float(np.asarray(d["phi_final"], dtype=float).ravel()[0]) if "phi_final" in d else math.nan
    out["elapsed_s"] = float(np.asarray(d["elapsed"], dtype=float).ravel()[0]) if "elapsed" in d else math.nan
    if "stopped_reason" in d:
        try:
            out["stopped_reason"] = str(np.asarray(d["stopped_reason"], dtype=object).ravel()[0])
        except Exception:
            out["stopped_reason"] = ""
    else:
        out["stopped_reason"] = ""
    return out


def _read_error_trace(error_path: Path) -> Dict[str, float]:
    out = {
        "n_steps_recorded": math.nan,
        "phi_initial": math.nan,
        "phi_last_trace": math.nan,
        "phi_drop_pct": math.nan,
        "mean_tJ_s": math.nan,
        "mean_t_iter_s": math.nan,
    }
    if not error_path.exists():
        return out
    try:
        arr = np.loadtxt(error_path, comments="#")
        if arr.ndim == 1 and arr.size > 0:
            arr = arr[None, :]
        if arr.size == 0:
            return out
        phi0 = float(arr[0, 1])
        phil = float(arr[-1, 1])
        out["n_steps_recorded"] = int(arr.shape[0])
        out["phi_initial"] = phi0
        out["phi_last_trace"] = phil
        out["phi_drop_pct"] = 100.0 * (phi0 - phil) / phi0 if phi0 != 0 else math.nan
        # Skip row 0 for timing means. Column 5=tJ, 6=t_it.
        if arr.shape[0] > 1:
            tJ = arr[1:, 5]
            tit = arr[1:, 6]
            tJ_nonzero = tJ[tJ > 0]
            tit_nonzero = tit[tit > 0]
            out["mean_tJ_s"] = float(np.mean(tJ_nonzero)) if tJ_nonzero.size else math.nan
            out["mean_t_iter_s"] = float(np.mean(tit_nonzero)) if tit_nonzero.size else math.nan
    except Exception:
        pass
    return out


def _mape_pct(est: Optional[np.ndarray], true: Optional[np.ndarray]) -> float:
    if est is None or true is None or len(est) != len(true):
        return math.nan
    true = np.asarray(true, dtype=float)
    est = np.asarray(est, dtype=float)
    denom = np.maximum(np.abs(true), 1e-12)
    return float(np.mean(np.abs(est - true) / denom) * 100.0)


def _maxape_pct(est: Optional[np.ndarray], true: Optional[np.ndarray]) -> float:
    if est is None or true is None or len(est) != len(true):
        return math.nan
    true = np.asarray(true, dtype=float)
    est = np.asarray(est, dtype=float)
    denom = np.maximum(np.abs(true), 1e-12)
    return float(np.max(np.abs(est - true) / denom) * 100.0)


def _mae(est: Optional[np.ndarray], true: Optional[np.ndarray]) -> float:
    if est is None or true is None or len(est) != len(true):
        return math.nan
    return float(np.mean(np.abs(np.asarray(est, dtype=float) - np.asarray(true, dtype=float))))


def _maxae(est: Optional[np.ndarray], true: Optional[np.ndarray]) -> float:
    if est is None or true is None or len(est) != len(true):
        return math.nan
    return float(np.max(np.abs(np.asarray(est, dtype=float) - np.asarray(true, dtype=float))))


def _scalar1(x: Optional[np.ndarray]) -> float:
    if x is None or np.asarray(x).size == 0:
        return math.nan
    return float(np.asarray(x, dtype=float).ravel()[0])


def _yes_no_success(row: Dict[str, object], rho_thr: float, a_thr: float, zb_thr: float, theta_thr: float) -> str:
    vals = [
        float(row.get("rhoh_mape_pct", math.nan)),
        float(row.get("a_mape_pct", math.nan)),
        float(row.get("zb_mae_m", math.nan)),
        float(row.get("theta_abs_error_deg", math.nan)),
    ]
    if any(not np.isfinite(v) for v in vals):
        return "NA"
    ok = vals[0] <= rho_thr and vals[1] <= a_thr and vals[2] <= zb_thr and vals[3] <= theta_thr
    return "yes" if ok else "no"


def collect(args: argparse.Namespace) -> List[Dict[str, object]]:
    cases_dir = Path(args.cases_dir)
    results_dir = Path(args.results_dir)
    rows: List[Dict[str, object]] = []
    for L in args.layers:
        case_path = cases_dir / f"D2_true_{L}L.h5"
        if not case_path.exists():
            for mode in args.modes:
                rows.append({"layer_count": L, "data_mode": mode, "status": "missing_case", "case": str(case_path)})
            continue
        truth = _read_case_truth_and_prior(case_path)
        for mode in args.modes:
            npz_path = results_dir / f"D2_{L}L_{mode}.npz"
            error_path = results_dir / f"D2_{L}L_{mode}_error.dat"
            row: Dict[str, object] = {
                "layer_count": L,
                "data_mode": mode,
                "case": str(case_path),
                "npz": str(npz_path),
                "status": "ok" if npz_path.exists() else "missing_result",
                "Nz": int(_scalar1(truth.get("Nz"))),
                "Nf": int(_scalar1(truth.get("Nf"))),
                "Nr": int(_scalar1(truth.get("Nr"))),
                "valid_pairs": int(_scalar1(truth.get("valid_pairs"))) if np.isfinite(_scalar1(truth.get("valid_pairs"))) else "",
                "all_pairs": int(_scalar1(truth.get("all_pairs"))) if np.isfinite(_scalar1(truth.get("all_pairs"))) else "",
            }
            if not npz_path.exists():
                rows.append(row)
                continue
            res = _read_npz_result(npz_path)
            trace = _read_error_trace(error_path)

            theta_true = _scalar1(truth.get("theta_true_deg"))
            theta_prior = _scalar1(truth.get("theta_prior_deg"))
            theta_est = float(res.get("theta_est_deg", math.nan))

            row.update({
                "rhoh_mape_pct": _mape_pct(res.get("rhoh_est"), truth.get("rhoh_true")),
                "rhoh_maxape_pct": _maxape_pct(res.get("rhoh_est"), truth.get("rhoh_true")),
                "a_mape_pct": _mape_pct(res.get("a_est"), truth.get("a_true")),
                "a_maxape_pct": _maxape_pct(res.get("a_est"), truth.get("a_true")),
                "zb_mae_m": _mae(res.get("zb_est"), truth.get("zb_true")),
                "zb_maxae_m": _maxae(res.get("zb_est"), truth.get("zb_true")),
                "theta_est_deg": theta_est,
                "theta_true_deg": theta_true,
                "theta_abs_error_deg": abs(theta_est - theta_true) if np.isfinite(theta_est) and np.isfinite(theta_true) else math.nan,
                "phi_final": res.get("phi_final", math.nan),
                "elapsed_s": res.get("elapsed_s", math.nan),
                "stopped_reason": res.get("stopped_reason", ""),

                # prior-to-true distances: useful for explaining initial-model difficulty
                "prior_rhoh_mape_pct": _mape_pct(truth.get("rhoh_prior"), truth.get("rhoh_true")),
                "prior_a_mape_pct": _mape_pct(truth.get("a_prior"), truth.get("a_true")),
                "prior_zb_mae_m": _mae(truth.get("zb_prior"), truth.get("zb_true")),
                "prior_theta_abs_error_deg": abs(theta_prior - theta_true) if np.isfinite(theta_prior) and np.isfinite(theta_true) else math.nan,
            })
            row.update(trace)
            row["success"] = _yes_no_success(row, args.rho_success_pct, args.a_success_pct, args.zb_success_m, args.theta_success_deg)
            rows.append(row)
    return rows


def _fmt(x: object, nd: int = 4) -> str:
    if isinstance(x, (float, np.floating)):
        if not np.isfinite(float(x)):
            return ""
        return f"{float(x):.{nd}f}"
    return str(x)


def write_csv(rows: List[Dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    preferred = [
        "layer_count", "data_mode", "status", "success",
        "rhoh_mape_pct", "a_mape_pct", "zb_mae_m", "theta_abs_error_deg",
        "rhoh_maxape_pct", "a_maxape_pct", "zb_maxae_m",
        "phi_initial", "phi_final", "phi_drop_pct", "elapsed_s", "mean_tJ_s", "mean_t_iter_s", "n_steps_recorded",
        "Nz", "Nf", "Nr", "valid_pairs", "all_pairs",
        "prior_rhoh_mape_pct", "prior_a_mape_pct", "prior_zb_mae_m", "prior_theta_abs_error_deg",
        "theta_est_deg", "theta_true_deg", "stopped_reason", "case", "npz",
    ]
    keys = []
    for k in preferred:
        if any(k in r for r in rows):
            keys.append(k)
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_markdown(rows: List[Dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "layer_count", "data_mode", "success",
        "rhoh_mape_pct", "a_mape_pct", "zb_mae_m", "theta_abs_error_deg",
        "phi_drop_pct", "elapsed_s",
    ]
    with path.open("w", encoding="utf-8") as f:
        f.write("# D2 5–10 layer inversion summary\n\n")
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("|" + "|".join(["---"] * len(cols)) + "|\n")
        for r in rows:
            vals = []
            for c in cols:
                nd = 2 if c.endswith("pct") or c in ("elapsed_s", "phi_drop_pct") else 4
                vals.append(_fmt(r.get(c, ""), nd=nd))
            f.write("| " + " | ".join(vals) + " |\n")


def print_compact(rows: List[Dict[str, object]]) -> None:
    print("\nD2 compact summary")
    print("L  mode    ok  rho%    a%      zb_mae  theta_err  phi_drop%  elapsed")
    for r in rows:
        print(
            f"{r.get('layer_count', ''):>2} "
            f"{str(r.get('data_mode', '')):<7} "
            f"{str(r.get('success', '')):<3} "
            f"{_fmt(r.get('rhoh_mape_pct', math.nan), 2):>7} "
            f"{_fmt(r.get('a_mape_pct', math.nan), 2):>7} "
            f"{_fmt(r.get('zb_mae_m', math.nan), 4):>8} "
            f"{_fmt(r.get('theta_abs_error_deg', math.nan), 4):>10} "
            f"{_fmt(r.get('phi_drop_pct', math.nan), 2):>9} "
            f"{_fmt(r.get('elapsed_s', math.nan), 2):>8}"
        )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Collect D2 5-10 layer inversion results.")
    ap.add_argument("--cases_dir", default="cases")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--layers", nargs="+", type=int, default=[5, 6, 7, 8, 9, 10])
    ap.add_argument("--modes", nargs="+", default=["raw", "ratio", "hybrid"], choices=["raw", "ratio", "hybrid"])
    ap.add_argument("--out_csv", default="results/D2_5_10_summary.csv")
    ap.add_argument("--out_md", default="results/D2_5_10_summary.md")
    ap.add_argument("--rho_success_pct", type=float, default=5.0, help="Success threshold for rho MAPE (%).")
    ap.add_argument("--a_success_pct", type=float, default=10.0, help="Success threshold for anisotropy MAPE (%).")
    ap.add_argument("--zb_success_m", type=float, default=1.0, help="Success threshold for interface MAE (m).")
    ap.add_argument("--theta_success_deg", type=float, default=0.5, help="Success threshold for theta abs error (deg).")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    rows = collect(args)
    write_csv(rows, Path(args.out_csv))
    write_markdown(rows, Path(args.out_md))
    print_compact(rows)
    print(f"\nWrote {args.out_csv}")
    print(f"Wrote {args.out_md}")


if __name__ == "__main__":
    main()
