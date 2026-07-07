#!/usr/bin/env python3
"""Collect D3 multi-initial-model inversion results.

Supports both legacy output names:
  results/D3_{L}L_{mode}_D3_start_0001.npz
and style-aware names:
  results/D3_{L}L_{style}_{mode}_D3_start_0001.npz
"""
from __future__ import annotations

import argparse
import csv
import glob
import re
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np


def parse_list(s: str, cast=str):
    return [cast(x.strip()) for x in str(s).replace(";", ",").split(",") if x.strip()]


def read_true_model(case_path: Path) -> Dict[str, np.ndarray]:
    with h5py.File(case_path, "r") as f:
        mt = f["model_true"]
        return {
            "rhoh": np.asarray(mt["rhoh_true_ohmm"], float).ravel(),
            "a": np.asarray(mt["a_true"], float).ravel(),
            "zb": np.asarray(mt["zb_true_z_user"], float).ravel(),
            "theta_deg": np.asarray(mt["theta_true_deg"], float).ravel(),
        }


def read_constraint_or_prior_model(case_path: Path) -> Dict[str, np.ndarray]:
    with h5py.File(case_path, "r") as f:
        if "model_constraint" in f:
            mp = f["model_constraint"]
            return {
                "rhoh": np.asarray(mp["rhoh_constraint_ohmm"], float).ravel(),
                "a": np.asarray(mp["a_constraint"], float).ravel(),
                "zb": np.asarray(mp["zb_constraint_z_user"], float).ravel(),
                "theta_deg": np.asarray(mp["theta_constraint_deg"], float).ravel(),
            }
        mp = f["model_prior"]
        return {
            "rhoh": np.asarray(mp["rhoh_prior_ohmm"], float).ravel(),
            "a": np.asarray(mp["a_prior"], float).ravel(),
            "zb": np.asarray(mp["zb_prior_z_user"], float).ravel(),
            "theta_deg": np.asarray(mp["theta_prior_deg"], float).ravel(),
        }


def mape_pct(est, true) -> float:
    est = np.asarray(est, float).ravel(); true = np.asarray(true, float).ravel()
    n = min(est.size, true.size)
    if n == 0: return np.nan
    return float(np.mean(np.abs(est[:n] - true[:n]) / np.maximum(np.abs(true[:n]), 1e-30)) * 100.0)


def mae(est, true) -> float:
    est = np.asarray(est, float).ravel(); true = np.asarray(true, float).ravel()
    n = min(est.size, true.size)
    if n == 0: return np.nan
    return float(np.mean(np.abs(est[:n] - true[:n])))


def maxae(est, true) -> float:
    est = np.asarray(est, float).ravel(); true = np.asarray(true, float).ravel()
    n = min(est.size, true.size)
    if n == 0: return np.nan
    return float(np.max(np.abs(est[:n] - true[:n])))


def parse_error_file(npz_path: Path) -> Tuple[float, float, int]:
    err = npz_path.with_name(npz_path.stem + "_error.dat")
    if not err.exists():
        return np.nan, np.nan, 0
    phis_cur, phis_new = [], []
    with open(err, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            vals = []
            for p in line.split():
                try: vals.append(float(p))
                except ValueError: pass
            if len(vals) >= 3:
                phis_cur.append(vals[1]); phis_new.append(vals[2])
    if not phis_cur:
        return np.nan, np.nan, 0
    return float(phis_cur[0]), float(phis_new[-1]), len(phis_cur)


def start_index_from_name(path: Path) -> str:
    m = re.search(r"D3_start_(\d+)", path.stem)
    return m.group(1) if m else ""


def load_initial_distance(path: Path) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    if not path.exists():
        return out
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = row.get("case") or row.get("filename") or row.get("start") or ""
            if key:
                m = re.search(r"D3_start_(\d+)", key)
                if m:
                    out[m.group(1)] = row
            elif "start_index" in row:
                out[str(row["start_index"]).zfill(4)] = row
    return out


def success_flag(row: Dict[str, float], args) -> bool:
    return (
        row["rhoh_mape_pct"] <= args.rhoh_success_pct
        and row["a_mape_pct"] <= args.a_success_pct
        and row["zb_mae_m"] <= args.zb_success_mae_m
        and row["theta_abs_error_deg"] <= args.theta_success_deg
        and np.isfinite(row["phi_drop_pct"])
        and row["phi_drop_pct"] >= args.phi_drop_success_pct
    )


def pct(vals: List[float], q: float) -> float:
    arr = np.asarray([v for v in vals if np.isfinite(v)], float)
    return float(np.percentile(arr, q)) if arr.size else np.nan


def median(vals: List[float]) -> float:
    return pct(vals, 50)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="5,10")
    ap.add_argument("--styles", default="wide", help="Comma-separated styles: wide,prior,legacy. legacy collects old no-style result names.")
    ap.add_argument("--modes", default="hybrid")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--cases_dir", default="cases")
    ap.add_argument("--out_prefix", default="results/D3_0050")
    ap.add_argument("--rhoh_success_pct", type=float, default=5.0)
    ap.add_argument("--a_success_pct", type=float, default=10.0)
    ap.add_argument("--zb_success_mae_m", type=float, default=1.0)
    ap.add_argument("--theta_success_deg", type=float, default=0.5)
    ap.add_argument("--phi_drop_success_pct", type=float, default=90.0)
    args = ap.parse_args()

    layers = parse_list(args.layers, int)
    styles = parse_list(args.styles, str)
    modes = parse_list(args.modes, str)
    results_dir = Path(args.results_dir)
    cases_dir = Path(args.cases_dir)
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    run_rows: List[Dict[str, object]] = []
    for L in layers:
        true_case = cases_dir / f"D2_true_{L}L.h5"
        if not true_case.exists():
            print(f"WARNING: missing true case {true_case}; skip {L}L")
            continue
        true = read_true_model(true_case)
        prior_ref_base = read_constraint_or_prior_model(true_case)

        dist_maps_by_style: Dict[str, Dict[str, Dict[str, str]]] = {}
        for style in styles:
            dist_maps_by_style[style] = {}
            if style == "legacy":
                patterns = [str(results_dir / f"D3_{L}L_initial_*_distance.csv")]
            else:
                patterns = [str(results_dir / f"D3_{L}L_{style}_initial_*_distance.csv")]
            for pat in patterns:
                for dist in glob.glob(pat):
                    dist_maps_by_style[style].update(load_initial_distance(Path(dist)))

        for style in styles:
            for mode in modes:
                if style == "legacy":
                    pattern = str(results_dir / f"D3_{L}L_{mode}_D3_start_*.npz")
                else:
                    pattern = str(results_dir / f"D3_{L}L_{style}_{mode}_D3_start_*.npz")
                for npz_file in sorted(glob.glob(pattern)):
                    p = Path(npz_file)
                    d = np.load(p, allow_pickle=True)
                    rhoh = np.asarray(d["rhoh"], float).ravel()
                    a = np.asarray(d["a"], float).ravel()
                    zb = np.asarray(d["zb"], float).ravel()
                    theta_deg = float(np.rad2deg(np.asarray(d["theta_rad"], float).ravel()[0]))
                    phi_final_npz = float(np.asarray(d["phi_final"], float).ravel()[0]) if "phi_final" in d else np.nan
                    elapsed = float(np.asarray(d["elapsed"], float).ravel()[0]) if "elapsed" in d else np.nan
                    stopped_reason = str(np.asarray(d["stopped_reason"], dtype=object).ravel()[0]) if "stopped_reason" in d else ""
                    phi_init, phi_final_trace, n_iter_rows = parse_error_file(p)
                    phi_final = phi_final_trace if np.isfinite(phi_final_trace) else phi_final_npz
                    phi_drop = (phi_init - phi_final) / phi_init * 100.0 if np.isfinite(phi_init) and phi_init != 0 else np.nan

                    start_id = start_index_from_name(p)
                    dist = dist_maps_by_style.get(style, {}).get(start_id, {})
                    constraint_ref = prior_ref_base
                    h5_for_start = dist.get("h5", "") if isinstance(dist, dict) else ""
                    if h5_for_start:
                        try:
                            hp = Path(h5_for_start)
                            if hp.exists():
                                constraint_ref = read_constraint_or_prior_model(hp)
                        except Exception:
                            constraint_ref = prior_ref_base

                    row = {
                        "layer": L,
                        "style": style,
                        "mode": mode,
                        "start_id": start_id,
                        "npz": str(p),
                        "rhoh_mape_pct": mape_pct(rhoh, true["rhoh"]),
                        "a_mape_pct": mape_pct(a, true["a"]),
                        "zb_mae_m": mae(zb, true["zb"]),
                        "zb_maxae_m": maxae(zb, true["zb"]),
                        "theta_abs_error_deg": abs(theta_deg - float(true["theta_deg"][0])),
                        "prior_rhoh_mape_pct": mape_pct(rhoh, constraint_ref["rhoh"]),
                        "prior_a_mape_pct": mape_pct(a, constraint_ref["a"]),
                        "prior_zb_mae_m": mae(zb, constraint_ref["zb"]),
                        "prior_theta_abs_error_deg": abs(theta_deg - float(constraint_ref["theta_deg"][0])),
                        "phi_initial": phi_init,
                        "phi_final": phi_final,
                        "phi_drop_pct": phi_drop,
                        "elapsed_s": elapsed,
                        "n_iter_rows": n_iter_rows,
                        "stopped_reason": stopped_reason,
                    }
                    row["success"] = "yes" if success_flag(row, args) else "no"
                    for k in ["rho_mape_to_true_percent", "a_mape_to_true_percent", "zb_mae_to_true_m", "theta_abs_error_to_true_deg", "min_layer_thickness_m", "constraint_blend_true", "init_style"]:
                        if k in dist:
                            row[f"initial_{k}"] = dist[k]
                    run_rows.append(row)

    run_csv = out_prefix.with_name(out_prefix.name + "_runs.csv")
    agg_csv = out_prefix.with_name(out_prefix.name + "_aggregate.csv")
    agg_md = out_prefix.with_name(out_prefix.name + "_aggregate.md")

    fieldnames = []
    for r in run_rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(run_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(run_rows)

    agg_rows = []
    for L in layers:
        for style in styles:
            for mode in modes:
                subset = [r for r in run_rows if r["layer"] == L and r["style"] == style and r["mode"] == mode]
                if not subset:
                    continue
                n = len(subset); succ = sum(1 for r in subset if r["success"] == "yes")
                get = lambda key: [float(r[key]) for r in subset if key in r and str(r[key]) != ""]
                agg_rows.append({
                    "layer": L,
                    "style": style,
                    "mode": mode,
                    "n_runs": n,
                    "success_count": succ,
                    "success_rate_pct": succ / n * 100.0 if n else np.nan,
                    "rhoh_mape_median_pct": median(get("rhoh_mape_pct")),
                    "rhoh_mape_p90_pct": pct(get("rhoh_mape_pct"), 90),
                    "a_mape_median_pct": median(get("a_mape_pct")),
                    "a_mape_p90_pct": pct(get("a_mape_pct"), 90),
                    "zb_mae_median_m": median(get("zb_mae_m")),
                    "zb_mae_p90_m": pct(get("zb_mae_m"), 90),
                    "theta_error_median_deg": median(get("theta_abs_error_deg")),
                    "theta_error_p90_deg": pct(get("theta_abs_error_deg"), 90),
                    "phi_drop_median_pct": median(get("phi_drop_pct")),
                    "elapsed_median_s": median(get("elapsed_s")),
                    "elapsed_p90_s": pct(get("elapsed_s"), 90),
                    "initial_rhoh_mape_median_pct": median(get("initial_rho_mape_to_true_percent")),
                    "initial_zb_mae_median_m": median(get("initial_zb_mae_to_true_m")),
                    "initial_theta_error_median_deg": median(get("initial_theta_abs_error_to_true_deg")),
                    "prior_rhoh_mape_median_pct": median(get("prior_rhoh_mape_pct")),
                    "prior_zb_mae_median_m": median(get("prior_zb_mae_m")),
                    "prior_theta_error_median_deg": median(get("prior_theta_abs_error_deg")),
                })

    with open(agg_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()) if agg_rows else [])
        if agg_rows:
            writer.writeheader(); writer.writerows(agg_rows)

    with open(agg_md, "w", encoding="utf-8") as f:
        f.write("| L | style | mode | n | success % | rho median % | rho P90 % | a median % | zb median m | theta median deg | phi drop median % | elapsed median s | init rho median % | init zb median m | init theta median deg | prior rho median % | prior zb median m | prior theta median deg |\n")
        f.write("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for r in agg_rows:
            f.write(
                f"| {r['layer']} | {r['style']} | {r['mode']} | {r['n_runs']} | {r['success_rate_pct']:.1f} | "
                f"{r['rhoh_mape_median_pct']:.3f} | {r['rhoh_mape_p90_pct']:.3f} | "
                f"{r['a_mape_median_pct']:.3f} | {r['zb_mae_median_m']:.4f} | "
                f"{r['theta_error_median_deg']:.4f} | {r['phi_drop_median_pct']:.2f} | {r['elapsed_median_s']:.2f} | "
                f"{r['initial_rhoh_mape_median_pct']:.3f} | {r['initial_zb_mae_median_m']:.4f} | {r['initial_theta_error_median_deg']:.4f} | "
                f"{r['prior_rhoh_mape_median_pct']:.3f} | {r['prior_zb_mae_median_m']:.4f} | {r['prior_theta_error_median_deg']:.4f} |\n"
            )

    print("D3 aggregate summary")
    for r in agg_rows:
        print(
            f"L={r['layer']:>2} style={r['style']:<6} mode={r['mode']:<6} n={r['n_runs']:>4} "
            f"success={r['success_rate_pct']:6.1f}% rho_med={r['rhoh_mape_median_pct']:7.3f}% "
            f"rho_p90={r['rhoh_mape_p90_pct']:7.3f}% a_med={r['a_mape_median_pct']:7.3f}% "
            f"zb_med={r['zb_mae_median_m']:7.4f}m theta_med={r['theta_error_median_deg']:7.4f}deg "
            f"init_rho_med={r['initial_rhoh_mape_median_pct']:7.3f}% prior_zb_med={r['prior_zb_mae_median_m']:7.4f}m elapsed_med={r['elapsed_median_s']:7.2f}s"
        )
    print(f"Wrote {run_csv}")
    print(f"Wrote {agg_csv}")
    print(f"Wrote {agg_md}")


if __name__ == "__main__":
    main()
