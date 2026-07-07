#!/usr/bin/env python3
"""Collect D5 robustness / ablation test results."""
from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np


def parse_list(s: str, typ=str):
    return [typ(x.strip()) for x in str(s).split(",") if x.strip()]


def read_group_model(f: h5py.File, group_name: str, prefix: str) -> Dict[str, np.ndarray]:
    g = f[group_name]
    return {
        "rhoh": np.asarray(g[f"rhoh_{prefix}_ohmm"], float).ravel(),
        "a": np.asarray(g[f"a_{prefix}"], float).ravel(),
        "zb": np.asarray(g[f"zb_{prefix}_z_user"], float).ravel(),
        "theta_deg": np.asarray(g[f"theta_{prefix}_deg"], float).ravel(),
    }


def read_true_model(case_path: Path) -> Dict[str, np.ndarray]:
    with h5py.File(case_path, "r") as f:
        return read_group_model(f, "model_true", "true")


def read_constraint_or_prior_model(case_path: Path) -> Dict[str, np.ndarray]:
    with h5py.File(case_path, "r") as f:
        if "model_constraint" in f:
            return read_group_model(f, "model_constraint", "constraint")
        return read_group_model(f, "model_prior", "prior")


def read_initial_or_prior_model(case_path: Path) -> Dict[str, np.ndarray]:
    with h5py.File(case_path, "r") as f:
        if "model_initial" in f:
            return read_group_model(f, "model_initial", "initial")
        if "model_constraint" in f:
            return read_group_model(f, "model_constraint", "constraint")
        return read_group_model(f, "model_prior", "prior")


def read_case_variant_info(case_path: Path) -> Dict[str, object]:
    info: Dict[str, object] = {
        "n_valid_pairs": np.nan,
        "n_channels": np.nan,
        "case_channels": "",
        "case_freq_band": "",
        "case_offset_band": "",
    }
    with h5py.File(case_path, "r") as f:
        if "geometry" in f:
            geo = f["geometry"]
            if "valid_freq_offset_mask" in geo:
                info["n_valid_pairs"] = int(np.sum(np.asarray(geo["valid_freq_offset_mask"], bool)))
        if "data_obs" in f and "channels" in f["data_obs"]:
            chans = []
            for x in np.asarray(f["data_obs/channels"]).ravel():
                chans.append(x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x))
            info["n_channels"] = len(chans)
            info["case_channels"] = ";".join(chans)
        if "d5_variant" in f:
            g = f["d5_variant"]
            info["case_freq_band"] = str(g.attrs.get("freq_band", ""))
            info["case_offset_band"] = str(g.attrs.get("offset_band", ""))
            if "n_valid_pairs" in g.attrs:
                info["n_valid_pairs"] = int(g.attrs["n_valid_pairs"])
    return info


def mape_pct(est, true) -> float:
    est = np.asarray(est, float).ravel(); true = np.asarray(true, float).ravel()
    n = min(est.size, true.size)
    if n == 0:
        return np.nan
    return float(np.mean(np.abs(est[:n] - true[:n]) / np.maximum(np.abs(true[:n]), 1e-30)) * 100.0)


def mae(est, true) -> float:
    est = np.asarray(est, float).ravel(); true = np.asarray(true, float).ravel()
    n = min(est.size, true.size)
    if n == 0:
        return np.nan
    return float(np.mean(np.abs(est[:n] - true[:n])))


def maxae(est, true) -> float:
    est = np.asarray(est, float).ravel(); true = np.asarray(true, float).ravel()
    n = min(est.size, true.size)
    if n == 0:
        return np.nan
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
                try:
                    vals.append(float(p))
                except ValueError:
                    pass
            if len(vals) >= 3:
                phis_cur.append(vals[1]); phis_new.append(vals[2])
    if not phis_cur:
        return np.nan, np.nan, 0
    return float(phis_cur[0]), float(phis_new[-1]), len(phis_cur)


def load_npz_model(npz_path: Path) -> Dict[str, object]:
    d = np.load(npz_path, allow_pickle=True)
    rhoh = np.asarray(d["rhoh"], float).ravel()
    a = np.asarray(d["a"], float).ravel()
    zb = np.asarray(d["zb"], float).ravel()
    theta_deg = float(np.rad2deg(np.asarray(d["theta_rad"], float).ravel()[0]))
    phi_final_npz = float(np.asarray(d["phi_final"], float).ravel()[0]) if "phi_final" in d else np.nan
    elapsed = float(np.asarray(d["elapsed"], float).ravel()[0]) if "elapsed" in d else np.nan
    stopped_reason = str(np.asarray(d["stopped_reason"], dtype=object).ravel()[0]) if "stopped_reason" in d else ""
    return {
        "rhoh": rhoh,
        "a": a,
        "zb": zb,
        "theta_deg": theta_deg,
        "phi_final_npz": phi_final_npz,
        "elapsed_s": elapsed,
        "stopped_reason": stopped_reason,
    }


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


def read_manifest(paths: List[str]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for pat in paths:
        for path in sorted(glob.glob(pat)):
            with open(path, "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    row["manifest"] = path
                    rows.append(row)
    by_result: Dict[str, Dict[str, str]] = {}
    for row in rows:
        key = row.get("result_npz", "")
        if key:
            by_result[key] = row
    return list(by_result.values())


def fget(row: Dict[str, str], key: str, default: float = np.nan) -> float:
    try:
        v = row.get(key, "")
        if v == "":
            return default
        return float(v)
    except Exception:
        return default


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="results/D5_*_manifest.csv", help="Manifest CSV glob or comma-separated globs.")
    ap.add_argument("--out_prefix", default="results/D5_summary")
    ap.add_argument("--suites", default="", help="Optional comma-separated suite filter.")
    ap.add_argument("--labels", default="", help="Optional comma-separated label filter.")
    ap.add_argument("--layers", default="", help="Optional comma-separated layer filter.")
    ap.add_argument("--modes", default="", help="Optional comma-separated mode filter.")
    ap.add_argument("--rhoh_success_pct", type=float, default=5.0)
    ap.add_argument("--a_success_pct", type=float, default=10.0)
    ap.add_argument("--zb_success_mae_m", type=float, default=1.0)
    ap.add_argument("--theta_success_deg", type=float, default=0.5)
    ap.add_argument("--phi_drop_success_pct", type=float, default=90.0)
    args = ap.parse_args()

    manifest_globs = parse_list(args.manifest, str)
    rows = read_manifest(manifest_globs)
    if args.suites:
        allowed = set(parse_list(args.suites, str)); rows = [r for r in rows if r.get("suite") in allowed]
    if args.labels:
        allowed = set(parse_list(args.labels, str)); rows = [r for r in rows if r.get("label") in allowed]
    if args.layers:
        allowed = set(parse_list(args.layers, int)); rows = [r for r in rows if int(r.get("layer", -999)) in allowed]
    if args.modes:
        allowed = set(parse_list(args.modes, str)); rows = [r for r in rows if r.get("mode") in allowed]

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    run_rows: List[Dict[str, object]] = []
    for mrow in rows:
        npz_path = Path(mrow.get("result_npz", ""))
        case_path = Path(mrow.get("case", ""))
        if not npz_path.exists() or not case_path.exists():
            continue
        try:
            est = load_npz_model(npz_path)
            true = read_true_model(case_path)
            constraint = read_constraint_or_prior_model(case_path)
            initial = read_initial_or_prior_model(case_path)
            cinfo = read_case_variant_info(case_path)
            phi_init, phi_final_trace, n_iter_rows = parse_error_file(npz_path)
            phi_final = phi_final_trace if np.isfinite(phi_final_trace) else float(est["phi_final_npz"])
            phi_drop = (phi_init - phi_final) / phi_init * 100.0 if np.isfinite(phi_init) and phi_init != 0 else np.nan

            theta = float(est["theta_deg"])
            row: Dict[str, object] = dict(mrow)
            row.update(cinfo)
            row.update({
                "rhoh_mape_pct": mape_pct(est["rhoh"], true["rhoh"]),
                "a_mape_pct": mape_pct(est["a"], true["a"]),
                "zb_mae_m": mae(est["zb"], true["zb"]),
                "zb_maxae_m": maxae(est["zb"], true["zb"]),
                "theta_abs_error_deg": abs(theta - float(true["theta_deg"][0])),
                "initial_rhoh_mape_pct": mape_pct(initial["rhoh"], true["rhoh"]),
                "initial_a_mape_pct": mape_pct(initial["a"], true["a"]),
                "initial_zb_mae_m": mae(initial["zb"], true["zb"]),
                "initial_theta_abs_error_deg": abs(float(initial["theta_deg"][0]) - float(true["theta_deg"][0])),
                "prior_rhoh_mape_pct": mape_pct(est["rhoh"], constraint["rhoh"]),
                "prior_a_mape_pct": mape_pct(est["a"], constraint["a"]),
                "prior_zb_mae_m": mae(est["zb"], constraint["zb"]),
                "prior_theta_abs_error_deg": abs(theta - float(constraint["theta_deg"][0])),
                "phi_initial": phi_init,
                "phi_final": phi_final,
                "phi_drop_pct": phi_drop,
                "elapsed_s": float(est["elapsed_s"]),
                "n_iter_rows": n_iter_rows,
                "stopped_reason": str(est["stopped_reason"]),
            })
            row["success"] = "yes" if success_flag(row, args) else "no"
            run_rows.append(row)
        except Exception as exc:
            row = dict(mrow)
            row["error"] = repr(exc)
            row["success"] = "no"
            run_rows.append(row)

    run_csv = out_prefix.with_name(out_prefix.name + "_runs.csv")
    agg_csv = out_prefix.with_name(out_prefix.name + "_aggregate.csv")
    agg_md = out_prefix.with_name(out_prefix.name + "_aggregate.md")

    fieldnames: List[str] = []
    for r in run_rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(run_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(run_rows)

    groups = sorted({(r.get("suite", ""), r.get("label", ""), int(r.get("layer", -1)), r.get("style", ""), r.get("mode", "")) for r in run_rows})
    agg_rows: List[Dict[str, object]] = []
    for suite, label, layer, style, mode in groups:
        gr = [r for r in run_rows if r.get("suite") == suite and r.get("label") == label and int(r.get("layer", -1)) == layer and r.get("style") == style and r.get("mode") == mode]
        if not gr:
            continue
        success_count = sum(1 for r in gr if r.get("success") == "yes")
        agg = {
            "suite": suite,
            "label": label,
            "L": layer,
            "style": style,
            "mode": mode,
            "n": len(gr),
            "success_pct": 100.0 * success_count / len(gr),
            "rho_med_pct": median([float(r.get("rhoh_mape_pct", np.nan)) for r in gr]),
            "rho_p90_pct": pct([float(r.get("rhoh_mape_pct", np.nan)) for r in gr], 90),
            "a_med_pct": median([float(r.get("a_mape_pct", np.nan)) for r in gr]),
            "zb_med_m": median([float(r.get("zb_mae_m", np.nan)) for r in gr]),
            "theta_med_deg": median([float(r.get("theta_abs_error_deg", np.nan)) for r in gr]),
            "phi_drop_med_pct": median([float(r.get("phi_drop_pct", np.nan)) for r in gr]),
            "elapsed_med_s": median([float(r.get("elapsed_s", np.nan)) for r in gr]),
            "n_channels_med": median([float(r.get("n_channels", np.nan)) for r in gr]),
            "n_valid_pairs_med": median([float(r.get("n_valid_pairs", np.nan)) for r in gr]),
            "noise_ln_sigma": median([fget(r, "noise_ln_sigma") for r in gr]),
            "noise_phase_deg": median([fget(r, "noise_phase_deg") for r in gr]),
            "W(rho,a,zb,theta)": f"{gr[0].get('w_rho_prior','')},{gr[0].get('w_a_prior','')},{gr[0].get('w_zb_prior','')},{gr[0].get('w_theta_prior','')}",
            "iter/J": f"{gr[0].get('max_iter','')}/{gr[0].get('J_every','')}",
        }
        agg_rows.append(agg)

    with open(agg_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()) if agg_rows else [])
        if agg_rows:
            writer.writeheader()
            writer.writerows(agg_rows)

    headers = ["suite", "label", "L", "mode", "n", "success %", "rho med %", "rho P90 %", "a med %", "zb med m", "theta med deg", "phi drop med %", "elapsed med s", "n ch", "n valid", "noise ln", "noise ph deg", "W(rho,a,zb,theta)", "iter/J"]
    with open(agg_md, "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("|" + "|".join(["---"] * len(headers)) + "|\n")
        for r in agg_rows:
            vals = [
                r["suite"], r["label"], r["L"], r["mode"], r["n"],
                f"{r['success_pct']:.1f}", f"{r['rho_med_pct']:.3f}", f"{r['rho_p90_pct']:.3f}",
                f"{r['a_med_pct']:.3f}", f"{r['zb_med_m']:.4f}", f"{r['theta_med_deg']:.4f}",
                f"{r['phi_drop_med_pct']:.2f}", f"{r['elapsed_med_s']:.2f}",
                f"{r['n_channels_med']:.0f}", f"{r['n_valid_pairs_med']:.0f}",
                f"{r['noise_ln_sigma']:.3f}", f"{r['noise_phase_deg']:.2f}",
                r["W(rho,a,zb,theta)"], r["iter/J"],
            ]
            f.write("| " + " | ".join(map(str, vals)) + " |\n")

    print("D5 aggregate summary")
    for r in agg_rows:
        print(
            f"{r['suite']:10s} {r['label']:14s} L={r['L']:2d} mode={r['mode']:<6s} "
            f"n={r['n']:3d} success={r['success_pct']:6.1f}% "
            f"rho_med={r['rho_med_pct']:7.3f}% rho_p90={r['rho_p90_pct']:7.3f}% "
            f"a_med={r['a_med_pct']:7.3f}% zb_med={r['zb_med_m']:7.4f}m "
            f"theta_med={r['theta_med_deg']:7.4f}deg elapsed_med={r['elapsed_med_s']:7.2f}s "
            f"nch={r['n_channels_med']:.0f} nvalid={r['n_valid_pairs_med']:.0f}"
        )
    print(f"Wrote {run_csv}")
    print(f"Wrote {agg_csv}")
    print(f"Wrote {agg_md}")


if __name__ == "__main__":
    main()
