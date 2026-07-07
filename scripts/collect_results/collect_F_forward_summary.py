#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collect F1--F5 forward-validation results into one concise table."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def add_status(df: pd.DataFrame, cols) -> str:
    present = [c for c in cols if c in df.columns]
    if not present:
        return "not_evaluated"
    ok = True
    for c in present:
        vals = df[c]
        if vals.dtype == object:
            vals = vals.astype(str).str.lower().isin(["true", "1", "yes", "pass"])
        ok = ok and bool(vals.fillna(False).all())
    return "PASS" if ok else "CHECK"


def safe_max(series):
    vals = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return float(vals.max()) if len(vals) else np.nan


def safe_min(series):
    vals = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return float(vals.min()) if len(vals) else np.nan


def df_to_markdown_simple(df: pd.DataFrame) -> str:
    """Small markdown table writer without the optional tabulate package."""
    if df.empty:
        return ""
    show = df.copy()
    for c in show.columns:
        if pd.api.types.is_float_dtype(show[c]):
            show[c] = show[c].map(lambda x: "" if pd.isna(x) else f"{x:.6g}")
        else:
            show[c] = show[c].astype(str)
    cols = list(show.columns)
    lines = []
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for _, row in show.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results/F_forward")
    args = ap.parse_args()
    root = Path(args.results_dir)
    rows = []

    files = {
        "F1": root / "F1_uniform_forward_summary.csv",
        "F2": root / "F2_local_coefficients_summary.csv",
        "F3": root / "F3_global_coefficients_summary.csv",
        "F4": root / "F4_sommerfeld_acceleration_summary.csv",
        "F5": root / "F5_layer_angle_forward_summary.csv",
    }

    if files["F1"].exists():
        df = pd.read_csv(files["F1"])
        rows.append({
            "test_id": "F1",
            "test_name": "均匀各向异性介质正演一致性",
            "n_cases": len(df),
            "key_metric_1": "1L-vs-equivalent-5L max rel",
            "value_1": safe_max(df["uniform_1L_vs_artificial_5L_max_rel"]),
            "key_metric_2": "single-vs-batch max rel",
            "value_2": safe_max(df["single_vs_batch_5L_max_rel"]),
            "status": add_status(df, ["pass_equivalent", "pass_single_batch"]),
        })
    if files["F2"].exists():
        df = pd.read_csv(files["F2"])
        rows.append({
            "test_id": "F2",
            "test_name": "TI 两层局部反射/透射系数连续性",
            "n_cases": len(df),
            "key_metric_1": "max continuity residual",
            "value_1": safe_max(df["max_continuity_residual"]),
            "key_metric_2": "max |R|",
            "value_2": safe_max(df["max_abs_R"]),
            "status": add_status(df, ["pass_continuity"]),
        })
    if files["F3"].exists():
        df = pd.read_csv(files["F3"])
        rows.append({
            "test_id": "F3",
            "test_name": "水平层状全局系数递推一致性",
            "n_cases": len(df),
            "key_metric_1": "recursive-vs-matrix max rel",
            "value_1": safe_max(df["max_recursive_vs_matrix_rel"]),
            "key_metric_2": "max |global R|",
            "value_2": safe_max(df["abs_R_k0p2"]),
            "status": add_status(df, ["pass_recursive_matrix"]),
        })
    if files["F4"].exists():
        df = pd.read_csv(files["F4"])
        df["direct_rel_error"] = pd.to_numeric(df["direct_rel_error"], errors="coerce")
        df["accelerated_rel_error"] = pd.to_numeric(df["accelerated_rel_error"], errors="coerce")
        last = df.sort_values("n_nodes").groupby("case").tail(1)
        v1 = safe_max(last["direct_rel_error"])
        v2 = safe_max(last["accelerated_rel_error"])
        ok_finite = np.isfinite(v2)
        ok_better = ok_finite and np.isfinite(v1) and (v2 < v1)
        rows.append({
            "test_id": "F4",
            "test_name": "索末菲型积分加速收敛性",
            "n_cases": len(df),
            "key_metric_1": "direct final max rel error",
            "value_1": v1,
            "key_metric_2": "accelerated final max rel error",
            "value_2": v2,
            "status": "PASS" if ok_better else "CHECK",
        })
    if files["F5"].exists():
        df = pd.read_csv(files["F5"])
        rows.append({
            "test_id": "F5",
            "test_name": "5–10层与0–90°井斜角正演验证",
            "n_cases": len(df),
            "key_metric_1": "single-vs-batch max rel",
            "value_1": safe_max(df["single_batch_max_rel"]),
            "key_metric_2": "min finite ratio",
            "value_2": safe_min(df["finite_ratio"]),
            "status": add_status(df, ["pass_single_batch", "pass_finite"]),
        })

    out = pd.DataFrame(rows)
    out_path = root / "F_forward_tests_summary.csv"
    out.to_csv(out_path, index=False)

    md = ["# F1–F5 forward-validation summary", ""]
    if not out.empty:
        md.append(df_to_markdown_simple(out))
    else:
        md.append("No F1–F5 result files were found.")
    (root / "F_forward_tests_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Wrote", out_path)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
