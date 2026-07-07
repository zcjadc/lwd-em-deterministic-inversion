#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    cols = list(df.columns)
    lines = []
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                if abs(v) >= 100 or (abs(v) > 0 and abs(v) < 1e-3):
                    vals.append(f"{v:.6g}")
                else:
                    vals.append(f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results/L_local")
    args = ap.parse_args()
    d = Path(args.results_dir)
    files = [
        d / "L1_thin_interbed_summary.csv",
        d / "L2_lens_equiv_summary.csv",
        d / "L3_local_window_summary.csv",
    ]
    frames = []
    for f in files:
        if f.exists() and f.stat().st_size > 0:
            frames.append(pd.read_csv(f))
    if not frames:
        raise FileNotFoundError("No L summary CSV files found")
    full = pd.concat(frames, ignore_index=True)
    out_csv = d / "L_local_strategy_summary.csv"
    full.to_csv(out_csv, index=False)

    cols = [
        "test_id", "scenario", "strategy", "active_params", "local_rho_mape_pct", "local_zb_mae_m",
        "rho_mape_pct", "a_mape_pct", "phi_drop_pct", "elapsed_s", "status",
    ]
    view = full[[c for c in cols if c in full.columns]].copy()
    out_md = d / "L_local_strategy_summary.md"
    out_md.write_text("# L1–L3 local selective-inversion strategy summary\n\n" + md_table(view) + "\n", encoding="utf-8")
    print("Wrote", out_csv)
    print(md_table(view))


if __name__ == "__main__":
    main()
