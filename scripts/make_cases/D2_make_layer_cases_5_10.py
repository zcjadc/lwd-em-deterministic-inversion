#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""D2: build contract-core true 5--10 layer cases.

The goal is to close the review requirement: true 5, 6, 7, 8, 9 and 10 layer
models are each inverted with the same method, rather than relying only on a
single 5--15 candidate-layer model-selection experiment.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
from pathlib import Path

from _common_models import repo_root, load_layer_models, case_command


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, default=0, help="1=execute generation commands; 0=write manifest only.")
    ap.add_argument("--nz", type=int, default=41, help="small-sample Nz. Use 121 for full tests.")
    ap.add_argument("--models", default="5L,6L,7L,8L,9L,10L")
    ap.add_argument("--seed", type=int, default=200)
    args = ap.parse_args()

    root = repo_root()
    cases_dir = root / "cases"
    logs_dir = root / "logs"
    results_dir = root / "results"
    for d in (cases_dir, logs_dir, results_dir):
        d.mkdir(parents=True, exist_ok=True)

    models = load_layer_models()
    selected = [x.strip() for x in args.models.split(",") if x.strip()]
    manifest = results_dir / "D2_layer_5_10_cases_manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "layers", "h5", "log", "command"])
        for i, name in enumerate(selected):
            if name not in models:
                raise KeyError(f"Unknown model {name}; available={list(models)}")
            out_h5 = cases_dir / f"D2_true_{name}.h5"
            log = logs_dir / f"D2_true_{name}.log"
            cmd = case_command(name, models[name], out_h5, nz=args.nz, instrument_config=root / "configs" / "instrument_config.json", seed=args.seed + i)
            w.writerow([name, name.replace("L", ""), out_h5, log, " ".join(cmd)])
            if args.run:
                print("Running:", " ".join(cmd))
                with open(log, "w", encoding="utf-8") as lf:
                    subprocess.run(cmd, cwd=root, stdout=lf, stderr=subprocess.STDOUT, check=True)
            else:
                print("DRY-RUN:", " ".join(cmd))
    print(f"Wrote {manifest}")


if __name__ == "__main__":
    main()
