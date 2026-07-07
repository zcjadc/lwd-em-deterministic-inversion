#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

mkdir -p results/L_local figures/L_local logs/L_local

MAX_ITER="${MAX_ITER:-4}"
NZ="${NZ:-81}"

export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT/scripts/run_tests:$REPO_ROOT/scripts/make_cases:$REPO_ROOT/scripts/collect_results:${PYTHONPATH:-}"

echo "[L] Running L1 thin-interbed selective local-inversion test"
python scripts/run_tests/L1_thin_interbed_local_test.py --max_iter "$MAX_ITER" --nz "$NZ" | tee logs/L_local/L1_thin_interbed.log

echo "[L] Running L2 lens-equivalent selective local-inversion test"
python scripts/run_tests/L2_lens_equiv_local_test.py --max_iter "$MAX_ITER" --nz "$NZ" | tee logs/L_local/L2_lens_equiv.log

echo "[L] Running L3 active-window sensitivity test"
python scripts/run_tests/L3_local_window_sensitivity_test.py --max_iter "$MAX_ITER" --nz "$NZ" | tee logs/L_local/L3_window_sensitivity.log

echo "[L] Collecting summary"
python scripts/collect_results/collect_L_local_summary.py --results_dir results/L_local | tee logs/L_local/L_summary.log

echo "[L] Done. Summary: results/L_local/L_local_strategy_summary.md"
