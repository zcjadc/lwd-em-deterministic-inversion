#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

mkdir -p results/F_forward figures/F_forward logs/F_forward
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT/scripts/run_tests:$REPO_ROOT/scripts/make_cases:$REPO_ROOT/scripts/collect_results:${PYTHONPATH:-}"

echo "[F] Running F1 uniform anisotropic forward validation"
python scripts/run_tests/F1_uniform_forward_test.py 2>&1 | tee logs/F_forward/F1_uniform_forward_test.log

echo "[F] Running F2 local TI coefficient validation"
python scripts/run_tests/F2_local_coefficients_test.py 2>&1 | tee logs/F_forward/F2_local_coefficients_test.log

echo "[F] Running F3 global layered coefficient validation"
python scripts/run_tests/F3_global_coefficients_test.py 2>&1 | tee logs/F_forward/F3_global_coefficients_test.log

echo "[F] Running F4 Sommerfeld-type acceleration validation"
python scripts/run_tests/F4_sommerfeld_acceleration_test.py 2>&1 | tee logs/F_forward/F4_sommerfeld_acceleration_test.log

echo "[F] Running F5 5-10 layer and 0-90 degree forward validation"
python scripts/run_tests/F5_layer_angle_forward_test.py 2>&1 | tee logs/F_forward/F5_layer_angle_forward_test.log

echo "[F] Collecting summary"
python scripts/collect_results/collect_F_forward_summary.py 2>&1 | tee logs/F_forward/F_collect_summary.log

echo "[F] Done. Summary: results/F_forward/F_forward_tests_summary.md"
