#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT/scripts/run_tests:$REPO_ROOT/scripts/make_cases:$REPO_ROOT/scripts/collect_results:${PYTHONPATH:-}"

# Full numerical reproduction requires a CUDA-capable Python environment.
# Prepare root-level working cases expected by the legacy runners.
mkdir -p cases
cp -n data/cases/layer_models/*.h5 cases/ 2>/dev/null || true

bash scripts/run_tests/run_F_forward_tests.sh
bash scripts/run_tests/run_D3_multi_initial.sh
bash scripts/run_tests/run_D5_robustness.sh
bash scripts/run_tests/run_L_local_tests.sh

python scripts/collect_results/collect_F_forward_summary.py
python scripts/collect_results/collect_D2_summary.py
python scripts/collect_results/collect_D3_summary.py
python scripts/collect_results/collect_D5_summary.py
python scripts/collect_results/collect_L_local_summary.py

bash scripts/reproduce/quick_reproduce_figures.sh