#!/usr/bin/env bash
set -euo pipefail

if [ ! -d "cases" ] || [ -z "$(find cases -name '*.h5' -print -quit 2>/dev/null)" ]; then
    echo "Required HDF5 case ensembles were not found."
    echo "Generate the cases using scripts/make_cases/ before running this workflow."
    echo "See docs/full_reproduction.md for instructions."
    exit 1
fi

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
