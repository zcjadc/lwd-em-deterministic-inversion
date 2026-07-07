#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT/scripts/run_tests:$REPO_ROOT/scripts/make_cases:$REPO_ROOT/scripts/collect_results:${PYTHONPATH:-}"

python figures/plot_fig2_forward_validation.py
python figures/plot_fig3_representative_inversion.py
python figures/plot_fig4_input_mode_performance.py
python figures/plot_fig5_prior_initialization.py
python figures/plot_fig6_robustness.py
python figures/plot_fig7_local_refinement.py