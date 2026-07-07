#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

# Small-sample workflow for local checking.
# On a no-GPU machine, this still runs D0, D1/D2 manifests, D3 on an existing case,
# and D4 ratio augmentation on that existing case. The actual D1/D2 generation and
# inversion commands need CUDA and are run only when RUN_GPU=1.

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p cases results figures logs

echo "[D0] Collecting environment"
echo "D0_collect_gpu_env.py is not included in the paper reproduction repository."

echo "[D1] Writing instrument-case manifest"
python scripts/make_cases/D1_make_instrument_cases.py --run ${RUN_GPU:-0} --nz ${NZ_SMALL:-21} --models 5L,10L

echo "[D2] Writing 5-10 layer-case manifest"
python scripts/make_cases/D2_make_layer_cases_5_10.py --run ${RUN_GPU:-0} --nz ${NZ_SMALL:-21}

# For no-GPU smoke test, use an existing A-package HDF5 if supplied.
# Example:
#   BASE_CASE=/path/to/A2_5L_standard.h5 bash scripts/D5_run_small_sample.sh
if [[ -n "${BASE_CASE:-}" && -f "${BASE_CASE}" ]]; then
  echo "[D3] Building 5 initial-model smoke cases from BASE_CASE=${BASE_CASE}"
  python scripts/make_cases/D3_make_initial_ensemble.py --base_case "${BASE_CASE}" --out_dir cases/D3_smoke_init_0005 --n_starts 5 --summary results/D3_smoke_initial_model_distance.csv

  if [[ -f scripts/make_cases/D4_make_ratio_cases.py ]]; then
    echo "[D4] Copying and augmenting BASE_CASE with ratio observables"
    python scripts/make_cases/D4_make_ratio_cases.py --input_cases "${BASE_CASE}" --copy_to_dir cases/D4_smoke_ratio --manifest results/D4_smoke_ratio_data_modes_manifest.csv
  else
    echo "[D4] D4_make_ratio_cases.py is not included; skipping optional smoke augmentation."
  fi
else
  echo "[D3/D4] Skipped no-GPU smoke augmentation because BASE_CASE is not set."
fi

if [[ "${RUN_GPU:-0}" == "1" ]]; then
  echo "[GPU inversion smoke] Running raw/ratio/hybrid on D1 5L case"
  python -m lwdem.invert_level0_fixedN_gpu_clean --case cases/D1_instrument_5L.h5 --data_mode raw    --save_npz results/D1_5L_raw.npz    --max_iter 3 | tee logs/D1_5L_raw_inv.log
  python -m lwdem.invert_level0_fixedN_gpu_clean --case cases/D1_instrument_5L.h5 --data_mode ratio  --save_npz results/D1_5L_ratio.npz  --max_iter 3 | tee logs/D1_5L_ratio_inv.log
  python -m lwdem.invert_level0_fixedN_gpu_clean --case cases/D1_instrument_5L.h5 --data_mode hybrid --save_npz results/D1_5L_hybrid.npz --max_iter 3 | tee logs/D1_5L_hybrid_inv.log
else
  echo "[GPU inversion smoke] Skipped because RUN_GPU != 1."
fi

echo "Done."
