#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

# D3 multi-initial-model test runner
# Run from the D_contract_upgrade_tests project root.
# Examples:
#   INIT_STYLE=prior LAYERS="10" N_STARTS=50 MODE=hybrid MAX_ITER=20 bash scripts/run_D3_multi_initial.sh
#   INIT_STYLE=wide  LAYERS="10" N_STARTS=50 MODE=hybrid MAX_ITER=12 bash scripts/run_D3_multi_initial.sh

LAYERS="${LAYERS:-5 10}"
N_STARTS="${N_STARTS:-50}"
MODE="${MODE:-hybrid}"
MAX_ITER="${MAX_ITER:-12}"
SEED_BASE="${SEED_BASE:-300}"
INIT_STYLE="${INIT_STYLE:-wide}"          # wide or prior
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"

# Optional overrides. Leave empty to use style defaults in D3_make_initial_ensemble.py.
CONSTRAINT_BLEND_TRUE="${CONSTRAINT_BLEND_TRUE:-}"
RHO_LOG_SIGMA="${RHO_LOG_SIGMA:-}"
A_LOG_SIGMA="${A_LOG_SIGMA:-}"
ZB_JITTER_M="${ZB_JITTER_M:-}"
THETA_JITTER_DEG="${THETA_JITTER_DEG:-}"
SPACING_MARGIN_M="${SPACING_MARGIN_M:-}"
LAM0="${LAM0:-10.0}"
# Prior/similarity regularization. Defaults are enabled only for INIT_STYLE=prior.
if [[ "$INIT_STYLE" == "prior" ]]; then
  USE_PRIOR_REG="${USE_PRIOR_REG:-1}"
else
  USE_PRIOR_REG="${USE_PRIOR_REG:-0}"
fi
W_RHO_PRIOR="${W_RHO_PRIOR:-1.0}"
W_A_PRIOR="${W_A_PRIOR:-0.5}"
W_ZB_PRIOR="${W_ZB_PRIOR:-2.0}"
W_THETA_PRIOR="${W_THETA_PRIOR:-0.5}"
SIGMA_LOG_RHO_PRIOR="${SIGMA_LOG_RHO_PRIOR:-0.25}"
SIGMA_LOG_A_PRIOR="${SIGMA_LOG_A_PRIOR:-0.20}"
SIGMA_ZB_PRIOR_M="${SIGMA_ZB_PRIOR_M:-1.0}"
SIGMA_THETA_PRIOR_DEG="${SIGMA_THETA_PRIOR_DEG:-2.0}"

mkdir -p cases results logs logs/D3

printf "D3 multi-initial test\n"
printf "  layers     : %s\n" "$LAYERS"
printf "  n_starts   : %s\n" "$N_STARTS"
printf "  mode       : %s\n" "$MODE"
printf "  max_iter   : %s\n" "$MAX_ITER"
printf "  init_style : %s\n" "$INIT_STYLE"
printf "  use_prior_reg : %s\n" "$USE_PRIOR_REG"

build_optional_args=()
[[ -n "$CONSTRAINT_BLEND_TRUE" ]] && build_optional_args+=(--constraint_blend_true "$CONSTRAINT_BLEND_TRUE")
[[ -n "$RHO_LOG_SIGMA" ]] && build_optional_args+=(--rho_log_sigma "$RHO_LOG_SIGMA")
[[ -n "$A_LOG_SIGMA" ]] && build_optional_args+=(--a_log_sigma "$A_LOG_SIGMA")
[[ -n "$ZB_JITTER_M" ]] && build_optional_args+=(--zb_jitter_m "$ZB_JITTER_M")
[[ -n "$THETA_JITTER_DEG" ]] && build_optional_args+=(--theta_jitter_deg "$THETA_JITTER_DEG")
[[ -n "$SPACING_MARGIN_M" ]] && build_optional_args+=(--spacing_margin_m "$SPACING_MARGIN_M")

for L in $LAYERS; do
  BASE_CASE="cases/D2_true_${L}L.h5"
  OUT_DIR="cases/D3_${L}L_${INIT_STYLE}_init_$(printf '%04d' "$N_STARTS")"
  DIST_CSV="results/D3_${L}L_${INIT_STYLE}_initial_$(printf '%04d' "$N_STARTS")_distance.csv"
  SEED=$((SEED_BASE + L))

  if [[ ! -f "$BASE_CASE" ]]; then
    echo "ERROR: missing base case: $BASE_CASE" >&2
    exit 1
  fi

  echo "[D3] Generating initial ensemble: ${L}L, n=${N_STARTS}, style=${INIT_STYLE}"
  python scripts/make_cases/D3_make_initial_ensemble.py \
    --base_case "$BASE_CASE" \
    --out_dir "$OUT_DIR" \
    --n_starts "$N_STARTS" \
    --seed "$SEED" \
    --init_style "$INIT_STYLE" \
    --summary "$DIST_CSV" \
    "${build_optional_args[@]}"

  echo "[D3] Running inversions: ${L}L, style=${INIT_STYLE}, mode=${MODE}"
  i=0
  shopt -s nullglob
  for CASE in "$OUT_DIR"/D3_start_*.h5; do
    i=$((i+1))
    STEM=$(basename "$CASE" .h5)
    SAVE_NPZ="results/D3_${L}L_${INIT_STYLE}_${MODE}_${STEM}.npz"
    LOG="logs/D3/D3_${L}L_${INIT_STYLE}_${MODE}_${STEM}.log"
    echo "  ${L}L ${INIT_STYLE} ${MODE} ${STEM} (${i}/${N_STARTS})"
    if ! python -m lwdem.invert_level0_fixedN_gpu_clean \
      --case "$CASE" \
      --save_npz "$SAVE_NPZ" \
      --data_mode "$MODE" \
      --max_iter "$MAX_ITER" \
      --lam0 "$LAM0" \
      --use_model_initial 1 \
      --use_prior_reg "$USE_PRIOR_REG" \
      --w_rho_prior "$W_RHO_PRIOR" \
      --w_a_prior "$W_A_PRIOR" \
      --w_zb_prior "$W_ZB_PRIOR" \
      --w_theta_prior "$W_THETA_PRIOR" \
      --sigma_log_rho_prior "$SIGMA_LOG_RHO_PRIOR" \
      --sigma_log_a_prior "$SIGMA_LOG_A_PRIOR" \
      --sigma_zb_prior_m "$SIGMA_ZB_PRIOR_M" \
      --sigma_theta_prior_deg "$SIGMA_THETA_PRIOR_DEG" \
      > "$LOG" 2>&1; then
      echo "ERROR: inversion failed for $CASE; see $LOG" >&2
      if [[ "$CONTINUE_ON_ERROR" == "1" ]]; then
        continue
      else
        exit 1
      fi
    fi
  done
  shopt -u nullglob

  if [[ "$i" -ne "$N_STARTS" ]]; then
    echo "WARNING: expected $N_STARTS case files, found $i in $OUT_DIR" >&2
  fi

done

echo "D3 runs finished. Next:"
echo "python scripts/collect_results/collect_D3_summary.py --layers ${LAYERS// /,} --styles $INIT_STYLE --modes $MODE --results_dir results --cases_dir cases --out_prefix results/D3_${INIT_STYLE}_$(printf '%04d' "$N_STARTS")"
