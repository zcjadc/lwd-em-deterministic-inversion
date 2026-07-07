#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

# D5 robustness and ablation test runner.
# Run from the D_contract_upgrade_tests project root.
# D5 covers:
#   1) noise robustness: clean/low/mid/high noise under hybrid input;
#   2) channel ablation: raw input using different 9-component subsets;
#   3) frequency-band ablation: hybrid input using low/mid/high instrument bands.

LAYERS="${LAYERS:-10}"
D5_SUITE="${D5_SUITE:-noise}"        # noise, channel, band, all
STYLE="${STYLE:-prior}"
INIT_POOL_N="${INIT_POOL_N:-50}"
N_RUNS="${N_RUNS:-20}"
SEED_BASE="${SEED_BASE:-300}"
NOISE_SEED_BASE="${NOISE_SEED_BASE:-9100}"
START_FIRST="${START_FIRST:-1}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
SKIP_CASE_EXISTING="${SKIP_CASE_EXISTING:-1}"
APPEND_MANIFEST="${APPEND_MANIFEST:-0}"
D5_MANIFEST="${D5_MANIFEST:-results/D5_${D5_SUITE}_manifest.csv}"

# Initial-pool generation defaults, used only if D3 prior pool is missing.
CONSTRAINT_BLEND_TRUE="${CONSTRAINT_BLEND_TRUE:-0.75}"
RHO_LOG_SIGMA="${RHO_LOG_SIGMA:-0.12}"
A_LOG_SIGMA="${A_LOG_SIGMA:-0.08}"
ZB_JITTER_M="${ZB_JITTER_M:-0.6}"
THETA_JITTER_DEG="${THETA_JITTER_DEG:-1.0}"
SPACING_MARGIN_M="${SPACING_MARGIN_M:-0.75}"

# Recommended inversion settings from D4.
MODE_DEFAULT="${MODE:-hybrid}"
USE_PRIOR_REG_DEFAULT="${USE_PRIOR_REG:-1}"
W_RHO_PRIOR_DEFAULT="${W_RHO_PRIOR:-1.0}"
W_A_PRIOR_DEFAULT="${W_A_PRIOR:-0.5}"
W_ZB_PRIOR_DEFAULT="${W_ZB_PRIOR:-2.0}"
W_THETA_PRIOR_DEFAULT="${W_THETA_PRIOR:-0.5}"
LAM0_DEFAULT="${LAM0:-10.0}"
MAX_ITER_DEFAULT="${MAX_ITER:-16}"
J_EVERY_DEFAULT="${J_EVERY:-2}"
MAX_TRIALS_DEFAULT="${MAX_TRIALS:-5}"
STALLED_REFRESH_DEFAULT="${STALLED_REFRESH:-0}"
SAVE_FIT_DEFAULT="${SAVE_FIT:-0}"
Z_STRIDE_DEFAULT="${Z_STRIDE:-1}"
F_STRIDE_DEFAULT="${F_STRIDE:-1}"
R_STRIDE_DEFAULT="${R_STRIDE:-1}"
FD_REL="${FD_REL:-1e-3}"
FD_ABS_ZB="${FD_ABS_ZB:-1e-3}"
FD_ABS_THETA_DEG="${FD_ABS_THETA_DEG:-1e-2}"

SIGMA_LOG_RHO_PRIOR="${SIGMA_LOG_RHO_PRIOR:-0.25}"
SIGMA_LOG_A_PRIOR="${SIGMA_LOG_A_PRIOR:-0.20}"
SIGMA_ZB_PRIOR_M="${SIGMA_ZB_PRIOR_M:-1.0}"
SIGMA_THETA_PRIOR_DEG="${SIGMA_THETA_PRIOR_DEG:-2.0}"

mkdir -p cases results logs/D5

# Make project-root modules importable when helper scripts are run from scripts/.
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT/scripts/run_tests:$REPO_ROOT/scripts/make_cases:$REPO_ROOT/scripts/collect_results:${PYTHONPATH:-}"

printf "D5 robustness / ablation test\n"
printf "  suite      : %s\n" "$D5_SUITE"
printf "  layers     : %s\n" "$LAYERS"
printf "  style      : %s\n" "$STYLE"
printf "  init_pool  : %s\n" "$INIT_POOL_N"
printf "  n_runs     : %s\n" "$N_RUNS"
printf "  manifest   : %s\n" "$D5_MANIFEST"

if [[ "$APPEND_MANIFEST" != "1" || ! -f "$D5_MANIFEST" ]]; then
  echo "suite,label,layer,style,mode,start_id,base_case,case,result_npz,log,noise_ln_sigma,noise_phase_deg,channel_mode,channels,freq_band,offset_band,use_prior_reg,w_rho_prior,w_a_prior,w_zb_prior,w_theta_prior,max_iter,lam0,J_every,max_trials,stalled_refresh,save_fit,z_stride,f_stride,r_stride" > "$D5_MANIFEST"
fi

ensure_case_pool() {
  local L="$1"
  local pool_n_padded
  pool_n_padded=$(printf '%04d' "$INIT_POOL_N")
  local base_case="cases/D2_true_${L}L.h5"
  local out_dir="cases/D3_${L}L_${STYLE}_init_${pool_n_padded}"
  local dist_csv="results/D3_${L}L_${STYLE}_initial_${pool_n_padded}_distance.csv"
  local seed=$((SEED_BASE + L))

  if [[ -d "$out_dir" && -f "$out_dir/D3_start_$(printf '%04d' "$START_FIRST").h5" ]]; then
    echo "$out_dir"
    return 0
  fi

  if [[ ! -f "$base_case" ]]; then
    echo "ERROR: missing base case: $base_case" >&2
    exit 1
  fi

  echo "[D5] Missing initial-case pool. Generating ${L}L ${STYLE} pool n=${INIT_POOL_N}" >&2
  python scripts/make_cases/D3_make_initial_ensemble.py \
    --base_case "$base_case" \
    --out_dir "$out_dir" \
    --n_starts "$INIT_POOL_N" \
    --seed "$seed" \
    --init_style "$STYLE" \
    --summary "$dist_csv" \
    --constraint_blend_true "$CONSTRAINT_BLEND_TRUE" \
    --rho_log_sigma "$RHO_LOG_SIGMA" \
    --a_log_sigma "$A_LOG_SIGMA" \
    --zb_jitter_m "$ZB_JITTER_M" \
    --theta_jitter_deg "$THETA_JITTER_DEG" \
    --spacing_margin_m "$SPACING_MARGIN_M"
  echo "$out_dir"
}

run_variant_for_layer() {
  local L="$1"
  local CASE_DIR="$2"
  local SUITE="$3"
  local LABEL="$4"
  local MODE="$5"
  local NOISE_LN="$6"
  local NOISE_PHASE="$7"
  local CHANNEL_MODE="$8"
  local CHANNELS_DESC="$9"
  local FREQ_BAND="${10}"
  local OFFSET_BAND="${11}"
  local USE_PRIOR_REG="${12}"
  local W_RHO="${13}"
  local W_A="${14}"
  local W_ZB="${15}"
  local W_THETA="${16}"
  local MAX_ITER="${17}"
  local J_EVERY="${18}"
  local MAX_TRIALS="${19}"
  local STALLED_REFRESH="${20}"
  local SAVE_FIT="${21}"
  local Z_STRIDE="${22}"
  local F_STRIDE="${23}"
  local R_STRIDE="${24}"
  local LAM0="${25}"

  echo "[D5] ${SUITE}/${LABEL}: ${L}L ${STYLE} mode=${MODE}, n=${N_RUNS}, noise=(${NOISE_LN},${NOISE_PHASE}deg), channel=${CHANNEL_MODE}, band=${FREQ_BAND}/${OFFSET_BAND}"

  local end_idx=$((START_FIRST + N_RUNS - 1))
  local i
  for ((i=START_FIRST; i<=end_idx; i++)); do
    local ID
    ID=$(printf '%04d' "$i")
    local STEM="D3_start_${ID}"
    local BASE_CASE="$CASE_DIR/${STEM}.h5"
    local VAR_CASE="cases/D5_${SUITE}_${LABEL}_${L}L_${STYLE}_${STEM}.h5"
    local SAVE_NPZ="results/D5_${SUITE}_${LABEL}_${L}L_${STYLE}_${MODE}_${STEM}.npz"
    local LOG="logs/D5/D5_${SUITE}_${LABEL}_${L}L_${STYLE}_${MODE}_${STEM}.log"
    local NOISE_SEED=$((NOISE_SEED_BASE + 1000*L + i))

    if [[ ! -f "$BASE_CASE" ]]; then
      echo "ERROR: missing base case $BASE_CASE" >&2
      exit 1
    fi

    if [[ "$SKIP_CASE_EXISTING" != "1" || ! -f "$VAR_CASE" ]]; then
      python scripts/make_cases/D5_make_case_variant.py \
        --base_case "$BASE_CASE" \
        --out_case "$VAR_CASE" \
        --noise_ln_sigma "$NOISE_LN" \
        --noise_phase_deg "$NOISE_PHASE" \
        --noise_seed "$NOISE_SEED" \
        --channel_mode "$CHANNEL_MODE" \
        --custom_channels "$CHANNELS_DESC" \
        --freq_band "$FREQ_BAND" \
        --offset_band "$OFFSET_BAND" \
        --force 1 > /dev/null
    fi

    if [[ "$SKIP_EXISTING" == "1" && -f "$SAVE_NPZ" ]]; then
      echo "  ${L}L ${LABEL} ${MODE} ${STEM} already exists; skip"
    else
      echo "  ${L}L ${LABEL} ${MODE} ${STEM} ($((i-START_FIRST+1))/${N_RUNS})"
      if ! python -m lwdem.invert_level0_fixedN_gpu_clean \
        --case "$VAR_CASE" \
        --save_npz "$SAVE_NPZ" \
        --data_mode "$MODE" \
        --max_iter "$MAX_ITER" \
        --lam0 "$LAM0" \
        --J_every "$J_EVERY" \
        --max_trials "$MAX_TRIALS" \
        --stalled_refresh "$STALLED_REFRESH" \
        --save_fit "$SAVE_FIT" \
        --z_stride "$Z_STRIDE" \
        --f_stride "$F_STRIDE" \
        --r_stride "$R_STRIDE" \
        --fd_rel "$FD_REL" \
        --fd_abs_zb "$FD_ABS_ZB" \
        --fd_abs_theta_deg "$FD_ABS_THETA_DEG" \
        --use_model_initial 1 \
        --use_prior_reg "$USE_PRIOR_REG" \
        --w_rho_prior "$W_RHO" \
        --w_a_prior "$W_A" \
        --w_zb_prior "$W_ZB" \
        --w_theta_prior "$W_THETA" \
        --sigma_log_rho_prior "$SIGMA_LOG_RHO_PRIOR" \
        --sigma_log_a_prior "$SIGMA_LOG_A_PRIOR" \
        --sigma_zb_prior_m "$SIGMA_ZB_PRIOR_M" \
        --sigma_theta_prior_deg "$SIGMA_THETA_PRIOR_DEG" \
        > "$LOG" 2>&1; then
        echo "ERROR: inversion failed for $VAR_CASE; see $LOG" >&2
        if [[ "$CONTINUE_ON_ERROR" != "1" ]]; then
          exit 1
        fi
      fi
    fi

    echo "${SUITE},${LABEL},${L},${STYLE},${MODE},${ID},${BASE_CASE},${VAR_CASE},${SAVE_NPZ},${LOG},${NOISE_LN},${NOISE_PHASE},${CHANNEL_MODE},${CHANNELS_DESC},${FREQ_BAND},${OFFSET_BAND},${USE_PRIOR_REG},${W_RHO},${W_A},${W_ZB},${W_THETA},${MAX_ITER},${LAM0},${J_EVERY},${MAX_TRIALS},${STALLED_REFRESH},${SAVE_FIT},${Z_STRIDE},${F_STRIDE},${R_STRIDE}" >> "$D5_MANIFEST"
  done
}

run_suite_for_layer() {
  local L="$1"
  local CASE_DIR="$2"
  case "$D5_SUITE" in
    noise)
      run_variant_for_layer "$L" "$CASE_DIR" noise noise_clean "$MODE_DEFAULT" 0.00 0.0 all9 "" all all "$USE_PRIOR_REG_DEFAULT" "$W_RHO_PRIOR_DEFAULT" "$W_A_PRIOR_DEFAULT" "$W_ZB_PRIOR_DEFAULT" "$W_THETA_PRIOR_DEFAULT" "$MAX_ITER_DEFAULT" "$J_EVERY_DEFAULT" "$MAX_TRIALS_DEFAULT" "$STALLED_REFRESH_DEFAULT" "$SAVE_FIT_DEFAULT" "$Z_STRIDE_DEFAULT" "$F_STRIDE_DEFAULT" "$R_STRIDE_DEFAULT" "$LAM0_DEFAULT"
      run_variant_for_layer "$L" "$CASE_DIR" noise noise_low   "$MODE_DEFAULT" 0.01 0.5 all9 "" all all "$USE_PRIOR_REG_DEFAULT" "$W_RHO_PRIOR_DEFAULT" "$W_A_PRIOR_DEFAULT" "$W_ZB_PRIOR_DEFAULT" "$W_THETA_PRIOR_DEFAULT" "$MAX_ITER_DEFAULT" "$J_EVERY_DEFAULT" "$MAX_TRIALS_DEFAULT" "$STALLED_REFRESH_DEFAULT" "$SAVE_FIT_DEFAULT" "$Z_STRIDE_DEFAULT" "$F_STRIDE_DEFAULT" "$R_STRIDE_DEFAULT" "$LAM0_DEFAULT"
      run_variant_for_layer "$L" "$CASE_DIR" noise noise_mid   "$MODE_DEFAULT" 0.03 1.0 all9 "" all all "$USE_PRIOR_REG_DEFAULT" "$W_RHO_PRIOR_DEFAULT" "$W_A_PRIOR_DEFAULT" "$W_ZB_PRIOR_DEFAULT" "$W_THETA_PRIOR_DEFAULT" "$MAX_ITER_DEFAULT" "$J_EVERY_DEFAULT" "$MAX_TRIALS_DEFAULT" "$STALLED_REFRESH_DEFAULT" "$SAVE_FIT_DEFAULT" "$Z_STRIDE_DEFAULT" "$F_STRIDE_DEFAULT" "$R_STRIDE_DEFAULT" "$LAM0_DEFAULT"
      run_variant_for_layer "$L" "$CASE_DIR" noise noise_high  "$MODE_DEFAULT" 0.05 2.0 all9 "" all all "$USE_PRIOR_REG_DEFAULT" "$W_RHO_PRIOR_DEFAULT" "$W_A_PRIOR_DEFAULT" "$W_ZB_PRIOR_DEFAULT" "$W_THETA_PRIOR_DEFAULT" "$MAX_ITER_DEFAULT" "$J_EVERY_DEFAULT" "$MAX_TRIALS_DEFAULT" "$STALLED_REFRESH_DEFAULT" "$SAVE_FIT_DEFAULT" "$Z_STRIDE_DEFAULT" "$F_STRIDE_DEFAULT" "$R_STRIDE_DEFAULT" "$LAM0_DEFAULT"
      ;;
    channel)
      # Channel suite is run in raw mode so that each component subset is directly tested.
      run_variant_for_layer "$L" "$CASE_DIR" channel ch_all9       raw 0.00 0.0 all9       "" all all "$USE_PRIOR_REG_DEFAULT" "$W_RHO_PRIOR_DEFAULT" "$W_A_PRIOR_DEFAULT" "$W_ZB_PRIOR_DEFAULT" "$W_THETA_PRIOR_DEFAULT" "$MAX_ITER_DEFAULT" "$J_EVERY_DEFAULT" "$MAX_TRIALS_DEFAULT" "$STALLED_REFRESH_DEFAULT" "$SAVE_FIT_DEFAULT" "$Z_STRIDE_DEFAULT" "$F_STRIDE_DEFAULT" "$R_STRIDE_DEFAULT" "$LAM0_DEFAULT"
      run_variant_for_layer "$L" "$CASE_DIR" channel ch_lookahead5 raw 0.00 0.0 lookahead5 "" all all "$USE_PRIOR_REG_DEFAULT" "$W_RHO_PRIOR_DEFAULT" "$W_A_PRIOR_DEFAULT" "$W_ZB_PRIOR_DEFAULT" "$W_THETA_PRIOR_DEFAULT" "$MAX_ITER_DEFAULT" "$J_EVERY_DEFAULT" "$MAX_TRIALS_DEFAULT" "$STALLED_REFRESH_DEFAULT" "$SAVE_FIT_DEFAULT" "$Z_STRIDE_DEFAULT" "$F_STRIDE_DEFAULT" "$R_STRIDE_DEFAULT" "$LAM0_DEFAULT"
      run_variant_for_layer "$L" "$CASE_DIR" channel ch_diag3      raw 0.00 0.0 diag3      "" all all "$USE_PRIOR_REG_DEFAULT" "$W_RHO_PRIOR_DEFAULT" "$W_A_PRIOR_DEFAULT" "$W_ZB_PRIOR_DEFAULT" "$W_THETA_PRIOR_DEFAULT" "$MAX_ITER_DEFAULT" "$J_EVERY_DEFAULT" "$MAX_TRIALS_DEFAULT" "$STALLED_REFRESH_DEFAULT" "$SAVE_FIT_DEFAULT" "$Z_STRIDE_DEFAULT" "$F_STRIDE_DEFAULT" "$R_STRIDE_DEFAULT" "$LAM0_DEFAULT"
      run_variant_for_layer "$L" "$CASE_DIR" channel ch_zcouple3   raw 0.00 0.0 zcouple3   "" all all "$USE_PRIOR_REG_DEFAULT" "$W_RHO_PRIOR_DEFAULT" "$W_A_PRIOR_DEFAULT" "$W_ZB_PRIOR_DEFAULT" "$W_THETA_PRIOR_DEFAULT" "$MAX_ITER_DEFAULT" "$J_EVERY_DEFAULT" "$MAX_TRIALS_DEFAULT" "$STALLED_REFRESH_DEFAULT" "$SAVE_FIT_DEFAULT" "$Z_STRIDE_DEFAULT" "$F_STRIDE_DEFAULT" "$R_STRIDE_DEFAULT" "$LAM0_DEFAULT"
      ;;
    band)
      run_variant_for_layer "$L" "$CASE_DIR" band band_all  "$MODE_DEFAULT" 0.00 0.0 all9 "" all  all "$USE_PRIOR_REG_DEFAULT" "$W_RHO_PRIOR_DEFAULT" "$W_A_PRIOR_DEFAULT" "$W_ZB_PRIOR_DEFAULT" "$W_THETA_PRIOR_DEFAULT" "$MAX_ITER_DEFAULT" "$J_EVERY_DEFAULT" "$MAX_TRIALS_DEFAULT" "$STALLED_REFRESH_DEFAULT" "$SAVE_FIT_DEFAULT" "$Z_STRIDE_DEFAULT" "$F_STRIDE_DEFAULT" "$R_STRIDE_DEFAULT" "$LAM0_DEFAULT"
      run_variant_for_layer "$L" "$CASE_DIR" band band_low  "$MODE_DEFAULT" 0.00 0.0 all9 "" low  all "$USE_PRIOR_REG_DEFAULT" "$W_RHO_PRIOR_DEFAULT" "$W_A_PRIOR_DEFAULT" "$W_ZB_PRIOR_DEFAULT" "$W_THETA_PRIOR_DEFAULT" "$MAX_ITER_DEFAULT" "$J_EVERY_DEFAULT" "$MAX_TRIALS_DEFAULT" "$STALLED_REFRESH_DEFAULT" "$SAVE_FIT_DEFAULT" "$Z_STRIDE_DEFAULT" "$F_STRIDE_DEFAULT" "$R_STRIDE_DEFAULT" "$LAM0_DEFAULT"
      run_variant_for_layer "$L" "$CASE_DIR" band band_mid  "$MODE_DEFAULT" 0.00 0.0 all9 "" mid  all "$USE_PRIOR_REG_DEFAULT" "$W_RHO_PRIOR_DEFAULT" "$W_A_PRIOR_DEFAULT" "$W_ZB_PRIOR_DEFAULT" "$W_THETA_PRIOR_DEFAULT" "$MAX_ITER_DEFAULT" "$J_EVERY_DEFAULT" "$MAX_TRIALS_DEFAULT" "$STALLED_REFRESH_DEFAULT" "$SAVE_FIT_DEFAULT" "$Z_STRIDE_DEFAULT" "$F_STRIDE_DEFAULT" "$R_STRIDE_DEFAULT" "$LAM0_DEFAULT"
      run_variant_for_layer "$L" "$CASE_DIR" band band_high "$MODE_DEFAULT" 0.00 0.0 all9 "" high all "$USE_PRIOR_REG_DEFAULT" "$W_RHO_PRIOR_DEFAULT" "$W_A_PRIOR_DEFAULT" "$W_ZB_PRIOR_DEFAULT" "$W_THETA_PRIOR_DEFAULT" "$MAX_ITER_DEFAULT" "$J_EVERY_DEFAULT" "$MAX_TRIALS_DEFAULT" "$STALLED_REFRESH_DEFAULT" "$SAVE_FIT_DEFAULT" "$Z_STRIDE_DEFAULT" "$F_STRIDE_DEFAULT" "$R_STRIDE_DEFAULT" "$LAM0_DEFAULT"
      ;;
    all)
      local old="$D5_SUITE"
      D5_SUITE=noise; run_suite_for_layer "$L" "$CASE_DIR"
      D5_SUITE=channel; run_suite_for_layer "$L" "$CASE_DIR"
      D5_SUITE=band; run_suite_for_layer "$L" "$CASE_DIR"
      D5_SUITE="$old"
      ;;
    *)
      echo "ERROR: unknown D5_SUITE=$D5_SUITE (use noise, channel, band, all)" >&2
      exit 1
      ;;
  esac
}

for L in $LAYERS; do
  CASE_DIR=$(ensure_case_pool "$L")
  run_suite_for_layer "$L" "$CASE_DIR"
done

echo "D5 runs finished. Suggested summary command:"
echo "python scripts/collect_results/collect_D5_summary.py --manifest '$D5_MANIFEST' --out_prefix results/D5_${D5_SUITE}_summary"
