# Data description

## 1. Overview

All data used in the associated manuscript are synthetic. This repository contains the processed numerical outputs required to reproduce Figs. 2–7.

The original large multi-start HDF5 case ensembles, temporary inversion files, runtime logs, and cache files are not included. These files are reproducible intermediate products and can be regenerated using the scripts under `scripts/make_cases/` on a compatible CUDA-capable system.

The processed figure data are stored under:

```text
data/summary/
```

## 2. Directory structure

### 2.1 Forward validation

```text
data/summary/forward_validation/
```

This directory contains the numerical summaries used for Fig. 2, including:

- uniform-medium equivalence errors;
- local-interface continuity residuals;
- recursive-versus-matrix coefficient errors;
- direct and accelerated Sommerfeld-integration results;
- single-model versus batch-forward comparison results;
- combined forward-validation summaries.

Associated plotting script:

```text
figures/plot_fig2_forward_validation.py
```

### 2.2 Representative inversions

```text
data/summary/representative/
```

This directory contains processed outputs for the representative 5-layer and 10-layer hybrid inversions used in Fig. 3, including:

- true, prior, and estimated model parameters;
- resistivity and anisotropy profiles;
- raw-response fits;
- Level-1-ratio fits;
- parameter-error summaries.

Associated plotting script:

```text
figures/plot_fig3_representative_inversion.py
```

### 2.3 Input-mode comparison

```text
data/summary/input_mode/
```

This directory contains the 5–10 layer comparison among:

- raw-response input;
- Level-1-only input;
- hybrid input.

The summaries include convergence status and resistivity, anisotropy, and interface-depth errors.

Associated plotting script:

```text
figures/plot_fig4_input_mode_performance.py
```

### 2.4 Prior-constrained initialization

```text
data/summary/prior_initialization/
```

This directory contains the multi-start statistics used in Fig. 5, including:

- 10-layer wide-random initialization results;
- 5-layer prior-constrained initialization results;
- 10-layer prior-constrained initialization results;
- individual-run statistics;
- aggregate success rates;
- resistivity-error distributions;
- interface-depth-error distributions;
- runtime distributions.

Associated plotting script:

```text
figures/plot_fig5_prior_initialization.py
```

### 2.5 Robustness tests

```text
data/summary/robustness/
```

The robustness summaries are divided into:

```text
data/summary/robustness/noise/
data/summary/robustness/channel/
data/summary/robustness/band/
```

They contain the success rates and error metrics used in Fig. 6 for:

- clean, low-noise, intermediate-noise, and high-noise data;
- full and reduced channel groups;
- full-, high-, middle-, and low-frequency-band configurations.

Associated plotting script:

```text
figures/plot_fig6_robustness.py
```

### 2.6 Local refinement

```text
data/summary/local_refinement/
```

This directory contains the summaries used in Fig. 7 for:

- thin-interbed tests;
- lens-equivalent interval tests;
- full-parameter inversion;
- direct local-only inversion;
- two-stage local refinement;
- high-noise local-window sensitivity.

Associated plotting script:

```text
figures/plot_fig7_local_refinement.py
```

## 3. File formats

The repository uses the following processed-data formats:

- `.csv`: aggregate metrics, run-level statistics, and plotting tables;
- `.dat`: model profiles, response fits, and parameter summaries;
- `.npz`: compact NumPy archives containing representative inversion arrays;
- `.json`: instrument and model configuration files;
- `.md`: human-readable descriptions and summary notes.

The plotting scripts read these files directly and do not require proprietary software.

## 4. Configuration files

The principal synthetic configurations are stored in:

```text
configs/instrument_config.json
configs/layer_models_5_10.json
```

These files document the instrument configuration and representative layered models used by the numerical workflow.

## 5. Data exclusions

The following generated files are intentionally excluded:

- large HDF5 multi-start case ensembles;
- temporary inversion outputs;
- intermediate caches;
- solver logs;
- development archives and patch files;
- Python bytecode and `__pycache__` directories.

Their exclusion does not affect direct reproduction of Figs. 2–7.

## 6. Reproduction

Run the following command from the repository root:

```bash
bash scripts/reproduce/quick_reproduce_figures.sh
```

Generated figures are written to:

```text
figures/output/
```
