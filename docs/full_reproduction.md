# Full numerical reproduction

## 1. Scope

This document describes the requirements for reconstructing the complete numerical workflow associated with the manuscript.

Direct reproduction of Figs. 2–7 does not require the full workflow. Reviewers who only need to verify the reported figures should run:

```bash
bash scripts/reproduce/quick_reproduce_figures.sh
```

The full workflow regenerates synthetic cases, performs forward and inversion tests, collects numerical summaries, and redraws the manuscript figures.

## 2. Important limitation

The repository does not include the complete large HDF5 case ensembles generated for the multi-start experiments. These files are reproducible intermediate products but substantially increase repository size and file count.

Full reruns therefore require regeneration of the relevant cases using the scripts in:

```text
scripts/make_cases/
```

The repository also does not include temporary solver files, cache files, or runtime logs.

## 3. Hardware requirements

Full numerical reproduction requires:

- a 64-bit Linux environment or Windows Subsystem for Linux;
- a CUDA-capable NVIDIA GPU;
- a compatible NVIDIA driver;
- a CUDA installation compatible with the Python and Numba versions;
- sufficient GPU and system memory for the selected layer model;
- sufficient storage for regenerated HDF5 cases and inversion outputs.

A CPU-only environment is sufficient for direct figure reproduction but not recommended for the full inversion experiments.

## 4. Software environment

Create the supplied Conda environment:

```bash
conda env create -f environment.yml
```

Activate the environment using the name defined in `environment.yml`.

Alternatively, install the Python dependencies using:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

CUDA and driver compatibility must be configured separately.

## 5. Case generation

The case-generation scripts are stored in:

```text
scripts/make_cases/
```

They include scripts for:

- representative 5-layer and 10-layer cases;
- systematic 5–10 layer models;
- wide-random initialization ensembles;
- prior-constrained initialization ensembles;
- noise, channel, and frequency-band variants.

Generated HDF5 files should be written to a local working directory such as:

```text
cases/
```

The exact output location may be changed, but all run and collection scripts must use the same repository-relative path.

## 6. Numerical tests

### 6.1 Forward validation

Run the forward-validation tests using:

```bash
bash scripts/run_tests/run_F_forward_tests.sh
```

These tests cover:

- uniform-medium equivalence;
- local-interface continuity;
- recursive-versus-matrix propagation;
- accelerated Sommerfeld-type integration;
- single-model versus batch-forward consistency.

### 6.2 Initialization tests

Run the multi-start initialization workflow using:

```bash
bash scripts/run_tests/run_D3_multi_initial.sh
```

This workflow requires regenerated wide-random and prior-constrained initialization ensembles.

### 6.3 Robustness tests

Run:

```bash
bash scripts/run_tests/run_D5_robustness.sh
```

The tests cover:

- increasing noise levels;
- reduced channel groups;
- restricted frequency-band configurations.

### 6.4 Local-refinement tests

Run:

```bash
bash scripts/run_tests/run_L_local_tests.sh
```

The tests compare:

- full-parameter inversion;
- direct local-only inversion;
- two-stage local refinement;
- alternative local-window widths under high noise.

## 7. Result collection

After numerical execution, generate compact summaries using the scripts in:

```text
scripts/collect_results/
```

The principal collectors are:

```bash
python scripts/collect_results/collect_F_forward_summary.py
python scripts/collect_results/collect_D2_summary.py
python scripts/collect_results/collect_D3_summary.py
python scripts/collect_results/collect_D5_summary.py
python scripts/collect_results/collect_L_local_summary.py
```

The resulting CSV, DAT, and NPZ files should match the structure documented in:

```text
docs/data_description.md
```

## 8. Figure generation

After collecting the results, run:

```bash
bash scripts/reproduce/quick_reproduce_figures.sh
```

The generated figures are written to:

```text
figures/output/
```

## 9. Expected numerical variability

Minor differences may occur because of:

- GPU architecture;
- CUDA and driver versions;
- Numba version;
- floating-point operation order;
- random-number generation when seeds are changed.

The reported statistical conclusions should remain consistent when the same configurations, random seeds, and stopping criteria are used.

## 10. Recommended reviewer workflow

For manuscript verification, the recommended route is:

1. install the standard Python dependencies;
2. run `scripts/reproduce/quick_reproduce_figures.sh`;
3. compare the generated figures with Figs. 2–7;
4. inspect the source and numerical scripts as needed.

Full regeneration is intended for users with a compatible CUDA environment who wish to repeat the complete numerical experiments.
