# lwd-em-deterministic-inversion

Reproducible code and synthetic data for the manuscript:

**A deterministic inversion workflow for multichannel logging-while-drilling electromagnetic data in layered anisotropic formations**

This repository contains a cleaned paper-reproduction version of the deterministic LWD electromagnetic inversion workflow. It is organized so that the main manuscript figures can be reproduced directly from the processed summary files, while the full numerical tests can be rerun on a CUDA-capable workstation.

## Repository structure

```text
src/lwdem/                  Core forward, dataset and inversion modules
scripts/run_tests/           Numerical test runners
scripts/make_cases/          Synthetic case and initial-model generation scripts
scripts/collect_results/     Scripts for aggregating raw test outputs
scripts/reproduce/           Quick and full reproduction entry points
data/cases/                  Synthetic HDF5 case files
data/summary/                Processed data used to draw manuscript figures
figures/                     Plotting scripts for manuscript figures
figures/output/              Reproduced figure files
configs/                     Instrument and layer-model configuration files
```

## Installation

A minimal Python environment is sufficient for quick figure reproduction:

```bash
pip install -r requirements.txt
```

For full numerical tests, install a CUDA-enabled Python/Numba environment and ensure that `numba.cuda.is_available()` returns `True`.

## Quick reproduction of manuscript figures

This command regenerates Figs. 2--7 from the processed summary files in `data/summary/`:

```bash
bash scripts/reproduce/quick_reproduce_figures.sh
```

The generated files are written to `figures/output/`.

## Full numerical reproduction

The full tests require a CUDA-capable workstation and may take substantially longer:

```bash
bash scripts/reproduce/full_reproduce_tests.sh
```

The full script prepares root-level working cases from `data/cases/layer_models/`, reruns the forward-validation, initialization, robustness and local-refinement tests, collects the summaries, and redraws the figures.

## Data

All data included here are synthetic. The processed CSV/NPZ/DAT files in `data/summary/` are sufficient to reproduce the manuscript figures. No proprietary field data are included.

## License

This repository is released under the MIT License.
