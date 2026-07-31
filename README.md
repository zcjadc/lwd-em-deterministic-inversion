# Deterministic LWD EM Inversion

This repository contains the source code, processed synthetic data summaries, configuration files, documentation, and plotting scripts associated with the manuscript:

**A deterministic inversion workflow for multichannel logging-while-drilling electromagnetic data in layered anisotropic formations**

The repository supports direct reproduction of Figs. 2–7 from the processed synthetic outputs included in `data/summary/`. Source code and scripts for case generation, forward modelling, deterministic inversion, numerical testing, and result collection are also provided for inspection and further numerical experiments.

## Main features

The repository includes:

- layered transversely isotropic LWD electromagnetic forward modelling;
- raw-response, Level-1-ratio, and hybrid data construction;
- similarity-constrained deterministic inversion;
- wide-random and prior-constrained initialization;
- forward-solver consistency tests;
- input-mode, noise, channel-group, and frequency-band tests;
- full-parameter, local-only, and two-stage local-refinement tests;
- processed outputs and plotting scripts for Figs. 2–7.

## Repository structure

```text
lwd-em-deterministic-inversion/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── environment.yml
├── configs/
│   ├── instrument_config.json
│   └── layer_models_5_10.json
├── src/
│   └── lwdem/
│       ├── dataset.py
│       ├── forward_numba.py
│       ├── inversion.py
│       └── synthetic.py
├── scripts/
│   ├── make_cases/
│   ├── run_tests/
│   ├── collect_results/
│   └── reproduce/
├── data/
│   └── summary/
│       ├── forward_validation/
│       ├── representative/
│       ├── input_mode/
│       ├── prior_initialization/
│       ├── robustness/
│       └── local_refinement/
├── figures/
│   ├── plot_fig2_forward_validation.py
│   ├── plot_fig3_representative_inversion.py
│   ├── plot_fig4_input_mode_performance.py
│   ├── plot_fig5_prior_initialization.py
│   ├── plot_fig6_robustness.py
│   ├── plot_fig7_local_refinement.py
│   └── output/
└── docs/
    ├── workflow_overview.md
    ├── data_description.md
    └── full_reproduction.md
```

Large multi-start case ensembles, temporary solver outputs, cache files, and runtime logs are not included in the repository. The processed synthetic outputs required to reproduce the manuscript figures are included in `data/summary/`.

## Quick installation

The following setup is sufficient for direct figure reproduction.

### Using `venv`

```bash
python -m venv .venv
```

Linux, macOS, or WSL:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the required packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

A Conda environment specification is also provided:

```bash
conda env create -f environment.yml
```

## Quick figure reproduction

From the repository root, run:

```bash
bash scripts/reproduce/quick_reproduce_figures.sh
```

The script reads the processed files in `data/summary/` and generates Figs. 2–7 in:

```text
figures/output/
```

The figures can also be generated individually:

```bash
python figures/plot_fig2_forward_validation.py
python figures/plot_fig3_representative_inversion.py
python figures/plot_fig4_input_mode_performance.py
python figures/plot_fig5_prior_initialization.py
python figures/plot_fig6_robustness.py
python figures/plot_fig7_local_refinement.py
```

## Numerical workflow

The source code and numerical workflow scripts are provided under `src/` and `scripts/`. Full reruns of the forward modelling and inversion experiments require:

- a CUDA-capable workstation;
- a compatible NVIDIA driver and CUDA environment;
- regeneration of the synthetic HDF5 case ensembles;
- substantially more computation time than direct figure reproduction.

The large generated case ensembles are not stored in the repository because they are reproducible intermediate files. Instructions and limitations for rebuilding the complete numerical workflow are provided in:

```text
docs/full_reproduction.md
```

The recommended route for reviewers is the direct figure-reproduction workflow based on the archived processed summaries.

## Data

All data used in the manuscript are synthetic. The repository contains:

- processed forward-validation results;
- representative 5-layer and 10-layer inversion outputs;
- input-mode comparison summaries;
- multi-start initialization statistics;
- noise, channel-group, and frequency-band robustness summaries;
- local-refinement test summaries;
- configuration files used to define the principal synthetic models.

See `docs/data_description.md` for details.

## Reproducibility scope

The repository provides two levels of reproducibility:

1. **Direct figure reproduction:** Figs. 2–7 can be regenerated from the included processed data.
2. **Numerical workflow reconstruction:** the forward-modelling, inversion, case-generation, testing, and result-collection scripts are provided, but large case ensembles must be regenerated on a CUDA-capable system.

The repository does not claim that all large multi-start experiments can be rerun on a standard CPU-only computer with a single command.

## Documentation

- `docs/workflow_overview.md`: relationship between the numerical workflow and manuscript figures;
- `docs/data_description.md`: description of processed data directories and file roles;
- `docs/full_reproduction.md`: prerequisites and procedure for rebuilding the full CUDA-based numerical workflow.

## License

The source code is released under the MIT License. See `LICENSE`.

## Citation

Citation metadata are provided in `CITATION.cff`.

After publication, please cite both the associated manuscript and the archived software release.

## Contact

For questions about the repository or reproduction workflow, please contact the corresponding author of the associated manuscript.
