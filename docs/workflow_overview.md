# Workflow overview

## 1. Purpose

This repository documents a deterministic inversion workflow for multichannel logging-while-drilling electromagnetic data in layered transversely isotropic formations.

The numerical workflow contains five principal components:

1. layered anisotropic forward modelling;
2. construction of raw, Level-1, and hybrid data vectors;
3. similarity-constrained deterministic inversion;
4. prior-constrained initialization and robustness testing;
5. collection and visualization of numerical results.

## 2. Reproduction levels

The repository supports two distinct levels of reproducibility.

### 2.1 Direct figure reproduction

Processed synthetic outputs used in the manuscript are included in:

```text
data/summary/
```

These files can be used to regenerate Figs. 2–7 without rerunning the computationally expensive multi-start inversions.

Run:

```bash
bash scripts/reproduce/quick_reproduce_figures.sh
```

The output is written to:

```text
figures/output/
```

This is the recommended reproduction route for reviewers.

### 2.2 Numerical workflow reconstruction

The repository also provides:

- forward-modelling source code;
- deterministic inversion source code;
- case-generation scripts;
- numerical test scripts;
- result-collection scripts;
- final plotting scripts.

Full reconstruction requires a CUDA-capable workstation and regeneration of the large synthetic HDF5 case ensembles. These ensembles are reproducible intermediate products and are not stored in the repository.

See:

```text
docs/full_reproduction.md
```

for prerequisites and workflow details.

## 3. Workflow stages

### Stage 1: Configuration

Instrument and model parameters are defined in:

```text
configs/instrument_config.json
configs/layer_models_5_10.json
```

### Stage 2: Case generation

Scripts under:

```text
scripts/make_cases/
```

generate representative layered models, 5–10 layer test cases, initialization ensembles, and robustness variants.

### Stage 3: Forward modelling and inversion

The principal source modules are stored under:

```text
src/lwdem/
```

They provide:

- data handling;
- layered anisotropic forward calculations;
- deterministic inversion;
- synthetic-data generation.

### Stage 4: Numerical testing

Scripts under:

```text
scripts/run_tests/
```

perform:

- forward-validation tests;
- multi-start initialization tests;
- robustness tests;
- local-refinement tests.

### Stage 5: Result collection

Scripts under:

```text
scripts/collect_results/
```

convert individual numerical outputs into compact CSV, DAT, and NPZ summaries.

### Stage 6: Figure generation

Scripts under:

```text
figures/
```

read the processed summaries and generate the manuscript figures.

## 4. Relationship to manuscript figures

| Figure | Numerical component | Main data directory |
|---|---|---|
| Fig. 2 | Forward-validation tests | `data/summary/forward_validation/` |
| Fig. 3 | Representative 5-layer and 10-layer inversions | `data/summary/representative/` |
| Fig. 4 | Raw, Level-1, and hybrid input comparison | `data/summary/input_mode/` |
| Fig. 5 | Wide-random and prior-constrained initialization | `data/summary/prior_initialization/` |
| Fig. 6 | Noise, channel, and frequency-band robustness | `data/summary/robustness/` |
| Fig. 7 | Local-refinement tests | `data/summary/local_refinement/` |

## 5. Scope

The direct reproduction workflow is self-contained for Figs. 2–7.

The full numerical workflow is provided for methodological transparency and reconstruction on suitable hardware. It is not intended as a CPU-only, single-command benchmark because the multi-start experiments require substantial CUDA computation and regenerated case ensembles.
