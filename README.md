# Binary–Continuous Social Models

This repository contains cleaned, reproducible implementations for comparing **binary** and **continuous/spectrum** social-state approximations in coupled environmental–social dynamical models.

| Figure | Environmental system | Social dynamics |
| --- | --- | --- |
| 1 | Climate / carbon cycle | Replicator dynamics |
| 2 | Climate / carbon cycle | FJ-style opinion dynamics |
| 3 | Forest system | Replicator dynamics |
| 4 | Forest system | FJ-style opinion dynamics |

## Repository structure

- `climate_core.py` — carbon-cycle and temperature equations shared by the climate models.
- `climate_replicator.py` — climate model with binary or continuous mitigation-category replicator dynamics.
- `climate_fj.py` — climate model with continuous or sign-mapped binary FJ-style opinions.
- `forest_replicator.py` — forest model with replicator social dynamics.
- `forest_fj.py` — forest model with bounded continuous or binary FJ-style opinions.
- `metrics.py` — relative integrated absolute error (RIAE) definitions.
- `parameters.py` — shared climate parameters.
- `data_utils.py` — emissions-data loading.
- `figure_1.py` through `figure_4.py` — cleaned sweep/figure workflows.
- `main.py` — command-line entry point.
- `global.1751_2017.csv` — historical carbon-emissions data required by the climate models.
- `requirements.txt` — Python dependencies.

## Original versions

The original Colab-exported scripts (`plot 1.py`, `plot 2.py`, `plot 3.py`, and `plot 4.py`) remain available in Git history. The original repository state is:

`13329d71cee45f2009de479e3817465a16c1661e` — **Add files via upload**

## Installation

```bash
pip install -r requirements.txt
```

## Running the analyses

```bash
python main.py --figure 1
python main.py --figure 2
python main.py --figure 3
python main.py --figure 4
```

Figures 2 and 4 contain stochastic repeated simulations. For a quicker test:

```bash
python main.py --figure 2 --repetitions 2
python main.py --figure 4 --repetitions 2
```

Outputs are saved in the `figures/` directory.

## Stage-1 cleanup

This refactor focuses on code quality and reproducibility, not on changing the scientific models. It removes Colab boilerplate and duplicated notebook cells, separates climate physics/social models/metrics/plotting, replaces opaque numeric modes with `binary` and `continuous`, adds named simulation results, centralizes repeated climate equations and constants, and adds explicit random seeds for reproducibility.

Where `plot 3.py` and `plot 4.py` contained multiple successive versions of the same equations, the cleaned branch uses the final/master implementation and leaves earlier exploratory versions in Git history.

Stage 1 intentionally preserves the final active versions' binary/continuous mappings, social activation times, stochastic susceptibility distributions, opinion bounds, RIAE conventions, baseline parameters, sweep ranges, climate equations, forest equations, and convergence logic.

## Data

`global.1751_2017.csv` is the same historical emissions dataset used by the related `Socio-Climate-model` repository and expected by the original climate notebooks.
