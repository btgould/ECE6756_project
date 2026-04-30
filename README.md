# ECE6756 Project: Online Inverse Optimal Control for LQR

## Installation

The project dependencies are managed by `uv`; install them to a virtual environment with

```
uv sync
```

## Usage

The file `compare_trajectories.py` computes and plots the main results of this project, comparing batched to online learning for inverse LQR.
The inverse control computation takes some time, so the results are serialized and reused for any subsequent plot modifications.

The `common.py` module contains utilities, and `iso_cost_plot.py` generates a visualization of quadratic costs.

