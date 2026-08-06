# Transport Map Interpolation for Bayesian Model Updating and Uncertainty Quantification

This project implements **interpolation of optimal transport maps** for efficient Bayesian inference and uncertainty quantification in engineering systems. By pre-computing transport maps at selected parameter values and interpolating between them, posterior distributions can be evaluated at arbitrary parameter values without re-running expensive forward simulations.

## Overview

The method combines:
- **Optimal Transport Maps** (via `TransportMaps.jl`) to approximate posterior distributions
- **BSpline-based interpolation** of transport map coefficients across parameter space
- **Bayesian Model Updating** for structural dynamics problems

### Key Idea

Instead of computing a new transport map for every parameter value during MCMC or optimization, transport maps are computed at a set of training parameter values. The map coefficients are then interpolated using BSplines, enabling fast evaluation of the posterior density at any parameter value in the interpolation range.

## Prerequisites

- **Julia 1.6+** (tested with Julia 1.12)
- Recommended: Juliaup or the official Julia installer

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd ASCE_RiskAndUncertainty_TMInterpolation
   ```

2. Activate the project environment and install dependencies:
   ```julia
   julia --project=. -e 'using Pkg; Pkg.instantiate()'
   ```

   This will install all required packages as specified in `Project.toml` and `Manifest.toml`.

### Main Dependencies

| Package | Purpose |
|---------|---------|
| `TransportMaps.jl` | Optimal transport map construction |
| `UncertaintyQuantification.jl` | Sampling, model evaluation, and uncertainty propagation |
| `CairoMakie.jl` | Publication-quality plotting |
| `LaTeXStrings.jl` | LaTeX formatting in plots |
| `DataFrames.jl` | Data management |
| `Interpolations.jl` | BSpline interpolation utilities |
| `Distributions.jl` | Probability distributions |
| `LinearAlgebra.jl` | Matrix operations |
| `Random.jl` | Random number generation |

## Project Structure

```
├── src/
│   ├── interpolate_map.jl   # Core map interpolation implementation
│   ├── dyn_model.jl         # 3DOF dynamic system model
│   └── utils.jl             # Utility functions (marginal extraction, etc.)
├── main_3DOF.jl             # Example 1: 3-DOF spring-mass system
├── main_ASCE_num_ex.jl      # Example 2: ASCE numerical example
├── main_BMU_beam.jl         # Example 3: Beam model updating
├── 3DOF_example/            # Output figures/results for 3DOF example
├── ASCE_numerical_example/  # Output figures for ASCE example
├── beam_example/            # Output figures for beam example
├── Project.toml             # Julia project dependencies
├── Manifest.toml            # Pinned package versions
└── README.md                # This file
```

## Examples

### Example 1: 3-DOF Spring-Mass System (`main_3DOF.jl`)

Demonstrates transport map interpolation for a 3-degree-of-freedom spring-mass system with uncertain stiffness parameters.

**What it does:**
- Defines a 3DOF system with known mass and uncertain stiffness values
- Generates synthetic measurement data (natural frequencies) with aleatory uncertainty
- Constructs transport maps at discrete stiffness parameter values
- Interpolates transport maps using cubic BSplines
- Performs Bayesian inference via MCMC using the interpolated maps
- Visualizes posterior distributions and comparisons with direct computation

**To run:**
```julia
include("main_3DOF.jl")
```

**Key parameters:**
- `n_data = 20` — number of data points
- `n_hybrid_samples = 5000` — samples for likelihood evaluation
- `k_idx` — index of the stiffness parameter to update
- `k_values` — training parameter values for map interpolation

---

### Example 2: ASCE Numerical Example (`main_ASCE_num_ex.jl`)

Illustrates the method on a numerical example suitable for journal publication, with systematic comparison of interpolation accuracy.

**What it does:**
- Runs multiple simulation configurations with varying numbers of training points
- Computes KL-divergence between interpolated and direct transport maps
- Generates publication-quality figures comparing interpolation accuracy
- Validates the method against ground-truth transport maps

**To run:**
```julia
include("main_ASCE_num_ex.jl")
```

---

### Example 3: Beam Model Updating (`main_BMU_beam.jl`)

Applies the method to Bayesian Model Updating of an Euler-Bernoulli beam with uncertain Young's modulus.

**What it does:**
- Models a cantilever beam with uncertain elastic modulus `E`
- Generates deflection measurements with measurement noise
- Constructs transport maps across the elastic modulus parameter space
- Interpolates maps and performs Bayesian updating
- Compares interpolated posterior with direct computation

**To run:**
```julia
include("main_BMU_beam.jl")
```

## Core Function: `map_interpolation_1d`

The main interpolation routine is defined in `src/interpolate_map.jl`:

```julia
map_interpolation_1d(param_values, map_data; order=3)
```

**Arguments:**
- `param_values` — Vector of parameter values at which transport maps were computed
- `map_data` — Vector of sample matrices (one per parameter value)
- `order` — BSpline interpolation order (default: 3, i.e., cubic)

**Returns:** A `map_interpolation_1d` object that can be used to:
- `interpolate_map(tmi, param_value)` — retrieve an interpolated transport map
- `calculate_marginals(tmi, param_value)` — extract 1D and 2D marginal densities

## Citation

If you use this code in your research, please cite:

> *[Add your paper citation here]*

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Notes

- Results and figures are saved in the `*_example/` subdirectories
- Random seeds are set for reproducibility (`Random.seed!(42)`)
- Plots use LaTeX fonts via `CairoMakie` with `theme_latexfonts()`
- Multi-threading is used where possible (`Threads.@threads`)