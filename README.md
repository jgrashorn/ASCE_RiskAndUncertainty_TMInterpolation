# Transport Map Interpolation for Bayesian Model Updating and Uncertainty Quantification

This project implements **interpolation of polynomial transport maps** for efficient Bayesian inference and uncertainty quantification in engineering systems. By pre-computing transport maps at selected parameter values and interpolating between them, posterior distributions can be evaluated at arbitrary parameter values without re-running expensive forward simulations.

## Overview

The method combines:
- **Transport Maps** (via `TransportMaps.jl`) to approximate posterior distributions
- **BSpline-based interpolation** of transport map coefficients across parameter space
- **Bayesian Model Updating** for structural dynamics problems

### Key Idea

Instead of computing a new transport map for every parameter value during MCMC or optimization, transport maps are computed at a set of training parameter values. The map coefficients are then interpolated using BSplines, enabling fast evaluation of the posterior density at any parameter value in the interpolation range.

## Julia version

- **tested with Julia 1.13**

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

   This will install all required packages as specified in `Project.toml`.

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

Once the paper is published we will update the citation information here.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.