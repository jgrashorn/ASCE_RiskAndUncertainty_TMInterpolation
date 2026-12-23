# Transport Map Interpolation for Bayesian Model Updating and Uncertainty Quantification

This project implements **interpolation of polynomial transport maps** for efficient Bayesian inference and uncertainty quantification in engineering systems. By pre-computing transport maps at selected parameter values and interpolating between them, posterior distributions can be evaluated at arbitrary parameter values without re-running expensive forward simulations.

## Overview

The method combines:
- **Transport Maps** (via `TransportMaps.jl`) to approximate posterior distributions
- **BSpline-based interpolation** of transport map coefficients across parameter space
- **Bayesian Model Updating** for structural dynamics problems

- NOTE: There have been some improvements on the TM.jl package after releasing the paper. The runtimes we reported in the paper are from v0.1.5, the version used in this repo is now v0.3.0.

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

   This will install all required packages as specified in `Project.toml` with the versions specified in `Manifest.toml`. 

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
map_interpolation_1d(param_values::Vector{Float64}, out_samples::Vector{<:AbstractVecOrMat{Float64}}; order::Int = 4)
```

**Arguments:**
- `param_values` — Vector of parameter values at which transport maps were computed
- `map_data` — Vector of sample matrices (one per parameter value)
- `order` — map order (see transportmaps.de for documentation)

**Returns:** A `map_interpolation_1d` object that can be used to:
- `interpolate_map(tmi, param_value)` — retrieve an interpolated transport map
- `calculate_marginals(tmi, param_value)` — extract 1D and 2D marginal densities

## Citation

arxiv-paper:

@misc{grashorn2026transportmaplikelihoodmetamodels,
      title={Transport Map Likelihood Metamodels for Bayesian Updating under Hybrid Uncertainty}, 
      author={Jan Grashorn and Lukas Fritsch and Francesca Marsili and Michael Beer and Sylvia Keßler},
      year={2026},
      eprint={2612.34856},
      archivePrefix={arXiv},
      primaryClass={stat.CO},
      url={https://arxiv.org/abs/2612.34856}, 
}

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
