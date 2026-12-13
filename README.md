# PopulationViability.jl

[![CI](https://github.com/ecorecipes/PopulationViability.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/ecorecipes/PopulationViability.jl/actions/workflows/CI.yml)

Count-based, state-space, mechanistic, and eco-evolutionary **Population Viability Analysis
(PVA)**, **Minimum Viable Population (MVP)**, **IUCN Red List Criterion E**, conservation
genetics, translocation and reintroduction modelling, and optimal invasive-species
eradication stopping rules in Julia 1.13.

## Highlights

- **Count-based diffusion & state-space PVA**: Dennis, Munholland & Scott (1991) / Morris
  & Doak (2002) unequal-interval diffusion MLE (`fit_dennis_pva`), overflow-free
  Inverse-Gaussian hitting-time CDF & fiducial parametric bootstrap bands
  (`quasi_extinction_prob`, `quasi_extinction_cdf`), and Dennis et al. (2006)
  Kalman-filter REML/MLE state-space exponential growth separating process variance from
  observation error (`fit_state_space_pva`), cross-validated against R `popbio` and
  `MARSS`.
- **Mechanistic stochastic PVA**: scalar and stage-structured `StochasticPVAModel`
  combining Multinomial/Binomial survival, Poisson reproduction, correlated & AR(1)
  autocorrelated environmental noise, catastrophes, density dependence (`:none`,
  `:ceiling`, `:ricker`, `:beverton_holt`, `:theta_logistic`), weak and strong Allee
  effects, Monte Carlo viability trajectories (`simulate_pva`), variance-reduced
  forced-survival and exact PGF extinction-risk estimation (`estimate_extinction_risk`),
  and Common Random Numbers vital-rate elasticity (`pva_elasticity`).
- **Minimum Viable Population & IUCN Criterion E**: monotone CRN bisection
  (`minimum_viable_population`) and quantitative IUCN Red List v3.1 Criterion E
  assessment (`iucn_criterion_e`).
- **Conservation genetics & extinction vortex**: Wright–Fisher / Crow–Kimura
  `effective_population_size`, `ne_nc_ratio`, `inbreeding_trajectory`, O'Grady et al.
  (2006) lethal-equivalent `inbreeding_depression_factor`, coupled `EcoEvoPVAModel`,
  `genetic_rescue_effect`, and `assisted_gene_flow`.
- **Translocation & eradication stopping**: coupled source–recipient
  `simulate_translocation` (with head-starting and post-release acclimation survival),
  Regan et al. (2006) cost-minimising `regan_stopping_rule`, and Rout et al. (2009/2014)
  Bayesian HMM `rout_stopping_rule`.
- **Lean, Catlab-free core with optional `ecorecipes` extensions**: zero-overwrite
  weak-dependency bridges to `MatrixProjectionModels.jl`, `DecisionAnalysis.jl`,
  `ResilienceCore.jl`, and `EcologicalMonitoring.jl`.

## Installation

`PopulationViability.jl` requires Julia 1.13 or later. Install via [EcorecipesRegistry](https://github.com/ecorecipes/EcorecipesRegistry):

```julia
using Pkg
Pkg.Registry.add(url="https://github.com/ecorecipes/EcorecipesRegistry.git")
Pkg.add("PopulationViability")
```

## Quick Start

```julia
using PopulationViability, Random

# 1. Yellowstone grizzly bear (1959-1997) state-space vs count-based diffusion PVA
years = collect(1959:1997)
counts = [44, 47, 46, 44, 46, 45, 46, 40, 39, 39, 42, 39, 41, 40, 33, 36, 34, 39,
          35, 34, 38, 36, 37, 41, 39, 51, 47, 57, 48, 60, 65, 74, 69, 65, 57, 70,
          81, 99, 99]
fit_d = fit_dennis_pva(years, counts)
fit_ss = fit_state_space_pva(years, counts; method=:reml)
cdf = quasi_extinction_cdf(fit_ss, 20.0, 50)

# 2. Mechanistic PVA, MVP, and IUCN Criterion E
model = StochasticPVAModel(; survival=0.80, fecundity=0.26, env_sd_survival=0.16,
                           catastrophe_prob=0.04, density_dependence=:ricker,
                           carrying_capacity=200.0)
pva = simulate_pva(model; n0=45, horizon=100, n_reps=1000, rng=Xoshiro(1))
mvp = minimum_viable_population(model; max_ext_prob=0.05, horizon=100)
status = iucn_criterion_e(pva; generation_length=5.0)

# 3. Invasive-species eradication stopping rules
reg = regan_stopping_rule(0.5, 0.3, 1_000.0, 100_000.0)
rt = rout_stopping_rule(0.5, 0.3, 0.90; target_confidence=0.95)
```

## Vignettes and Documentation

Browse the [online documentation](https://ecorecipes.github.io/PopulationViability.jl/dev/) or read the three ecological case-study vignettes directly:

1. [Count-based diffusion PVA and state-space observation-error separation](https://github.com/ecorecipes/PopulationViability.jl/blob/main/vignettes/01_ecology_dennis1991_grizzly_and_statespace_pva/01_ecology_dennis1991_grizzly_and_statespace_pva.md)
2. [The extinction vortex: conservation genetics, stage-structured PVA, MVP, and IUCN Criterion E](https://github.com/ecorecipes/PopulationViability.jl/blob/main/vignettes/02_ecology_extinction_vortex_genetics_and_mvp/02_ecology_extinction_vortex_genetics_and_mvp.md)
3. [Invasive eradication stopping rules and translocation decision analysis](https://github.com/ecorecipes/PopulationViability.jl/blob/main/vignettes/03_ecology_reintroduction_and_eradication_stopping/03_ecology_reintroduction_and_eradication_stopping.md)

To run the vignettes locally, activate the `vignettes/` environment (`julia --project=vignettes -e 'using Pkg; Pkg.instantiate()'`). To re-render all three vignettes and rebuild the strict Documenter manual:

```sh
julia +1.13 scripts/render_vignettes.jl
julia +1.13 scripts/sync_vignettes.jl
julia +1.13 --project=docs docs/make.jl --no-deploy
```
