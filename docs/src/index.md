# PopulationViability.jl

Count-based, state-space, mechanistic, and eco-evolutionary **Population Viability Analysis
(PVA)**, **Minimum Viable Population (MVP)**, **IUCN Red List Criterion E**, conservation
genetics, translocation and reintroduction modelling, and optimal invasive-species
eradication stopping rules for the `ecorecipes` Julia 1.13 ecosystem.

## Installation

`PopulationViability.jl` requires Julia 1.13 or later. Install via [EcorecipesRegistry](https://github.com/ecorecipes/EcorecipesRegistry):

```julia
using Pkg
Pkg.Registry.add(url="https://github.com/ecorecipes/EcorecipesRegistry.git")
Pkg.add("PopulationViability")
```

## Case Studies

1. [Count-based diffusion PVA and state-space observation-error separation](tutorials/01_ecology_dennis1991_grizzly_and_statespace_pva.md)
2. [The extinction vortex: conservation genetics, stage-structured PVA, MVP, and IUCN Criterion E](tutorials/02_ecology_extinction_vortex_genetics_and_mvp.md)
3. [Invasive eradication stopping rules and translocation decision analysis](tutorials/03_ecology_reintroduction_and_eradication_stopping.md)

## Key Capabilities

1. **Count-Based Stochastic Diffusion & State-Space PVA** (`src/count_pva.jl`):
   - Unequal-interval Dennis, Munholland & Scott (1991) / Morris & Doak (2002) diffusion MLE
     and exact confidence intervals ([`fit_dennis_pva`](@ref)).
   - Exact overflow-free Inverse-Gaussian / Brownian hitting-time CDF and fiducial
     parametric bootstrap bands ([`quasi_extinction_prob`](@ref),
     [`quasi_extinction_cdf`](@ref)).
   - Dennis et al. (2006) / Humbert et al. (2009) Kalman-filter REML and MLE state-space
     exponential growth separating environmental process variance ``\sigma^2_{\text{proc}}``
     from observation error variance ``\tau^2_{\text{obs}}``, with Rauch–Tung–Striebel
     smoothing across missing census years ([`fit_state_space_pva`](@ref)).
2. **Mechanistic Stochastic PVA** (`src/mechanistic_pva.jl`):
   - Scalar and stage-structured [`StochasticPVAModel`](@ref) combining Multinomial/Binomial
     survival and Poisson reproduction, correlated & AR(1) autocorrelated environmental
     noise, catastrophes, density dependence (`:none`, `:ceiling`, `:ricker`,
     `:beverton_holt`, `:theta_logistic`), and weak or strong Allee effects.
   - Common Random Numbers Monte Carlo simulation ([`simulate_pva`](@ref)) with exact
     Clopper–Pearson confidence intervals, variance-reduced forced-survival and exact
     multitype PGF extinction-risk estimation ([`estimate_extinction_risk`](@ref),
     [`ExtinctionRiskEstimate`](@ref)), and vital-rate elasticity analysis
     ([`pva_elasticity`](@ref)).
3. **Minimum Viable Population & IUCN Criterion E** (`src/mvp_iucn.jl`):
   - Monotone CRN bisection for mechanistic models and exact analytical inversion for
     diffusion models ([`minimum_viable_population`](@ref)).
   - Exact quantitative IUCN Red List v3.1 Criterion E classification (`:CR`, `:EN`, `:VU`,
     `:LC`) accounting for generation length and the 100-year horizon cap
     ([`iucn_criterion_e`](@ref)).
4. **Conservation Genetics & Eco-Evolutionary Coupling** (`src/genetics.jl`):
   - Wright–Fisher and Crow–Kimura effective population size
     ([`effective_population_size`](@ref), [`ne_nc_ratio`](@ref)), pedigree
     [`inbreeding_trajectory`](@ref), O'Grady et al. (2006) lethal-equivalent
     [`inbreeding_depression_factor`](@ref), coupled extinction-vortex
     [`EcoEvoPVAModel`](@ref), [`genetic_rescue_effect`](@ref), and
     [`assisted_gene_flow`](@ref).
5. **Translocation, Reintroduction & Invasive Eradication Stopping**
   (`src/recovery_eradication.jl`):
   - Coupled source–recipient [`simulate_translocation`](@ref) quantifying source harvest
     impacts, post-release acclimation survival, head-starting, and net metapopulation risk.
   - Regan et al. (2006) cost-minimising optimal consecutive zero-sighting surveys
     ([`regan_stopping_rule`](@ref)) and Rout et al. (2009/2014) Bayesian HMM eradication
     stopping under imperfect detection and natural persistence
     ([`rout_stopping_rule`](@ref)).

## Ecosystem Bridges (Weak-Dependency Extensions)

`PopulationViability.jl` connects seamlessly to sibling `ecorecipes` packages through
optional weak-dependency extensions when loaded via `using`:

- `MatrixProjectionModels.jl`: [`stage_pva_from_mpm`](@ref) lifts any
  `MatrixProjectionModel` directly into a stage-structured or eco-evolutionary PVA.
- `DecisionAnalysis.jl`: [`pva_utility`](@ref), [`pva_decision_problem`](@ref), and
  [`translocation_decision_problem`](@ref) wrap viability and translocation scenarios into
  `DecisionProblem`s with full EVPI/EVPPI and minimax-regret analysis.
- `ResilienceCore.jl`: `coarsening_bound` emits certified Dvoretzky–Kiefer–Wolfowitz,
  Hoeffding, Clopper–Pearson, Maurer–Pontil empirical-Bernstein, and
  diffusion-approximation `CoarseningBound`s, while `derivation_events` and
  `derivation_ledger` emit structured provenance trails.
- `EcologicalMonitoring.jl`: [`eradication_stopping_from_occupancy`](@ref) feeds fitted
  single-season, dynamic, and multiscale eDNA occupancy models directly into Regan and
  Rout eradication stopping rules.
