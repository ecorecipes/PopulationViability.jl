# PopulationViability.jl

Count-based, state-space, mechanistic, and eco-evolutionary Population Viability Analysis
(PVA), Minimum Viable Population (MVP), IUCN Red List Criterion E, conservation genetics,
translocation/reintroduction modelling, and optimal invasive-species eradication stopping
rules for the `ecorecipes` Julia 1.13 ecosystem.

## Place in the ecosystem

`PopulationViability.jl` sits in the strictly Catlab-free numerical core of `ecorecipes`
(ADR 0009). Its hard dependencies are standard registered Julia packages (`Distributions`,
`Optim`, `SpecialFunctions`, `Tables`), standard libraries (`LinearAlgebra`, `Logging`,
`Random`, `Statistics`), and the zero-dependency `EcologicalInterfaces.jl`.

Four optional weak-dependency extensions bridge into sibling `ecorecipes` packages without
adding hard dependencies or precompilation method overwrites:

- `ext/PopulationViabilityMPMExt.jl` (`MatrixProjectionModels`): `stage_pva_from_mpm`
  lifting `MatrixProjectionModel` (`A = U + F + C`) directly into stage-structured
  `StochasticPVAModel` or coupled `EcoEvoPVAModel` (inheriting generation time).
- `ext/PopulationViabilityDecisionAnalysisExt.jl` (`DecisionAnalysis`): `PVAUtil <:
  EcologicalInterfaces.AbstractUtility` (`pva_utility`), `pva_decision_problem`, and
  `translocation_decision_problem` connecting viability and recovery scenarios into
  `DecisionAnalysis.DecisionProblem`.
- `ext/PopulationViabilityResilienceCoreExt.jl` (`ResilienceCore`): `derivation_events` /
  `derivation_ledger` across viability results plus `coarsening_bound` emitting certified
  Dvoretzky–Kiefer–Wolfowitz, Hoeffding, Clopper–Pearson, and diffusion-surrogate
  `CoarseningBound`s.
- `ext/PopulationViabilityMonitoringExt.jl` (`EcologicalMonitoring`):
  `eradication_stopping_from_occupancy` linking fitted single-season, dynamic, and
  multiscale eDNA occupancy models directly into Regan (2006) and Rout (2009/2014)
  optimal eradication stopping rules.

A companion `CategoricalPopulationViability.jl` can lift diffusion hitting times as
ordered monotone risk functors, the inbreeding contraction monoid, and eradication
stopping as a **FinStoch** Bayesian filtering coalgebra without modifying this core (see
`docs/src/categorical.md`).

## Invariants that must not be broken

- **Strictly Catlab-free (ADR 0009)**: ZERO `Catlab`, `GATlab`, or `ACSets` in `[deps]`,
  `[weakdeps]`, `[extras]`, `docs/`, or `vignettes/`.
- **Reserved ecosystem names**: NEVER define, import, or export `:compose`, `:otimes`,
  `:id`, `:mcopy`, `:delete`, `:braid`, `:dom`, `:codom`, `:regret`, `:regrets`, or
  `:ConvergenceError`. Enforced by `test/test_docstrings.jl`.
- **Zero `Core.Box` closures**: Every method owned by `PopulationViability` and its
  extensions must be free of boxed variables. Enforced by `test/test_docstrings.jl`.
- **Zero precompilation method overwrites**: All public extension hooks dispatch through
  `Base.get_extension(PopulationViability, ...)` and throw
  `MissingViabilityExtensionError` before the weak dependency is loaded.
- **Exact mathematics & seeded `Xoshiro`**: All public structs are immutable and copy
  input arrays; every stochastic routine uses seeded `Random.Xoshiro` with separated
  per-replicate environmental/demographic sub-streams for Common Random Numbers.
- **Every owned exported symbol has a docstring** (`test/test_docstrings.jl`) and appears
  in the strict Documenter manual (`docs/make.jl`, no `warnonly`).

## Layout

- `src/errors.jl`: `ViabilityError`, `PVADomainError`, `GeneticsDomainError`,
  `MissingViabilityExtensionError`.
- `src/utils.jl`: validation, spectral radius, Multinomial/Binomial/Poisson helpers,
  Clopper–Pearson CIs, and density-dependence calibration.
- `src/count_pva.jl`: Dennis, Munholland & Scott (1991) / Morris & Doak (2002)
  unequal-interval diffusion PVA, overflow-free Inverse-Gaussian hitting-time CDF &
  fiducial bootstrap bands, and Dennis et al. (2006) Kalman-filter REML/MLE state-space
  PVA with Rauch–Tung–Striebel smoothing.
- `src/mechanistic_pva.jl`: scalar and stage-structured `StochasticPVAModel`,
  `simulate_pva`, and CRN `pva_elasticity`.
- `src/genetics.jl`: Wright–Fisher / Crow–Kimura `effective_population_size`,
  `ne_nc_ratio`, `inbreeding_trajectory`, O'Grady et al. (2006)
  `inbreeding_depression_factor`, coupled `EcoEvoPVAModel`, `genetic_rescue_effect`, and
  `assisted_gene_flow`.
- `src/mvp_iucn.jl`: monotone CRN bisection `minimum_viable_population` and quantitative
  IUCN Red List Criterion E `iucn_criterion_e`.
- `src/recovery_eradication.jl`: coupled source–recipient `simulate_translocation`,
  Regan et al. (2006) `regan_stopping_rule`, and Rout et al. (2009/2014)
  `rout_stopping_rule`.
- `src/interfaces.jl`: `PVAScenarioProblem`, `TranslocationScenarioProblem`,
  `EcologicalInterfaces` verbs, extension stubs, `Tables.jl` row access, and plain-text
  `Base.show`.
- `ext/`: weak-dependency extensions for `MatrixProjectionModels`, `DecisionAnalysis`,
  `ResilienceCore`, and `EcologicalMonitoring`.
- `vignettes/`: three executed published-study Quarto vignettes rendered once to `.md`,
  `.html`, and `.pdf` and synced to `docs/src/tutorials/`.
- `validation/` & `test/fixtures/validation/`: cross-language R (`popbio`, `MARSS`) and
  Python (`NumPy`, `SciPy`) reference scripts and JSON fixtures read by pure-Julia
  `test/test_validation.jl`.

## Commands

```sh
julia +1.13 --project -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia +1.13 scripts/render_vignettes.jl
julia +1.13 scripts/sync_vignettes.jl
julia +1.13 scripts/sync_vignettes.jl --check
julia +1.13 --project=docs docs/make.jl --no-deploy
```

## Style

Formatted with `Runic.jl` (`julia +1.13 --project=@runic -m Runic --inplace .`);
`snake_case` functions, `CamelCase` types, leading underscore for internals; British
spelling in prose and American in identifiers; no emojis.
