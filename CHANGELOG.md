# Changelog

All notable changes to `PopulationViability.jl` are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.2] - 2026-12-08

### Added
- **Variance-reduced and exact extinction-risk estimators** (`ExtinctionRiskEstimate` and
  `estimate_extinction_risk`) for `StochasticPVAModel` and `EcoEvoPVAModel`, supporting:
  - `:forced_survival`: hybrid forced-survival product estimator using exact log-space
    one-step hit probabilities (`_step_hit_probability`) with closed-form `b = 0, 1, 2`
    fast paths and shifted linear convolution for general `b`, a bounded-cost hybrid
    forced/natural threshold (`forced_survival_cap = 0.85`), exact bounded-$M$ rejection
    correction, and strictly `[0, 1]`-bounded unbiased Russian roulette.
  - `:last_step`: one-step Rao–Blackwellisation replacing the terminal hit indicator on
    surviving trajectories with the exact one-step hazard.
  - `:pgf`: exact backward multitype branching-process probability generating function
    recursion (strictly gated on `quasi_extinction_threshold < 1`,
    `density_dependence === :none`, `allee_threshold == 0.0`, and
    `demographic_stochasticity == true`) with an exact `n_reps = 1` analytical shortcut
    under deterministic environments.
  - `:indicator`: bit-for-bit parity raw indicator baseline under the same interface and
    Common Random Numbers seeding.
- **CRN elasticity & decision-analysis integration**:
  - Opt-in `method` keyword (`:indicator`, `:forced_survival`, `:last_step`, `:pgf`) on
    `pva_elasticity` for both `StochasticPVAModel` and `EcoEvoPVAModel` (default
    `:indicator` unchanged).
  - Opt-in `risk_estimator` keyword on `PVAScenarioProblem` appending
    `:extinction_risk_conditional` and `:persistence_conditional` alongside unchanged
    `:extinction_risk` and `:persistence`, plus `:extinction_risk_conditional` utility
    support in `PopulationViabilityDecisionAnalysisExt`.
- **Certified empirical-Bernstein bounds** (`PopulationViabilityResilienceCoreExt`):
  - `ResilienceCore.coarsening_bound(::ExtinctionRiskEstimate)` implementing the exact
    Maurer–Pontil empirical-Bernstein bound (`:empirical_bernstein`, returning `0.0` for
    exact deterministic `:pgf`) and `[0, 1]` Hoeffding bound (`:hoeffding`), while
    explicitly rejecting `:clopper_pearson` and `:dkw` with `PVADomainError`.
  - `derivation_events`, `derivation_ledger`, `Tables.jl` row access, `Base.show`, and
    `iucn_criterion_e` support for `ExtinctionRiskEstimate`.

### Changed
- Refactored internal `_step_mechanistic!` cleanly into `_realised_rates!` and
  `_draw_step!` while preserving bit-for-bit identical RNG streams and outputs across
  `simulate_pva`, `simulate_translocation`, `extinction_vortex_pva`, `assisted_gene_flow`,
  and default `pva_elasticity`.

## [0.1.1] - 2026-12-01

### Added
- `from_diploid_lethal_equivalents`, `CSDDiploidMaleCoupling`, `CSDDiploidMaleState`, and
  `csd_diploid_male_load`.
- Direct zero-piracy `StochasticPVAModel(mpm::MatrixProjectionModel; kwargs...)`
  constructor in `PopulationViabilityMPMExt`.
- Aqua.jl, JET.jl, and Runic.jl formatting enforcement in tests and CI.

### Fixed
- Finite mean inbreeding summaries under 100% extinction trajectories.

## [0.1.0] - 2026-11-29

### Added
- Initial release with count-based diffusion & state-space PVA, mechanistic stochastic PVA,
  conservation genetics & eco-evolutionary vortex, MVP & IUCN Criterion E, translocation &
  invasive eradication stopping rules, and optional bridges to `MatrixProjectionModels.jl`,
  `DecisionAnalysis.jl`, `ResilienceCore.jl`, and `EcologicalMonitoring.jl`.
