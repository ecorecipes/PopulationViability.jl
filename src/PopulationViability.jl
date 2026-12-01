"""
    PopulationViability

Count-based, state-space, mechanistic, and eco-evolutionary Population Viability Analysis
(PVA), Minimum Viable Population (MVP), IUCN Red List Criterion E, conservation genetics,
translocation/reintroduction modelling, and optimal invasive-species eradication stopping
rules for the `ecorecipes` Julia 1.13 ecosystem.

Provides:
- **Count-based diffusion & state-space PVA**: Dennis, Munholland & Scott (1991) / Morris &
  Doak (2002) unequal-interval diffusion MLE ([`fit_dennis_pva`](@ref)), exact overflow-free
  Inverse-Gaussian hitting-time CDF and parametric bootstrap bands
  ([`quasi_extinction_prob`](@ref), [`quasi_extinction_cdf`](@ref)), and Dennis et al.
  (2006) Kalman-filter REML/MLE state-space exponential growth separating environmental
  process variance from survey observation error ([`fit_state_space_pva`](@ref)).
- **Mechanistic stochastic PVA**: scalar and stage-structured [`StochasticPVAModel`](@ref)
  integrating demographic stochasticity (Binomial/Multinomial survival + Poisson
  reproduction), correlated & AR(1) autocorrelated environmental noise, catastrophes,
  density dependence (`:none`, `:ceiling`, `:ricker`, `:beverton_holt`, `:theta_logistic`),
  weak and strong Allee effects, Monte Carlo viability trajectories
  ([`simulate_pva`](@ref)), and Common Random Numbers elasticity analysis
  ([`pva_elasticity`](@ref)).
- **MVP & IUCN Criterion E**: monotone CRN bisection [`minimum_viable_population`](@ref)
  and exact IUCN Red List v3.1 quantitative assessment [`iucn_criterion_e`](@ref).
- **Conservation genetics & eco-evolutionary vortex**: Wright–Fisher / Crow–Kimura
  [`effective_population_size`](@ref) and [`ne_nc_ratio`](@ref), pedigree
  [`inbreeding_trajectory`](@ref), O'Grady et al. (2006) lethal-equivalent
  [`inbreeding_depression_factor`](@ref), coupled extinction-vortex
  [`EcoEvoPVAModel`](@ref), [`genetic_rescue_effect`](@ref), and
  [`assisted_gene_flow`](@ref).
- **Translocation & eradication stopping**: coupled source–recipient
  [`simulate_translocation`](@ref) with head-starting and acclimation mortality, Regan et
  al. (2006) cost-minimising [`regan_stopping_rule`](@ref), and Rout et al. (2009/2014)
  Bayesian HMM [`rout_stopping_rule`](@ref).
- **Ecosystem bridges**: `EcologicalInterfaces` adapter problems
  ([`PVAScenarioProblem`](@ref), [`TranslocationScenarioProblem`](@ref)) plus optional
  weak-dependency extensions for `MatrixProjectionModels.jl`, `DecisionAnalysis.jl`,
  `ResilienceCore.jl`, and `EcologicalMonitoring.jl`.
"""
module PopulationViability

using Distributions: Beta, Binomial, Chisq, Poisson, TDist, quantile
using EcologicalInterfaces: EcologicalInterfaces, AbstractEffectiveSizeDefinition,
                            AbstractResilienceDefinition, AdditiveVarianceEffectiveSize,
                            CriticalSpeedResilience, EffectiveSizeEstimate,
                            EvolutionaryRescueResilience, InbreedingEffectiveSize,
                            NoIntervention, PersistenceResilience,
                            ProportionalEffectiveSize, RecoveryDebtResilience,
                            ResilienceEstimate, TemporalHarmonicEffectiveSize,
                            apply_action, cumulative_effective_size, draw_weights,
                            effective_size, evaluate_resilience, no_intervention, outcome,
                            parameter_draws, simulate, with_parameters
using LinearAlgebra: Diagonal, I, Symmetric, cholesky, eigen, eigvals, issuccess
using Logging: @warn
using Optim: Optim
using Random: AbstractRNG, Xoshiro
using SpecialFunctions: erfc, erfcx
using Statistics: cor, mean, median, quantile, std
using Tables: Tables

# Domain exceptions
export ViabilityError, PVADomainError, GeneticsDomainError, MissingViabilityExtensionError

# Count-based diffusion & state-space PVA
export DennisPVAFit, QuasiExtinctionCDF, StateSpacePVAFit
export fit_dennis_pva, quasi_extinction_prob, quasi_extinction_cdf, fit_state_space_pva

# Mechanistic stochastic PVA
export StochasticPVAModel, PVAResult, PVAElasticityResult
export deterministic_growth_rate, stable_stage_distribution, simulate_pva, pva_elasticity

# Conservation genetics & eco-evolutionary extinction vortex
export LETHAL_EQUIVALENTS_JUVENILE, LETHAL_EQUIVALENTS_TOTAL
export InbreedingTrajectory, GeneticRescueResult, EcoEvoPVAModel, AssistedGeneFlowResult
export effective_population_size, ne_nc_ratio, inbreeding_trajectory,
       inbreeding_depression_factor, haploid_lethal_equivalents,
       from_diploid_lethal_equivalents, genetic_rescue_effect, assisted_gene_flow
export AbstractGeneticCoupling, AbstractGeneticState, NoGeneticCoupling,
       ParametricInbreedingCoupling, ParametricInbreedingState,
       CSDDiploidMaleCoupling, CSDDiploidMaleState, csd_diploid_male_load
export init_genetic_state, step_genetics!, genetic_fitness_factor,
       genetic_fecundity_factor, apply_gene_flow!, genetic_summary, baseline_coupling
export ExtinctionVortexSpec, ExtinctionVortexResult, simulate_extinction_vortex,
       extinction_vortex_pva
export GeneticRescueSpec, GeneticRescuePolicyResult, simulate_genetic_rescue,
       genetic_rescue_pva
export MovingOptimumPVAModel, MovingOptimumPVAResult, simulate_moving_optimum,
       moving_optimum_critical_speed

# MVP & IUCN Criterion E
export MVPResult, IUCNCriterionEResult
export minimum_viable_population, iucn_criterion_e

# Translocation, reintroduction & invasive eradication stopping
export TranslocationResult, ReganStoppingResult, RoutStoppingResult
export simulate_translocation, regan_expected_cost, regan_stopping_rule,
       rout_posterior_eradication, rout_stopping_rule

# EcologicalInterfaces adapter problems & weak-dependency extension entry points
export PVAScenarioProblem, TranslocationScenarioProblem
export stage_pva_from_mpm, pva_utility, pva_decision_problem,
       translocation_decision_problem, eradication_stopping_from_occupancy

include("errors.jl")
include("utils.jl")
include("count_pva.jl")
include("mechanistic_pva.jl")
include("genetics.jl")
include("eco_evo_coupling.jl")
include("moving_optimum_resilience.jl")
include("mvp_iucn.jl")
include("recovery_eradication.jl")
include("interfaces.jl")

end # module PopulationViability
