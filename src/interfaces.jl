# EcologicalInterfaces model-to-decision adapters, weak-dependency extension stubs
# (Base.get_extension dispatch; zero precompilation method overwrites), Tables.jl row
# access, and plain-text Base.show formatting.

# ==============================================================================
# 1. EcologicalInterfaces adapters: PVAScenarioProblem & TranslocationScenarioProblem
# ==============================================================================

"""
    PVAScenarioProblem(model, parameters; n0, horizon=50,
                       quasi_extinction_threshold=1, n_reps=1,
                       risk_estimator=:indicator,
                       action_effect=(m, θ, a) -> m, action=no_intervention)

Immutable population viability decision-simulation problem implementing the
`EcologicalInterfaces` adapter verbs (`with_parameters`, `apply_action`, `simulate`,
`outcome`) for seamless integration with `DecisionAnalysis.jl`.

- `model`: baseline [`StochasticPVAModel`](@ref) or [`EcoEvoPVAModel`](@ref).
- `parameters::NamedTuple`: uncertain ecological parameters updated by `with_parameters`.
- `action_effect(model, θ, action)`: pure callable returning either a modified model or a
  `NamedTuple` `(; model=..., n0=..., cost=...)` specifying how `θ` and `action` modify
  demography, initial abundance, and management cost.
- `n_reps::Int = 1`: internal trajectories per `simulate` call (default `1` so
  `DecisionAnalysis.outcomes` controls outer replicates with Common Random Numbers).
- `risk_estimator::Symbol = :indicator`: when `:indicator` (default), `outcome` emits
  standard Monte Carlo `:extinction_risk` and `:persistence`; when set to
  `:forced_survival`, `:last_step`, or `:pgf`, `simulate` also evaluates
  [`estimate_extinction_risk`](@ref) under paired CRN and `outcome` appends
  `:extinction_risk_conditional` and `:persistence_conditional` alongside unchanged
  `:extinction_risk` and `:persistence`.
"""
struct PVAScenarioProblem{M <: Union{StochasticPVAModel, EcoEvoPVAModel}, P <: NamedTuple, N, F, A}
    model::M
    parameters::P
    n0::N
    horizon::Int
    quasi_extinction_threshold::Float64
    n_reps::Int
    risk_estimator::Symbol
    action_effect::F
    action::A
    function PVAScenarioProblem(
            model::M, parameters::P; n0::N, horizon::Integer = 50,
            quasi_extinction_threshold::Real = 1, n_reps::Integer = 1,
            risk_estimator::Symbol = :indicator,
            action_effect::F = (m, _, _) -> m,
            action::A = no_intervention
        ) where {
            M <: Union{
                StochasticPVAModel,
                EcoEvoPVAModel,
            },
            P <: NamedTuple, N, F, A,
        }
        H = Int(horizon)
        H >= 1 || throw(PVADomainError(:horizon, horizon, "horizon must be >= 1"))
        R = Int(n_reps)
        R >= 1 || throw(PVADomainError(:n_reps, n_reps, "n_reps must be >= 1"))
        nx = _check_nonneg(quasi_extinction_threshold, :quasi_extinction_threshold)
        risk_estimator in VALID_RISK_METHODS ||
            throw(
            PVADomainError(
                :risk_estimator, risk_estimator,
                "risk_estimator must be one of $(VALID_RISK_METHODS)"
            )
        )
        return new{M, P, N, F, A}(
            model, parameters, n0, H, nx, R, risk_estimator, action_effect, action
        )
    end
end

function EcologicalInterfaces.with_parameters(prob::PVAScenarioProblem, θ::NamedTuple)
    merged = merge(prob.parameters, θ)
    return PVAScenarioProblem(
        prob.model, merged; n0 = prob.n0, horizon = prob.horizon,
        quasi_extinction_threshold = prob.quasi_extinction_threshold,
        n_reps = prob.n_reps, risk_estimator = prob.risk_estimator,
        action_effect = prob.action_effect, action = prob.action
    )
end

function EcologicalInterfaces.apply_action(prob::PVAScenarioProblem, ::NoIntervention)
    return PVAScenarioProblem(
        prob.model, prob.parameters; n0 = prob.n0,
        horizon = prob.horizon,
        quasi_extinction_threshold = prob.quasi_extinction_threshold,
        n_reps = prob.n_reps, risk_estimator = prob.risk_estimator,
        action_effect = prob.action_effect, action = no_intervention
    )
end

function EcologicalInterfaces.apply_action(prob::PVAScenarioProblem, action)
    return PVAScenarioProblem(
        prob.model, prob.parameters; n0 = prob.n0,
        horizon = prob.horizon,
        quasi_extinction_threshold = prob.quasi_extinction_threshold,
        n_reps = prob.n_reps, risk_estimator = prob.risk_estimator,
        action_effect = prob.action_effect, action
    )
end

function EcologicalInterfaces.simulate(
        prob::PVAScenarioProblem;
        rng::AbstractRNG = Xoshiro(1)
    )
    eff = prob.action_effect(prob.model, prob.parameters, prob.action)
    if eff isa NamedTuple
        m_eff = eff.model
        n0_eff = haskey(eff, :n0) ? eff.n0 : prob.n0
        cost_eff = haskey(eff, :cost) ? Float64(eff.cost) : 0.0
    else
        m_eff = eff
        n0_eff = prob.n0
        cost_eff = 0.0
    end
    if prob.risk_estimator === :indicator
        res = simulate_pva(
            m_eff; n0 = n0_eff, horizon = prob.horizon, n_reps = prob.n_reps,
            quasi_extinction_threshold = prob.quasi_extinction_threshold, rng
        )
        return (; pva = res, risk_estimate = nothing, cost = cost_eff, action = prob.action)
    else
        seed = rand(rng, UInt64)
        res = simulate_pva(
            m_eff; n0 = n0_eff, horizon = prob.horizon, n_reps = prob.n_reps,
            quasi_extinction_threshold = prob.quasi_extinction_threshold,
            rng = Xoshiro(seed)
        )
        rb = estimate_extinction_risk(
            m_eff; n0 = n0_eff, horizon = prob.horizon, n_reps = prob.n_reps,
            quasi_extinction_threshold = prob.quasi_extinction_threshold,
            method = prob.risk_estimator, rng = Xoshiro(seed)
        )
        return (; pva = res, risk_estimate = rb, cost = cost_eff, action = prob.action)
    end
end

function _pva_outcome(pva::PVAResult, ::Nothing, cost::Float64)
    p_ext = pva.final_extinction_prob
    ab = pva.mean_abundance[end]
    rs = isfinite(pva.stochastic_growth_rate) ? pva.stochastic_growth_rate : 0.0
    return (;
        persistence = 1.0 - p_ext, extinction_risk = p_ext, final_abundance = ab,
        log_abundance = log1p(max(0.0, ab)), stochastic_growth_rate = rs,
        cost,
    )
end

function _pva_outcome(pva::PVAResult, rb::ExtinctionRiskEstimate, cost::Float64)
    p_ext = pva.final_extinction_prob
    p_rb = rb.final_extinction_prob
    ab = pva.mean_abundance[end]
    rs = isfinite(pva.stochastic_growth_rate) ? pva.stochastic_growth_rate : 0.0
    return (;
        persistence = 1.0 - p_ext, extinction_risk = p_ext,
        persistence_conditional = 1.0 - p_rb,
        extinction_risk_conditional = p_rb, final_abundance = ab,
        log_abundance = log1p(max(0.0, ab)), stochastic_growth_rate = rs,
        cost,
    )
end

function EcologicalInterfaces.outcome(::PVAScenarioProblem, sol::NamedTuple)
    rb = haskey(sol, :risk_estimate) ? sol.risk_estimate : nothing
    return _pva_outcome(sol.pva, rb, Float64(sol.cost))
end

"""
    TranslocationScenarioProblem(recipient_model, parameters;
                                 source_model=nothing, source_n0=nothing,
                                 recipient_n0=0, horizon=50,
                                 quasi_extinction_threshold=1, n_reps=1,
                                 strategy_effect=(src, rec, θ, a) -> (;),
                                 action=no_intervention)

Immutable translocation / reintroduction decision problem implementing
`EcologicalInterfaces` verbs (`with_parameters`, `apply_action`, `simulate`, `outcome`)
for `DecisionAnalysis.jl`.

`strategy_effect(source_model, recipient_model, θ, action)` returns a `NamedTuple` of
keyword overrides for [`simulate_translocation`](@ref) (such as `release_schedule`,
`release_times`, `release_sizes`, `release_stage`, `harvest_stage`,
`acclimation_survival`, `headstart_survival_boost`, optional modified `source_model` /
`recipient_model`, and `cost`).
"""
struct TranslocationScenarioProblem{
        SM, RM <: Union{StochasticPVAModel, EcoEvoPVAModel},
        P <: NamedTuple, SN, RN, F, A,
    }
    source_model::SM
    recipient_model::RM
    parameters::P
    source_n0::SN
    recipient_n0::RN
    horizon::Int
    quasi_extinction_threshold::Float64
    n_reps::Int
    strategy_effect::F
    action::A
    function TranslocationScenarioProblem(
            recipient_model::RM, parameters::P;
            source_model::SM = nothing, source_n0::SN = nothing,
            recipient_n0::RN = 0, horizon::Integer = 50,
            quasi_extinction_threshold::Real = 1,
            n_reps::Integer = 1,
            strategy_effect::F = (_, _, _, _) -> (;),
            action::A = no_intervention
        ) where {
            SM,
            RM <: Union{
                StochasticPVAModel,
                EcoEvoPVAModel,
            },
            P <: NamedTuple,
            SN, RN, F, A,
        }
        H = Int(horizon)
        H >= 1 || throw(PVADomainError(:horizon, horizon, "horizon must be >= 1"))
        R = Int(n_reps)
        R >= 1 || throw(PVADomainError(:n_reps, n_reps, "n_reps must be >= 1"))
        nx = _check_nonneg(quasi_extinction_threshold, :quasi_extinction_threshold)
        return new{SM, RM, P, SN, RN, F, A}(
            source_model, recipient_model, parameters, source_n0,
            recipient_n0, H, nx, R, strategy_effect, action
        )
    end
end

function EcologicalInterfaces.with_parameters(
        prob::TranslocationScenarioProblem,
        θ::NamedTuple
    )
    merged = merge(prob.parameters, θ)
    return TranslocationScenarioProblem(
        prob.recipient_model, merged;
        source_model = prob.source_model,
        source_n0 = prob.source_n0,
        recipient_n0 = prob.recipient_n0,
        horizon = prob.horizon,
        quasi_extinction_threshold = prob.quasi_extinction_threshold,
        n_reps = prob.n_reps,
        strategy_effect = prob.strategy_effect,
        action = prob.action
    )
end

function EcologicalInterfaces.apply_action(
        prob::TranslocationScenarioProblem,
        ::NoIntervention
    )
    return TranslocationScenarioProblem(
        prob.recipient_model, prob.parameters;
        source_model = prob.source_model,
        source_n0 = prob.source_n0,
        recipient_n0 = prob.recipient_n0,
        horizon = prob.horizon,
        quasi_extinction_threshold = prob.quasi_extinction_threshold,
        n_reps = prob.n_reps,
        strategy_effect = prob.strategy_effect,
        action = no_intervention
    )
end

function EcologicalInterfaces.apply_action(prob::TranslocationScenarioProblem, action)
    return TranslocationScenarioProblem(
        prob.recipient_model, prob.parameters;
        source_model = prob.source_model,
        source_n0 = prob.source_n0,
        recipient_n0 = prob.recipient_n0,
        horizon = prob.horizon,
        quasi_extinction_threshold = prob.quasi_extinction_threshold,
        n_reps = prob.n_reps,
        strategy_effect = prob.strategy_effect, action
    )
end

function EcologicalInterfaces.simulate(
        prob::TranslocationScenarioProblem;
        rng::AbstractRNG = Xoshiro(1)
    )
    eff = prob.strategy_effect(
        prob.source_model, prob.recipient_model, prob.parameters,
        prob.action
    )
    src_m = haskey(eff, :source_model) ? eff.source_model : prob.source_model
    rec_m = haskey(eff, :recipient_model) ? eff.recipient_model : prob.recipient_model
    src_n0 = haskey(eff, :source_n0) ? eff.source_n0 : prob.source_n0
    rec_n0 = haskey(eff, :recipient_n0) ? eff.recipient_n0 : prob.recipient_n0
    r_sched = haskey(eff, :release_schedule) ? eff.release_schedule : nothing
    r_times = haskey(eff, :release_times) ? eff.release_times : nothing
    r_sizes = haskey(eff, :release_sizes) ? eff.release_sizes : 10
    r_stage = haskey(eff, :release_stage) ? eff.release_stage : 1
    h_stage = haskey(eff, :harvest_stage) ? eff.harvest_stage : 1
    p_acc = haskey(eff, :acclimation_survival) ? eff.acclimation_survival : 1.0
    hs_b = haskey(eff, :headstart_survival_boost) ? eff.headstart_survival_boost : 1.0
    cost_eff = haskey(eff, :cost) ? Float64(eff.cost) : 0.0

    tr = simulate_translocation(
        rec_m; source_model = src_m, source_n0 = src_n0,
        recipient_n0 = rec_n0, release_schedule = r_sched,
        release_times = r_times, release_sizes = r_sizes,
        release_stage = r_stage, harvest_stage = h_stage,
        acclimation_survival = p_acc, headstart_survival_boost = hs_b,
        horizon = prob.horizon, n_reps = prob.n_reps,
        quasi_extinction_threshold = prob.quasi_extinction_threshold,
        rng
    )
    return (; translocation = tr, cost = cost_eff, action = prob.action)
end

function EcologicalInterfaces.outcome(::TranslocationScenarioProblem, sol::NamedTuple)
    tr = sol.translocation
    src_ext = tr.source === nothing ? 0.0 : tr.source.final_extinction_prob
    meta_ext = tr.metapopulation_extinction_prob[end]
    return (;
        persistence = tr.establishment_prob,
        extinction_risk = tr.recipient.final_extinction_prob,
        source_extinction_risk = src_ext, metapopulation_persistence = 1.0 - meta_ext,
        metapopulation_extinction_risk = meta_ext,
        final_abundance = tr.recipient.mean_abundance[end],
        final_metapopulation_abundance = tr.net_metapopulation_abundance[end],
        total_released = tr.total_released, total_harvested = tr.total_harvested,
        cost = Float64(sol.cost),
    )
end

function EcologicalInterfaces.parameter_draws(cdf::QuasiExtinctionCDF)
    bmu = cdf.boot_mu
    bs2 = cdf.boot_sigma2
    (bmu === nothing || bs2 === nothing) &&
        throw(
        PVADomainError(
            :boot_mu, nothing,
            "re-run quasi_extinction_cdf with n_boot > 0 to obtain parameter_draws"
        )
    )
    return (; mu = copy(bmu), sigma2 = copy(bs2))
end

function EcologicalInterfaces.draw_weights(cdf::QuasiExtinctionCDF)
    (cdf.boot_mu === nothing || cdf.n_boot <= 0) &&
        throw(
        PVADomainError(
            :boot_mu, nothing,
            "re-run quasi_extinction_cdf with n_boot > 0 to obtain draw_weights"
        )
    )
    return fill(1.0 / cdf.n_boot, cdf.n_boot)
end

# ==============================================================================
# 2. Weak-dependency extension stubs (Base.get_extension; zero method overwrites)
# ==============================================================================

"""
    stage_pva_from_mpm(mpm; kwargs...) -> Union{StochasticPVAModel,EcoEvoPVAModel}

Lift a `MatrixProjectionModels.MatrixProjectionModel` directly into a stage-structured
[`StochasticPVAModel`](@ref) (or [`EcoEvoPVAModel`](@ref) when `eco_evo = true` or nonzero
lethal equivalents are supplied), preserving stage names, survival matrix `U`, sexual plus
clonal fecundity `F + C`, and MPM generation time.

Requires `using MatrixProjectionModels` (extension `PopulationViabilityMPMExt`).
"""
function stage_pva_from_mpm(mpm; kwargs...)
    ext = Base.get_extension(PopulationViability, :PopulationViabilityMPMExt)
    ext === nothing &&
        throw(MissingViabilityExtensionError(:stage_pva_from_mpm, :MatrixProjectionModels))
    return ext._stage_pva_from_mpm(mpm; kwargs...)
end

"""
    pva_utility(metric::Symbol=:persistence; kwargs...) -> AbstractUtility

Construct a typed `PVAUtil <: EcologicalInterfaces.AbstractUtility` mapping a PVA or
translocation outcome `NamedTuple` to a scalar decision utility for `DecisionAnalysis.jl`.

Supported metrics: `:persistence`, `:extinction_risk` (negated), `:persistence_conditional`,
`:extinction_risk_conditional` (negated), `:metapopulation_persistence`, `:final_abundance`,
`:log_abundance`, `:net_benefit` (`benefit_weight * persistence - cost_weight * cost`),
`:weighted` (with `weights`), or `:custom` (with `fn`).

Requires `using DecisionAnalysis` (extension `PopulationViabilityDecisionAnalysisExt`).
"""
function pva_utility(metric::Symbol = :persistence; kwargs...)
    ext = Base.get_extension(PopulationViability, :PopulationViabilityDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingViabilityExtensionError(:pva_utility, :DecisionAnalysis))
    return ext._pva_utility(metric; kwargs...)
end

"""
    pva_decision_problem(prob::PVAScenarioProblem, actions; kwargs...) -> DecisionProblem

Wrap a [`PVAScenarioProblem`](@ref) and candidate conservation management `actions` into a
`DecisionAnalysis.DecisionProblem` evaluated across uncertain parameter `draws` with
Common Random Numbers.

Requires `using DecisionAnalysis` (extension `PopulationViabilityDecisionAnalysisExt`).
"""
function pva_decision_problem(prob::PVAScenarioProblem, actions; kwargs...)
    ext = Base.get_extension(PopulationViability, :PopulationViabilityDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingViabilityExtensionError(:pva_decision_problem, :DecisionAnalysis))
    return ext._pva_decision_problem(prob, actions; kwargs...)
end

"""
    translocation_decision_problem(prob::TranslocationScenarioProblem, actions;
                                   kwargs...) -> DecisionProblem

Wrap a [`TranslocationScenarioProblem`](@ref) and candidate translocation / head-starting
strategies into a `DecisionAnalysis.DecisionProblem` ready for `decide`, `evpi`, `evppi`,
and robustness analyses.

Requires `using DecisionAnalysis` (extension `PopulationViabilityDecisionAnalysisExt`).
"""
function translocation_decision_problem(
        prob::TranslocationScenarioProblem, actions;
        kwargs...
    )
    ext = Base.get_extension(PopulationViability, :PopulationViabilityDecisionAnalysisExt)
    ext === nothing &&
        throw(
        MissingViabilityExtensionError(
            :translocation_decision_problem,
            :DecisionAnalysis
        )
    )
    return ext._translocation_decision_problem(prob, actions; kwargs...)
end

"""
    eradication_stopping_from_occupancy(occ_fit; rule=:rout, kwargs...)

Link an `EcologicalMonitoring.jl` occupancy model (`OccupancyModel`,
`DynamicOccupancyModel`, or `MultiscaleOccupancyModel`) directly into the
[`rout_stopping_rule`](@ref) (`rule = :rout`) or [`regan_stopping_rule`](@ref)
(`rule = :regan`) invasive-species eradication stopping rule, automatically extracting
site occupancy ``\\hat{\\psi}``, per-survey detection probability
``1 - (1 - \\hat{p})^K``, and (for dynamic occupancy) persistence probability
``1 - \\hat{\\epsilon}``.

Requires `using EcologicalMonitoring` (extension `PopulationViabilityMonitoringExt`).
"""
function eradication_stopping_from_occupancy(occ_fit; kwargs...)
    ext = Base.get_extension(PopulationViability, :PopulationViabilityMonitoringExt)
    ext === nothing &&
        throw(
        MissingViabilityExtensionError(
            :eradication_stopping_from_occupancy,
            :EcologicalMonitoring
        )
    )
    return ext._eradication_stopping_from_occupancy(occ_fit; kwargs...)
end

# ==============================================================================
# 3. Tables.jl row access
# ==============================================================================

Tables.istable(::Type{QuasiExtinctionCDF}) = true
Tables.rowaccess(::Type{QuasiExtinctionCDF}) = true
function Tables.rows(r::QuasiExtinctionCDF)
    lo = r.lower
    hi = r.upper
    if lo === nothing || hi === nothing
        return [
            (; time = r.times[i], extinction_prob = r.probs[i])
                for i in eachindex(r.times)
        ]
    end
    return [
        (;
            time = r.times[i], extinction_prob = r.probs[i], lower = lo[i],
            upper = hi[i],
        ) for i in eachindex(r.times)
    ]
end

Tables.istable(::Type{StateSpacePVAFit}) = true
Tables.rowaccess(::Type{StateSpacePVAFit}) = true
function Tables.rows(r::StateSpacePVAFit)
    return [
        (;
            year = r.years[i], observed_count = r.counts[i],
            filtered_log_count = r.filtered_log_counts[i],
            smoothed_log_count = r.smoothed_log_counts[i],
            smoothed_count = r.smoothed_counts[i], smoothed_se = r.smoothed_se[i],
        )
            for i in eachindex(r.years)
    ]
end

Tables.istable(::Type{PVAResult}) = true
Tables.rowaccess(::Type{PVAResult}) = true
function Tables.rows(r::PVAResult)
    mi = r.mean_inbreeding
    if mi === nothing
        return [
            (;
                time = r.times[i], extinction_prob = r.extinction_prob[i],
                ci_lower = r.extinction_ci_lower[i], ci_upper = r.extinction_ci_upper[i],
                mean_abundance = r.mean_abundance[i],
                median_abundance = r.median_abundance[i],
            )
                for i in eachindex(r.times)
        ]
    end
    return [
        (;
            time = r.times[i], extinction_prob = r.extinction_prob[i],
            ci_lower = r.extinction_ci_lower[i], ci_upper = r.extinction_ci_upper[i],
            mean_abundance = r.mean_abundance[i], median_abundance = r.median_abundance[i],
            mean_inbreeding = mi[i],
        ) for i in eachindex(r.times)
    ]
end

Tables.istable(::Type{ExtinctionRiskEstimate}) = true
Tables.rowaccess(::Type{ExtinctionRiskEstimate}) = true
function Tables.rows(r::ExtinctionRiskEstimate)
    return [
        (;
            time = i - 1,
            extinction_prob = r.extinction_prob[i],
            extinction_se = r.extinction_se[i],
            sample_var = r.sample_var[i],
        ) for i in eachindex(r.extinction_prob)
    ]
end

Tables.istable(::Type{PVAElasticityResult}) = true
Tables.rowaccess(::Type{PVAElasticityResult}) = true
function Tables.rows(r::PVAElasticityResult)
    return [
        (;
            parameter = r.parameters[i], baseline = r.baseline_values[i],
            extinction_sensitivity = r.extinction_sensitivity[i],
            extinction_elasticity = r.extinction_elasticity[i],
            growth_sensitivity = r.growth_sensitivity[i],
            growth_elasticity = r.growth_elasticity[i],
            tte_sensitivity = r.tte_sensitivity[i],
        )
            for i in eachindex(r.parameters)
    ]
end

Tables.istable(::Type{InbreedingTrajectory}) = true
Tables.rowaccess(::Type{InbreedingTrajectory}) = true
function Tables.rows(r::InbreedingTrajectory)
    return [
        (;
            generation = r.generations[i], F = r.F[i],
            heterozygosity_ratio = r.heterozygosity_ratio[i],
        )
            for i in eachindex(r.generations)
    ]
end

Tables.istable(::Type{ReganStoppingResult}) = true
Tables.rowaccess(::Type{ReganStoppingResult}) = true
function Tables.rows(r::ReganStoppingResult)
    return [
        (;
            surveys = i - 1, expected_cost = r.cost_curve[i],
            posterior_extant = r.posterior_extant_curve[i],
            posterior_eradicated = 1.0 - r.posterior_extant_curve[i],
        )
            for i in eachindex(r.cost_curve)
    ]
end

Tables.istable(::Type{RoutStoppingResult}) = true
Tables.rowaccess(::Type{RoutStoppingResult}) = true
function Tables.rows(r::RoutStoppingResult)
    return [
        (;
            surveys = i - 1, posterior_eradicated = r.posterior_eradicated_curve[i],
            posterior_extant = r.posterior_extant_curve[i],
        )
            for i in eachindex(r.posterior_eradicated_curve)
    ]
end

Tables.istable(::Type{TranslocationResult}) = true
Tables.rowaccess(::Type{TranslocationResult}) = true
function Tables.rows(r::TranslocationResult)
    return [
        (;
            time = r.recipient.times[i],
            recipient_extinction_prob = r.recipient.extinction_prob[i],
            recipient_mean_abundance = r.recipient.mean_abundance[i],
            metapopulation_extinction_prob = r.metapopulation_extinction_prob[i],
            net_metapopulation_abundance = r.net_metapopulation_abundance[i],
        )
            for i in eachindex(r.recipient.times)
    ]
end

Tables.istable(::Type{ExtinctionVortexResult}) = true
Tables.rowaccess(::Type{ExtinctionVortexResult}) = true
function Tables.rows(r::ExtinctionVortexResult)
    return [
        (;
            time = r.times[i], extinction_prob = r.extinction_prob[i],
            baseline_extinction_prob = r.baseline.extinction_prob[i],
            mean_abundance = r.mean_abundance[i], mean_inbreeding = r.mean_inbreeding[i],
            mean_ne = r.mean_ne[i], mean_fitness_factor = r.mean_fitness_factor[i],
        )
            for i in eachindex(r.times)
    ]
end

Tables.istable(::Type{GeneticRescuePolicyResult}) = true
Tables.rowaccess(::Type{GeneticRescuePolicyResult}) = true
function Tables.rows(r::GeneticRescuePolicyResult)
    return [
        (;
            time = r.times[i],
            baseline_extinction_prob = r.baseline.extinction_prob[i],
            rescued_extinction_prob = r.rescued.extinction_prob[i],
            baseline_mean_abundance = r.baseline.mean_abundance[i],
            rescued_mean_abundance = r.rescued.mean_abundance[i],
            baseline_inbreeding = r.mean_inbreeding_baseline[i],
            rescued_inbreeding = r.mean_inbreeding_rescued[i],
            baseline_ne = r.mean_ne_baseline[i], rescued_ne = r.mean_ne_rescued[i],
        )
            for i in eachindex(r.times)
    ]
end

# ==============================================================================
# 4. Plain-text Base.show formatting (no emojis, <= 80 columns)
# ==============================================================================

function _fmt_num(x::Real; digits::Int = 4)
    isnan(x) && return "NaN"
    isinf(x) && return x > 0 ? "Inf" : "-Inf"
    return string(round(Float64(x); digits))
end

function Base.show(io::IO, ::MIME"text/plain", r::DennisPVAFit)
    println(
        io, "DennisPVAFit (", length(r.years), " censuses, q = ", r.n_transitions,
        " transitions, duration = ", _fmt_num(r.total_duration; digits = 2), "):"
    )
    println(
        io, "  mu = ", _fmt_num(r.mu), " (SE ", _fmt_num(r.mu_se), ", ",
        round(Int, 100 * r.conf), "% CI [", _fmt_num(r.mu_ci[1]), ", ",
        _fmt_num(r.mu_ci[2]), "])"
    )
    println(
        io, "  sigma2 = ", _fmt_num(r.sigma2), " (MLE ", _fmt_num(r.sigma2_mle),
        ", CI [", _fmt_num(r.sigma2_ci[1]), ", ", _fmt_num(r.sigma2_ci[2]), "])"
    )
    println(
        io, "  lambda_G = ", _fmt_num(r.lambda_g), ", lambda_A = ",
        _fmt_num(r.lambda_a), ", lag-1 autocorr = ",
        _fmt_num(r.lag1_autocorr; digits = 3)
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::QuasiExtinctionCDF)
    println(
        io, "QuasiExtinctionCDF (mu = ", _fmt_num(r.mu), ", sigma2 = ",
        _fmt_num(r.sigma2), ", n0 = ", _fmt_num(r.n0; digits = 2), ", nx = ",
        _fmt_num(r.nx; digits = 2), "):"
    )
    println(
        io, "  G(t=", _fmt_num(r.times[end]; digits = 1), ") = ",
        _fmt_num(r.probs[end]), ", ultimate G(Inf) = ", _fmt_num(r.ultimate_prob),
        ", E[T | ext] = ", _fmt_num(r.conditional_mean_time; digits = 2)
    )
    lo = r.lower
    hi = r.upper
    if lo !== nothing && hi !== nothing
        println(
            io, "  ", round(Int, 100 * r.conf), "% bootstrap band (n_boot = ", r.n_boot,
            ") at tmax: [", _fmt_num(lo[end]), ", ", _fmt_num(hi[end]), "]"
        )
    end
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::StateSpacePVAFit)
    println(
        io, "StateSpacePVAFit (:", r.method, ", ", r.n_obs, " observed / ",
        length(r.years), " time points, converged = ", r.converged, "):"
    )
    println(
        io, "  mu = ", _fmt_num(r.mu), " (SE ", _fmt_num(r.mu_se),
        "), sigma2_proc = ", _fmt_num(r.sigma2_proc), ", tau2_obs = ",
        _fmt_num(r.tau2_obs)
    )
    println(
        io, "  logLik = ", _fmt_num(r.loglik; digits = 3), ", AICc = ",
        _fmt_num(r.aicc; digits = 2), ", smoothed N_end = ",
        _fmt_num(r.smoothed_counts[end]; digits = 2)
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", m::StochasticPVAModel)
    S = size(m.U, 1)
    println(
        io, "StochasticPVAModel (", S, S == 1 ? " stage" : " stages",
        ", lambda_0 = ", _fmt_num(deterministic_growth_rate(m)),
        ", demo_stoch = ", m.demographic_stochasticity, "):"
    )
    println(
        io, "  DD = :", m.density_dependence,
        isfinite(m.carrying_capacity) ?
            " (K = " * _fmt_num(m.carrying_capacity; digits = 1) * ")" : "",
        ", Allee = :", m.allee_type,
        m.allee_threshold > 0 ? " (A = " * _fmt_num(m.allee_threshold; digits = 1) * ")" :
            "",
        ", p_cat = ", _fmt_num(m.catastrophe_prob; digits = 3)
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::PVAResult)
    println(
        io, "PVAResult (horizon = ", r.horizon, ", n_reps = ", r.n_reps, ", N0 = ",
        _fmt_num(sum(r.n0); digits = 1), ", nx = ",
        _fmt_num(r.quasi_extinction_threshold; digits = 1), "):"
    )
    println(
        io, "  P_ext(T) = ", _fmt_num(r.final_extinction_prob), " (",
        round(Int, 100 * r.conf), "% CI [", _fmt_num(r.final_extinction_ci[1]), ", ",
        _fmt_num(r.final_extinction_ci[2]), "]), r_s = ",
        _fmt_num(r.stochastic_growth_rate)
    )
    println(
        io, "  final mean N = ", _fmt_num(r.mean_abundance[end]; digits = 2),
        ", median N = ", _fmt_num(r.median_abundance[end]; digits = 2),
        ", mean T_ext = ", _fmt_num(r.mean_time_to_extinction; digits = 2)
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::ExtinctionRiskEstimate)
    println(
        io, "ExtinctionRiskEstimate (method = :", r.method, ", horizon = ", r.horizon,
        ", n_reps = ", r.n_reps, ", nx = ",
        _fmt_num(r.quasi_extinction_threshold; digits = 1), "):"
    )
    println(
        io, "  P_ext(T) = ", _fmt_num(r.final_extinction_prob; digits = 6),
        " (SE ", _fmt_num(r.final_extinction_se; digits = 6),
        ", sample_var = ", _fmt_num(r.sample_var[end]; digits = 6), ")"
    )
    if r.method === :forced_survival
        println(
            io, "  mean_rejections = ", _fmt_num(r.mean_rejections; digits = 3),
            ", roulette_terminations = ", r.roulette_terminations,
            " (floor = ", r.roulette_floor, ")"
        )
    end
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::MVPResult)
    println(
        io, "MVPResult (converged = ", r.converged, ", evaluations = ", r.evaluations,
        "):"
    )
    println(
        io, "  MVP = ", _fmt_num(r.mvp; digits = 2), " for P_ext(T=", r.horizon,
        ", nx=", _fmt_num(r.quasi_extinction_threshold; digits = 1), ") <= ",
        _fmt_num(r.max_ext_prob), " (achieved ", _fmt_num(r.extinction_prob), ")"
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::IUCNCriterionEResult)
    println(
        io, "IUCNCriterionEResult (category = :", r.category,
        isempty(r.criteria_string) ? "" : ", criteria = " * repr(r.criteria_string),
        ", gen_length = ", _fmt_num(r.generation_length; digits = 2), " yr):"
    )
    println(
        io, "  P(CR, ", _fmt_num(r.horizon_cr; digits = 1), " yr) = ",
        _fmt_num(r.prob_cr), ", P(EN, ", _fmt_num(r.horizon_en; digits = 1), " yr) = ",
        _fmt_num(r.prob_en), ", P(VU, 100 yr) = ", _fmt_num(r.prob_vu)
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::ReganStoppingResult)
    println(
        io, "ReganStoppingResult (n* = ", r.optimal_surveys,
        " consecutive zero surveys):"
    )
    println(
        io, "  threshold belief b* = ", _fmt_num(r.threshold_belief),
        ", P(erad | 0^n*) = ", _fmt_num(r.posterior_eradicated_at_stop)
    )
    println(
        io, "  expected cost = ", _fmt_num(r.expected_total_cost; digits = 2),
        " (survey ", _fmt_num(r.expected_survey_cost; digits = 2), " + escape ",
        _fmt_num(r.expected_escape_cost; digits = 2), ")"
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::RoutStoppingResult)
    println(
        io, "RoutStoppingResult (n* = ", r.required_surveys,
        " consecutive zero surveys for ", round(Int, 100 * r.target_confidence),
        "% confidence):"
    )
    println(
        io, "  P(erad | 0^n*) = ", _fmt_num(r.posterior_eradicated_at_stop),
        " (prior = ", _fmt_num(r.prior_extant), ", p_detect = ", _fmt_num(r.p_detect),
        ", p_persist = ", _fmt_num(r.p_persist), ")"
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::TranslocationResult)
    src = r.source
    println(
        io, "TranslocationResult (establishment = ", _fmt_num(r.establishment_prob),
        ", mean released = ", _fmt_num(r.total_released; digits = 2),
        src === nothing ? ", ex-situ source):" :
            ", mean harvested = " * _fmt_num(r.total_harvested; digits = 2) * "):"
    )
    println(
        io, "  P_ext(recipient) = ", _fmt_num(r.recipient.final_extinction_prob),
        src === nothing ? "" :
            ", P_ext(source) = " * _fmt_num(src.final_extinction_prob),
        ", P_ext(metapop) = ", _fmt_num(r.metapopulation_extinction_prob[end])
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::ExtinctionVortexResult)
    println(
        io, "ExtinctionVortexResult (horizon = ", r.vortex.horizon, ", n_reps = ",
        r.vortex.n_reps, "):"
    )
    println(
        io, "  P_ext(vortex) = ", _fmt_num(r.final_extinction_prob),
        ", P_ext(baseline) = ", _fmt_num(r.baseline_extinction_prob),
        ", acceleration = ", _fmt_num(r.vortex_acceleration_ratio; digits = 3), "x"
    )
    println(
        io, "  final mean N = ", _fmt_num(r.mean_abundance[end]; digits = 2),
        ", final mean F = ", _fmt_num(r.mean_inbreeding[end]), ", final mean Ne = ",
        _fmt_num(r.mean_ne[end]; digits = 2)
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::GeneticRescuePolicyResult)
    println(
        io, "GeneticRescuePolicyResult (horizon = ", r.rescued.horizon, ", n_reps = ",
        r.rescued.n_reps, ", mean events = ",
        _fmt_num(r.mean_rescue_events; digits = 2), "):"
    )
    println(
        io, "  P_ext: ", _fmt_num(r.baseline_extinction_prob), " -> ",
        _fmt_num(r.rescued_extinction_prob), " (reduction ",
        _fmt_num(r.extinction_prob_reduction), ")"
    )
    println(
        io, "  P_rec: ", _fmt_num(r.baseline_recovery_prob), " -> ",
        _fmt_num(r.rescued_recovery_prob), ", F reduction = ",
        _fmt_num(r.inbreeding_reduction)
    )
    return nothing
end
