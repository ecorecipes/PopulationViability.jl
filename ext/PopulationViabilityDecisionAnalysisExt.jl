"""
    PopulationViabilityDecisionAnalysisExt

Weak-dependency extension bridging `PopulationViability.jl` and `DecisionAnalysis.jl`:
provides `PVAUtil <: EcologicalInterfaces.AbstractUtility`, `pva_decision_problem`, and
`translocation_decision_problem`.
"""
module PopulationViabilityDecisionAnalysisExt

using DecisionAnalysis: DecisionAnalysis, DecisionProblem, SampleBelief, outcomes,
    payoff_table
using EcologicalInterfaces: AbstractUtility
using PopulationViability: PVADomainError, PVAScenarioProblem, TranslocationScenarioProblem

"""
    PVAUtil <: EcologicalInterfaces.AbstractUtility

Typed population viability utility mapping an outcome `NamedTuple` (produced by
[`PVAScenarioProblem`](@ref) or [`TranslocationScenarioProblem`](@ref)) to a scalar
objective in `DecisionAnalysis.jl`. Construct via [`pva_utility`](@ref).
"""
struct PVAUtil{F} <: AbstractUtility
    metric::Symbol
    weights::Union{Nothing, Vector{Pair{Symbol, Float64}}}
    fn::F
    scale::Float64
    benefit_key::Symbol
    benefit_weight::Float64
    cost_weight::Float64
end

function (u::PVAUtil)(o::NamedTuple)
    if u.metric === :custom
        return u.scale * Float64(u.fn(o))
    elseif u.metric === :weighted
        ws = u.weights
        ws === nothing &&
            throw(
            PVADomainError(
                :weights, nothing,
                "PVAUtil with metric = :weighted requires weights"
            )
        )
        acc = 0.0
        for (k, w) in ws
            haskey(o, k) ||
                throw(
                PVADomainError(
                    :outcome, k,
                    "outcome tuple missing required metric :$k (available: $(keys(o)))"
                )
            )
            acc += w * Float64(o[k])
        end
        return u.scale * acc
    elseif u.metric === :net_benefit
        haskey(o, u.benefit_key) ||
            throw(
            PVADomainError(
                :outcome, u.benefit_key,
                "outcome tuple missing benefit metric :$(u.benefit_key)"
            )
        )
        cost_val = haskey(o, :cost) ? Float64(o.cost) : 0.0
        return u.scale * (
            u.benefit_weight * Float64(o[u.benefit_key]) -
                u.cost_weight * cost_val
        )
    elseif u.metric === :extinction_risk
        haskey(o, :extinction_risk) ||
            throw(
            PVADomainError(
                :outcome, :extinction_risk,
                "outcome tuple missing :extinction_risk"
            )
        )
        return -u.scale * Float64(o.extinction_risk)
    elseif u.metric === :extinction_risk_conditional
        haskey(o, :extinction_risk_conditional) ||
            throw(
            PVADomainError(
                :outcome, :extinction_risk_conditional,
                "outcome tuple missing :extinction_risk_conditional (set risk_estimator = :forced_survival, :last_step, or :pgf on PVAScenarioProblem)"
            )
        )
        return -u.scale * Float64(o.extinction_risk_conditional)
    else
        haskey(o, u.metric) ||
            throw(
            PVADomainError(
                :outcome, u.metric,
                "outcome tuple missing metric :$(u.metric) (available: $(keys(o)))"
            )
        )
        return u.scale * Float64(o[u.metric])
    end
end

function Base.show(io::IO, u::PVAUtil)
    print(io, "PVAUtil(:", u.metric)
    u.scale == 1.0 || print(io, ", scale=", u.scale)
    print(io, ")")
    return nothing
end

function _pva_utility(
        metric::Symbol = :persistence; weights = nothing, fn = nothing,
        scale::Real = 1.0, benefit_key::Symbol = :persistence,
        benefit_weight::Real = 1.0, cost_weight::Real = 1.0
    )
    sc = Float64(scale)
    (isfinite(sc) && sc > 0.0) ||
        throw(PVADomainError(:scale, scale, "utility scale must be finite and > 0"))
    bw = Float64(benefit_weight)
    cw = Float64(cost_weight)
    isfinite(bw) ||
        throw(
        PVADomainError(
            :benefit_weight, benefit_weight,
            "benefit_weight must be finite"
        )
    )
    (isfinite(cw) && cw >= 0.0) ||
        throw(
        PVADomainError(
            :cost_weight, cost_weight,
            "cost_weight must be finite and >= 0"
        )
    )
    if metric === :custom
        fn === nothing &&
            throw(ArgumentError("metric = :custom requires keyword argument `fn`"))
        return PVAUtil(:custom, nothing, fn, sc, benefit_key, bw, cw)
    elseif metric === :weighted
        weights === nothing &&
            throw(ArgumentError("metric = :weighted requires keyword argument `weights`"))
        pairs_vec = Pair{Symbol, Float64}[]
        for (k, v) in pairs(weights)
            fv = Float64(v)
            isfinite(fv) || throw(PVADomainError(:weights, v, "weights must be finite"))
            push!(pairs_vec, Symbol(k) => fv)
        end
        isempty(pairs_vec) &&
            throw(ArgumentError("weights must contain at least one metric => weight pair"))
        return PVAUtil(:weighted, pairs_vec, nothing, sc, benefit_key, bw, cw)
    else
        return PVAUtil(metric, nothing, nothing, sc, benefit_key, bw, cw)
    end
end

function _normalize_actions(actions)
    if actions isa AbstractVector{<:Pair}
        return [Symbol(first(p)) => last(p) for p in actions]
    elseif actions isa NamedTuple
        return [Symbol(k) => v for (k, v) in pairs(actions)]
    elseif actions isa AbstractDict
        return [Symbol(k) => v for (k, v) in pairs(actions)]
    else
        return [Symbol(a) => a for a in actions]
    end
end

function _build_decision_problem(
        prob, actions; draws = nothing, utility::AbstractUtility,
        replicates::Integer = 1, seed::Integer = 1, baseline = nothing,
        feasible = nothing
    )
    act_pairs = _normalize_actions(actions)
    belief = if draws === nothing
        SampleBelief([prob.parameters])
    elseif draws isa SampleBelief
        draws
    else
        SampleBelief(draws)
    end
    tbl = outcomes(
        prob, act_pairs, belief; replicates = Int(replicates), seed = Int(seed),
        on_error = :throw
    )
    payoff = payoff_table(tbl, utility)
    base_sym = baseline === nothing ? first(payoff.actions) : Symbol(baseline)
    return DecisionProblem(payoff, SampleBelief(tbl); feasible, baseline = base_sym)
end

function _pva_decision_problem(
        prob::PVAScenarioProblem, actions; draws = nothing,
        utility::AbstractUtility = prob.risk_estimator === :indicator ?
            _pva_utility(:persistence) : _pva_utility(:persistence_conditional),
        replicates::Integer = 1, seed::Integer = 1, baseline = nothing,
        feasible = nothing
    )
    return _build_decision_problem(
        prob, actions; draws, utility, replicates, seed,
        baseline, feasible
    )
end

function _translocation_decision_problem(
        prob::TranslocationScenarioProblem, actions;
        draws = nothing,
        utility::AbstractUtility = _pva_utility(:metapopulation_persistence),
        replicates::Integer = 1, seed::Integer = 1,
        baseline = nothing, feasible = nothing
    )
    return _build_decision_problem(
        prob, actions; draws, utility, replicates, seed,
        baseline, feasible
    )
end

end # module PopulationViabilityDecisionAnalysisExt
