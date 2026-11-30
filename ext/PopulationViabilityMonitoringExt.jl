"""
    PopulationViabilityMonitoringExt

Weak-dependency extension bridging `EcologicalMonitoring.jl` imperfect-detection occupancy
models (`OccupancyModel`, `DynamicOccupancyModel`, `MultiscaleOccupancyModel`) directly
into `PopulationViability.jl` invasive-species eradication stopping rules (Regan et al.
2006; Rout et al. 2009/2014).
"""
module PopulationViabilityMonitoringExt

using EcologicalMonitoring: DynamicOccupancyModel, MultiscaleOccupancyModel, OccupancyModel
using PopulationViability: PVADomainError, regan_stopping_rule, rout_stopping_rule
using Statistics: mean

@inline function _multi_visit_detect(p_visit::Real, visits_per_survey::Int)
    pv = clamp(Float64(p_visit), 0.0, 1.0)
    return visits_per_survey == 1 ? pv : 1.0 - (1.0 - pv)^visits_per_survey
end

function _extract_occupancy_params(occ::OccupancyModel, prior_extant, p_persist,
                                   site_index, visits_per_survey::Int)
    S = length(occ.psi_hat)
    if site_index !== nothing
        si = Int(site_index)
        (1 <= si <= S) ||
            throw(PVADomainError(:site_index, site_index, "site_index must lie in 1:$S"))
        p_visit = mean(view(occ.p_hat, si, :))
        psi_val = occ.conditional_occupancy[si]
    else
        p_visit = occ.mean_p
        psi_val = occ.mean_psi
    end
    p_det = _multi_visit_detect(p_visit, visits_per_survey)
    prior = prior_extant === nothing ? clamp(psi_val, 1e-9, 1.0 - 1e-9) :
            Float64(prior_extant)
    persist = p_persist === nothing ? 1.0 : Float64(p_persist)
    return prior, p_det, persist
end

function _extract_occupancy_params(occ::DynamicOccupancyModel, prior_extant, p_persist,
                                   site_index, visits_per_survey::Int)
    p_visit = occ.p[end]
    p_det = _multi_visit_detect(p_visit, visits_per_survey)
    prior = prior_extant === nothing ? clamp(occ.psi_t[end], 1e-9, 1.0 - 1e-9) :
            Float64(prior_extant)
    # Local persistence probability 1 - epsilon from MacKenzie et al. (2003) dynamic occupancy
    persist = p_persist === nothing ? clamp(1.0 - occ.epsilon[end], 1e-9, 1.0) :
              Float64(p_persist)
    return prior, p_det, persist
end

function _extract_occupancy_params(occ::MultiscaleOccupancyModel, prior_extant, p_persist,
                                   site_index, visits_per_survey::Int)
    p_det = _multi_visit_detect(occ.p_site, visits_per_survey)
    psi_val = site_index === nothing ? occ.psi : occ.conditional_occupancy[Int(site_index)]
    prior = prior_extant === nothing ? clamp(psi_val, 1e-9, 1.0 - 1e-9) :
            Float64(prior_extant)
    persist = p_persist === nothing ? 1.0 : Float64(p_persist)
    return prior, p_det, persist
end

function _extract_occupancy_params(params::NamedTuple, prior_extant, p_persist,
                                   site_index, visits_per_survey::Int)
    (haskey(params, :psi) && haskey(params, :p)) ||
        throw(PVADomainError(:occ_fit, params,
                             "NamedTuple input must contain :psi and :p fields"))
    p_det = _multi_visit_detect(params.p, visits_per_survey)
    prior = prior_extant === nothing ? Float64(params.psi) : Float64(prior_extant)
    persist = if p_persist !== nothing
        Float64(p_persist)
    elseif haskey(params, :p_persist)
        Float64(params.p_persist)
    elseif haskey(params, :epsilon)
        1.0 - Float64(params.epsilon)
    else
        1.0
    end
    return prior, p_det, persist
end

function _eradication_stopping_from_occupancy(occ_fit; rule::Symbol=:rout,
                                              prior_extant=nothing, p_persist=nothing,
                                              target_confidence::Real=0.95,
                                              survey_cost=nothing, damage_cost=nothing,
                                              discount::Real=0.0, site_index=nothing,
                                              visits_per_survey::Integer=1,
                                              max_surveys::Integer=10_000)
    rule in (:rout, :regan) ||
        throw(PVADomainError(:rule, rule, "rule must be :rout or :regan"))
    K = Int(visits_per_survey)
    K >= 1 ||
        throw(PVADomainError(:visits_per_survey, visits_per_survey,
                             "visits_per_survey must be >= 1"))
    prior, p_det, persist = _extract_occupancy_params(occ_fit, prior_extant, p_persist,
                                                      site_index, K)
    if rule === :rout
        return rout_stopping_rule(prior, p_det, persist; target_confidence, max_surveys)
    else
        (survey_cost !== nothing && damage_cost !== nothing) ||
            throw(PVADomainError(:survey_cost, (survey_cost, damage_cost),
                                 "rule = :regan requires both survey_cost and damage_cost keyword arguments"))
        return regan_stopping_rule(prior, p_det, survey_cost, damage_cost; discount)
    end
end

end # module PopulationViabilityMonitoringExt
