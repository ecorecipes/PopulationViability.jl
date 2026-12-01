"""
    PopulationViabilityResilienceCoreExt

Compositional provenance (`derivation_events`, `derivation_ledger`) and extinction-risk
fidelity certificates (`coarsening_bound` returning `ResilienceCore.CoarseningBound` via
Dvoretzky–Kiefer–Wolfowitz, Hoeffding, Clopper–Pearson, and diffusion-approximation bounds)
bridging `PopulationViability.jl` to `ResilienceCore.jl`.
"""
module PopulationViabilityResilienceCoreExt

using PopulationViability: AssistedGeneFlowResult, DennisPVAFit, ExtinctionVortexResult,
                           GeneticRescuePolicyResult, IUCNCriterionEResult, MVPResult,
                           PVADomainError, PVAResult, QuasiExtinctionCDF,
                           ReganStoppingResult, RoutStoppingResult, StateSpacePVAFit,
                           TranslocationResult
using ResilienceCore: ResilienceCore, CoarseningBound, DerivationEvent, ModelLedger,
                      coarsening_bound, derivation_events, derivation_ledger

function _dkw_hoeffding_eps(n_reps::Int, confidence::Float64)
    δ = 1.0 - confidence
    return min(1.0, sqrt(log(2.0 / δ) / (2.0 * n_reps)))
end

function ResilienceCore.coarsening_bound(res::PVAResult; confidence::Real=res.conf,
                                         method::Symbol=:dkw,
                                         fine_model::Symbol=:true_stochastic_pva,
                                         coarse_model::Symbol=:monte_carlo_pva,
                                         note::AbstractString="")
    c = Float64(confidence)
    (isfinite(c) && 0.0 < c < 1.0) ||
        throw(PVADomainError(:confidence, confidence, "confidence must lie in (0, 1)"))
    method in (:dkw, :hoeffding, :clopper_pearson) ||
        throw(PVADomainError(:method, method,
                             "method must be :dkw, :hoeffding, or :clopper_pearson"))
    eb = if method === :clopper_pearson
        lo, hi = res.final_extinction_ci
        p = res.final_extinction_prob
        max(hi - p, p - lo)
    else
        _dkw_hoeffding_eps(res.n_reps, c)
    end
    tag = method === :clopper_pearson ? :clopper_pearson :
          (method === :hoeffding ? :hoeffding : :dkw)
    msg = isempty(note) ?
          "Monte Carlo extinction-CDF $(tag) error bound at $(round(100 * c; digits=1))% " *
          "confidence (n_reps=$(res.n_reps), horizon=$(res.horizon)): eps=$(round(eb; digits=6))" :
          String(note)
    witness = Dict{Symbol,Any}(:n_reps => res.n_reps,
                               :horizon => res.horizon,
                               :confidence => c,
                               :bound_method => tag,
                               :final_extinction_prob => res.final_extinction_prob,
                               :final_extinction_ci => res.final_extinction_ci)
    return coarsening_bound(fine_model, coarse_model, eb; metric=:tv, method=:surrogate,
                            witness, note=msg)
end

function ResilienceCore.coarsening_bound(mc::PVAResult, diff::QuasiExtinctionCDF;
                                         confidence::Real=mc.conf,
                                         fine_model::Symbol=:mechanistic_pva,
                                         coarse_model::Symbol=:diffusion_pva,
                                         note::AbstractString="")
    c = Float64(confidence)
    (isfinite(c) && 0.0 < c < 1.0) ||
        throw(PVADomainError(:confidence, confidence, "confidence must lie in (0, 1)"))
    max_gap = 0.0
    n_matched = 0
    for (i, t) in enumerate(diff.times)
        ti = round(Int, t)
        if abs(t - ti) <= 1e-9 && 0 <= ti <= mc.horizon
            gap = abs(mc.extinction_prob[ti + 1] - diff.probs[i])
            if gap > max_gap
                max_gap = gap
            end
            n_matched += 1
        end
    end
    n_matched >= 1 ||
        throw(PVADomainError(:times, diff.times,
                             "no overlapping integer horizons between PVAResult and QuasiExtinctionCDF"))
    dkw_eps = _dkw_hoeffding_eps(mc.n_reps, c)
    total_eb = min(1.0, max_gap + dkw_eps)
    msg = isempty(note) ?
          "Diffusion-approximation TV bound across $n_matched horizons: " *
          "sup|P_MC - G_diff|=$(round(max_gap; digits=4)) + DKW($(mc.n_reps))=$(round(dkw_eps; digits=4))" :
          String(note)
    witness = Dict{Symbol,Any}(:sup_empirical_gap => max_gap,
                               :dkw_mc_bound => dkw_eps,
                               :n_matched_horizons => n_matched,
                               :n_reps => mc.n_reps,
                               :confidence => c,
                               :diffusion_mu => diff.mu,
                               :diffusion_sigma2 => diff.sigma2)
    return coarsening_bound(fine_model, coarse_model, total_eb; metric=:tv,
                            method=:surrogate, witness, note=msg)
end

function ResilienceCore.coarsening_bound(cdf::QuasiExtinctionCDF;
                                         fine_model::Symbol=:true_diffusion_pva,
                                         coarse_model::Symbol=:estimated_diffusion_pva,
                                         note::AbstractString="")
    eb = if cdf.lower === nothing || cdf.upper === nothing
        0.0
    else
        m_hw = 0.0
        for i in eachindex(cdf.probs)
            hw = max(cdf.upper[i] - cdf.probs[i], cdf.probs[i] - cdf.lower[i])
            if hw > m_hw
                m_hw = hw
            end
        end
        clamp(m_hw, 0.0, 1.0)
    end
    msg = isempty(note) ?
          (cdf.lower === nothing ?
           "Exact analytical Dennis (1991) hitting-time CDF (mu=$(round(cdf.mu; digits=4)), sigma2=$(round(cdf.sigma2; digits=4)))" :
           "Parametric bootstrap worst-case $(round(100 * cdf.conf; digits=1))% half-width across $(length(cdf.times)) horizons (n_boot=$(cdf.n_boot))") :
          String(note)
    witness = Dict{Symbol,Any}(:mu => cdf.mu, :sigma2 => cdf.sigma2, :n0 => cdf.n0,
                               :nx => cdf.nx, :n_boot => cdf.n_boot, :conf => cdf.conf)
    return coarsening_bound(fine_model, coarse_model, eb; metric=:tv, method=:surrogate,
                            witness, note=msg)
end

function ResilienceCore.derivation_events(res::DennisPVAFit;
                                          model_name::Symbol=:dennis_pva)
    return DerivationEvent[DerivationEvent(:parameterize, model_name;
                                           inputs=Symbol[:census_counts],
                                           witness=Dict{Symbol,Any}(:mu => res.mu,
                                                                    :sigma2 => res.sigma2,
                                                                    :n_transitions =>
                                                                        res.n_transitions,
                                                                    :total_duration =>
                                                                        res.total_duration),
                                           verification=:checked_runtime,
                                           note="Dennis et al. (1991) count-based diffusion PVA (mu=$(round(res.mu; digits=4)), sigma2=$(round(res.sigma2; digits=4)))")]
end

function ResilienceCore.derivation_events(res::StateSpacePVAFit;
                                          model_name::Symbol=:state_space_pva)
    return DerivationEvent[DerivationEvent(:parameterize, model_name;
                                           inputs=Symbol[:census_counts],
                                           witness=Dict{Symbol,Any}(:method => res.method,
                                                                    :mu => res.mu,
                                                                    :sigma2_proc =>
                                                                        res.sigma2_proc,
                                                                    :tau2_obs =>
                                                                        res.tau2_obs,
                                                                    :loglik => res.loglik,
                                                                    :n_obs => res.n_obs,
                                                                    :converged =>
                                                                        res.converged),
                                           verification=:checked_runtime,
                                           note="Dennis et al. (2006) state-space PVA (method=:$(res.method), proc=$(round(res.sigma2_proc; digits=4)), obs=$(round(res.tau2_obs; digits=4)))")]
end

function ResilienceCore.derivation_events(res::QuasiExtinctionCDF;
                                          model_name::Symbol=:quasi_extinction_cdf)
    cb = coarsening_bound(res)
    return DerivationEvent[DerivationEvent(:derive, model_name;
                                           inputs=Symbol[:diffusion_parameters],
                                           witness=Dict{Symbol,Any}(:mu => res.mu,
                                                                    :sigma2 => res.sigma2,
                                                                    :n0 => res.n0,
                                                                    :nx => res.nx,
                                                                    :tmax => res.times[end],
                                                                    :p_tmax =>
                                                                        res.probs[end],
                                                                    :ultimate_prob =>
                                                                        res.ultimate_prob),
                                           verification=:checked_runtime,
                                           error_bound=cb.error_bound,
                                           note="Exact Inverse-Gaussian quasi-extinction CDF (G(T)=$(round(res.probs[end]; digits=4)), n_boot=$(res.n_boot))")]
end

function ResilienceCore.derivation_events(res::PVAResult;
                                          model_name::Symbol=:stochastic_pva)
    cb = coarsening_bound(res)
    return DerivationEvent[DerivationEvent(:approximate, :monte_carlo_sampling;
                                           inputs=Symbol[:mechanistic_pva_model],
                                           witness=cb.witness,
                                           verification=:checked_runtime,
                                           error_bound=cb.error_bound,
                                           note=cb.note),
                           DerivationEvent(:derive, model_name;
                                           inputs=Symbol[:monte_carlo_sampling],
                                           witness=Dict{Symbol,Any}(:horizon => res.horizon,
                                                                    :n_reps => res.n_reps,
                                                                    :final_extinction_prob =>
                                                                        res.final_extinction_prob,
                                                                    :stochastic_growth_rate =>
                                                                        res.stochastic_growth_rate),
                                           verification=:checked_runtime,
                                           note="Mechanistic stochastic PVA (P_ext($(res.horizon))=$(round(res.final_extinction_prob; digits=4)), n_reps=$(res.n_reps))")]
end

function ResilienceCore.derivation_events(res::MVPResult; model_name::Symbol=:mvp)
    return DerivationEvent[DerivationEvent(:derive, model_name;
                                           inputs=Symbol[:pva_model],
                                           witness=Dict{Symbol,Any}(:mvp => res.mvp,
                                                                    :max_ext_prob =>
                                                                        res.max_ext_prob,
                                                                    :achieved_ext_prob =>
                                                                        res.extinction_prob,
                                                                    :horizon => res.horizon,
                                                                    :converged =>
                                                                        res.converged,
                                                                    :evaluations =>
                                                                        res.evaluations),
                                           verification=:checked_runtime,
                                           note="Minimum Viable Population N_min=$(round(res.mvp; digits=2)) for P_ext($(res.horizon)) <= $(res.max_ext_prob)")]
end

function ResilienceCore.derivation_events(res::IUCNCriterionEResult;
                                          model_name::Symbol=:iucn_criterion_e)
    return DerivationEvent[DerivationEvent(:derive, model_name;
                                           inputs=Symbol[:extinction_risk_curve],
                                           witness=Dict{Symbol,Any}(:category =>
                                                                        res.category,
                                                                    :generation_length =>
                                                                        res.generation_length,
                                                                    :prob_cr => res.prob_cr,
                                                                    :prob_en => res.prob_en,
                                                                    :prob_vu => res.prob_vu),
                                           verification=:checked_runtime,
                                           note="IUCN Red List Criterion E assessment: :$(res.category) (gen=$(res.generation_length) yr)")]
end

function ResilienceCore.derivation_events(res::AssistedGeneFlowResult;
                                          model_name::Symbol=:assisted_gene_flow)
    cb = coarsening_bound(res.rescued)
    return DerivationEvent[DerivationEvent(:intervene, model_name;
                                           inputs=Symbol[:eco_evo_pva_model,
                                                         :migrant_schedule],
                                           witness=Dict{Symbol,Any}(:migrant_times =>
                                                                        res.migrant_times,
                                                                    :n_migrants =>
                                                                        res.n_migrants,
                                                                    :outbreeding_penalty =>
                                                                        res.outbreeding_penalty,
                                                                    :extinction_prob_reduction =>
                                                                        res.extinction_prob_reduction,
                                                                    :final_F_baseline =>
                                                                        res.final_inbreeding_baseline,
                                                                    :final_F_rescued =>
                                                                        res.final_inbreeding_rescued),
                                           verification=:checked_runtime,
                                           error_bound=cb.error_bound,
                                           note="Assisted gene flow reduced P_ext by $(round(res.extinction_prob_reduction; digits=4))")]
end

function ResilienceCore.derivation_events(res::TranslocationResult;
                                          model_name::Symbol=:translocation)
    cb = coarsening_bound(res.recipient)
    return DerivationEvent[DerivationEvent(:intervene, model_name;
                                           inputs=Symbol[:source_population,
                                                         :recipient_population],
                                           witness=Dict{Symbol,Any}(:establishment_prob =>
                                                                        res.establishment_prob,
                                                                    :total_released =>
                                                                        res.total_released,
                                                                    :total_harvested =>
                                                                        res.total_harvested,
                                                                    :acclimation_survival =>
                                                                        res.acclimation_survival,
                                                                    :headstart_survival_boost =>
                                                                        res.headstart_survival_boost,
                                                                    :metapop_ext_prob =>
                                                                        res.metapopulation_extinction_prob[end]),
                                           verification=:checked_runtime,
                                           error_bound=cb.error_bound,
                                           note="Translocation simulation (establishment=$(round(res.establishment_prob; digits=4)), metapop P_ext=$(round(res.metapopulation_extinction_prob[end]; digits=4)))")]
end

function ResilienceCore.derivation_events(res::ReganStoppingResult;
                                          model_name::Symbol=:regan_stopping_rule)
    return DerivationEvent[DerivationEvent(:derive, model_name;
                                           inputs=Symbol[:prior_extant, :p_detect,
                                                         :survey_cost, :damage_cost],
                                           witness=Dict{Symbol,Any}(:optimal_surveys =>
                                                                        res.optimal_surveys,
                                                                    :threshold_belief =>
                                                                        res.threshold_belief,
                                                                    :expected_total_cost =>
                                                                        res.expected_total_cost,
                                                                    :posterior_eradicated =>
                                                                        res.posterior_eradicated_at_stop),
                                           verification=:checked_runtime,
                                           error_bound=0.0,
                                           note="Regan et al. (2006) exact optimal eradication stop n*=$(res.optimal_surveys) surveys")]
end

function ResilienceCore.derivation_events(res::RoutStoppingResult;
                                          model_name::Symbol=:rout_stopping_rule)
    return DerivationEvent[DerivationEvent(:derive, model_name;
                                           inputs=Symbol[:prior_extant, :p_detect,
                                                         :p_persist],
                                           witness=Dict{Symbol,Any}(:required_surveys =>
                                                                        res.required_surveys,
                                                                    :target_confidence =>
                                                                        res.target_confidence,
                                                                    :posterior_eradicated =>
                                                                        res.posterior_eradicated_at_stop,
                                                                    :p_detect =>
                                                                        res.p_detect,
                                                                    :p_persist =>
                                                                        res.p_persist),
                                           verification=:checked_runtime,
                                           error_bound=0.0,
                                           note="Rout et al. (2009/2014) Bayesian eradication stop n*=$(res.required_surveys) surveys (P(erad)=$(round(res.posterior_eradicated_at_stop; digits=4)))")]
end

function ResilienceCore.derivation_events(res::ExtinctionVortexResult;
                                          model_name::Symbol=:extinction_vortex)
    cb = coarsening_bound(res.vortex)
    return DerivationEvent[DerivationEvent(:derive, model_name;
                                           inputs=Symbol[:mechanistic_pva_model,
                                                         :genetic_coupling],
                                           witness=Dict{Symbol,Any}(:final_extinction_prob =>
                                                                        res.final_extinction_prob,
                                                                    :baseline_extinction_prob =>
                                                                        res.baseline_extinction_prob,
                                                                    :vortex_acceleration_ratio =>
                                                                        res.vortex_acceleration_ratio,
                                                                    :final_inbreeding =>
                                                                        res.mean_inbreeding[end]),
                                           verification=:checked_runtime,
                                           error_bound=cb.error_bound,
                                           note="Extinction vortex P_ext=$(round(res.final_extinction_prob; digits=4)) vs baseline $(round(res.baseline_extinction_prob; digits=4))")]
end

function ResilienceCore.derivation_events(res::GeneticRescuePolicyResult;
                                          model_name::Symbol=:genetic_rescue_policy)
    cb = coarsening_bound(res.rescued)
    return DerivationEvent[DerivationEvent(:intervene, model_name;
                                           inputs=Symbol[:mechanistic_pva_model,
                                                         :genetic_coupling,
                                                         :rescue_policy],
                                           witness=Dict{Symbol,Any}(:baseline_extinction_prob =>
                                                                        res.baseline_extinction_prob,
                                                                    :rescued_extinction_prob =>
                                                                        res.rescued_extinction_prob,
                                                                    :extinction_prob_reduction =>
                                                                        res.extinction_prob_reduction,
                                                                    :rescued_recovery_prob =>
                                                                        res.rescued_recovery_prob,
                                                                    :inbreeding_reduction =>
                                                                        res.inbreeding_reduction,
                                                                    :mean_rescue_events =>
                                                                        res.mean_rescue_events),
                                           verification=:checked_runtime,
                                           error_bound=cb.error_bound,
                                           note="Genetic rescue reduced P_ext by $(round(res.extinction_prob_reduction; digits=4)) (recovery=$(round(res.rescued_recovery_prob; digits=4)))")]
end

const _LEDGER_TYPES = Union{AssistedGeneFlowResult,DennisPVAFit,ExtinctionVortexResult,
                            GeneticRescuePolicyResult,IUCNCriterionEResult,MVPResult,
                            PVAResult,QuasiExtinctionCDF,ReganStoppingResult,
                            RoutStoppingResult,StateSpacePVAFit,TranslocationResult}

function ResilienceCore.derivation_ledger(res::_LEDGER_TYPES;
                                          model_name::Symbol=nameof(typeof(res)))
    evs = derivation_events(res; model_name)
    meta = Dict{Symbol,Any}(:result_type => nameof(typeof(res)),
                            :package => :PopulationViability)
    return ModelLedger(model_name, evs, meta)
end

end # module PopulationViabilityResilienceCoreExt
