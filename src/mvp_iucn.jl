# Minimum Viable Population (MVP) via monotone Common Random Numbers bisection
# and quantitative IUCN Red List Criterion E assessment (v3.1).

# ==============================================================================
# 1. Minimum Viable Population (MVP)
# ==============================================================================

"""
    MVPResult

Result of a Minimum Viable Population search ([`minimum_viable_population`](@ref)) finding
the smallest initial population size ``N_{\\min}`` achieving quasi-extinction risk
``P_{\\text{ext}}(T \\mid N_{\\min}) \\le \\alpha`` over horizon ``T``.

# Fields
- `mvp::Float64`: minimum viable initial total population size.
- `extinction_prob::Float64`: quasi-extinction probability at `mvp`.
- `extinction_ci::Tuple{Float64,Float64}`: confidence interval on extinction probability
  at `mvp` (exact Clopper–Pearson for mechanistic PVA; `(p, p)` for analytical diffusion).
- `max_ext_prob::Float64`: target maximum allowable extinction probability ``\\alpha``.
- `horizon::Int`: assessment time horizon ``T``.
- `quasi_extinction_threshold::Float64`: quasi-extinction threshold ``N_x``.
- `converged::Bool`: `true` if a feasible `mvp` satisfying ``P_{\\text{ext}} \\le \\alpha``
  was found within the search bracket.
- `evaluations::Int`: number of PVA evaluations performed during bracketing and bisection.
- `stage_vector::Vector{Float64}`: initial stage vector corresponding to `mvp`.
"""
struct MVPResult
    mvp::Float64
    extinction_prob::Float64
    extinction_ci::Tuple{Float64, Float64}
    max_ext_prob::Float64
    horizon::Int
    quasi_extinction_threshold::Float64
    converged::Bool
    evaluations::Int
    stage_vector::Vector{Float64}
end

function _mvp_stage_vector(
        N::Real, model::StochasticPVAModel,
        stage_proportions::Union{Nothing, Vector{Float64}}
    )
    props = stage_proportions === nothing ? model.stable_dist : stage_proportions
    return Float64(N) .* props
end

"""
    minimum_viable_population(model::Union{StochasticPVAModel,EcoEvoPVAModel};
                              max_ext_prob=0.05, horizon=100,
                              quasi_extinction_threshold=1, n_reps=1000,
                              n_min=nothing, n_max=10_000, max_expand=6,
                              stage_proportions=nothing, seed=1, conf=0.95) -> MVPResult
    minimum_viable_population(fit::Union{DennisPVAFit,StateSpacePVAFit};
                              max_ext_prob=0.05, horizon=100,
                              quasi_extinction_threshold=1) -> MVPResult
    minimum_viable_population(mu::Real, sigma2::Real;
                              max_ext_prob=0.05, horizon=100,
                              quasi_extinction_threshold=1) -> MVPResult

Determine the smallest initial total population size ``N_{\\min}`` such that cumulative
quasi-extinction probability over `horizon` time steps does not exceed `max_ext_prob`
(e.g., ``\\le 5\\%`` over 100 years; cf. Shaffer 1981's classic 99% persistence over 1,000 years).

- For mechanistic [`StochasticPVAModel`](@ref) and [`EcoEvoPVAModel`](@ref) models, uses
  monotone integer bisection under Common Random Numbers (`seed`) so stochastic evaluation
  noise is tightly aligned across candidate initial sizes.
- For count-based diffusion fits ([`DennisPVAFit`](@ref), [`StateSpacePVAFit`](@ref), or
  `(mu, sigma2)`), solves ``G(T \\mid \\mu, \\sigma^2, \\ln(N_0 / N_x)) = \\alpha`` to
  machine precision via monotone bisection in log-distance ``d = \\ln(N_0 / N_x)``.
"""
function minimum_viable_population(
        model::Union{StochasticPVAModel, EcoEvoPVAModel};
        max_ext_prob::Real = 0.05, horizon::Integer = 100,
        quasi_extinction_threshold::Real = 1,
        n_reps::Integer = 1000,
        n_min::Union{Nothing, Integer} = nothing,
        n_max::Integer = 10_000, max_expand::Integer = 6,
        stage_proportions::Union{Nothing, AbstractVector{<:Real}} = nothing,
        seed::Integer = 1, conf::Real = 0.95
    )
    α = _check_prob(max_ext_prob, :max_ext_prob; strict_lower = true, strict_upper = true)
    H = Int(horizon)
    H >= 1 || throw(PVADomainError(:horizon, horizon, "horizon must be >= 1"))
    nx = _check_nonneg(quasi_extinction_threshold, :quasi_extinction_threshold)
    R = Int(n_reps)
    R >= 1 || throw(PVADomainError(:n_reps, n_reps, "n_reps must be >= 1"))
    c = _check_conf(conf)
    demo = model isa EcoEvoPVAModel ? model.demography : model
    S = size(demo.U, 1)

    props = if stage_proportions === nothing
        nothing
    else
        length(stage_proportions) == S ||
            throw(
            PVADomainError(
                :stage_proportions, length(stage_proportions),
                "stage_proportions length must equal n_stages = $S"
            )
        )
        pv = collect(Float64, stage_proportions)
        (all(x -> isfinite(x) && x >= 0.0, pv) && sum(pv) > 0.0) ||
            throw(
            PVADomainError(
                :stage_proportions, stage_proportions,
                "stage_proportions must be nonnegative with positive sum"
            )
        )
        pv ./ sum(pv)
    end

    lo = n_min === nothing ? max(1, floor(Int, nx) + 1) : Int(n_min)
    lo >= 1 || throw(PVADomainError(:n_min, n_min, "n_min must be >= 1"))
    hi = max(lo, Int(n_max))
    seed_u = UInt64(abs(Int(seed)) + 1)

    evals = 0
    # Evaluate at lo
    vec_lo = _mvp_stage_vector(lo, demo, props)
    res_lo = simulate_pva(
        model; n0 = vec_lo, horizon = H, n_reps = R,
        quasi_extinction_threshold = nx, conf = c, rng = Xoshiro(seed_u)
    )
    evals += 1
    if res_lo.final_extinction_prob <= α
        return MVPResult(
            Float64(lo), res_lo.final_extinction_prob,
            res_lo.final_extinction_ci, α, H, nx, true, evals, res_lo.n0
        )
    end

    # Bracket feasible upper bound hi (doubling up to max_expand times)
    vec_hi = _mvp_stage_vector(hi, demo, props)
    res_hi = simulate_pva(
        model; n0 = vec_hi, horizon = H, n_reps = R,
        quasi_extinction_threshold = nx, conf = c, rng = Xoshiro(seed_u)
    )
    evals += 1
    expands = 0
    while res_hi.final_extinction_prob > α && expands < Int(max_expand)
        lo = hi
        hi = hi * 2
        vec_hi = _mvp_stage_vector(hi, demo, props)
        res_hi = simulate_pva(
            model; n0 = vec_hi, horizon = H, n_reps = R,
            quasi_extinction_threshold = nx, conf = c, rng = Xoshiro(seed_u)
        )
        evals += 1
        expands += 1
    end
    if res_hi.final_extinction_prob > α
        return MVPResult(
            Float64(hi), res_hi.final_extinction_prob,
            res_hi.final_extinction_ci, α, H, nx, false, evals, res_hi.n0
        )
    end

    # Monotone integer bisection on (lo, hi] where lo is infeasible and hi is feasible
    best_N = hi
    best_res = res_hi
    while hi - lo > 1
        mid = lo + fld(hi - lo, 2)
        vec_mid = _mvp_stage_vector(mid, demo, props)
        res_mid = simulate_pva(
            model; n0 = vec_mid, horizon = H, n_reps = R,
            quasi_extinction_threshold = nx, conf = c, rng = Xoshiro(seed_u)
        )
        evals += 1
        if res_mid.final_extinction_prob <= α
            hi = mid
            best_N = mid
            best_res = res_mid
        else
            lo = mid
        end
    end

    return MVPResult(
        Float64(best_N), best_res.final_extinction_prob,
        best_res.final_extinction_ci, α, H, nx, true, evals, best_res.n0
    )
end

function minimum_viable_population(
        mu::Real, sigma2::Real; max_ext_prob::Real = 0.05,
        horizon::Integer = 100,
        quasi_extinction_threshold::Real = 1.0
    )
    μ = Float64(mu)
    isfinite(μ) || throw(PVADomainError(:mu, mu, "drift mu must be finite"))
    σ2 = _check_nonneg(sigma2, :sigma2)
    α = _check_prob(max_ext_prob, :max_ext_prob; strict_lower = true, strict_upper = true)
    H = Int(horizon)
    H >= 1 || throw(PVADomainError(:horizon, horizon, "horizon must be >= 1"))
    nx = _check_pos(quasi_extinction_threshold, :quasi_extinction_threshold)

    if σ2 == 0.0
        n_star = μ < 0.0 ? nx * exp(-μ * H) : nx
        p_star = quasi_extinction_prob(μ, σ2, n_star, nx, H)
        return MVPResult(
            n_star, p_star, (p_star, p_star), α, H, nx, true, 1,
            Float64[n_star]
        )
    end

    # Bisection on d = ln(N0 / nx) > 0 since G(H | μ, σ2, d) is strictly decreasing in d
    lo = 0.0
    hi = max(1.0, abs(μ) * H + 4.0 * sqrt(σ2 * H))
    evals = 1
    while quasi_extinction_prob(μ, σ2, nx * exp(hi), nx, H) > α && hi < 500.0
        hi *= 2.0
        evals += 1
    end
    p_hi = quasi_extinction_prob(μ, σ2, nx * exp(hi), nx, H)
    if p_hi > α
        n_hi = nx * exp(hi)
        return MVPResult(n_hi, p_hi, (p_hi, p_hi), α, H, nx, false, evals, Float64[n_hi])
    end

    for _ in 1:80
        mid = 0.5 * (lo + hi)
        pm = quasi_extinction_prob(μ, σ2, nx * exp(mid), nx, H)
        evals += 1
        if pm <= α
            hi = mid
        else
            lo = mid
        end
        if hi - lo <= 1.0e-12
            break
        end
    end
    n_star = nx * exp(hi)
    p_star = quasi_extinction_prob(μ, σ2, n_star, nx, H)
    return MVPResult(
        n_star, p_star, (p_star, p_star), α, H, nx, true, evals,
        Float64[n_star]
    )
end

function minimum_viable_population(
        fit::DennisPVAFit; max_ext_prob::Real = 0.05,
        horizon::Integer = 100,
        quasi_extinction_threshold::Real = 1.0
    )
    return minimum_viable_population(
        fit.mu, fit.sigma2; max_ext_prob, horizon,
        quasi_extinction_threshold
    )
end

function minimum_viable_population(
        fit::StateSpacePVAFit; max_ext_prob::Real = 0.05,
        horizon::Integer = 100,
        quasi_extinction_threshold::Real = 1.0
    )
    return minimum_viable_population(
        fit.mu, fit.sigma2_proc; max_ext_prob, horizon,
        quasi_extinction_threshold
    )
end

# ==============================================================================
# 2. IUCN Red List Criterion E (Quantitative Analysis, v3.1)
# ==============================================================================

"""
    IUCNCriterionEResult

Quantitative IUCN Red List Criterion E (v3.1) extinction-risk assessment:

- **Critically Endangered (`:CR`)**: ``P_{\\text{ext}}(T_{\\text{CR}}) \\ge 0.50`` within
  ``T_{\\text{CR}} = \\min(100, \\max(10, 3 g))`` years.
- **Endangered (`:EN`)**: ``P_{\\text{ext}}(T_{\\text{EN}}) \\ge 0.20`` within
  ``T_{\\text{EN}} = \\min(100, \\max(20, 5 g))`` years.
- **Vulnerable (`:VU`)**: ``P_{\\text{ext}}(100) \\ge 0.10`` within 100 years.
- **Least Concern (`:LC`)**: below all quantitative Criterion E thresholds.
"""
struct IUCNCriterionEResult
    category::Symbol
    generation_length::Float64
    horizon_cr::Float64
    horizon_en::Float64
    horizon_vu::Float64
    prob_cr::Float64
    prob_en::Float64
    prob_vu::Float64
    criteria_string::String
end

function _iucn_e_horizons(generation_length::Real)
    g = _check_pos(generation_length, :generation_length)
    t_cr = min(100.0, max(10.0, 3.0 * g))
    t_en = min(100.0, max(20.0, 5.0 * g))
    t_vu = 100.0
    return g, t_cr, t_en, t_vu
end

"""
    iucn_criterion_e(prob_cr, prob_en, prob_vu; generation_length=1.0) -> IUCNCriterionEResult
    iucn_criterion_e(pva::PVAResult; generation_length=1.0) -> IUCNCriterionEResult
    iucn_criterion_e(est::ExtinctionRiskEstimate; generation_length=1.0) -> IUCNCriterionEResult
    iucn_criterion_e(cdf::QuasiExtinctionCDF; generation_length=1.0) -> IUCNCriterionEResult
    iucn_criterion_e(fit::Union{DennisPVAFit,StateSpacePVAFit};
                     generation_length=1.0, n0=..., nx=1.0) -> IUCNCriterionEResult
    iucn_criterion_e(model::Union{StochasticPVAModel,EcoEvoPVAModel};
                     n0, generation_length=1.0, n_reps=1000,
                     quasi_extinction_threshold=1, rng=Xoshiro(1)) -> IUCNCriterionEResult

Evaluate IUCN Red List Criterion E (v3.1) quantitative extinction-risk category (`:CR`,
`:EN`, `:VU`, or `:LC`) for a species with generation length `generation_length` (years).
"""
function iucn_criterion_e(
        prob_cr::Real, prob_en::Real, prob_vu::Real;
        generation_length::Real = 1.0
    )
    g, t_cr, t_en, t_vu = _iucn_e_horizons(generation_length)
    p_cr = _check_prob(prob_cr, :prob_cr)
    p_en = _check_prob(prob_en, :prob_en)
    p_vu = _check_prob(prob_vu, :prob_vu)
    cat = if p_cr >= 0.5
        :CR
    elseif p_en >= 0.2
        :EN
    elseif p_vu >= 0.1
        :VU
    else
        :LC
    end
    crit = cat === :LC ? "" : "E"
    return IUCNCriterionEResult(cat, g, t_cr, t_en, t_vu, p_cr, p_en, p_vu, crit)
end

function _iucn_criterion_e_curve(
        ext_prob::Vector{Float64}, horizon::Int, generation_length::Real,
        type_label::AbstractString
    )
    g, t_cr, t_en, t_vu = _iucn_e_horizons(generation_length)
    idx_cr = ceil(Int, t_cr) + 1
    idx_en = ceil(Int, t_en) + 1
    idx_vu = ceil(Int, t_vu) + 1
    n_t = length(ext_prob)
    if idx_cr <= n_t && ext_prob[idx_cr] >= 0.5
        p_cr = ext_prob[idx_cr]
        p_en = idx_en <= n_t ? ext_prob[idx_en] : NaN
        p_vu = idx_vu <= n_t ? ext_prob[idx_vu] : NaN
        return IUCNCriterionEResult(:CR, g, t_cr, t_en, t_vu, p_cr, p_en, p_vu, "E")
    end
    if idx_en <= n_t && ext_prob[idx_en] >= 0.2
        p_cr = ext_prob[idx_cr]
        p_en = ext_prob[idx_en]
        p_vu = idx_vu <= n_t ? ext_prob[idx_vu] : NaN
        return IUCNCriterionEResult(:EN, g, t_cr, t_en, t_vu, p_cr, p_en, p_vu, "E")
    end
    n_t >= idx_vu ||
        throw(
        PVADomainError(
            :horizon, horizon,
            "$(type_label) horizon must be >= 100 years to evaluate IUCN Criterion E (VU requires 100-year horizon)"
        )
    )
    return iucn_criterion_e(
        ext_prob[idx_cr], ext_prob[idx_en], ext_prob[idx_vu]; generation_length = g
    )
end

function iucn_criterion_e(pva::PVAResult; generation_length::Real = 1.0)
    return _iucn_criterion_e_curve(
        pva.extinction_prob, pva.horizon, generation_length, "PVAResult"
    )
end

function iucn_criterion_e(est::ExtinctionRiskEstimate; generation_length::Real = 1.0)
    return _iucn_criterion_e_curve(
        est.extinction_prob, est.horizon, generation_length, "ExtinctionRiskEstimate"
    )
end

function iucn_criterion_e(cdf::QuasiExtinctionCDF; generation_length::Real = 1.0)
    g, t_cr, t_en, t_vu = _iucn_e_horizons(generation_length)
    p_cr = quasi_extinction_prob(cdf.mu, cdf.sigma2, cdf.n0, cdf.nx, t_cr)
    p_en = quasi_extinction_prob(cdf.mu, cdf.sigma2, cdf.n0, cdf.nx, t_en)
    p_vu = quasi_extinction_prob(cdf.mu, cdf.sigma2, cdf.n0, cdf.nx, t_vu)
    return iucn_criterion_e(p_cr, p_en, p_vu; generation_length = g)
end

function iucn_criterion_e(
        fit::DennisPVAFit; generation_length::Real = 1.0,
        n0::Real = fit.counts[end], nx::Real = 1.0
    )
    g, t_cr, t_en, t_vu = _iucn_e_horizons(generation_length)
    p_cr = quasi_extinction_prob(fit.mu, fit.sigma2, n0, nx, t_cr)
    p_en = quasi_extinction_prob(fit.mu, fit.sigma2, n0, nx, t_en)
    p_vu = quasi_extinction_prob(fit.mu, fit.sigma2, n0, nx, t_vu)
    return iucn_criterion_e(p_cr, p_en, p_vu; generation_length = g)
end

function iucn_criterion_e(
        fit::StateSpacePVAFit; generation_length::Real = 1.0,
        n0::Real = fit.smoothed_counts[end], nx::Real = 1.0
    )
    g, t_cr, t_en, t_vu = _iucn_e_horizons(generation_length)
    p_cr = quasi_extinction_prob(fit.mu, fit.sigma2_proc, n0, nx, t_cr)
    p_en = quasi_extinction_prob(fit.mu, fit.sigma2_proc, n0, nx, t_en)
    p_vu = quasi_extinction_prob(fit.mu, fit.sigma2_proc, n0, nx, t_vu)
    return iucn_criterion_e(p_cr, p_en, p_vu; generation_length = g)
end

function iucn_criterion_e(
        model::Union{StochasticPVAModel, EcoEvoPVAModel}; n0,
        generation_length::Real = 1.0, n_reps::Integer = 1000,
        quasi_extinction_threshold::Real = 1, rng::AbstractRNG = Xoshiro(1)
    )
    g = _check_pos(generation_length, :generation_length)
    pva = simulate_pva(model; n0, horizon = 100, n_reps, quasi_extinction_threshold, rng)
    return iucn_criterion_e(pva; generation_length = g)
end
