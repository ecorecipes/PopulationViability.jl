# Conservation translocation / reintroduction simulation (source harvesting + recipient
# release + head-starting + post-release acclimation mortality) and optimal invasive-species
# eradication stopping rules (Regan et al. 2006; Rout, Salomon & McCarthy 2009; Rout et al. 2014).

# ==============================================================================
# 1. Translocation & Reintroduction Simulation
# ==============================================================================

"""
    TranslocationResult

Immutable outcome of a coupled source–recipient translocation, reintroduction, or
head-starting simulation ([`simulate_translocation`](@ref)).

# Fields
- `recipient::PVAResult`: viability trajectory of the recipient (reintroduced/reinforced) population.
- `source::Union{Nothing,PVAResult}`: viability trajectory of the wild source population
  (or `nothing` when releases come from an ex-situ captive colony).
- `metapopulation_extinction_prob::Vector{Float64}`: probability that *all* active wild
  populations (recipient, and source if modelled) have reached quasi-extinction by time `t`.
- `net_metapopulation_abundance::Vector{Float64}`: mean combined abundance (recipient + source).
- `establishment_prob::Float64`: recipient persistence probability ``1 - P_{\\text{ext,rec}}(T)``.
- `total_released::Float64`: mean cumulative number of individuals released into the recipient.
- `total_harvested::Float64`: mean cumulative number of individuals harvested from the source.
- `acclimation_survival::Float64`, `headstart_survival_boost::Float64`: release parameters.
"""
struct TranslocationResult
    recipient::PVAResult
    source::Union{Nothing, PVAResult}
    metapopulation_extinction_prob::Vector{Float64}
    net_metapopulation_abundance::Vector{Float64}
    establishment_prob::Float64
    total_released::Float64
    total_harvested::Float64
    acclimation_survival::Float64
    headstart_survival_boost::Float64
end

function _normalize_release_schedule(release_schedule, release_times, release_sizes, H::Int)
    sched = Dict{Int, Float64}()
    if release_schedule !== nothing
        iter = release_schedule isa AbstractVector{<:Pair} ? release_schedule :
            pairs(release_schedule)
        for (k, v) in iter
            t = Int(k)
            (1 <= t <= H) ||
                throw(
                PVADomainError(
                    :release_schedule, t,
                    "release times must lie in 1:$H"
                )
            )
            fv = _check_nonneg(v, :release_schedule)
            sched[t] = get(sched, t, 0.0) + fv
        end
        return sched
    end
    if release_times !== nothing
        rtimes = Int[Int(t) for t in release_times]
        all(t -> 1 <= t <= H, rtimes) ||
            throw(
            PVADomainError(
                :release_times, release_times,
                "release_times must lie in 1:$H"
            )
        )
        rsizes = if release_sizes isa Real
            fill(_check_nonneg(release_sizes, :release_sizes), length(rtimes))
        else
            length(release_sizes) == length(rtimes) ||
                throw(
                PVADomainError(
                    :release_sizes, length(release_sizes),
                    "release_sizes length must match release_times"
                )
            )
            Float64[_check_nonneg(v, :release_sizes) for v in release_sizes]
        end
        for (t, v) in zip(rtimes, rsizes)
            sched[t] = get(sched, t, 0.0) + v
        end
    end
    return sched
end

"""
    simulate_translocation(recipient_model;
                           source_model=nothing, source_n0=nothing, recipient_n0=0,
                           release_schedule=nothing, release_times=nothing,
                           release_sizes=10, release_stage=1, harvest_stage=1,
                           acclimation_survival=1.0, headstart_survival_boost=1.0,
                           horizon=50, n_reps=1000, quasi_extinction_threshold=1,
                           conf=0.95, rng=Xoshiro(1)) -> TranslocationResult

Simulate a translocation, reintroduction, or head-starting programme evaluating both
recipient establishment and (when `source_model !== nothing`) wild source harvesting
impact and net metapopulation extinction risk.

- Releases occur at the start of each scheduled year `t ∈ 1:horizon` (specified via
  `release_schedule` as a `Dict`/`Vector{Pair}` of `year => n_individuals`, or via
  `release_times` + `release_sizes`).
- When `source_model !== nothing`, harvested individuals are removed from `harvest_stage`
  of the wild source (capped at available source individuals in that stage, never leaving
  the source below 0) and transferred to `release_stage` of the recipient.
- Released individuals survive initial post-release acclimation with probability
  `acclimation_survival ∈ (0, 1]` (Binomial when demographic stochasticity is active).
- During scheduled release years, `headstart_survival_boost >= 1.0` multiplies the
  recipient's `release_stage` survival probability (clamped so column sums stay ``\\le 1``),
  representing head-starting survival enhancement.
- Quasi-extinction of a reintroduction starting at `recipient_n0 <= nx` is tracked from
  the first step *after* the first scheduled release so initial zero abundance before
  reintroduction does not artificially mark the population extinct at `t = 0`.
"""
function simulate_translocation(
        recipient_model::Union{StochasticPVAModel, EcoEvoPVAModel};
        source_model::Union{
            Nothing, StochasticPVAModel,
            EcoEvoPVAModel,
        } = nothing,
        source_n0 = nothing,
        recipient_n0 = 0,
        release_schedule = nothing,
        release_times::Union{Nothing, AbstractVector{<:Integer}} = nothing,
        release_sizes::Union{Real, AbstractVector{<:Real}} = 10,
        release_stage::Integer = 1,
        harvest_stage::Integer = 1,
        acclimation_survival::Real = 1.0,
        headstart_survival_boost::Real = 1.0,
        horizon::Integer = 50,
        n_reps::Integer = 1000,
        quasi_extinction_threshold::Real = 1,
        conf::Real = 0.95,
        rng::AbstractRNG = Xoshiro(1)
    )
    H = Int(horizon)
    H >= 1 || throw(PVADomainError(:horizon, horizon, "horizon must be >= 1"))
    R = Int(n_reps)
    R >= 1 || throw(PVADomainError(:n_reps, n_reps, "n_reps must be >= 1"))
    nx = _check_nonneg(quasi_extinction_threshold, :quasi_extinction_threshold)
    c = _check_conf(conf)
    p_acc = _check_prob(acclimation_survival, :acclimation_survival; strict_lower = true)
    hs_boost = Float64(headstart_survival_boost)
    (isfinite(hs_boost) && hs_boost >= 1.0) ||
        throw(
        PVADomainError(
            :headstart_survival_boost, headstart_survival_boost,
            "headstart_survival_boost must be finite and >= 1.0"
        )
    )

    rec_demo = recipient_model isa EcoEvoPVAModel ? recipient_model.demography :
        recipient_model
    S_rec = size(rec_demo.U, 1)
    r_stage = Int(release_stage)
    (1 <= r_stage <= S_rec) ||
        throw(
        PVADomainError(
            :release_stage, release_stage,
            "release_stage must lie in 1:$S_rec"
        )
    )

    sched = _normalize_release_schedule(release_schedule, release_times, release_sizes, H)
    first_rel_t = isempty(sched) ? 0 : minimum(keys(sched))

    rec_n0_vec = _normalize_stage_vector(recipient_n0, S_rec, rec_demo.stable_dist)
    rec_n0_int = _normalize_integer_stages(rec_n0_vec)
    rec_n0_start = rec_demo.demographic_stochasticity ? Float64.(rec_n0_int) :
        copy(rec_n0_vec)

    src_demo = if source_model === nothing
        nothing
    elseif source_model isa EcoEvoPVAModel
        source_model.demography
    else
        source_model
    end
    S_src = src_demo !== nothing ? size(src_demo.U, 1) : 1
    h_stage = Int(harvest_stage)
    src_n0_vec = if src_demo !== nothing
        source_n0 === nothing &&
            throw(
            PVADomainError(
                :source_n0, nothing,
                "source_n0 is required when source_model is provided"
            )
        )
        (1 <= h_stage <= S_src) ||
            throw(
            PVADomainError(
                :harvest_stage, harvest_stage,
                "harvest_stage must lie in 1:$S_src"
            )
        )
        _normalize_stage_vector(source_n0, S_src, src_demo.stable_dist)
    else
        Float64[0.0]
    end
    src_n0_int = _normalize_integer_stages(src_n0_vec)
    src_n0_start = (src_demo !== nothing && src_demo.demographic_stochasticity) ?
        Float64.(src_n0_int) : copy(src_n0_vec)

    base_seed = rand(rng, UInt64)
    q_probs = Float64[0.05, 0.25, 0.5, 0.75, 0.95]

    rec_tot_mat = Matrix{Float64}(undef, R, H + 1)
    rec_hit = fill(-1, R)
    rec_r_means = Vector{Float64}(undef, R)
    rec_valid_r = 0

    src_tot_mat = src_demo !== nothing ? Matrix{Float64}(undef, R, H + 1) :
        Matrix{Float64}(undef, 0, 0)
    src_hit = src_demo !== nothing ? fill(-1, R) : Int[]
    src_r_means = src_demo !== nothing ? Vector{Float64}(undef, R) : Float64[]
    src_valid_r = 0

    meta_ext_counts = zeros(Int, H + 1)
    meta_ab_sum = zeros(Float64, H + 1)
    tot_rel_acc = 0.0
    tot_harv_acc = 0.0

    # Buffers for recipient
    Ur = Matrix{Float64}(undef, S_rec, S_rec)
    Fr = Matrix{Float64}(undef, S_rec, S_rec)
    zr = Vector{Float64}(undef, 2 * S_rec)
    er = Vector{Float64}(undef, 2 * S_rec)
    nr_curr = Vector{Float64}(undef, S_rec)
    nr_next = Vector{Float64}(undef, S_rec)
    nr_curr_i = Vector{Int}(undef, S_rec)
    nr_next_i = Vector{Int}(undef, S_rec)
    rec_surv_mult = ones(Float64, S_rec)
    rec_eco = recipient_model isa EcoEvoPVAModel ? recipient_model : nothing
    rec_aff = falses(S_rec)
    if rec_eco !== nothing
        for s in rec_eco.affected_survival_stages
            rec_aff[s] = true
        end
    end

    # Buffers for source
    Us = Matrix{Float64}(undef, S_src, S_src)
    Fs = Matrix{Float64}(undef, S_src, S_src)
    zs = Vector{Float64}(undef, 2 * S_src)
    es = Vector{Float64}(undef, 2 * S_src)
    ns_curr = Vector{Float64}(undef, S_src)
    ns_next = Vector{Float64}(undef, S_src)
    ns_curr_i = Vector{Int}(undef, S_src)
    ns_next_i = Vector{Int}(undef, S_src)
    src_surv_mult = ones(Float64, S_src)
    src_eco = source_model isa EcoEvoPVAModel ? source_model : nothing
    src_aff = falses(S_src)
    if src_eco !== nothing
        for s in src_eco.affected_survival_stages
            src_aff[s] = true
        end
    end

    rec_init = sum(rec_n0_start)
    src_init = src_demo !== nothing ? sum(src_n0_start) : 0.0

    @inbounds for rep in 1:R
        rec_env_rng = Xoshiro(hash((base_seed, rep, UInt64(0x1111222233334444))))
        rec_demo_rng = Xoshiro(hash((base_seed, rep, UInt64(0x5555666677778888))))
        src_env_rng = Xoshiro(hash((base_seed, rep, UInt64(0x9999aaaabbbbcccc))))
        src_demo_rng = Xoshiro(hash((base_seed, rep, UInt64(0xddddeeeeffff0001))))

        for k in 1:(2 * S_rec)
            er[k] = randn(rec_env_rng)
        end
        for i in 1:(2 * S_rec)
            acc = 0.0
            for j in 1:(2 * S_rec)
                acc += rec_demo.env_chol[i, j] * er[j]
            end
            zr[i] = acc
        end
        if src_demo !== nothing
            for k in 1:(2 * S_src)
                es[k] = randn(src_env_rng)
            end
            for i in 1:(2 * S_src)
                acc = 0.0
                for j in 1:(2 * S_src)
                    acc += src_demo.env_chol[i, j] * es[j]
                end
                zs[i] = acc
            end
        end

        copyto!(nr_curr, rec_n0_start)
        copyto!(nr_curr_i, rec_n0_int)
        rec_tot_mat[rep, 1] = rec_init
        rec_prev = rec_init
        rec_F = rec_eco === nothing ? 0.0 : rec_eco.initial_inbreeding
        rec_ext = (first_rel_t == 0 && rec_init <= nx)
        rec_ext && (rec_hit[rep] = 0)
        rec_lr_sum = 0.0
        rec_lr_cnt = 0

        if src_demo !== nothing
            copyto!(ns_curr, src_n0_start)
            copyto!(ns_curr_i, src_n0_int)
            src_tot_mat[rep, 1] = src_init
        end
        src_prev = src_init
        src_F = src_eco === nothing ? 0.0 : src_eco.initial_inbreeding
        src_ext = src_demo !== nothing ? (src_init <= nx) : true
        (src_demo !== nothing && src_ext) && (src_hit[rep] = 0)
        src_lr_sum = 0.0
        src_lr_cnt = 0

        meta_ab_sum[1] += rec_init + src_init
        if (src_demo !== nothing ? (rec_ext && src_ext) : rec_ext)
            meta_ext_counts[1] += 1
        end

        for t in 1:H
            planned_rel = get(sched, t, 0.0)
            actual_rel = 0.0
            if planned_rel > 0.0
                if src_demo !== nothing
                    if src_demo.demographic_stochasticity
                        avail = ns_curr_i[h_stage]
                        harv = min(avail, round(Int, planned_rel))
                        ns_curr_i[h_stage] -= harv
                        ns_curr[h_stage] = Float64(ns_curr_i[h_stage])
                        actual_rel = Float64(harv)
                    else
                        avail = ns_curr[h_stage]
                        harv = min(avail, planned_rel)
                        ns_curr[h_stage] -= harv
                        actual_rel = harv
                    end
                    tot_harv_acc += actual_rel
                    src_prev = sum(ns_curr)
                else
                    actual_rel = planned_rel
                end

                # Apply post-release acclimation survival
                surv_rel = if rec_demo.demographic_stochasticity
                    Float64(_safe_binomial(rec_demo_rng, round(Int, actual_rel), p_acc))
                else
                    actual_rel * p_acc
                end
                tot_rel_acc += surv_rel

                # Genetic rescue if recipient is EcoEvoPVAModel and receives immigrants
                if rec_eco !== nothing && surv_rel > 0.0
                    m_frac = surv_rel / (rec_prev + surv_rel)
                    rec_F = (1.0 - m_frac)^2 * rec_F
                end

                if rec_demo.demographic_stochasticity
                    nr_curr_i[r_stage] += round(Int, surv_rel)
                    nr_curr[r_stage] = Float64(nr_curr_i[r_stage])
                else
                    nr_curr[r_stage] += surv_rel
                end
                rec_prev = sum(nr_curr)
            end

            # Step recipient
            fill!(rec_surv_mult, 1.0)
            rec_fec_mult = 1.0
            if rec_eco !== nothing
                ws = exp(-rec_eco.lethal_equivalents_survival * rec_F)
                rec_fec_mult = exp(-rec_eco.lethal_equivalents_fecundity * rec_F)
                for j in 1:S_rec
                    rec_aff[j] && (rec_surv_mult[j] *= ws)
                end
            end
            if planned_rel > 0.0 && hs_boost > 1.0
                rec_surv_mult[r_stage] *= hs_boost
            end
            rec_new = _step_mechanistic!(
                nr_next, nr_next_i, Ur, Fr, zr, er, rec_demo,
                nr_curr, nr_curr_i, rec_env_rng, rec_demo_rng,
                rec_surv_mult, rec_fec_mult
            )
            rec_tot_mat[rep, t + 1] = rec_new
            if rec_prev > 0.0 && rec_new > 0.0
                rec_lr_sum += log(rec_new / rec_prev)
                rec_lr_cnt += 1
            end
            if rec_eco !== nothing && rec_new > 0.0
                ne_r = max(1.0, rec_eco.ne_nc_ratio * rec_new)
                rec_F = 1.0 -
                    (1.0 - rec_F) *
                    (1.0 - 1.0 / (2.0 * ne_r))^(1.0 / rec_eco.generation_length)
            end
            if !rec_ext && t >= first_rel_t && rec_new <= nx
                rec_ext = true
                rec_hit[rep] = t
            end
            copyto!(nr_curr, nr_next)
            copyto!(nr_curr_i, nr_next_i)
            rec_prev = rec_new

            # Step source
            src_new = 0.0
            if src_demo !== nothing
                fill!(src_surv_mult, 1.0)
                src_fec_mult = 1.0
                if src_eco !== nothing
                    ws = exp(-src_eco.lethal_equivalents_survival * src_F)
                    src_fec_mult = exp(-src_eco.lethal_equivalents_fecundity * src_F)
                    for j in 1:S_src
                        src_aff[j] && (src_surv_mult[j] *= ws)
                    end
                end
                src_new = _step_mechanistic!(
                    ns_next, ns_next_i, Us, Fs, zs, es, src_demo,
                    ns_curr, ns_curr_i, src_env_rng, src_demo_rng,
                    src_surv_mult, src_fec_mult
                )
                src_tot_mat[rep, t + 1] = src_new
                if src_prev > 0.0 && src_new > 0.0
                    src_lr_sum += log(src_new / src_prev)
                    src_lr_cnt += 1
                end
                if src_eco !== nothing && src_new > 0.0
                    ne_s = max(1.0, src_eco.ne_nc_ratio * src_new)
                    src_F = 1.0 -
                        (1.0 - src_F) *
                        (1.0 - 1.0 / (2.0 * ne_s))^(1.0 / src_eco.generation_length)
                end
                if !src_ext && src_new <= nx
                    src_ext = true
                    src_hit[rep] = t
                end
                copyto!(ns_curr, ns_next)
                copyto!(ns_curr_i, ns_next_i)
                src_prev = src_new
            end

            meta_ab_sum[t + 1] += rec_new + src_new
            if (src_demo !== nothing ? (rec_ext && src_ext) : rec_ext)
                meta_ext_counts[t + 1] += 1
            end
        end

        if rec_lr_cnt > 0
            rec_valid_r += 1
            rec_r_means[rec_valid_r] = rec_lr_sum / rec_lr_cnt
        end
        if src_demo !== nothing && src_lr_cnt > 0
            src_valid_r += 1
            src_r_means[src_valid_r] = src_lr_sum / src_lr_cnt
        end
    end

    rec_res = _summarize_pva_runs(
        rec_tot_mat, rec_hit, rec_r_means, rec_valid_r,
        rec_n0_start, nx, c, q_probs, false
    )
    src_res = src_demo !== nothing ?
        _summarize_pva_runs(
            src_tot_mat, src_hit, src_r_means, src_valid_r,
            src_n0_start, nx, c, q_probs, false
        ) : nothing
    meta_ext_prob = [meta_ext_counts[i] / R for i in 1:(H + 1)]
    meta_ab = [meta_ab_sum[i] / R for i in 1:(H + 1)]
    return TranslocationResult(
        rec_res, src_res, meta_ext_prob, meta_ab,
        1.0 - rec_res.final_extinction_prob, tot_rel_acc / R,
        tot_harv_acc / R, p_acc, hs_boost
    )
end

# ==============================================================================
# 2. Regan et al. (2006) Optimal Eradication Stopping Rule
# ==============================================================================

"""
    ReganStoppingResult

Optimal consecutive zero-sighting survey stopping rule minimizing expected total survey
plus escape-damage costs (Regan et al. 2006, *Ecological Applications* 16:1098–1105).

# Fields
- `optimal_surveys::Int`: exact optimal number of consecutive zero-sighting surveys ``n^*``.
- `threshold_belief::Float64`: critical extant belief ``b^* = C_s / [C_e (1 - \\delta (1 - p_d))]``.
- `posterior_extant_at_stop::Float64`: ``P(\\text{extant} \\mid 0^{n^*})``.
- `posterior_eradicated_at_stop::Float64`: ``P(\\text{eradicated} \\mid 0^{n^*}) = 1 - P(\\text{extant} \\mid 0^{n^*})``.
- `expected_total_cost::Float64`: minimum expected total cost ``J(n^*)``.
- `expected_survey_cost::Float64`: expected cumulative discounted survey cost at ``n^*``.
- `expected_escape_cost::Float64`: expected discounted escape-damage cost at ``n^*``.
- `cost_curve::Vector{Float64}`: ``J(n)`` for ``n = 0, 1, \\dots, N_{\\max}``.
- `posterior_extant_curve::Vector{Float64}`: ``P(\\text{extant} \\mid 0^n)`` for ``n = 0, \\dots, N_{\\max}``.
- `prior_extant::Float64`, `p_detect::Float64`, `survey_cost::Float64`,
  `damage_cost::Float64`, `discount::Float64`.
"""
struct ReganStoppingResult
    optimal_surveys::Int
    threshold_belief::Float64
    posterior_extant_at_stop::Float64
    posterior_eradicated_at_stop::Float64
    expected_total_cost::Float64
    expected_survey_cost::Float64
    expected_escape_cost::Float64
    cost_curve::Vector{Float64}
    posterior_extant_curve::Vector{Float64}
    prior_extant::Float64
    p_detect::Float64
    survey_cost::Float64
    damage_cost::Float64
    discount::Float64
end

"""
    regan_expected_cost(n::Integer, prior_extant, p_detect, survey_cost, damage_cost;
                        discount=0.0) -> NamedTuple

Exact expected discounted survey cost, escape-damage cost, and total cost ``J(n)`` of the
policy "conduct up to `n` consecutive zero-sighting surveys, then declare eradication"
under prior extant probability `prior_extant`, per-survey detection probability `p_detect`,
survey cost `survey_cost`, escape damage cost `damage_cost`, and annual discount rate
`discount >= 0` (``\\delta = 1 / (1 + r)``):

```math
J(n) = C_s \\sum_{k=0}^{n-1} \\delta^k \\bigl(p_0 (1 - p_d)^k + 1 - p_0\\bigr)
     + \\delta^n p_0 (1 - p_d)^n C_e.
```
"""
function regan_expected_cost(
        n::Integer, prior_extant::Real, p_detect::Real,
        survey_cost::Real, damage_cost::Real; discount::Real = 0.0
    )
    nn = Int(n)
    nn >= 0 || throw(PVADomainError(:n, n, "number of surveys n must be >= 0"))
    p0 = _check_prob(prior_extant, :prior_extant; strict_lower = true, strict_upper = true)
    pd = _check_prob(p_detect, :p_detect; strict_lower = true, strict_upper = true)
    Cs = _check_pos(survey_cost, :survey_cost)
    Ce = _check_pos(damage_cost, :damage_cost)
    r = _check_nonneg(discount, :discount)
    δ = 1.0 / (1.0 + r)
    q = 1.0 - pd

    # Exact closed-form geometric sums for survey cost
    δq = δ * q
    sum_extant = (1.0 - δq^nn) / (1.0 - δq)
    sum_absent = r == 0.0 ? Float64(nn) : (1.0 - δ^nn) / (1.0 - δ)
    exp_survey = Cs * (p0 * sum_extant + (1.0 - p0) * sum_absent)
    exp_escape = (δq^nn) * p0 * Ce
    return (;
        total_cost = exp_survey + exp_escape, survey_cost = exp_survey,
        escape_cost = exp_escape,
    )
end

"""
    regan_stopping_rule(prior_extant, p_detect, survey_cost, damage_cost;
                        discount=0.0, max_curve=nothing) -> ReganStoppingResult

Compute the exact Regan et al. (2006) optimal number of consecutive zero-sighting surveys
``n^*`` before declaring eradication of an invasive species.

Because the marginal cost difference
``J(n+1) - J(n) = \\delta^n P(0^n)\\bigl[C_s - b_n C_e (1 - \\delta(1 - p_d))\\bigr]``
changes sign at most once as the posterior belief ``b_n = P(\\text{extant} \\mid 0^n)``
decreases monotonically, the global optimum is exact in closed form:

```math
b^* = \\frac{C_s}{C_e \\bigl(1 - \\delta (1 - p_d)\\bigr)},
\\qquad
n^* = \\max\\!\\left(0,\\;
\\left\\lceil
\\frac{\\ln\\!\\left(\\frac{(1 - p_0) b^*}{p_0 (1 - b^*)}\\right)}{\\ln(1 - p_d)}
\\right\\rceil\\right)
\\quad (0 < b^* < p_0),
```

with ``n^* = 0`` whenever ``b^* \\ge p_0`` (stopping immediately is optimal).
"""
function regan_stopping_rule(
        prior_extant::Real, p_detect::Real, survey_cost::Real,
        damage_cost::Real; discount::Real = 0.0,
        max_curve::Union{Nothing, Integer} = nothing
    )
    p0 = _check_prob(prior_extant, :prior_extant; strict_lower = true, strict_upper = true)
    pd = _check_prob(p_detect, :p_detect; strict_lower = true, strict_upper = true)
    Cs = _check_pos(survey_cost, :survey_cost)
    Ce = _check_pos(damage_cost, :damage_cost)
    r = _check_nonneg(discount, :discount)
    δ = 1.0 / (1.0 + r)
    q = 1.0 - pd

    denom = Ce * (1.0 - δ * q)
    b_star = Cs / denom
    n_star = if b_star >= p0 || b_star >= 1.0
        0
    else
        raw = log(((1.0 - p0) * b_star) / (p0 * (1.0 - b_star))) / log(q)
        max(0, ceil(Int, raw - 1.0e-12))
    end
    # Guard floating-point tie on exact integer threshold
    if n_star > 0
        c_prev = regan_expected_cost(n_star - 1, p0, pd, Cs, Ce; discount = r).total_cost
        c_curr = regan_expected_cost(n_star, p0, pd, Cs, Ce; discount = r).total_cost
        if c_prev < c_curr
            n_star -= 1
        end
    end

    N_max = max_curve === nothing ? max(n_star + 10, 20) : max(n_star, Int(max_curve))
    cost_curve = Vector{Float64}(undef, N_max + 1)
    post_curve = Vector{Float64}(undef, N_max + 1)
    @inbounds for k in 0:N_max
        cost_curve[k + 1] = regan_expected_cost(k, p0, pd, Cs, Ce; discount = r).total_cost
        num = p0 * (q^k)
        post_curve[k + 1] = num / (num + (1.0 - p0))
    end

    c_opt = regan_expected_cost(n_star, p0, pd, Cs, Ce; discount = r)
    b_opt = post_curve[n_star + 1]
    return ReganStoppingResult(
        n_star, b_star, b_opt, 1.0 - b_opt, c_opt.total_cost,
        c_opt.survey_cost, c_opt.escape_cost, cost_curve, post_curve,
        p0, pd, Cs, Ce, r
    )
end

# ==============================================================================
# 3. Rout, Salomon & McCarthy (2009) / Rout et al. (2014) Bayesian Eradication
# ==============================================================================

"""
    RoutStoppingResult

Bayesian eradication stopping rule under imperfect detection and natural population
persistence (Rout, Salomon & McCarthy 2009, *Journal of Applied Ecology* 46:1303–1309;
Rout et al. 2014, *Conservation Letters* 7:392–398).

# Fields
- `required_surveys::Int`: minimum consecutive zero-sighting surveys ``n^*`` reaching
  `target_confidence`.
- `target_confidence::Float64`: desired posterior probability of eradication.
- `posterior_eradicated_at_stop::Float64`: ``P(\\text{eradicated} \\mid 0^{n^*})``.
- `posterior_extant_at_stop::Float64`: ``P(\\text{extant} \\mid 0^{n^*})``.
- `posterior_eradicated_curve::Vector{Float64}`: ``P(\\text{eradicated} \\mid 0^k)`` for ``k = 0:n_{\\max}``.
- `posterior_extant_curve::Vector{Float64}`: ``P(\\text{extant} \\mid 0^k)`` for ``k = 0:n_{\\max}``.
- `prior_extant::Float64`, `p_detect::Float64`, `p_persist::Float64`.
"""
struct RoutStoppingResult
    required_surveys::Int
    target_confidence::Float64
    posterior_eradicated_at_stop::Float64
    posterior_extant_at_stop::Float64
    posterior_eradicated_curve::Vector{Float64}
    posterior_extant_curve::Vector{Float64}
    prior_extant::Float64
    p_detect::Float64
    p_persist::Float64
end

"""
    rout_posterior_eradication(prior_extant, p_detect, p_persist, n_zeros::Integer) -> Float64
    rout_posterior_eradication(prior_extant, p_detect_vec::AbstractVector,
                               p_persist_vec::AbstractVector) -> Vector{Float64}

Compute the exact Rout et al. (2009/2014) Bayesian posterior probability of eradication
``P(\\text{eradicated} \\mid 0^n) = 1 - P_n`` after consecutive zero-detection surveys
under per-survey detection probability `p_detect` and per-interval natural persistence
probability `p_persist`, via the exact two-state Hidden Markov Model (HMM) filtering
recursion:

```math
P_t = \\frac{s_t (1 - p_{d,t}) P_{t-1}}{1 - s_t p_{d,t} P_{t-1}},
\\qquad
P(\\text{eradicated} \\mid 0^t) = 1 - P_t.
```

The vector form accepts time-varying survey detection and persistence probabilities and
returns the full trajectory of length `length(p_detect_vec) + 1` (starting at `t = 0`).
"""
function rout_posterior_eradication(
        prior_extant::Real, p_detect::Real, p_persist::Real,
        n_zeros::Integer
    )
    p0 = _check_prob(prior_extant, :prior_extant; strict_lower = true)
    pd = _check_prob(p_detect, :p_detect)
    s = _check_prob(p_persist, :p_persist; strict_lower = true)
    nn = Int(n_zeros)
    nn >= 0 || throw(PVADomainError(:n_zeros, n_zeros, "n_zeros must be >= 0"))
    P = p0
    for _ in 1:nn
        P = (s * (1.0 - pd) * P) / (1.0 - s * pd * P)
    end
    return 1.0 - P
end

function rout_posterior_eradication(
        prior_extant::Real,
        p_detect_vec::AbstractVector{<:Real},
        p_persist_vec::AbstractVector{<:Real}
    )
    p0 = _check_prob(prior_extant, :prior_extant; strict_lower = true)
    length(p_detect_vec) == length(p_persist_vec) ||
        throw(
        PVADomainError(
            :p_persist_vec, length(p_persist_vec),
            "p_detect_vec and p_persist_vec must have equal length"
        )
    )
    n = length(p_detect_vec)
    erad = Vector{Float64}(undef, n + 1)
    P = p0
    erad[1] = 1.0 - P
    @inbounds for t in 1:n
        pd = _check_prob(p_detect_vec[t], :p_detect_vec)
        s = _check_prob(p_persist_vec[t], :p_persist_vec; strict_lower = true)
        P = (s * (1.0 - pd) * P) / (1.0 - s * pd * P)
        erad[t + 1] = 1.0 - P
    end
    return erad
end

"""
    rout_stopping_rule(prior_extant, p_detect, p_persist=1.0;
                       target_confidence=0.95, max_surveys=10_000) -> RoutStoppingResult

Compute the exact minimum number of consecutive zero-detection surveys ``n^*`` required
for the Bayesian posterior probability of eradication ``P(\\text{eradicated} \\mid 0^{n^*})``
to reach or exceed `target_confidence` (Rout, Salomon & McCarthy 2009; Rout et al. 2014).

Requires at least one of `p_detect > 0` or `p_persist < 1`, and if `prior_extant == 1.0`,
requires `p_persist < 1.0` so that natural mortality enables non-zero posterior absence.
"""
function rout_stopping_rule(
        prior_extant::Real, p_detect::Real, p_persist::Real = 1.0;
        target_confidence::Real = 0.95, max_surveys::Integer = 10_000
    )
    p0 = _check_prob(prior_extant, :prior_extant; strict_lower = true)
    pd = _check_prob(p_detect, :p_detect)
    s = _check_prob(p_persist, :p_persist; strict_lower = true)
    tc = _check_prob(
        target_confidence, :target_confidence; strict_lower = true,
        strict_upper = true
    )
    max_n = Int(max_surveys)
    max_n >= 1 ||
        throw(PVADomainError(:max_surveys, max_surveys, "max_surveys must be >= 1"))
    (pd > 0.0 || s < 1.0) ||
        throw(
        PVADomainError(
            :p_detect, pd,
            "need p_detect > 0 or p_persist < 1 for posterior absence to increase"
        )
    )
    if p0 == 1.0 && s == 1.0
        throw(
            PVADomainError(
                :prior_extant, prior_extant,
                "when prior_extant = 1.0 and p_persist = 1.0, eradication can never be inferred from non-detections"
            )
        )
    end

    extant_curve = Float64[p0]
    erad_curve = Float64[1.0 - p0]
    P = p0
    n_req = 0
    if 1.0 - P < tc
        found = false
        for k in 1:max_n
            P = (s * (1.0 - pd) * P) / (1.0 - s * pd * P)
            push!(extant_curve, P)
            push!(erad_curve, 1.0 - P)
            if 1.0 - P >= tc
                n_req = k
                found = true
                break
            end
        end
        found ||
            throw(
            PVADomainError(
                :max_surveys, max_surveys,
                "target_confidence = $tc not reached within $max_n surveys (reached $(1.0 - P))"
            )
        )
    end
    # Extend curve by a few extra surveys for plotting convenience
    extra = min(5, max_n - length(extant_curve) + 1)
    for _ in 1:extra
        P = (s * (1.0 - pd) * P) / (1.0 - s * pd * P)
        push!(extant_curve, P)
        push!(erad_curve, 1.0 - P)
    end

    p_ext_stop = extant_curve[n_req + 1]
    return RoutStoppingResult(
        n_req, tc, 1.0 - p_ext_stop, p_ext_stop, erad_curve,
        extant_curve, p0, pd, s
    )
end
