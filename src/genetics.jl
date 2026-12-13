# Conservation genetics and eco-evolutionary extinction-vortex coupling:
# Wright–Fisher / Crow–Kimura effective population size N_e, inbreeding trajectories F_t,
# Morton–Crow–Muller / O'Grady et al. (2006) diploid lethal equivalents, EcoEvoPVAModel,
# and genetic rescue / assisted gene flow (Frankham 2015).

"""
    LETHAL_EQUIVALENTS_JUVENILE = 6.29

Empirical median **diploid** lethal equivalents ``2B \\approx 6.29`` per diploid genome for
juvenile survival to sexual maturity across wild vertebrate populations (O'Grady et al.
2006, *Biological Conservation* 133:42–51).

Under the Morton–Crow–Muller haploid-gamete survival equation ``w(F) = \\exp(-B F)``,
convert a diploid estimate ``2B`` to haploid lethal equivalents ``B = (2B)/2`` (`3.145`)
using [`haploid_lethal_equivalents`](@ref) or construct a juvenile-only coupling with
[`from_diploid_lethal_equivalents`](@ref). Retained at `6.29` for backward compatibility.
"""
const LETHAL_EQUIVALENTS_JUVENILE = 6.29

"""
    LETHAL_EQUIVALENTS_TOTAL = 12.3

Empirical median total **diploid** lethal equivalents ``2B \\approx 12.3`` per diploid
genome across complete lifetime fitness in wild vertebrate populations (O'Grady et al.
2006, *Biological Conservation* 133:42–51).

Convert to haploid gamete lethal equivalents ``B = (2B)/2 = 6.15`` with
[`haploid_lethal_equivalents`](@ref). Retained at `12.3` for backward compatibility.
"""
const LETHAL_EQUIVALENTS_TOTAL = 12.3

# ==============================================================================
# 1. Effective population size & Ne/Nc ratio
# ==============================================================================

"""
    effective_population_size(sizes::AbstractVector{<:Real}) -> Float64
    effective_population_size(; n_males, n_females) -> Float64
    effective_population_size(; n, mean_k, var_k) -> Float64
    effective_population_size(mode::Symbol, args...) -> Float64

Compute Wright–Fisher / Crow–Kimura effective population size ``N_e``:

1. **Fluctuating population size** (`sizes::AbstractVector{<:Real}` or
   `mode = :fluctuating`): exact harmonic mean across ``T`` generations:
   ```math
   N_e = \\frac{T}{\\sum_{t=1}^T N_t^{-1}}.
   ```
2. **Unequal breeding sex ratio** (`n_males`, `n_females` or `mode = :sex_ratio`):
   ```math
   N_e = \\frac{4 N_m N_f}{N_m + N_f}.
   ```
3. **Variance in reproductive success** (`n`, `mean_k`, `var_k` or
   `mode = :reproductive_variance`, Crow & Kimura 1970):
   ```math
   N_e = \\frac{N \\bar{k} - 1}{\\bar{k} - 1 + V_k / \\bar{k}}.
   ```
"""
function effective_population_size(sizes::AbstractVector{<:Real})
    isempty(sizes) &&
        throw(GeneticsDomainError(:sizes, sizes, "sizes vector must be non-empty"))
    inv_sum = 0.0
    for s in sizes
        fs = _check_pos(s, :sizes; errtype = GeneticsDomainError)
        inv_sum += 1.0 / fs
    end
    return length(sizes) / inv_sum
end

function effective_population_size(;
        n_males = nothing, n_females = nothing, n = nothing,
        mean_k = nothing, var_k = nothing
    )
    has_sex = (n_males !== nothing) || (n_females !== nothing)
    has_var = (n !== nothing) || (mean_k !== nothing) || (var_k !== nothing)
    if has_sex && !has_var
        (n_males !== nothing && n_females !== nothing) ||
            throw(
            GeneticsDomainError(
                :n_males, (n_males, n_females),
                "both n_males and n_females must be supplied"
            )
        )
        return effective_population_size(:sex_ratio, n_males, n_females)
    elseif has_var && !has_sex
        (n !== nothing && mean_k !== nothing && var_k !== nothing) ||
            throw(
            GeneticsDomainError(
                :mean_k, (n, mean_k, var_k),
                "n, mean_k, and var_k must all be supplied"
            )
        )
        return effective_population_size(:reproductive_variance, n, mean_k, var_k)
    else
        throw(
            GeneticsDomainError(
                :mode, nothing,
                "provide either (n_males, n_females), (n, mean_k, var_k), or a positional sizes vector"
            )
        )
    end
end

function effective_population_size(mode::Symbol, args...)
    if mode === :sex_ratio
        length(args) == 2 ||
            throw(
            GeneticsDomainError(
                :args, args,
                ":sex_ratio requires (n_males, n_females)"
            )
        )
        nm = _check_nonneg(args[1], :n_males; errtype = GeneticsDomainError)
        nf = _check_nonneg(args[2], :n_females; errtype = GeneticsDomainError)
        (nm == 0.0 || nf == 0.0) && return 0.0
        return (4.0 * nm * nf) / (nm + nf)
    elseif mode === :fluctuating
        length(args) == 1 ||
            throw(GeneticsDomainError(:args, args, ":fluctuating requires (sizes,)"))
        return effective_population_size(args[1])
    elseif mode === :reproductive_variance
        length(args) == 3 ||
            throw(
            GeneticsDomainError(
                :args, args,
                ":reproductive_variance requires (n, mean_k, var_k)"
            )
        )
        N = _check_pos(args[1], :n; errtype = GeneticsDomainError)
        kbar = _check_pos(args[2], :mean_k; errtype = GeneticsDomainError)
        vk = _check_nonneg(args[3], :var_k; errtype = GeneticsDomainError)
        num = N * kbar - 1.0
        den = kbar - 1.0 + vk / kbar
        (num > 0.0 && den > 0.0) ||
            throw(
            GeneticsDomainError(
                :var_k, (N, kbar, vk),
                "Crow–Kimura N_e requires N*mean_k > 1 and mean_k - 1 + var_k/mean_k > 0"
            )
        )
        return num / den
    else
        throw(
            GeneticsDomainError(
                :mode, mode,
                "mode must be :sex_ratio, :fluctuating, or :reproductive_variance"
            )
        )
    end
end

"""
    ne_nc_ratio(ne::Real, nc::Real) -> Float64

Compute the effective-to-census population size ratio ``N_e / N_c`` (empirically averaging
``\\approx 0.10\\text{–}0.14`` across wild vertebrate populations; Frankham 1995).
"""
function ne_nc_ratio(ne::Real, nc::Real)
    ne_f = _check_nonneg(ne, :ne; errtype = GeneticsDomainError)
    nc_f = _check_pos(nc, :nc; errtype = GeneticsDomainError)
    return ne_f / nc_f
end

# ==============================================================================
# 2. Inbreeding trajectory, lethal equivalents, and genetic rescue
# ==============================================================================

"""
    InbreedingTrajectory

Deterministic Wright–Fisher pedigree inbreeding coefficient trajectory ``F_t`` and retained
heterozygosity ``1 - F_t`` across generations.

# Fields
- `generations::Vector{Int}`: generation indices `0:T`.
- `F::Vector{Float64}`: inbreeding coefficient ``F_t \\in [0, 1)``.
- `heterozygosity_ratio::Vector{Float64}`: retained heterozygosity ``H_t / H_0 = 1 - F_t``.
- `ne_series::Vector{Float64}`: effective population sizes ``N_{e,0}, \\dots, N_{e,T-1}``.
- `harmonic_ne::Float64`: harmonic mean effective population size across the series.
"""
struct InbreedingTrajectory
    generations::Vector{Int}
    F::Vector{Float64}
    heterozygosity_ratio::Vector{Float64}
    ne_series::Vector{Float64}
    harmonic_ne::Float64
end

"""
    inbreeding_trajectory(ne_series::AbstractVector{<:Real}; F0=0.0) -> InbreedingTrajectory
    inbreeding_trajectory(ne::Real, generations::Integer; F0=0.0) -> InbreedingTrajectory

Propagate the Wright–Fisher inbreeding recurrence from initial inbreeding `F0 ∈ [0, 1)`:

```math
F_{t+1} = F_t + \\frac{1 - F_t}{2 N_{e,t}}
        = 1 - (1 - F_t)\\!\\left(1 - \\frac{1}{2 N_{e,t}}\\right).
```

Requires ``N_{e,t} > 0.5`` at every generation so the contraction factor
``1 - 1/(2 N_{e,t})`` lies strictly in ``(0, 1)``.
"""
function inbreeding_trajectory(ne_series::AbstractVector{<:Real}; F0::Real = 0.0)
    isempty(ne_series) &&
        throw(GeneticsDomainError(:ne_series, ne_series, "ne_series must be non-empty"))
    f0 = _check_prob(F0, :F0; strict_upper = true, errtype = GeneticsDomainError)
    T = length(ne_series)
    nes = Vector{Float64}(undef, T)
    @inbounds for t in 1:T
        v = Float64(ne_series[t])
        (isfinite(v) && v > 0.5) ||
            throw(
            GeneticsDomainError(
                :ne_series, ne_series[t],
                "every Ne in ne_series must be finite and > 0.5"
            )
        )
        nes[t] = v
    end
    F = Vector{Float64}(undef, T + 1)
    H = Vector{Float64}(undef, T + 1)
    F[1] = f0
    H[1] = 1.0 - f0
    @inbounds for t in 1:T
        F[t + 1] = F[t] + (1.0 - F[t]) / (2.0 * nes[t])
        H[t + 1] = 1.0 - F[t + 1]
    end
    return InbreedingTrajectory(collect(0:T), F, H, nes, effective_population_size(nes))
end

function inbreeding_trajectory(ne::Real, generations::Integer; F0::Real = 0.0)
    G = Int(generations)
    G >= 1 ||
        throw(GeneticsDomainError(:generations, generations, "generations must be >= 1"))
    ne_f = Float64(ne)
    (isfinite(ne_f) && ne_f > 0.5) ||
        throw(GeneticsDomainError(:ne, ne, "ne must be finite and > 0.5"))
    return inbreeding_trajectory(fill(ne_f, G); F0)
end

"""
    haploid_lethal_equivalents(two_B::Real) -> Float64

Convert **diploid** lethal equivalents ``2B \\ge 0`` (per diploid genome, as reported in
O'Grady et al. 2006 and most conservation-genetics meta-analyses) to **haploid** lethal
equivalents ``B = (2B) / 2`` (per gamete) for direct insertion into the Morton–Crow–Muller
inbreeding-depression equation ``w(F) = \\exp(-B F)``.

For example, `haploid_lethal_equivalents(LETHAL_EQUIVALENTS_JUVENILE)` returns `3.145`.
See also [`from_diploid_lethal_equivalents`](@ref).
"""
function haploid_lethal_equivalents(two_B::Real)
    b2 = _check_nonneg(two_B, :two_B; errtype = GeneticsDomainError)
    return b2 / 2.0
end

"""
    inbreeding_depression_factor(F::Real, B::Real=LETHAL_EQUIVALENTS_JUVENILE) -> Float64

Morton–Crow–Muller (1956) / O'Grady et al. (2006) multiplicative fitness/survival factor
under inbreeding coefficient `F ∈ [0, 1]` and exponent `B >= 0`:

```math
w(F) = \\exp(-B \\cdot F).
```

Defaults to `B = haploid_lethal_equivalents(LETHAL_EQUIVALENTS_JUVENILE)` (`3.145`), the
Morton–Crow–Muller per-gamete lethal equivalents corresponding to O'Grady et al. (2006)'s
median diploid `2B = 6.29` for juvenile survival.
"""
function inbreeding_depression_factor(
        F::Real, B::Real = haploid_lethal_equivalents(LETHAL_EQUIVALENTS_JUVENILE)
    )
    f = _check_prob(F, :F; errtype = GeneticsDomainError)
    b = _check_nonneg(B, :B; errtype = GeneticsDomainError)
    return exp(-b * f)
end

"""
    GeneticRescueResult

Single-generation effect of an unrelated migrant pulse (fraction `m`) on pedigree
inbreeding ``F' = (1 - m)^2 F`` and fitness under lethal equivalents ``B`` and optional
``F_1`` outbreeding depression penalty ``\\delta_{\\text{out}}``.
"""
struct GeneticRescueResult
    F_before::Float64
    F_after::Float64
    delta_F::Float64
    migrant_fraction::Float64
    lethal_equivalents::Float64
    outbreeding_penalty::Float64
    fitness_before::Float64
    fitness_after::Float64
    fitness_ratio::Float64
end

"""
    genetic_rescue_effect(F::Real, m::Real;
                          B=haploid_lethal_equivalents(LETHAL_EQUIVALENTS_JUVENILE),
                          outbreeding_penalty=0.0) -> GeneticRescueResult

Evaluate the single-generation effect of introducing a migrant fraction `m ∈ [0, 1]` from
an unrelated outbred source into an inbred population with inbreeding coefficient `F`:

```math
F_{\\text{after}} = (1 - m)^2 F,
\\qquad
w_{\\text{after}} = \\bigl(1 - 2 m (1 - m) \\delta_{\\text{out}}\\bigr)\\exp(-B F_{\\text{after}}),
```

where ``2 m (1 - m)`` is the Hardy–Weinberg fraction of ``F_1`` resident–migrant hybrids
experiencing outbreeding penalty ``\\delta_{\\text{out}} \\in [0, 1)``.
"""
function genetic_rescue_effect(
        F::Real, m::Real; B::Real = haploid_lethal_equivalents(LETHAL_EQUIVALENTS_JUVENILE),
        outbreeding_penalty::Real = 0.0
    )
    f = _check_prob(F, :F; errtype = GeneticsDomainError)
    mf = _check_prob(m, :m; errtype = GeneticsDomainError)
    b = _check_nonneg(B, :B; errtype = GeneticsDomainError)
    δ = _check_prob(
        outbreeding_penalty, :outbreeding_penalty; strict_upper = true,
        errtype = GeneticsDomainError
    )
    f_after = (1.0 - mf)^2 * f
    w_before = exp(-b * f)
    hybrid_frac = 2.0 * mf * (1.0 - mf)
    w_after = (1.0 - hybrid_frac * δ) * exp(-b * f_after)
    return GeneticRescueResult(
        f, f_after, f - f_after, mf, b, δ, w_before, w_after,
        w_after / w_before
    )
end

# ==============================================================================
# 3. EcoEvoPVAModel (coupled extinction vortex) & assisted_gene_flow
# ==============================================================================

"""
    EcoEvoPVAModel(demography::StochasticPVAModel;
                   lethal_equivalents_survival=haploid_lethal_equivalents(LETHAL_EQUIVALENTS_JUVENILE),
                   lethal_equivalents_fecundity=0.0,
                   ne_nc_ratio=0.2,
                   generation_length=1.0,
                   initial_inbreeding=0.0,
                   affected_survival_stages=nothing,
                   purging_rate=0.0)

Coupled eco-evolutionary population viability model capturing the **extinction vortex**
(Gilpin & Soulé 1986; O'Grady et al. 2006; Frankham 2015):

1. Small census abundance ``N_t`` yields small effective population size
   ``N_{e,t} = \\max(1.0, r_{N_e/N_c} N_t)``.
2. Pedigree inbreeding accumulates per time step over generation length ``G`` via the
   exact generation-consistent contraction:
   ```math
   1 - F_{t+1} = (1 - F_t)\\!\\left(1 - \\frac{1}{2 N_{e,t}}\\right)^{1/G}.
   ```
3. Accumulated inbreeding depresses survival in `affected_survival_stages` by
   ``\\exp(-B_s F_t)`` and fecundity by ``\\exp(-B_f F_t)``, accelerating decline into the
   extinction vortex.
4. Optional mild purging of lethal equivalents via ``B_{t+1} = B_t \\exp(-d_{\\text{purge}}
   \\Delta F_t)`` (defaults to `purging_rate = 0.0`).
"""
struct EcoEvoPVAModel
    demography::StochasticPVAModel
    lethal_equivalents_survival::Float64
    lethal_equivalents_fecundity::Float64
    ne_nc_ratio::Float64
    generation_length::Float64
    initial_inbreeding::Float64
    affected_survival_stages::Vector{Int}
    purging_rate::Float64
end

function EcoEvoPVAModel(
        demography::StochasticPVAModel;
        lethal_equivalents_survival::Real = haploid_lethal_equivalents(LETHAL_EQUIVALENTS_JUVENILE),
        lethal_equivalents_fecundity::Real = 0.0,
        ne_nc_ratio::Real = 0.2,
        generation_length::Real = 1.0,
        initial_inbreeding::Real = 0.0,
        affected_survival_stages::Union{Nothing, AbstractVector{<:Integer}} = nothing,
        purging_rate::Real = 0.0
    )
    Bs = _check_nonneg(
        lethal_equivalents_survival, :lethal_equivalents_survival;
        errtype = GeneticsDomainError
    )
    Bf = _check_nonneg(
        lethal_equivalents_fecundity, :lethal_equivalents_fecundity;
        errtype = GeneticsDomainError
    )
    r_ne = _check_prob(
        ne_nc_ratio, :ne_nc_ratio; strict_lower = true,
        errtype = GeneticsDomainError
    )
    G = _check_pos(generation_length, :generation_length; errtype = GeneticsDomainError)
    F0 = _check_prob(
        initial_inbreeding, :initial_inbreeding; strict_upper = true,
        errtype = GeneticsDomainError
    )
    S = size(demography.U, 1)
    stages = if affected_survival_stages === nothing
        collect(1:S)
    else
        st = sort(unique(Int[Int(s) for s in affected_survival_stages]))
        all(s -> 1 <= s <= S, st) ||
            throw(
            GeneticsDomainError(
                :affected_survival_stages, affected_survival_stages,
                "stage indices must lie in 1:$S"
            )
        )
        st
    end
    purge = _check_nonneg(purging_rate, :purging_rate; errtype = GeneticsDomainError)
    return EcoEvoPVAModel(demography, Bs, Bf, r_ne, G, F0, stages, purge)
end

function _simulate_ecoevo_core(
        eco::EcoEvoPVAModel; n0, horizon::Int, n_reps::Int,
        nx::Float64, conf::Float64, q_probs::Vector{Float64},
        store_trajectories::Bool, base_seed::UInt64,
        migrant_schedule::Dict{Int, Float64} = Dict{Int, Float64}(),
        migrant_stage::Int = size(eco.demography.U, 1),
        outbreeding_penalty::Float64 = 0.0
    )
    m = eco.demography
    S = size(m.U, 1)
    n0_vec = _normalize_stage_vector(n0, S, m.stable_dist)
    n0_int = _normalize_integer_stages(n0_vec)
    n0_start = m.demographic_stochasticity ? Float64.(n0_int) : copy(n0_vec)

    tot_mat = Matrix{Float64}(undef, n_reps, horizon + 1)
    hit_times = fill(-1, n_reps)
    r_rep_means = Vector{Float64}(undef, n_reps)
    n_valid_r = 0
    F_sum = zeros(Float64, horizon + 1)
    F_cnt = zeros(Int, horizon + 1)

    U_buf = Matrix{Float64}(undef, S, S)
    F_buf = Matrix{Float64}(undef, S, S)
    z_env = Vector{Float64}(undef, 2 * S)
    eps_buf = Vector{Float64}(undef, 2 * S)
    n_curr = Vector{Float64}(undef, S)
    n_next = Vector{Float64}(undef, S)
    n_curr_int = Vector{Int}(undef, S)
    n_next_int = Vector{Int}(undef, S)
    surv_mult = ones(Float64, S)
    affected_mask = falses(S)
    for st in eco.affected_survival_stages
        affected_mask[st] = true
    end

    init_tot = sum(n0_start)
    inv_G = 1.0 / eco.generation_length
    has_migrants = !isempty(migrant_schedule)

    @inbounds for rep in 1:n_reps
        env_rng = Xoshiro(hash((base_seed, rep, UInt64(0x9e3779b97f4a7c15))))
        demo_rng = Xoshiro(hash((base_seed, rep, UInt64(0xbf58476d1ce4e5b9))))
        for k in 1:(2 * S)
            eps_buf[k] = randn(env_rng)
        end
        for i in 1:(2 * S)
            acc = 0.0
            for j in 1:(2 * S)
                acc += m.env_chol[i, j] * eps_buf[j]
            end
            z_env[i] = acc
        end

        copyto!(n_curr, n0_start)
        copyto!(n_curr_int, n0_int)
        F_curr = eco.initial_inbreeding
        Bs_curr = eco.lethal_equivalents_survival
        Bf_curr = eco.lethal_equivalents_fecundity
        tot_mat[rep, 1] = init_tot
        if init_tot > 0.0
            F_sum[1] += F_curr
            F_cnt[1] += 1
        end
        extinct = init_tot <= nx
        if extinct
            hit_times[rep] = 0
        end
        prev_tot = init_tot
        log_r_sum = 0.0
        log_r_cnt = 0

        for t in 1:horizon
            out_mult = 1.0
            # Optional assisted gene flow pulse at start of step t (if population extant)
            if has_migrants && prev_tot > 0.0
                nmig = get(migrant_schedule, t, 0.0)
                if nmig > 0.0
                    m_frac = nmig / (prev_tot + nmig)
                    F_curr = (1.0 - m_frac)^2 * F_curr
                    out_mult = 1.0 - 2.0 * m_frac * (1.0 - m_frac) * outbreeding_penalty
                    if m.demographic_stochasticity
                        n_add = round(Int, nmig)
                        n_curr_int[migrant_stage] += n_add
                        n_curr[migrant_stage] = Float64(n_curr_int[migrant_stage])
                    else
                        n_curr[migrant_stage] += nmig
                    end
                    prev_tot = sum(n_curr)
                end
            end

            w_surv = exp(-Bs_curr * F_curr) * out_mult
            w_fec = exp(-Bf_curr * F_curr) * out_mult
            for j in 1:S
                surv_mult[j] = affected_mask[j] ? w_surv : 1.0
            end

            new_tot = _step_mechanistic!(
                n_next, n_next_int, U_buf, F_buf, z_env, eps_buf,
                m, n_curr, n_curr_int, env_rng, demo_rng,
                surv_mult, w_fec
            )
            tot_mat[rep, t + 1] = new_tot
            if prev_tot > 0.0 && new_tot > 0.0
                log_r_sum += log(new_tot / prev_tot)
                log_r_cnt += 1
            end

            # Advance pedigree inbreeding based on effective size N_e(t) >= 1.0 (diploid floor)
            if new_tot > 0.0
                ne_t = max(1.0, eco.ne_nc_ratio * new_tot)
                F_prev = F_curr
                F_curr = 1.0 - (1.0 - F_curr) * (1.0 - 1.0 / (2.0 * ne_t))^inv_G
                if eco.purging_rate > 0.0
                    dF = max(0.0, F_curr - F_prev)
                    p_fac = exp(-eco.purging_rate * dF)
                    Bs_curr *= p_fac
                    Bf_curr *= p_fac
                end
                F_sum[t + 1] += F_curr
                F_cnt[t + 1] += 1
            end

            if !extinct && new_tot <= nx
                extinct = true
                hit_times[rep] = t
            end
            copyto!(n_curr, n_next)
            copyto!(n_curr_int, n_next_int)
            prev_tot = new_tot
        end
        if log_r_cnt > 0
            n_valid_r += 1
            r_rep_means[n_valid_r] = log_r_sum / log_r_cnt
        end
    end

    mean_F = Vector{Float64}(undef, horizon + 1)
    @inbounds for i in 1:(horizon + 1)
        if F_cnt[i] > 0
            mean_F[i] = F_sum[i] / F_cnt[i]
        else
            mean_F[i] = i > 1 ? mean_F[i - 1] : eco.initial_inbreeding
        end
    end
    return _summarize_pva_runs(
        tot_mat, hit_times, r_rep_means, n_valid_r, n0_start, nx,
        conf, q_probs, store_trajectories, mean_F
    )
end

function simulate_pva(
        eco::EcoEvoPVAModel; n0, horizon::Integer = 50, n_reps::Integer = 1000,
        quasi_extinction_threshold::Real = 1, conf::Real = 0.95,
        quantile_probs::AbstractVector{<:Real} = [0.05, 0.25, 0.5, 0.75, 0.95],
        store_trajectories::Bool = false, rng::AbstractRNG = Xoshiro(1)
    )
    H = Int(horizon)
    H >= 1 || throw(PVADomainError(:horizon, horizon, "horizon must be >= 1"))
    R = Int(n_reps)
    R >= 1 || throw(PVADomainError(:n_reps, n_reps, "n_reps must be >= 1"))
    nx = _check_nonneg(quasi_extinction_threshold, :quasi_extinction_threshold)
    c = _check_conf(conf)
    q_probs = Float64[_check_prob(q, :quantile_probs) for q in quantile_probs]
    base_seed = rand(rng, UInt64)
    return _simulate_ecoevo_core(
        eco; n0, horizon = H, n_reps = R, nx, conf = c, q_probs,
        store_trajectories, base_seed
    )
end

function estimate_extinction_risk(
        eco::EcoEvoPVAModel; n0, horizon::Integer = 50,
        n_reps::Integer = 1000, quasi_extinction_threshold::Real = 1,
        method::Symbol = :forced_survival, roulette_floor::Real = 1.0e-6,
        max_rejections::Integer = 200,
        forced_survival_cap::Real = _FORCED_SURVIVAL_H_MAX,
        rng::AbstractRNG = Xoshiro(42)
    )
    S = size(eco.demography.U, 1)
    affected_mask = falses(S)
    for st in eco.affected_survival_stages
        affected_mask[st] = true
    end
    eco_params = _EcoEvoStepParams(
        eco.lethal_equivalents_survival,
        eco.lethal_equivalents_fecundity,
        eco.ne_nc_ratio,
        1.0 / eco.generation_length,
        eco.initial_inbreeding,
        eco.purging_rate,
        affected_mask
    )
    return _estimate_extinction_risk_core(
        eco.demography; n0, horizon, n_reps, quasi_extinction_threshold, method,
        roulette_floor, max_rejections, forced_survival_cap, rng, eco_params
    )
end

function _rebuild_ecoevo_model(
        eco::EcoEvoPVAModel; demography = eco.demography,
        lethal_equivalents_survival = eco.lethal_equivalents_survival,
        lethal_equivalents_fecundity = eco.lethal_equivalents_fecundity,
        ne_nc_ratio = eco.ne_nc_ratio
    )
    return EcoEvoPVAModel(
        demography; lethal_equivalents_survival,
        lethal_equivalents_fecundity, ne_nc_ratio,
        generation_length = eco.generation_length,
        initial_inbreeding = eco.initial_inbreeding,
        affected_survival_stages = eco.affected_survival_stages,
        purging_rate = eco.purging_rate
    )
end

function pva_elasticity(
        eco::EcoEvoPVAModel; n0, horizon::Integer = 50,
        n_reps::Integer = 1000, quasi_extinction_threshold::Real = 1,
        delta::Real = 0.05, method::Symbol = :indicator,
        roulette_floor::Real = 1.0e-6, max_rejections::Integer = 200,
        rng::AbstractRNG = Xoshiro(1)
    )
    δ = _check_prob(delta, :delta; strict_lower = true, strict_upper = true)
    method in VALID_RISK_METHODS ||
        throw(
        PVADomainError(
            :method, method,
            "method must be one of $(VALID_RISK_METHODS)"
        )
    )
    seed = rand(rng, UInt64)
    if method === :indicator
        runner = _PVACRNRunner{EcoEvoPVAModel, typeof(n0)}(
            n0, Int(horizon), Int(n_reps),
            Float64(quasi_extinction_threshold),
            seed
        )
        return _pva_elasticity_ecoevo_loop(eco, runner, δ)
    else
        rf = _check_prob(roulette_floor, :roulette_floor; strict_upper = true)
        M = Int(max_rejections)
        M >= 1 ||
            throw(
            PVADomainError(
                :max_rejections, max_rejections,
                "max_rejections must be >= 1"
            )
        )
        runner = _PVARiskCRNRunner{EcoEvoPVAModel, typeof(n0)}(
            n0, Int(horizon), Int(n_reps),
            Float64(quasi_extinction_threshold),
            method, rf, M, seed
        )
        return _pva_elasticity_ecoevo_loop(eco, runner, δ)
    end
end

function _pva_elasticity_ecoevo_loop(eco::EcoEvoPVAModel, runner, δ::Float64)
    base_res = runner(eco)
    m = eco.demography

    params = Symbol[]
    base_vals = Float64[]
    ext_sens = Float64[]
    ext_elas = Float64[]
    r_sens = Float64[]
    r_elas = Float64[]
    tte_sens = Float64[]

    s0 = mean(m.base_stage_survival)
    if s0 > 0.0
        lo_d = _rebuild_stochastic_model(m; U = _scale_U_clamped(m.U, 1.0 - δ))
        hi_d = _rebuild_stochastic_model(m; U = _scale_U_clamped(m.U, 1.0 + δ))
        lo_s = mean(lo_d.base_stage_survival)
        hi_s = mean(hi_d.base_stage_survival)
        if hi_s > lo_s
            ds, de, rs, re, ts = _crn_central_diff(
                runner, s0,
                _rebuild_ecoevo_model(
                    eco;
                    demography = lo_d
                ),
                _rebuild_ecoevo_model(
                    eco;
                    demography = hi_d
                ),
                lo_s, hi_s, base_res
            )
            push!(params, :survival)
            push!(base_vals, s0)
            push!(ext_sens, ds)
            push!(ext_elas, de)
            push!(r_sens, rs)
            push!(r_elas, re)
            push!(tte_sens, ts)
        end
    end

    f0 = mean(sum(m.F; dims = 1))
    if f0 > 0.0
        lo_d = _rebuild_stochastic_model(m; F = m.F .* (1.0 - δ))
        hi_d = _rebuild_stochastic_model(m; F = m.F .* (1.0 + δ))
        ds, de, rs, re, ts = _crn_central_diff(
            runner, f0,
            _rebuild_ecoevo_model(eco; demography = lo_d),
            _rebuild_ecoevo_model(eco; demography = hi_d),
            f0 * (1.0 - δ), f0 * (1.0 + δ), base_res
        )
        push!(params, :fecundity)
        push!(base_vals, f0)
        push!(ext_sens, ds)
        push!(ext_elas, de)
        push!(r_sens, rs)
        push!(r_elas, re)
        push!(tte_sens, ts)
    end

    if eco.lethal_equivalents_survival > 0.0
        bs0 = eco.lethal_equivalents_survival
        lo_m = _rebuild_ecoevo_model(eco; lethal_equivalents_survival = bs0 * (1.0 - δ))
        hi_m = _rebuild_ecoevo_model(eco; lethal_equivalents_survival = bs0 * (1.0 + δ))
        ds, de, rs, re, ts = _crn_central_diff(
            runner, bs0, lo_m, hi_m, bs0 * (1.0 - δ),
            bs0 * (1.0 + δ), base_res
        )
        push!(params, :lethal_equivalents_survival)
        push!(base_vals, bs0)
        push!(ext_sens, ds)
        push!(ext_elas, de)
        push!(r_sens, rs)
        push!(r_elas, re)
        push!(tte_sens, ts)
    end

    if eco.lethal_equivalents_fecundity > 0.0
        bf0 = eco.lethal_equivalents_fecundity
        lo_m = _rebuild_ecoevo_model(eco; lethal_equivalents_fecundity = bf0 * (1.0 - δ))
        hi_m = _rebuild_ecoevo_model(eco; lethal_equivalents_fecundity = bf0 * (1.0 + δ))
        ds, de, rs, re, ts = _crn_central_diff(
            runner, bf0, lo_m, hi_m, bf0 * (1.0 - δ),
            bf0 * (1.0 + δ), base_res
        )
        push!(params, :lethal_equivalents_fecundity)
        push!(base_vals, bf0)
        push!(ext_sens, ds)
        push!(ext_elas, de)
        push!(r_sens, rs)
        push!(r_elas, re)
        push!(tte_sens, ts)
    end

    r0 = eco.ne_nc_ratio
    lo_r = max(1.0e-4, r0 * (1.0 - δ))
    hi_r = min(1.0, r0 * (1.0 + δ))
    if hi_r > lo_r
        lo_m = _rebuild_ecoevo_model(eco; ne_nc_ratio = lo_r)
        hi_m = _rebuild_ecoevo_model(eco; ne_nc_ratio = hi_r)
        ds, de, rs, re, ts = _crn_central_diff(runner, r0, lo_m, hi_m, lo_r, hi_r, base_res)
        push!(params, :ne_nc_ratio)
        push!(base_vals, r0)
        push!(ext_sens, ds)
        push!(ext_elas, de)
        push!(r_sens, rs)
        push!(r_elas, re)
        push!(tte_sens, ts)
    end

    return PVAElasticityResult(
        params, base_vals, ext_sens, ext_elas, r_sens, r_elas,
        tte_sens, base_res, δ
    )
end

"""
    AssistedGeneFlowResult

Paired Common Random Numbers comparison of a coupled [`EcoEvoPVAModel`](@ref) with and
without scheduled unrelated migrant introductions (assisted gene flow / genetic rescue).
"""
struct AssistedGeneFlowResult
    baseline::PVAResult
    rescued::PVAResult
    migrant_times::Vector{Int}
    n_migrants::Vector{Float64}
    migrant_stage::Int
    outbreeding_penalty::Float64
    extinction_prob_reduction::Float64
    final_inbreeding_baseline::Float64
    final_inbreeding_rescued::Float64
end

"""
    assisted_gene_flow(eco::EcoEvoPVAModel; n0, horizon=50,
                       migrant_times=[10, 20, 30], n_migrants=5,
                       migrant_stage=size(eco.demography.U, 1),
                       outbreeding_penalty=0.0, n_reps=1000,
                       quasi_extinction_threshold=1, conf=0.95,
                       rng=Xoshiro(1)) -> AssistedGeneFlowResult

Quantify the demographic and genetic benefit of introducing unrelated migrants into an
inbred population under an [`EcoEvoPVAModel`](@ref) using paired Common Random Numbers.

At each scheduled time `t ∈ migrant_times`, adds `n_migrants` individuals to
`migrant_stage`, reduces pedigree inbreeding via ``F_t \\mapsto (1 - m_t)^2 F_t`` (where
``m_t = n_{\\text{mig}} / (N_t + n_{\\text{mig}})``), and applies optional ``F_1``
outbreeding depression penalty `outbreeding_penalty ∈ [0, 1)`.
"""
function assisted_gene_flow(
        eco::EcoEvoPVAModel; n0, horizon::Integer = 50,
        migrant_times::AbstractVector{<:Integer} = [10, 20, 30],
        n_migrants::Union{Real, AbstractVector{<:Real}} = 5,
        migrant_stage::Integer = size(eco.demography.U, 1),
        outbreeding_penalty::Real = 0.0, n_reps::Integer = 1000,
        quasi_extinction_threshold::Real = 1, conf::Real = 0.95,
        rng::AbstractRNG = Xoshiro(1)
    )
    H = Int(horizon)
    H >= 1 || throw(PVADomainError(:horizon, horizon, "horizon must be >= 1"))
    R = Int(n_reps)
    R >= 1 || throw(PVADomainError(:n_reps, n_reps, "n_reps must be >= 1"))
    nx = _check_nonneg(quasi_extinction_threshold, :quasi_extinction_threshold)
    c = _check_conf(conf)
    δ = _check_prob(
        outbreeding_penalty, :outbreeding_penalty; strict_upper = true,
        errtype = GeneticsDomainError
    )
    S = size(eco.demography.U, 1)
    ms = Int(migrant_stage)
    (1 <= ms <= S) ||
        throw(
        PVADomainError(
            :migrant_stage, migrant_stage,
            "migrant_stage must lie in 1:$S"
        )
    )

    mtimes = Int[Int(t) for t in migrant_times]
    all(t -> 1 <= t <= H, mtimes) ||
        throw(
        PVADomainError(
            :migrant_times, migrant_times,
            "all migrant_times must lie in 1:$H"
        )
    )
    nmigs = if n_migrants isa Real
        fill(
            _check_nonneg(n_migrants, :n_migrants; errtype = GeneticsDomainError),
            length(mtimes)
        )
    else
        length(n_migrants) == length(mtimes) ||
            throw(
            PVADomainError(
                :n_migrants, length(n_migrants),
                "n_migrants vector must match length of migrant_times"
            )
        )
        Float64[
            _check_nonneg(v, :n_migrants; errtype = GeneticsDomainError)
                for v in n_migrants
        ]
    end
    sched = Dict{Int, Float64}()
    for (t, v) in zip(mtimes, nmigs)
        sched[t] = get(sched, t, 0.0) + v
    end

    q_probs = Float64[0.05, 0.25, 0.5, 0.75, 0.95]
    base_seed = rand(rng, UInt64)
    base_res = _simulate_ecoevo_core(
        eco; n0, horizon = H, n_reps = R, nx, conf = c, q_probs,
        store_trajectories = false, base_seed
    )
    resc_res = _simulate_ecoevo_core(
        eco; n0, horizon = H, n_reps = R, nx, conf = c, q_probs,
        store_trajectories = false, base_seed,
        migrant_schedule = sched, migrant_stage = ms,
        outbreeding_penalty = δ
    )
    red = base_res.final_extinction_prob - resc_res.final_extinction_prob
    f_base = base_res.mean_inbreeding === nothing ? eco.initial_inbreeding :
        base_res.mean_inbreeding[end]
    f_resc = resc_res.mean_inbreeding === nothing ? eco.initial_inbreeding :
        resc_res.mean_inbreeding[end]
    return AssistedGeneFlowResult(
        base_res, resc_res, mtimes, nmigs, ms, δ, red, f_base,
        f_resc
    )
end
