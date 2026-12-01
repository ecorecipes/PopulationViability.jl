# Mechanistic scalar and stage-structured stochastic Population Viability Analysis (PVA):
# demographic stochasticity (Binomial/Multinomial survival + Poisson reproduction),
# correlated & AR(1) temporally autocorrelated environmental stochasticity, catastrophes,
# density dependence (:none, :ceiling, :ricker, :beverton_holt, :theta_logistic),
# weak and strong Allee effects, and CRN vital-rate sensitivity/elasticity analysis.

const VALID_DENSITY_MODES = (:none, :ceiling, :ricker, :beverton_holt, :theta_logistic)
const VALID_ALLEE_MODES = (:none, :weak, :strong)

"""
    StochasticPVAModel(U, F; kwargs...)
    StochasticPVAModel(; survival, fecundity, kwargs...)
    StochasticPVAModel(mpm::MatrixProjectionModel; kwargs...)

Immutable mechanistic stochastic population viability model supporting both unstructured
(scalar, `n_stages = 1`) and stage-structured (`n_stages >= 2`) life cycles. When
`MatrixProjectionModels.jl` is loaded, `StochasticPVAModel(mpm; kwargs...)` constructs a
stage-structured model directly from a decomposed `MatrixProjectionModel` (`U`, `F + C`,
and `stage_names`).

# Vital Rates
- `U::Matrix{Float64}`: `S × S` survival/growth/stasis transition matrix (`U[i, j] >= 0`,
  column sums ``\\le 1``).
- `F::Matrix{Float64}`: `S × S` per-capita fecundity matrix (`F[i, j] >= 0`).
- Convenience scalar constructor `StochasticPVAModel(; survival, fecundity, ...)` builds a
  1-stage model with `U = [survival;;]` and `F = [fecundity;;]`.

# Stochastic & Ecological Mechanisms (Keyword Arguments)
- `stage_names::Vector{Symbol}`: stage labels (defaults to `[:total]` for scalar or
  `[:stage_1, ...]`).
- `demographic_stochasticity::Bool = true`: when `true`, survival/stage transitions are
  drawn from exact Multinomial/Binomial distributions and offspring from Poisson
  distributions on integer abundances; when `false`, abundances evolve continuously.
- `env_sd_survival`: scalar or length-`S` vector of environmental noise SDs on logit total
  stage survival (default `0.0`).
- `env_sd_fecundity`: scalar or length-`S` vector of log-normal environmental noise SDs on
  stage fecundity (mean-preserving ``\\exp(\\sigma z - \\sigma^2 / 2)``, default `0.0`).
- `env_corr`: `nothing` (independent), a scalar correlation in `[-1, 1]` between survival
  and fecundity shocks, or a `(2S) × (2S)` positive-semidefinite correlation matrix
  ordered `[survival_1..S, fecundity_1..S]`.
- `env_autocorr::Float64 = 0.0`: stationary AR(1) temporal autocorrelation ``\\phi \\in (-1, 1)``
  of environmental shocks: ``z_t = \\phi z_{t-1} + \\sqrt{1 - \\phi^2} L \\varepsilon_t``.
- `catastrophe_prob::Float64 = 0.0`: per-step probability ``p_{\\text{cat}} \\in [0, 1]`` of a
  catastrophe event.
- `catastrophe_survival_mult::Float64 = 0.5`: multiplicative survival factor during a
  catastrophe (`∈ [0, 1]`).
- `catastrophe_fecundity_mult::Float64 = 0.5`: multiplicative fecundity factor during a
  catastrophe (`∈ [0, 1]`).
- `density_dependence::Symbol = :none`: one of `:none`, `:ceiling`, `:ricker`,
  `:beverton_holt`, or `:theta_logistic`.
- `carrying_capacity::Float64 = Inf`: equilibrium total population size ``K > 0`` (required
  to be finite when `density_dependence != :none`). When ``\\rho(U) < 1 < \\rho(U + F)``,
  `:ricker`, `:beverton_holt`, and `:theta_logistic` calibrate fecundity scaling so
  deterministic equilibrium total abundance equals ``K`` identically.
- `theta::Float64 = 1.0`: shape exponent ``\\theta > 0`` for `:theta_logistic`.
- `allee_threshold::Float64 = 0.0`: Allee half-saturation scale ``A \\ge 0``.
- `allee_type::Symbol = :none`: `:none`, `:weak` (fecundity factor
  ``\\alpha_{\\min} + (1 - \\alpha_{\\min}) N / (N + A)``), or `:strong` (mating-limitation
  factor ``N / (N + A)``, driving ``\\lambda(N) \\to \\rho(U) < 1`` as ``N \\to 0``). If
  `allee_threshold > 0` and `allee_type == :none`, defaults automatically to `:strong`.
- `allee_min_factor::Float64 = 0.5`: baseline low-density fecundity multiplier
  ``\\alpha_{\\min} \\in (0, 1)`` used when `allee_type == :weak`.
"""
struct StochasticPVAModel
    U::Matrix{Float64}
    F::Matrix{Float64}
    stage_names::Vector{Symbol}
    demographic_stochasticity::Bool
    env_sd_survival::Vector{Float64}
    env_sd_fecundity::Vector{Float64}
    env_chol::Matrix{Float64}
    env_autocorr::Float64
    catastrophe_prob::Float64
    catastrophe_survival_mult::Float64
    catastrophe_fecundity_mult::Float64
    density_dependence::Symbol
    carrying_capacity::Float64
    theta::Float64
    dd_c_star::Union{Nothing,Float64}
    allee_threshold::Float64
    allee_type::Symbol
    allee_min_factor::Float64
    base_stage_survival::Vector{Float64}
    stable_dist::Vector{Float64}
end

function StochasticPVAModel(U::AbstractMatrix{<:Real}, F::AbstractMatrix{<:Real};
                            stage_names::Union{Nothing,AbstractVector{Symbol}}=nothing,
                            demographic_stochasticity::Bool=true,
                            env_sd_survival=0.0,
                            env_sd_fecundity=0.0,
                            env_corr=nothing,
                            env_autocorr::Real=0.0,
                            catastrophe_prob::Real=0.0,
                            catastrophe_survival_mult::Real=0.5,
                            catastrophe_fecundity_mult::Real=0.5,
                            density_dependence::Symbol=:none,
                            carrying_capacity::Real=Inf,
                            theta::Real=1.0,
                            allee_threshold::Real=0.0,
                            allee_type::Symbol=:none,
                            allee_min_factor::Real=0.5)
    Um, Fm = _validate_stage_matrices(U, F)
    S = size(Um, 1)
    snames = if stage_names === nothing
        S == 1 ? Symbol[:total] : Symbol[Symbol("stage_", i) for i in 1:S]
    else
        length(stage_names) == S ||
            throw(PVADomainError(:stage_names, length(stage_names),
                                 "stage_names length must equal n_stages = $S"))
        collect(Symbol, stage_names)
    end
    sd_s = _expand_stage_sd(env_sd_survival, S, :env_sd_survival)
    sd_f = _expand_stage_sd(env_sd_fecundity, S, :env_sd_fecundity)
    L = _build_env_cholesky(S, env_corr)
    ϕ = Float64(env_autocorr)
    (isfinite(ϕ) && -1.0 < ϕ < 1.0) ||
        throw(PVADomainError(:env_autocorr, env_autocorr,
                             "env_autocorr must lie strictly inside (-1, 1)"))
    p_cat = _check_prob(catastrophe_prob, :catastrophe_prob)
    c_surv = _check_prob(catastrophe_survival_mult, :catastrophe_survival_mult)
    c_fec = _check_prob(catastrophe_fecundity_mult, :catastrophe_fecundity_mult)

    density_dependence in VALID_DENSITY_MODES ||
        throw(PVADomainError(:density_dependence, density_dependence,
                             "density_dependence must be one of $(VALID_DENSITY_MODES)"))
    K = Float64(carrying_capacity)
    if density_dependence === :none
        (!isnan(K) && K > 0.0) ||
            throw(PVADomainError(:carrying_capacity, carrying_capacity,
                                 "carrying_capacity must be > 0"))
    else
        (isfinite(K) && K > 0.0) ||
            throw(PVADomainError(:carrying_capacity, carrying_capacity,
                                 "carrying_capacity must be finite and > 0 when density_dependence = :$(density_dependence)"))
    end
    θ = _check_pos(theta, :theta)
    c_star = density_dependence in (:ricker, :beverton_holt, :theta_logistic) ?
             _calibrate_fecundity_multiplier(Um, Fm) : nothing

    allee_type in VALID_ALLEE_MODES ||
        throw(PVADomainError(:allee_type, allee_type,
                             "allee_type must be one of $(VALID_ALLEE_MODES)"))
    A = _check_nonneg(allee_threshold, :allee_threshold)
    eff_allee = (A > 0.0 && allee_type === :none) ? :strong :
                (A == 0.0 ? :none : allee_type)
    a_min = _check_prob(allee_min_factor, :allee_min_factor; strict_lower=true,
                        strict_upper=true)

    base_s = vec(sum(Um; dims=1))
    sdist = _stable_distribution_vec(Um .+ Fm)
    return StochasticPVAModel(Um, Fm, snames, demographic_stochasticity, sd_s, sd_f, L, ϕ,
                              p_cat, c_surv, c_fec, density_dependence, K, θ, c_star, A,
                              eff_allee, a_min, base_s, sdist)
end

function StochasticPVAModel(; survival::Real, fecundity::Real, kwargs...)
    s = _check_prob(survival, :survival)
    f = _check_nonneg(fecundity, :fecundity)
    return StochasticPVAModel(reshape(Float64[s], 1, 1), reshape(Float64[f], 1, 1);
                              kwargs...)
end

"""
    deterministic_growth_rate(model::StochasticPVAModel) -> Float64

Return the low-density deterministic asymptotic growth rate ``\\lambda_0 = \\rho(U + F)``
(dominant eigenvalue of the baseline projection matrix).
"""
deterministic_growth_rate(m::StochasticPVAModel) = _spectral_radius(m.U .+ m.F)

"""
    stable_stage_distribution(model::StochasticPVAModel) -> Vector{Float64}

Return a copy of the right Perron eigenvector of ``U + F``, normalised to sum to 1.
"""
stable_stage_distribution(m::StochasticPVAModel) = copy(m.stable_dist)

# Density-dependence multiplier on fecundity at total abundance N.
@inline function _dd_fecundity_multiplier(m::StochasticPVAModel, N::Float64)
    dd = m.density_dependence
    (dd === :none || dd === :ceiling) && return 1.0
    ratio = N / m.carrying_capacity
    c = m.dd_c_star
    if dd === :ricker
        if c === nothing
            return exp(-ratio)
        else
            return exp(log(c) * ratio)
        end
    elseif dd === :beverton_holt
        if c === nothing
            return 1.0 / (1.0 + ratio)
        else
            return 1.0 / (1.0 + (1.0 / c - 1.0) * ratio)
        end
    else # :theta_logistic
        r_th = ratio^(m.theta)
        if c === nothing
            return max(0.0, 1.0 - r_th)
        else
            return max(0.0, 1.0 - (1.0 - c) * r_th)
        end
    end
end

# Allee-effect multiplier on fecundity at total abundance N.
@inline function _allee_multiplier(m::StochasticPVAModel, N::Float64)
    at = m.allee_type
    (at === :none || m.allee_threshold <= 0.0) && return 1.0
    N <= 0.0 && return (at === :strong ? 0.0 : m.allee_min_factor)
    frac = N / (N + m.allee_threshold)
    return at === :strong ? frac : (m.allee_min_factor + (1.0 - m.allee_min_factor) * frac)
end

# Core one-step updater shared by StochasticPVAModel, EcoEvoPVAModel, and translocations.
function _step_mechanistic!(n_next::Vector{Float64}, n_next_int::Vector{Int},
                            U_buf::Matrix{Float64}, F_buf::Matrix{Float64},
                            z_env::Vector{Float64}, eps_buf::Vector{Float64},
                            m::StochasticPVAModel, n_curr::Vector{Float64},
                            n_curr_int::Vector{Int}, env_rng::AbstractRNG,
                            demo_rng::AbstractRNG,
                            surv_stage_mult::Union{Nothing,Vector{Float64}}=nothing,
                            fec_global_mult::Float64=1.0)
    S = size(m.U, 1)
    dim = 2 * S

    # Always advance environmental & catastrophe streams unconditionally for exact CRN!
    @inbounds for k in 1:dim
        eps_buf[k] = randn(env_rng)
    end
    u_cat = rand(env_rng)
    is_cat = u_cat < m.catastrophe_prob

    # AR(1) stationary update z_t = φ z_{t-1} + sqrt(1 - φ^2) * L * ε_t
    ϕ = m.env_autocorr
    innov_scale = sqrt(max(0.0, 1.0 - ϕ * ϕ))
    @inbounds for i in 1:dim
        acc = 0.0
        for j in 1:dim
            acc += m.env_chol[i, j] * eps_buf[j]
        end
        z_env[i] = ϕ * z_env[i] + innov_scale * acc
    end

    N_tot = 0.0
    @inbounds for i in 1:S
        N_tot += n_curr[i]
    end
    if N_tot <= 0.0
        fill!(n_next, 0.0)
        fill!(n_next_int, 0)
        return 0.0
    end

    dd_m = _dd_fecundity_multiplier(m, N_tot)
    al_m = _allee_multiplier(m, N_tot)
    cat_s = is_cat ? m.catastrophe_survival_mult : 1.0
    cat_f = is_cat ? m.catastrophe_fecundity_mult : 1.0
    tot_fec_m = dd_m * al_m * cat_f * fec_global_mult

    # Build realised U_buf and F_buf for this step
    @inbounds for j in 1:S
        base_sj = m.base_stage_survival[j]
        sd_sj = m.env_sd_survival[j]
        sj_env = if base_sj <= 0.0
            0.0
        elseif sd_sj > 0.0
            _logistic(_logit(base_sj) + sd_sj * z_env[j])
        else
            base_sj
        end
        s_extra = surv_stage_mult === nothing ? 1.0 : surv_stage_mult[j]
        s_scale = base_sj > 0.0 ?
                  clamp((sj_env / base_sj) * cat_s * s_extra, 0.0,
                        1.0 / base_sj) : 0.0

        sd_fj = m.env_sd_fecundity[j]
        f_env = sd_fj > 0.0 ? exp(sd_fj * z_env[S + j] - 0.5 * sd_fj * sd_fj) : 1.0
        f_scale = f_env * tot_fec_m

        col_sum = 0.0
        for i in 1:S
            uij = m.U[i, j] * s_scale
            U_buf[i, j] = uij
            col_sum += uij
            F_buf[i, j] = m.F[i, j] * f_scale
        end
        if col_sum > 1.0
            inv_c = 1.0 / col_sum
            for i in 1:S
                U_buf[i, j] *= inv_c
            end
        end
    end

    if m.demographic_stochasticity
        fill!(n_next_int, 0)
        @inbounds for j in 1:S
            nj = n_curr_int[j]
            nj <= 0 && continue
            _add_multinomial_transitions!(n_next_int, demo_rng, nj, U_buf, j)
            for i in 1:S
                fij = F_buf[i, j]
                if fij > 0.0
                    n_next_int[i] += _safe_poisson(demo_rng, nj * fij)
                end
            end
        end
        # Ceiling cap if requested
        tot_int = sum(n_next_int)
        if m.density_dependence === :ceiling && tot_int > m.carrying_capacity
            scale = m.carrying_capacity / tot_int
            @inbounds for i in 1:S
                n_next[i] = n_next_int[i] * scale
            end
            capped = _normalize_integer_stages(n_next)
            @inbounds for i in 1:S
                n_next_int[i] = capped[i]
                n_next[i] = Float64(capped[i])
            end
        else
            @inbounds for i in 1:S
                n_next[i] = Float64(n_next_int[i])
            end
        end
    else
        fill!(n_next, 0.0)
        @inbounds for j in 1:S
            nj = n_curr[j]
            nj <= 0.0 && continue
            for i in 1:S
                n_next[i] += (U_buf[i, j] + F_buf[i, j]) * nj
            end
        end
        tot_f = sum(n_next)
        if m.density_dependence === :ceiling && tot_f > m.carrying_capacity
            scale = m.carrying_capacity / tot_f
            @inbounds for i in 1:S
                n_next[i] *= scale
            end
        end
    end
    return sum(n_next)
end

"""
    PVAResult

Immutable summary of a Monte Carlo mechanistic PVA simulation (from [`simulate_pva`](@ref)).

# Fields
- `times::Vector{Int}`: time steps `0:horizon`.
- `extinction_prob::Vector{Float64}`: cumulative quasi-extinction probability ``\\hat{P}_{\\text{ext}}(t)``.
- `extinction_ci_lower::Vector{Float64}`, `extinction_ci_upper::Vector{Float64}`: exact
  Clopper–Pearson confidence bounds at each step `t`.
- `final_extinction_prob::Float64`: ``\\hat{P}_{\\text{ext}}(T)`` at `t = horizon`.
- `final_extinction_ci::Tuple{Float64,Float64}`: Clopper–Pearson CI at `t = horizon`.
- `mean_time_to_extinction::Float64`: mean hitting time among trajectories reaching quasi-extinction (`NaN` if none).
- `median_time_to_extinction::Float64`: median hitting time among extinct trajectories (`NaN` if none).
- `unconditional_median_time::Float64`: first time step where ``\\hat{P}_{\\text{ext}}(t) \\ge 0.5`` (`Inf` if never reached).
- `mean_abundance::Vector{Float64}`, `median_abundance::Vector{Float64}`: summary trajectories of total abundance.
- `quantile_probs::Vector{Float64}`: quantile levels (default `[0.05, 0.25, 0.5, 0.75, 0.95]`).
- `abundance_quantiles::Matrix{Float64}`: `(horizon + 1) × length(quantile_probs)` quantile trajectories.
- `stochastic_growth_rate::Float64`, `stochastic_growth_se::Float64`: realised mean annual log-growth rate ``\\hat{r}_s`` and its replicate standard error.
- `n_reps::Int`, `horizon::Int`, `n0::Vector{Float64}`, `quasi_extinction_threshold::Float64`, `conf::Float64`.
- `trajectories::Union{Nothing,Matrix{Float64}}`: optional `n_reps × (horizon + 1)` total abundance matrix when `store_trajectories = true`.
- `mean_inbreeding::Union{Nothing,Vector{Float64}}`: mean inbreeding coefficient ``\\bar{F}_t`` across surviving replicates (populated for [`EcoEvoPVAModel`](@ref)).
"""
struct PVAResult
    times::Vector{Int}
    extinction_prob::Vector{Float64}
    extinction_ci_lower::Vector{Float64}
    extinction_ci_upper::Vector{Float64}
    final_extinction_prob::Float64
    final_extinction_ci::Tuple{Float64,Float64}
    mean_time_to_extinction::Float64
    median_time_to_extinction::Float64
    unconditional_median_time::Float64
    mean_abundance::Vector{Float64}
    median_abundance::Vector{Float64}
    quantile_probs::Vector{Float64}
    abundance_quantiles::Matrix{Float64}
    stochastic_growth_rate::Float64
    stochastic_growth_se::Float64
    n_reps::Int
    horizon::Int
    n0::Vector{Float64}
    quasi_extinction_threshold::Float64
    conf::Float64
    trajectories::Union{Nothing,Matrix{Float64}}
    mean_inbreeding::Union{Nothing,Vector{Float64}}
end

function _summarize_pva_runs(tot_mat::Matrix{Float64}, hit_times::Vector{Int},
                             r_rep_means::Vector{Float64}, n_valid_r::Int,
                             n0_vec::Vector{Float64}, nx::Float64, conf::Float64,
                             q_probs::Vector{Float64}, store_trajectories::Bool,
                             mean_F::Union{Nothing,Vector{Float64}}=nothing)
    n_reps, T1 = size(tot_mat)
    horizon = T1 - 1
    times = collect(0:horizon)
    ext_counts = zeros(Int, T1)
    @inbounds for r in 1:n_reps
        ht = hit_times[r]
        if ht >= 0
            for idx in (ht + 1):T1
                ext_counts[idx] += 1
            end
        end
    end
    ext_prob = Vector{Float64}(undef, T1)
    ci_lo = Vector{Float64}(undef, T1)
    ci_hi = Vector{Float64}(undef, T1)
    @inbounds for idx in 1:T1
        k = ext_counts[idx]
        ext_prob[idx] = k / n_reps
        lo, hi = _clopper_pearson_ci(k, n_reps, conf)
        ci_lo[idx] = lo
        ci_hi[idx] = hi
    end

    extinct_hts = Float64[float(h) for h in hit_times if h >= 0]
    mean_tte = isempty(extinct_hts) ? NaN : mean(extinct_hts)
    med_tte = isempty(extinct_hts) ? NaN : median(extinct_hts)
    uncond_idx = findfirst(>=(0.5), ext_prob)
    uncond_med = uncond_idx === nothing ? Inf : Float64(times[uncond_idx])

    mean_ab = Vector{Float64}(undef, T1)
    med_ab = Vector{Float64}(undef, T1)
    nq = length(q_probs)
    q_mat = Matrix{Float64}(undef, T1, nq)
    col = Vector{Float64}(undef, n_reps)
    @inbounds for idx in 1:T1
        acc = 0.0
        for r in 1:n_reps
            v = tot_mat[r, idx]
            col[r] = v
            acc += v
        end
        mean_ab[idx] = acc / n_reps
        med_ab[idx] = median(col)
        for qj in 1:nq
            q_mat[idx, qj] = quantile(col, q_probs[qj])
        end
    end

    rs_mean = n_valid_r > 0 ? mean(@view r_rep_means[1:n_valid_r]) : NaN
    rs_se = n_valid_r > 1 ? std(@view r_rep_means[1:n_valid_r]) / sqrt(n_valid_r) : 0.0

    return PVAResult(times, ext_prob, ci_lo, ci_hi, ext_prob[end],
                     (ci_lo[end], ci_hi[end]), mean_tte, med_tte, uncond_med, mean_ab,
                     med_ab, copy(q_probs), q_mat, rs_mean, rs_se, n_reps, horizon,
                     copy(n0_vec), nx, conf, store_trajectories ? copy(tot_mat) : nothing,
                     mean_F)
end

"""
    simulate_pva(model::StochasticPVAModel; n0, horizon=50, n_reps=1000,
                 quasi_extinction_threshold=1, conf=0.95,
                 quantile_probs=[0.05, 0.25, 0.5, 0.75, 0.95],
                 store_trajectories=false, rng=Xoshiro(1)) -> PVAResult

Run `n_reps` Monte Carlo trajectories of `model` over `0:horizon` starting from initial
abundance `n0` (scalar total abundance distributed across the stable stage distribution,
or an explicit length-`S` stage vector).

Uses separated per-replicate environmental and demographic sub-streams derived from `rng`
so Common Random Numbers (CRN) remain tightly coupled across vital-rate perturbations,
minimum viable population searches, and management interventions.
"""
function simulate_pva(model::StochasticPVAModel; n0, horizon::Integer=50,
                      n_reps::Integer=1000, quasi_extinction_threshold::Real=1,
                      conf::Real=0.95,
                      quantile_probs::AbstractVector{<:Real}=[0.05, 0.25, 0.5, 0.75, 0.95],
                      store_trajectories::Bool=false, rng::AbstractRNG=Xoshiro(1))
    H = Int(horizon)
    H >= 1 || throw(PVADomainError(:horizon, horizon, "horizon must be >= 1"))
    R = Int(n_reps)
    R >= 1 || throw(PVADomainError(:n_reps, n_reps, "n_reps must be >= 1"))
    nx = _check_nonneg(quasi_extinction_threshold, :quasi_extinction_threshold)
    c = _check_conf(conf)
    q_probs = Float64[_check_prob(q, :quantile_probs) for q in quantile_probs]
    S = size(model.U, 1)
    n0_vec = _normalize_stage_vector(n0, S, model.stable_dist)
    n0_int = _normalize_integer_stages(n0_vec)
    n0_start = model.demographic_stochasticity ? Float64.(n0_int) : copy(n0_vec)

    base_seed = rand(rng, UInt64)
    tot_mat = Matrix{Float64}(undef, R, H + 1)
    hit_times = fill(-1, R)
    r_rep_means = Vector{Float64}(undef, R)
    n_valid_r = 0

    U_buf = Matrix{Float64}(undef, S, S)
    F_buf = Matrix{Float64}(undef, S, S)
    z_env = Vector{Float64}(undef, 2 * S)
    eps_buf = Vector{Float64}(undef, 2 * S)
    n_curr = Vector{Float64}(undef, S)
    n_next = Vector{Float64}(undef, S)
    n_curr_int = Vector{Int}(undef, S)
    n_next_int = Vector{Int}(undef, S)

    init_tot = sum(n0_start)
    @inbounds for rep in 1:R
        env_rng = Xoshiro(hash((base_seed, rep, UInt64(0x9e3779b97f4a7c15))))
        demo_rng = Xoshiro(hash((base_seed, rep, UInt64(0xbf58476d1ce4e5b9))))
        # Stationary draw for initial environmental state z_0 ~ N(0, R)
        for k in 1:(2 * S)
            eps_buf[k] = randn(env_rng)
        end
        for i in 1:(2 * S)
            acc = 0.0
            for j in 1:(2 * S)
                acc += model.env_chol[i, j] * eps_buf[j]
            end
            z_env[i] = acc
        end

        copyto!(n_curr, n0_start)
        copyto!(n_curr_int, n0_int)
        tot_mat[rep, 1] = init_tot
        extinct = init_tot <= nx
        if extinct
            hit_times[rep] = 0
        end
        prev_tot = init_tot
        log_r_sum = 0.0
        log_r_cnt = 0

        for t in 1:H
            new_tot = _step_mechanistic!(n_next, n_next_int, U_buf, F_buf, z_env, eps_buf,
                                         model, n_curr, n_curr_int, env_rng, demo_rng)
            tot_mat[rep, t + 1] = new_tot
            if prev_tot > 0.0 && new_tot > 0.0
                log_r_sum += log(new_tot / prev_tot)
                log_r_cnt += 1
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

    return _summarize_pva_runs(tot_mat, hit_times, r_rep_means, n_valid_r, n0_start, nx, c,
                               q_probs, store_trajectories)
end

# ==============================================================================
# Vital-rate sensitivity & elasticity via Common Random Numbers
# ==============================================================================

"""
    PVAElasticityResult

Vital-rate and threat-parameter sensitivity and elasticity analysis computed via Common
Random Numbers (CRN) finite differences around a baseline mechanistic PVA.

# Fields
- `parameters::Vector{Symbol}`: perturbed parameter names.
- `baseline_values::Vector{Float64}`: baseline scalar summaries for each parameter.
- `extinction_sensitivity::Vector{Float64}`: ``\\partial P_{\\text{ext}}(T) / \\partial \\theta``.
- `extinction_elasticity::Vector{Float64}`: ``(\\theta / P_{\\text{ext}}(T)) \\partial P_{\\text{ext}}(T) / \\partial \\theta`` (`NaN` if baseline ``P_{\\text{ext}}(T) = 0``).
- `growth_sensitivity::Vector{Float64}`: ``\\partial \\hat{r}_s / \\partial \\theta``.
- `growth_elasticity::Vector{Float64}`: ``(\\theta / |\\hat{r}_s|) \\partial \\hat{r}_s / \\partial \\theta``.
- `tte_sensitivity::Vector{Float64}`: ``\\partial \\bar{T}_{\\text{ext}} / \\partial \\theta``.
- `baseline_result::PVAResult`: unperturbed baseline simulation.
- `delta::Float64`: relative perturbation fraction used.
"""
struct PVAElasticityResult
    parameters::Vector{Symbol}
    baseline_values::Vector{Float64}
    extinction_sensitivity::Vector{Float64}
    extinction_elasticity::Vector{Float64}
    growth_sensitivity::Vector{Float64}
    growth_elasticity::Vector{Float64}
    tte_sensitivity::Vector{Float64}
    baseline_result::PVAResult
    delta::Float64
end

function _rebuild_stochastic_model(m::StochasticPVAModel; U=m.U, F=m.F,
                                   env_sd_survival=m.env_sd_survival,
                                   env_sd_fecundity=m.env_sd_fecundity,
                                   catastrophe_prob=m.catastrophe_prob,
                                   carrying_capacity=m.carrying_capacity,
                                   allee_threshold=m.allee_threshold)
    # Reconstruct exact correlation matrix R = L * L'
    R = m.env_chol * m.env_chol'
    # Clamp diagonal to 1.0 cleanly for floating-point hygiene
    for i in axes(R, 1)
        R[i, i] = 1.0
    end
    R = 0.5 .* (R .+ R')
    return StochasticPVAModel(U, F; stage_names=m.stage_names,
                              demographic_stochasticity=m.demographic_stochasticity,
                              env_sd_survival, env_sd_fecundity, env_corr=R,
                              env_autocorr=m.env_autocorr, catastrophe_prob,
                              catastrophe_survival_mult=m.catastrophe_survival_mult,
                              catastrophe_fecundity_mult=m.catastrophe_fecundity_mult,
                              density_dependence=m.density_dependence, carrying_capacity,
                              theta=m.theta, allee_threshold, allee_type=m.allee_type,
                              allee_min_factor=m.allee_min_factor)
end

function _scale_U_clamped(U::Matrix{Float64}, factor::Float64)
    U_new = U .* factor
    for j in axes(U_new, 2)
        cs = sum(@view U_new[:, j])
        if cs > 1.0
            U_new[:, j] ./= cs
        end
    end
    return U_new
end

function _crn_central_diff(eval_fn, val0::Float64, lo_model, hi_model, lo_val::Float64,
                           hi_val::Float64, base_res::PVAResult)
    h = hi_val - lo_val
    res_lo = eval_fn(lo_model)
    res_hi = eval_fn(hi_model)
    d_pext = (res_hi.final_extinction_prob - res_lo.final_extinction_prob) / h
    e_pext = base_res.final_extinction_prob > 0.0 ?
             (val0 / base_res.final_extinction_prob) * d_pext : NaN
    d_rs = (res_hi.stochastic_growth_rate - res_lo.stochastic_growth_rate) / h
    e_rs = (isfinite(base_res.stochastic_growth_rate) &&
            abs(base_res.stochastic_growth_rate) > 1e-12) ?
           (val0 / abs(base_res.stochastic_growth_rate)) * d_rs : NaN
    d_tte = (isfinite(res_hi.mean_time_to_extinction) &&
             isfinite(res_lo.mean_time_to_extinction)) ?
            (res_hi.mean_time_to_extinction - res_lo.mean_time_to_extinction) / h : NaN
    return d_pext, e_pext, d_rs, e_rs, d_tte
end

struct _PVACRNRunner{M,N}
    n0::N
    horizon::Int
    n_reps::Int
    nx::Float64
    seed::UInt64
end

function (r::_PVACRNRunner)(model)
    return simulate_pva(model; n0=r.n0, horizon=r.horizon, n_reps=r.n_reps,
                        quasi_extinction_threshold=r.nx, rng=Xoshiro(r.seed))
end

"""
    pva_elasticity(model::StochasticPVAModel; n0, horizon=50, n_reps=1000,
                   quasi_extinction_threshold=1, delta=0.05,
                   rng=Xoshiro(1)) -> PVAElasticityResult

Compute Common Random Numbers (CRN) finite-difference sensitivities and elasticities of
final quasi-extinction probability ``P_{\\text{ext}}(T)``, stochastic growth rate
``\\hat{r}_s``, and conditional mean time to extinction with respect to active vital rates
and threat parameters (`:survival`, `:fecundity`, `:env_sd_survival`, `:env_sd_fecundity`,
`:catastrophe_prob`, `:carrying_capacity`, `:allee_threshold`).
"""
function pva_elasticity(model::StochasticPVAModel; n0, horizon::Integer=50,
                        n_reps::Integer=1000, quasi_extinction_threshold::Real=1,
                        delta::Real=0.05, rng::AbstractRNG=Xoshiro(1))
    δ = _check_prob(delta, :delta; strict_lower=true, strict_upper=true)
    seed = rand(rng, UInt64)
    runner = _PVACRNRunner{StochasticPVAModel,typeof(n0)}(n0, Int(horizon), Int(n_reps),
                                                          Float64(quasi_extinction_threshold),
                                                          seed)
    base_res = runner(model)

    params = Symbol[]
    base_vals = Float64[]
    ext_sens = Float64[]
    ext_elas = Float64[]
    r_sens = Float64[]
    r_elas = Float64[]
    tte_sens = Float64[]

    # 1. Survival (scaled proportionally across stages)
    s0 = mean(model.base_stage_survival)
    if s0 > 0.0
        lo_m = _rebuild_stochastic_model(model; U=_scale_U_clamped(model.U, 1.0 - δ))
        hi_m = _rebuild_stochastic_model(model; U=_scale_U_clamped(model.U, 1.0 + δ))
        lo_s = mean(lo_m.base_stage_survival)
        hi_s = mean(hi_m.base_stage_survival)
        if hi_s > lo_s
            ds, de, rs, re, ts = _crn_central_diff(runner, s0, lo_m, hi_m, lo_s, hi_s,
                                                   base_res)
            push!(params, :survival)
            push!(base_vals, s0)
            push!(ext_sens, ds)
            push!(ext_elas, de)
            push!(r_sens, rs)
            push!(r_elas, re)
            push!(tte_sens, ts)
        end
    end

    # 2. Fecundity
    f0 = mean(sum(model.F; dims=1))
    if f0 > 0.0
        lo_m = _rebuild_stochastic_model(model; F=model.F .* (1.0 - δ))
        hi_m = _rebuild_stochastic_model(model; F=model.F .* (1.0 + δ))
        ds, de, rs, re, ts = _crn_central_diff(runner, f0, lo_m, hi_m, f0 * (1.0 - δ),
                                               f0 * (1.0 + δ), base_res)
        push!(params, :fecundity)
        push!(base_vals, f0)
        push!(ext_sens, ds)
        push!(ext_elas, de)
        push!(r_sens, rs)
        push!(r_elas, re)
        push!(tte_sens, ts)
    end

    # 3. Environmental survival SD
    es0 = mean(model.env_sd_survival)
    if es0 > 0.0
        lo_m = _rebuild_stochastic_model(model;
                                         env_sd_survival=model.env_sd_survival .* (1.0 - δ))
        hi_m = _rebuild_stochastic_model(model;
                                         env_sd_survival=model.env_sd_survival .* (1.0 + δ))
        ds, de, rs, re, ts = _crn_central_diff(runner, es0, lo_m, hi_m, es0 * (1.0 - δ),
                                               es0 * (1.0 + δ), base_res)
        push!(params, :env_sd_survival)
        push!(base_vals, es0)
        push!(ext_sens, ds)
        push!(ext_elas, de)
        push!(r_sens, rs)
        push!(r_elas, re)
        push!(tte_sens, ts)
    end

    # 4. Environmental fecundity SD
    ef0 = mean(model.env_sd_fecundity)
    if ef0 > 0.0
        lo_m = _rebuild_stochastic_model(model;
                                         env_sd_fecundity=model.env_sd_fecundity .*
                                                          (1.0 - δ))
        hi_m = _rebuild_stochastic_model(model;
                                         env_sd_fecundity=model.env_sd_fecundity .*
                                                          (1.0 + δ))
        ds, de, rs, re, ts = _crn_central_diff(runner, ef0, lo_m, hi_m, ef0 * (1.0 - δ),
                                               ef0 * (1.0 + δ), base_res)
        push!(params, :env_sd_fecundity)
        push!(base_vals, ef0)
        push!(ext_sens, ds)
        push!(ext_elas, de)
        push!(r_sens, rs)
        push!(r_elas, re)
        push!(tte_sens, ts)
    end

    # 5. Catastrophe probability
    pc0 = model.catastrophe_prob
    if pc0 > 0.0
        lo_p = max(0.0, pc0 * (1.0 - δ))
        hi_p = min(1.0, pc0 * (1.0 + δ))
        if hi_p > lo_p
            lo_m = _rebuild_stochastic_model(model; catastrophe_prob=lo_p)
            hi_m = _rebuild_stochastic_model(model; catastrophe_prob=hi_p)
            ds, de, rs, re, ts = _crn_central_diff(runner, pc0, lo_m, hi_m, lo_p, hi_p,
                                                   base_res)
            push!(params, :catastrophe_prob)
            push!(base_vals, pc0)
            push!(ext_sens, ds)
            push!(ext_elas, de)
            push!(r_sens, rs)
            push!(r_elas, re)
            push!(tte_sens, ts)
        end
    end

    # 6. Carrying capacity
    if model.density_dependence !== :none && isfinite(model.carrying_capacity)
        K0 = model.carrying_capacity
        lo_m = _rebuild_stochastic_model(model; carrying_capacity=K0 * (1.0 - δ))
        hi_m = _rebuild_stochastic_model(model; carrying_capacity=K0 * (1.0 + δ))
        ds, de, rs, re, ts = _crn_central_diff(runner, K0, lo_m, hi_m, K0 * (1.0 - δ),
                                               K0 * (1.0 + δ), base_res)
        push!(params, :carrying_capacity)
        push!(base_vals, K0)
        push!(ext_sens, ds)
        push!(ext_elas, de)
        push!(r_sens, rs)
        push!(r_elas, re)
        push!(tte_sens, ts)
    end

    # 7. Allee threshold
    if model.allee_type !== :none && model.allee_threshold > 0.0
        A0 = model.allee_threshold
        lo_m = _rebuild_stochastic_model(model; allee_threshold=A0 * (1.0 - δ))
        hi_m = _rebuild_stochastic_model(model; allee_threshold=A0 * (1.0 + δ))
        ds, de, rs, re, ts = _crn_central_diff(runner, A0, lo_m, hi_m, A0 * (1.0 - δ),
                                               A0 * (1.0 + δ), base_res)
        push!(params, :allee_threshold)
        push!(base_vals, A0)
        push!(ext_sens, ds)
        push!(ext_elas, de)
        push!(r_sens, rs)
        push!(r_elas, re)
        push!(tte_sens, ts)
    end

    return PVAElasticityResult(params, base_vals, ext_sens, ext_elas, r_sens, r_elas,
                               tte_sens, base_res, δ)
end
