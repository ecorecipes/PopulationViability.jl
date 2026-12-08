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
    dd_c_star::Union{Nothing, Float64}
    allee_threshold::Float64
    allee_type::Symbol
    allee_min_factor::Float64
    base_stage_survival::Vector{Float64}
    stable_dist::Vector{Float64}
end

function StochasticPVAModel(
        U::AbstractMatrix{<:Real}, F::AbstractMatrix{<:Real};
        stage_names::Union{Nothing, AbstractVector{Symbol}} = nothing,
        demographic_stochasticity::Bool = true,
        env_sd_survival = 0.0,
        env_sd_fecundity = 0.0,
        env_corr = nothing,
        env_autocorr::Real = 0.0,
        catastrophe_prob::Real = 0.0,
        catastrophe_survival_mult::Real = 0.5,
        catastrophe_fecundity_mult::Real = 0.5,
        density_dependence::Symbol = :none,
        carrying_capacity::Real = Inf,
        theta::Real = 1.0,
        allee_threshold::Real = 0.0,
        allee_type::Symbol = :none,
        allee_min_factor::Real = 0.5
    )
    Um, Fm = _validate_stage_matrices(U, F)
    S = size(Um, 1)
    snames = if stage_names === nothing
        S == 1 ? Symbol[:total] : Symbol[Symbol("stage_", i) for i in 1:S]
    else
        length(stage_names) == S ||
            throw(
            PVADomainError(
                :stage_names, length(stage_names),
                "stage_names length must equal n_stages = $S"
            )
        )
        collect(Symbol, stage_names)
    end
    sd_s = _expand_stage_sd(env_sd_survival, S, :env_sd_survival)
    sd_f = _expand_stage_sd(env_sd_fecundity, S, :env_sd_fecundity)
    L = _build_env_cholesky(S, env_corr)
    ϕ = Float64(env_autocorr)
    (isfinite(ϕ) && -1.0 < ϕ < 1.0) ||
        throw(
        PVADomainError(
            :env_autocorr, env_autocorr,
            "env_autocorr must lie strictly inside (-1, 1)"
        )
    )
    p_cat = _check_prob(catastrophe_prob, :catastrophe_prob)
    c_surv = _check_prob(catastrophe_survival_mult, :catastrophe_survival_mult)
    c_fec = _check_prob(catastrophe_fecundity_mult, :catastrophe_fecundity_mult)

    density_dependence in VALID_DENSITY_MODES ||
        throw(
        PVADomainError(
            :density_dependence, density_dependence,
            "density_dependence must be one of $(VALID_DENSITY_MODES)"
        )
    )
    K = Float64(carrying_capacity)
    if density_dependence === :none
        (!isnan(K) && K > 0.0) ||
            throw(
            PVADomainError(
                :carrying_capacity, carrying_capacity,
                "carrying_capacity must be > 0"
            )
        )
    else
        (isfinite(K) && K > 0.0) ||
            throw(
            PVADomainError(
                :carrying_capacity, carrying_capacity,
                "carrying_capacity must be finite and > 0 when density_dependence = :$(density_dependence)"
            )
        )
    end
    θ = _check_pos(theta, :theta)
    c_star = density_dependence in (:ricker, :beverton_holt, :theta_logistic) ?
        _calibrate_fecundity_multiplier(Um, Fm) : nothing

    allee_type in VALID_ALLEE_MODES ||
        throw(
        PVADomainError(
            :allee_type, allee_type,
            "allee_type must be one of $(VALID_ALLEE_MODES)"
        )
    )
    A = _check_nonneg(allee_threshold, :allee_threshold)
    eff_allee = (A > 0.0 && allee_type === :none) ? :strong :
        (A == 0.0 ? :none : allee_type)
    a_min = _check_prob(
        allee_min_factor, :allee_min_factor; strict_lower = true,
        strict_upper = true
    )

    base_s = vec(sum(Um; dims = 1))
    sdist = _stable_distribution_vec(Um .+ Fm)
    return StochasticPVAModel(
        Um, Fm, snames, demographic_stochasticity, sd_s, sd_f, L, ϕ,
        p_cat, c_surv, c_fec, density_dependence, K, θ, c_star, A,
        eff_allee, a_min, base_s, sdist
    )
end

function StochasticPVAModel(; survival::Real, fecundity::Real, kwargs...)
    s = _check_prob(survival, :survival)
    f = _check_nonneg(fecundity, :fecundity)
    return StochasticPVAModel(
        reshape(Float64[s], 1, 1), reshape(Float64[f], 1, 1);
        kwargs...
    )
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
    return if dd === :ricker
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

# Advance exogenous environmental & catastrophe streams unconditionally (preserving exact CRN)
# and populate realised stage-transition matrix `U_buf` and fecundity matrix `F_buf`.
# Returns `true` if `U_buf` and `F_buf` were populated (`N_tot > 0.0 || compute_if_zero`).
function _realised_rates!(
        U_buf::Matrix{Float64}, F_buf::Matrix{Float64},
        z_env::Vector{Float64}, eps_buf::Vector{Float64},
        m::StochasticPVAModel, N_tot::Float64, env_rng::AbstractRNG,
        surv_stage_mult::Union{Nothing, Vector{Float64}} = nothing,
        fec_global_mult::Float64 = 1.0;
        compute_if_zero::Bool = false
    )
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

    if N_tot <= 0.0 && !compute_if_zero
        return false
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
            clamp(
                (sj_env / base_sj) * cat_s * s_extra, 0.0,
                1.0 / base_sj
            ) : 0.0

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
    return true
end

# Draw one demographic transition step (Multinomial survival + independent Poisson
# reproduction + ceiling cap, or deterministic projection) from precomputed `(U_buf, F_buf)`.
function _draw_step!(
        n_next::Vector{Float64}, n_next_int::Vector{Int},
        m::StochasticPVAModel, U_buf::Matrix{Float64}, F_buf::Matrix{Float64},
        n_curr::Vector{Float64}, n_curr_int::Vector{Int}, demo_rng::AbstractRNG
    )
    S = size(m.U, 1)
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

# Core one-step updater shared by StochasticPVAModel, EcoEvoPVAModel, and translocations.
function _step_mechanistic!(
        n_next::Vector{Float64}, n_next_int::Vector{Int},
        U_buf::Matrix{Float64}, F_buf::Matrix{Float64},
        z_env::Vector{Float64}, eps_buf::Vector{Float64},
        m::StochasticPVAModel, n_curr::Vector{Float64},
        n_curr_int::Vector{Int}, env_rng::AbstractRNG,
        demo_rng::AbstractRNG,
        surv_stage_mult::Union{Nothing, Vector{Float64}} = nothing,
        fec_global_mult::Float64 = 1.0
    )
    S = size(m.U, 1)
    N_tot = 0.0
    @inbounds for i in 1:S
        N_tot += n_curr[i]
    end
    has_pop = _realised_rates!(
        U_buf, F_buf, z_env, eps_buf, m, N_tot, env_rng,
        surv_stage_mult, fec_global_mult
    )
    if !has_pop
        fill!(n_next, 0.0)
        fill!(n_next_int, 0)
        return 0.0
    end
    return _draw_step!(
        n_next, n_next_int, m, U_buf, F_buf, n_curr, n_curr_int, demo_rng
    )
end

# ==============================================================================
# Exact log-space one-step quasi-extinction hit probability kernel
# ==============================================================================

struct _StepHitBuffers
    log_pmf::Vector{Float64}
    log_bin::Vector{Float64}
    log_tmp::Vector{Float64}
end

function _StepHitBuffers(n::Int = 1)
    len = max(1, n)
    return _StepHitBuffers(
        Vector{Float64}(undef, len),
        Vector{Float64}(undef, len),
        Vector{Float64}(undef, len)
    )
end

@inline function _ensure_capacity!(bufs::_StepHitBuffers, len::Int)
    if length(bufs.log_pmf) < len
        resize!(bufs.log_pmf, len)
        resize!(bufs.log_bin, len)
        resize!(bufs.log_tmp, len)
    end
    return bufs
end

@inline function _col_sum_clamped(U::Matrix{Float64}, j::Int, S::Int)
    s = 0.0
    @inbounds for i in 1:S
        s += U[i, j]
    end
    return clamp(s, 0.0, 1.0)
end

@inline function _logsumexp_prefix(v::Vector{Float64}, len::Int)
    max_v = -Inf
    @inbounds for i in 1:len
        vi = v[i]
        if vi > max_v
            max_v = vi
        end
    end
    isinf(max_v) && return max_v
    acc = 0.0
    @inbounds for i in 1:len
        acc += exp(v[i] - max_v)
    end
    return max_v + log(acc)
end

# Exact one-step hit probability P(sum(N_next) <= nx | n_curr, U_buf, F_buf).
# Never mutates any RNG. Handles demographic_stochasticity = false, ceiling caps,
# b < 0, sum(n) == 0, sigma_j in {0, 1}, Lambda == 0, and optional immigration/releases.
function _step_hit_probability(
        m::StochasticPVAModel, U_buf::Matrix{Float64}, F_buf::Matrix{Float64},
        n_curr::Vector{Float64}, n_curr_int::Vector{Int}, nx::Float64,
        bufs::Union{Nothing, _StepHitBuffers} = nothing;
        immigration::Integer = 0, immigration_rate::Real = 0.0
    )
    nx < 0.0 && return 0.0
    isinf(nx) && return 1.0
    imm_int = max(0, Int(immigration))
    imm_rate = max(0.0, Float64(immigration_rate))
    S = size(U_buf, 1)

    if !m.demographic_stochasticity
        tot_curr = 0.0
        @inbounds for j in 1:S
            tot_curr += n_curr[j]
        end
        tot_f = Float64(imm_int) + imm_rate
        if tot_curr > 0.0
            @inbounds for j in 1:S
                nj = n_curr[j]
                nj <= 0.0 && continue
                for i in 1:S
                    tot_f += (U_buf[i, j] + F_buf[i, j]) * nj
                end
            end
        end
        if m.density_dependence === :ceiling && tot_f > m.carrying_capacity
            tot_f = m.carrying_capacity
        end
        return tot_f <= nx ? 1.0 : 0.0
    end

    # Integer demographic stochasticity: sum(N_next) <= nx iff sum(N_next) <= floor(Int, nx)
    nx >= Float64(typemax(Int)) && return 1.0
    b = floor(Int, nx)
    if m.density_dependence === :ceiling && round(Int, m.carrying_capacity) <= b
        return 1.0
    end

    b_rem = b - imm_int
    b_rem < 0 && return 0.0

    # Aggregate total Poisson fecundity rate Lambda and strip deterministic sigma_j == 1 stages
    tot_int = 0
    @inbounds for j in 1:S
        tot_int += n_curr_int[j]
    end
    if tot_int <= 0
        if imm_rate <= 0.0
            return 1.0
        end
        # Only Poisson(imm_rate) contributes
        if b_rem == 0
            return clamp(exp(-imm_rate), 0.0, 1.0)
        end
        if imm_rate > Float64(b_rem)
            lp_hi = -imm_rate + b_rem * log(imm_rate) - logfactorial(b_rem)
            lp_hi + log(b_rem + 1.0) < -750.0 && return 0.0
        end
        work = bufs === nothing ? _StepHitBuffers(b_rem + 1) : _ensure_capacity!(bufs, b_rem + 1)
        log_pmf = work.log_pmf
        log_imm = log(imm_rate)
        log_pmf[1] = -imm_rate
        @inbounds for k in 1:b_rem
            log_pmf[k + 1] = -imm_rate + k * log_imm - logfactorial(k)
        end
        return clamp(exp(_logsumexp_prefix(log_pmf, b_rem + 1)), 0.0, 1.0)
    end

    Λ = imm_rate
    active_n_sum = 0
    @inbounds for j in 1:S
        nj = n_curr_int[j]
        nj <= 0 && continue
        fj_sum = 0.0
        for i in 1:S
            fj_sum += F_buf[i, j]
        end
        Λ += nj * fj_sum
        σj = _col_sum_clamped(U_buf, j, S)
        if σj >= 1.0
            b_rem -= nj
            b_rem < 0 && return 0.0
        elseif σj > 0.0
            active_n_sum += nj
        end
    end

    # Exact b_rem == 0 fast path (zero allocation, sigma_j == 1 already stripped)
    if b_rem == 0
        logp = -Λ
        @inbounds for j in 1:S
            nj = n_curr_int[j]
            nj <= 0 && continue
            σj = _col_sum_clamped(U_buf, j, S)
            if 0.0 < σj < 1.0
                logp += nj * log1p(-σj)
            end
        end
        return clamp(exp(logp), 0.0, 1.0)
    end

    # Certainty shortcut when Lambda == 0 and total active individuals <= b_rem
    if Λ <= 0.0 && active_n_sum <= b_rem
        return 1.0
    end

    # Exact closed-form log-space fast paths for b_rem == 1 and b_rem == 2 (zero arrays,
    # zero subtraction, single log1p per stage). Guards extreme odds > 1e100 cleanly.
    if b_rem == 1
        logp0 = -Λ
        s1 = 0.0
        safe = true
        @inbounds for j in 1:S
            nj = n_curr_int[j]
            nj <= 0 && continue
            σj = _col_sum_clamped(U_buf, j, S)
            if 0.0 < σj < 1.0
                oms = 1.0 - σj
                if oms <= 1.0e-15
                    safe = false
                    break
                end
                logp0 += nj * log1p(-σj)
                s1 += nj * (σj / oms)
            end
        end
        if safe && isfinite(s1) && s1 <= 1.0e150
            return clamp(exp(logp0 + log1p(Λ + s1)), 0.0, 1.0)
        end
    elseif b_rem == 2
        logp0 = -Λ
        s1 = 0.0
        cross2 = 0.0
        safe = true
        @inbounds for j in 1:S
            nj = n_curr_int[j]
            nj <= 0 && continue
            σj = _col_sum_clamped(U_buf, j, S)
            if 0.0 < σj < 1.0
                oms = 1.0 - σj
                if oms <= 1.0e-12
                    safe = false
                    break
                end
                logp0 += nj * log1p(-σj)
                ρj = σj / oms
                tj = nj * ρj
                cross2 += 2.0 * s1 * tj + Float64(nj) * Float64(nj - 1) * (ρj * ρj)
                s1 += tj
            end
        end
        if safe && isfinite(cross2) && s1 <= 1.0e75 && Λ <= 1.0e75
            r1 = Λ + s1
            r2 = 0.5 * (Λ * Λ + 2.0 * Λ * s1 + cross2)
            return clamp(exp(logp0 + log1p(r1 + r2)), 0.0, 1.0)
        end
    end

    # Exact shifted linear convolution over 0:b_rem (stays strictly overflow/underflow-free
    # via per-stage log scaling while eliminating exp/log from the O(b^2) inner loop).
    work = bufs === nothing ? _StepHitBuffers(b_rem + 1) : _ensure_capacity!(bufs, b_rem + 1)
    p = work.log_pmf
    q = work.log_bin
    tmp = work.log_tmp

    log_scale = 0.0
    max_supp = 0
    if Λ <= 0.0
        p[1] = 1.0
        @inbounds for k in 1:b_rem
            p[k + 1] = 0.0
        end
        max_supp = 0
    else
        logΛ = log(Λ)
        max_lp = -Λ
        if b_rem <= 32
            lp = -Λ
            tmp[1] = lp
            @inbounds for k in 1:b_rem
                lp += logΛ - log(Float64(k))
                tmp[k + 1] = lp
                if lp > max_lp
                    max_lp = lp
                end
            end
        else
            tmp[1] = -Λ
            @inbounds for k in 1:b_rem
                lp = -Λ + k * logΛ - logfactorial(k)
                tmp[k + 1] = lp
                if lp > max_lp
                    max_lp = lp
                end
            end
        end
        # Exact IEEE-754 zero short-circuit: (b_rem + 1) * exp(max_lp) < exp(-750) < floatmin
        max_lp + log(Float64(b_rem + 1)) < -750.0 && return 0.0
        log_scale = max_lp
        @inbounds for k in 0:b_rem
            p[k + 1] = exp(tmp[k + 1] - max_lp)
        end
        max_supp = b_rem
    end

    @inbounds for j in 1:S
        nj = n_curr_int[j]
        nj <= 0 && continue
        σj = _col_sum_clamped(U_buf, j, S)
        (σj <= 0.0 || σj >= 1.0) && continue

        k_max = min(nj, b_rem)
        log_s = log(σj)
        log_1ms = log1p(-σj)
        lb0 = nj * log_1ms
        max_lb = lb0
        if k_max <= 32
            log_odds = log_s - log_1ms
            lb = lb0
            q[1] = lb
            for k in 1:k_max
                lb += log(Float64(nj - k + 1) / Float64(k)) + log_odds
                q[k + 1] = lb
                if lb > max_lb
                    max_lb = lb
                end
            end
        else
            log_nf = logfactorial(nj)
            q[1] = lb0
            for k in 1:k_max
                lb = log_nf - logfactorial(k) - logfactorial(nj - k) +
                    k * log_s + (nj - k) * log_1ms
                q[k + 1] = lb
                if lb > max_lb
                    max_lb = lb
                end
            end
        end

        log_scale += max_lb
        if log_scale + log(Float64(b_rem + 1) * Float64(k_max + 1)) < -750.0
            return 0.0
        end
        for k in 0:k_max
            q[k + 1] = exp(q[k + 1] - max_lb)
        end

        new_supp = min(b_rem, max_supp + k_max)
        max_tmp = 0.0
        for m_idx in 0:new_supp
            k_lo = max(0, m_idx - max_supp)
            k_hi = min(m_idx, k_max)
            acc = 0.0
            for k in k_lo:k_hi
                acc += p[m_idx - k + 1] * q[k + 1]
            end
            tmp[m_idx + 1] = acc
            if acc > max_tmp
                max_tmp = acc
            end
        end
        max_tmp <= 0.0 && return 0.0
        log_scale += log(max_tmp)
        inv_max = 1.0 / max_tmp
        for m_idx in 0:new_supp
            p[m_idx + 1] = tmp[m_idx + 1] * inv_max
        end
        for m_idx in (new_supp + 1):b_rem
            p[m_idx + 1] = 0.0
        end
        max_supp = new_supp
    end

    tot = 0.0
    @inbounds for m_idx in 0:max_supp
        tot += p[m_idx + 1]
    end
    tot <= 0.0 && return 0.0
    return clamp(exp(log_scale + log(tot)), 0.0, 1.0)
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
    final_extinction_ci::Tuple{Float64, Float64}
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
    trajectories::Union{Nothing, Matrix{Float64}}
    mean_inbreeding::Union{Nothing, Vector{Float64}}
end

function _summarize_pva_runs(
        tot_mat::Matrix{Float64}, hit_times::Vector{Int},
        r_rep_means::Vector{Float64}, n_valid_r::Int,
        n0_vec::Vector{Float64}, nx::Float64, conf::Float64,
        q_probs::Vector{Float64}, store_trajectories::Bool,
        mean_F::Union{Nothing, Vector{Float64}} = nothing
    )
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

    return PVAResult(
        times, ext_prob, ci_lo, ci_hi, ext_prob[end],
        (ci_lo[end], ci_hi[end]), mean_tte, med_tte, uncond_med, mean_ab,
        med_ab, copy(q_probs), q_mat, rs_mean, rs_se, n_reps, horizon,
        copy(n0_vec), nx, conf, store_trajectories ? copy(tot_mat) : nothing,
        mean_F
    )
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
function simulate_pva(
        model::StochasticPVAModel; n0, horizon::Integer = 50,
        n_reps::Integer = 1000, quasi_extinction_threshold::Real = 1,
        conf::Real = 0.95,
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
            new_tot = _step_mechanistic!(
                n_next, n_next_int, U_buf, F_buf, z_env, eps_buf,
                model, n_curr, n_curr_int, env_rng, demo_rng
            )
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

    return _summarize_pva_runs(
        tot_mat, hit_times, r_rep_means, n_valid_r, n0_start, nx, c,
        q_probs, store_trajectories
    )
end

# ==============================================================================
# Rao–Blackwellised & exact PGF extinction-risk estimation
# ==============================================================================

const VALID_RISK_METHODS = (:forced_survival, :last_step, :pgf, :indicator)
const _FORCED_SURVIVAL_H_MAX = 0.85

"""
    ExtinctionRiskEstimate

Immutable summary of a variance-reduced or exact cumulative quasi-extinction probability
estimate produced by [`estimate_extinction_risk`](@ref).

Unlike [`PVAResult`](@ref), whose Clopper–Pearson intervals require integer Binomial event
counts, `ExtinctionRiskEstimate` tracks continuous per-replicate risk estimates in ``[0, 1]``
together with their unbiased sample variance ``\\hat{V}_n`` at each step, supporting valid
Maurer–Pontil empirical-Bernstein and Hoeffding certificates via
`ResilienceCore.coarsening_bound`.

# Fields
- `extinction_prob::Vector{Float64}`: estimated cumulative quasi-extinction probability
  ``\\hat{P}(\\tau_b \\le t)`` for `t = 0:horizon` (index `1` corresponds to `t = 0`).
- `extinction_se::Vector{Float64}`: replicate standard error
  ``\\sqrt{\\hat{V}_n(t) / n_{\\text{reps}}}`` at each step (`0.0` for exact deterministic
  `:pgf`; `NaN` when `n_reps == 1` under stochastic sampling).
- `sample_var::Vector{Float64}`: unbiased sample variance ``\\hat{V}_n(t)`` of the
  per-replicate estimates at each step.
- `final_extinction_prob::Float64`: terminal risk estimate at `t = horizon`.
- `final_extinction_se::Float64`: terminal replicate standard error at `t = horizon`.
- `horizon::Int`: assessment time horizon ``H``.
- `n_reps::Int`: number of replicates used (`1` for deterministic-environment `:pgf`).
- `quasi_extinction_threshold::Float64`: quasi-extinction threshold ``N_x``.
- `method::Symbol`: estimator used (`:forced_survival`, `:last_step`, `:pgf`, or `:indicator`).
- `mean_rejections::Float64`: mean number of rejected demographic proposals per forced-survival
  step (`0.0` for non-forced methods or when no forced-survival step occurred).
- `roulette_terminations::Int`: number of replicates terminated by unbiased Russian roulette
  when the survival weight fell below `roulette_floor`.
- `roulette_floor::Float64`: survival-weight threshold triggering unbiased Russian roulette.
- `replicate_estimates::Vector{Float64}`: per-replicate terminal risk estimates
  ``1 - W_H^{(r)} \\in [0, 1]``, enabling paired contrasts and downstream diagnostics.
"""
struct ExtinctionRiskEstimate
    extinction_prob::Vector{Float64}
    extinction_se::Vector{Float64}
    sample_var::Vector{Float64}
    final_extinction_prob::Float64
    final_extinction_se::Float64
    horizon::Int
    n_reps::Int
    quasi_extinction_threshold::Float64
    method::Symbol
    mean_rejections::Float64
    roulette_terminations::Int
    roulette_floor::Float64
    replicate_estimates::Vector{Float64}
end

struct _EcoEvoStepParams
    Bs0::Float64
    Bf0::Float64
    ne_nc_ratio::Float64
    inv_G::Float64
    F0::Float64
    purging_rate::Float64
    affected_mask::BitVector
end

@inline function _welford_push!(
        mean_vec::Vector{Float64}, m2_vec::Vector{Float64},
        idx::Int, x::Float64, count::Int
    )
    @inbounds begin
        δ = x - mean_vec[idx]
        mean_vec[idx] += δ / count
        δ2 = x - mean_vec[idx]
        m2_vec[idx] += δ * δ2
    end
    return nothing
end

@inline function _pgf_eval_founders(
        s::Vector{Float64}, u::Vector{Float64}, n0_int::Vector{Int}
    )
    logp = 0.0
    @inbounds for j in eachindex(n0_int)
        nj = n0_int[j]
        nj <= 0 && continue
        sj = s[j]
        uj = u[j]
        if sj <= 0.0 || uj >= 1.0
            return 0.0
        end
        logp += nj * (sj < 0.5 ? log(sj) : log1p(-uj))
    end
    return clamp(exp(logp), 0.0, 1.0)
end

@inline function _pgf_backward_step!(
        s_prev::Vector{Float64}, u_prev::Vector{Float64},
        s::Vector{Float64}, u::Vector{Float64},
        U_t::Matrix{Float64}, F_t::Matrix{Float64}, S::Int
    )
    @inbounds for j in 1:S
        col_sum = 0.0
        for i in 1:S
            col_sum += U_t[i, j]
        end
        dj = max(0.0, 1.0 - col_sum)
        a_s = dj
        a_u = 0.0
        b_u = 0.0
        for i in 1:S
            uij = U_t[i, j]
            a_s += uij * s[i]
            a_u += uij * u[i]
            b_u += F_t[i, j] * u[i]
        end
        eb = exp(-b_u)
        s_prev[j] = clamp(a_s * eb, 0.0, 1.0)
        u_prev[j] = clamp(a_u * eb - expm1(-b_u), 0.0, 1.0)
    end
    return nothing
end

function _estimate_risk_pgf(
        m::StochasticPVAModel, n0_int::Vector{Int}, H::Int, R::Int,
        nx::Float64, rf::Float64, base_seed::UInt64
    )
    m.demographic_stochasticity ||
        throw(
        PVADomainError(
            :demographic_stochasticity, m.demographic_stochasticity,
            "method = :pgf requires demographic_stochasticity = true"
        )
    )
    nx < 1.0 ||
        throw(
        PVADomainError(
            :quasi_extinction_threshold, nx,
            "method = :pgf requires quasi_extinction_threshold < 1 (exact extinction N = 0)"
        )
    )
    m.density_dependence === :none ||
        throw(
        PVADomainError(
            :density_dependence, m.density_dependence,
            "method = :pgf requires density_dependence === :none"
        )
    )
    (m.allee_threshold == 0.0 && m.allee_type === :none) ||
        throw(
        PVADomainError(
            :allee_threshold, m.allee_threshold,
            "method = :pgf requires allee_threshold == 0.0 and allee_type === :none"
        )
    )

    S = size(m.U, 1)
    is_det_env = all(==(0.0), m.env_sd_survival) &&
        all(==(0.0), m.env_sd_fecundity) &&
        m.catastrophe_prob == 0.0
    init_tot = sum(n0_int)

    if init_tot <= 0
        if is_det_env
            return ExtinctionRiskEstimate(
                ones(Float64, H + 1), zeros(Float64, H + 1), zeros(Float64, H + 1),
                1.0, 0.0, H, 1, nx, :pgf, 0.0, 0, rf, Float64[1.0]
            )
        end
        svar = R >= 2 ? zeros(Float64, H + 1) : fill(NaN, H + 1)
        ese = R >= 2 ? zeros(Float64, H + 1) : fill(NaN, H + 1)
        return ExtinctionRiskEstimate(
            ones(Float64, H + 1), ese, svar, 1.0, ese[end],
            H, R, nx, :pgf, 0.0, 0, rf, ones(Float64, R)
        )
    end

    s = zeros(Float64, S)
    u = ones(Float64, S)
    s_prev = Vector{Float64}(undef, S)
    u_prev = Vector{Float64}(undef, S)

    if is_det_env
        ext_prob = Vector{Float64}(undef, H + 1)
        ext_prob[1] = 0.0
        for τ in 1:H
            _pgf_backward_step!(s_prev, u_prev, s, u, m.U, m.F, S)
            s, s_prev = s_prev, s
            u, u_prev = u_prev, u
            ext_prob[τ + 1] = _pgf_eval_founders(s, u, n0_int)
        end
        return ExtinctionRiskEstimate(
            ext_prob, zeros(Float64, H + 1), zeros(Float64, H + 1),
            ext_prob[end], 0.0, H, 1, nx, :pgf, 0.0, 0, rf, Float64[ext_prob[end]]
        )
    end

    # Stochastic environment: exact backward PGF recursion per environmental realisation
    # Never creates or mutates demo_rng!
    U_seq = Matrix{Float64}[Matrix{Float64}(undef, S, S) for _ in 1:H]
    F_seq = Matrix{Float64}[Matrix{Float64}(undef, S, S) for _ in 1:H]
    z_env = Vector{Float64}(undef, 2 * S)
    eps_buf = Vector{Float64}(undef, 2 * S)
    mean_vec = zeros(Float64, H + 1)
    m2_vec = zeros(Float64, H + 1)
    rep_est = Vector{Float64}(undef, R)

    @inbounds for rep in 1:R
        env_rng = Xoshiro(hash((base_seed, rep, UInt64(0x9e3779b97f4a7c15))))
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
        for t in 1:H
            _realised_rates!(
                U_seq[t], F_seq[t], z_env, eps_buf, m, 1.0, env_rng;
                compute_if_zero = true
            )
        end

        _welford_push!(mean_vec, m2_vec, 1, 0.0, rep)
        for τ in 1:H
            fill!(s, 0.0)
            fill!(u, 1.0)
            for t in τ:-1:1
                _pgf_backward_step!(s_prev, u_prev, s, u, U_seq[t], F_seq[t], S)
                s, s_prev = s_prev, s
                u, u_prev = u_prev, u
            end
            p_τ = _pgf_eval_founders(s, u, n0_int)
            _welford_push!(mean_vec, m2_vec, τ + 1, p_τ, rep)
            if τ == H
                rep_est[rep] = p_τ
            end
        end
    end

    sample_var = Vector{Float64}(undef, H + 1)
    ext_se = Vector{Float64}(undef, H + 1)
    @inbounds for idx in 1:(H + 1)
        if R >= 2
            sv = max(0.0, m2_vec[idx] / (R - 1))
            sample_var[idx] = sv
            ext_se[idx] = sqrt(sv / R)
        else
            sample_var[idx] = NaN
            ext_se[idx] = NaN
        end
    end
    return ExtinctionRiskEstimate(
        mean_vec, ext_se, sample_var, mean_vec[end], ext_se[end],
        H, R, nx, :pgf, 0.0, 0, rf, rep_est
    )
end

function _estimate_extinction_risk_core(
        m::StochasticPVAModel; n0, horizon::Integer = 50,
        n_reps::Integer = 1000, quasi_extinction_threshold::Real = 1,
        method::Symbol = :forced_survival, roulette_floor::Real = 1.0e-6,
        max_rejections::Integer = 200,
        forced_survival_cap::Real = _FORCED_SURVIVAL_H_MAX,
        rng::AbstractRNG = Xoshiro(42),
        eco_params::Union{Nothing, _EcoEvoStepParams} = nothing
    )
    H = Int(horizon)
    H >= 1 || throw(PVADomainError(:horizon, horizon, "horizon must be >= 1"))
    R = Int(n_reps)
    R >= 1 || throw(PVADomainError(:n_reps, n_reps, "n_reps must be >= 1"))
    nx = _check_nonneg(quasi_extinction_threshold, :quasi_extinction_threshold)
    method in VALID_RISK_METHODS ||
        throw(
        PVADomainError(
            :method, method,
            "method must be one of $(VALID_RISK_METHODS)"
        )
    )
    rf = _check_prob(roulette_floor, :roulette_floor; strict_upper = true)
    M = Int(max_rejections)
    M >= 1 ||
        throw(PVADomainError(:max_rejections, max_rejections, "max_rejections must be >= 1"))
    h_cap = _check_prob(forced_survival_cap, :forced_survival_cap; strict_upper = true)

    S = size(m.U, 1)
    n0_vec = _normalize_stage_vector(n0, S, m.stable_dist)
    n0_int = _normalize_integer_stages(n0_vec)
    n0_start = m.demographic_stochasticity ? Float64.(n0_int) : copy(n0_vec)
    base_seed = rand(rng, UInt64)

    if method === :pgf
        eco_params === nothing ||
            throw(
            PVADomainError(
                :method, :pgf,
                "method = :pgf is not supported for EcoEvoPVAModel (genetic coupling breaks linear branching independence)"
            )
        )
        return _estimate_risk_pgf(m, n0_int, H, R, nx, rf, base_seed)
    end

    init_tot = sum(n0_start)
    if init_tot <= nx
        svar = R >= 2 ? zeros(Float64, H + 1) : fill(NaN, H + 1)
        ese = R >= 2 ? zeros(Float64, H + 1) : fill(NaN, H + 1)
        return ExtinctionRiskEstimate(
            ones(Float64, H + 1), ese, svar, 1.0, ese[end],
            H, R, nx, method, 0.0, 0, rf, ones(Float64, R)
        )
    end

    U_buf = Matrix{Float64}(undef, S, S)
    F_buf = Matrix{Float64}(undef, S, S)
    z_env = Vector{Float64}(undef, 2 * S)
    eps_buf = Vector{Float64}(undef, 2 * S)
    n_curr = Vector{Float64}(undef, S)
    n_next = Vector{Float64}(undef, S)
    n_curr_int = Vector{Int}(undef, S)
    n_next_int = Vector{Int}(undef, S)
    surv_mult = eco_params === nothing ? nothing : ones(Float64, S)

    b_buf = (m.demographic_stochasticity && isfinite(nx) && nx >= 1.0) ?
        min(floor(Int, nx) + 1, 100_001) : 1
    hit_bufs = _StepHitBuffers(b_buf)

    mean_vec = zeros(Float64, H + 1)
    m2_vec = zeros(Float64, H + 1)
    ind_counts = method === :indicator ? zeros(Int, H + 1) : Int[]
    rep_est = Vector{Float64}(undef, R)
    total_rejections = 0
    n_forced_steps = 0
    roulette_terms = 0
    rr_target = min(1.0, 2.0 * rf)

    @inbounds for rep in 1:R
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
        F_curr = eco_params === nothing ? 0.0 : eco_params.F0
        Bs_curr = eco_params === nothing ? 0.0 : eco_params.Bs0
        Bf_curr = eco_params === nothing ? 0.0 : eco_params.Bf0

        if method !== :indicator
            _welford_push!(mean_vec, m2_vec, 1, 0.0, rep)
        end

        if method === :forced_survival
            alive = true
            log_W = 0.0
            r_H = 0.0
            for t in 1:H
                if !alive
                    _welford_push!(mean_vec, m2_vec, t + 1, 1.0, rep)
                    if t == H
                        r_H = 1.0
                    end
                    continue
                end

                w_fec = 1.0
                if eco_params !== nothing && surv_mult !== nothing
                    w_surv = exp(-Bs_curr * F_curr)
                    w_fec = exp(-Bf_curr * F_curr)
                    for j in 1:S
                        surv_mult[j] = eco_params.affected_mask[j] ? w_surv : 1.0
                    end
                end

                N_tot = 0.0
                for j in 1:S
                    N_tot += n_curr[j]
                end
                has_pop = _realised_rates!(
                    U_buf, F_buf, z_env, eps_buf, m, N_tot, env_rng,
                    surv_mult, w_fec
                )
                h_t = has_pop ?
                    _step_hit_probability(m, U_buf, F_buf, n_curr, n_curr_int, nx, hit_bufs) :
                    1.0

                r_t = 1.0
                if h_t >= 1.0
                    alive = false
                    log_W = -Inf
                    r_t = 1.0
                elseif t == H
                    if h_t > 0.0
                        log_W += log1p(-h_t)
                    end
                    r_t = log_W == 0.0 ? 0.0 : clamp(-expm1(log_W), 0.0, 1.0)
                elseif !m.demographic_stochasticity
                    new_tot = _draw_step!(
                        n_next, n_next_int, m, U_buf, F_buf, n_curr, n_curr_int, demo_rng
                    )
                    if new_tot > nx
                        r_t = log_W == 0.0 ? 0.0 : clamp(-expm1(log_W), 0.0, 1.0)
                        copyto!(n_curr, n_next)
                        copyto!(n_curr_int, n_next_int)
                        if eco_params !== nothing && new_tot > 0.0
                            ne_t = max(1.0, eco_params.ne_nc_ratio * new_tot)
                            F_prev = F_curr
                            F_curr = 1.0 -
                                (1.0 - F_curr) * (1.0 - 1.0 / (2.0 * ne_t))^eco_params.inv_G
                            if eco_params.purging_rate > 0.0
                                dF = max(0.0, F_curr - F_prev)
                                p_fac = exp(-eco_params.purging_rate * dF)
                                Bs_curr *= p_fac
                                Bf_curr *= p_fac
                            end
                        end
                    else
                        alive = false
                        log_W = -Inf
                        r_t = 1.0
                    end
                elseif h_t <= h_cap
                    n_forced_steps += 1
                    accepted = false
                    new_tot = 0.0
                    for attempt in 1:M
                        new_tot = _draw_step!(
                            n_next, n_next_int, m, U_buf, F_buf,
                            n_curr, n_curr_int, demo_rng
                        )
                        if new_tot > nx
                            accepted = true
                            total_rejections += (attempt - 1)
                            break
                        end
                    end
                    if accepted
                        if h_t > 0.0
                            h_pow = h_t^M
                            log_W += log1p(-h_t) - log1p(-h_pow)
                        end
                        r_t = log_W == 0.0 ? 0.0 : clamp(-expm1(log_W), 0.0, 1.0)
                        copyto!(n_curr, n_next)
                        copyto!(n_curr_int, n_next_int)
                        if eco_params !== nothing && new_tot > 0.0
                            ne_t = max(1.0, eco_params.ne_nc_ratio * new_tot)
                            F_prev = F_curr
                            F_curr = 1.0 -
                                (1.0 - F_curr) * (1.0 - 1.0 / (2.0 * ne_t))^eco_params.inv_G
                            if eco_params.purging_rate > 0.0
                                dF = max(0.0, F_curr - F_prev)
                                p_fac = exp(-eco_params.purging_rate * dF)
                                Bs_curr *= p_fac
                                Bf_curr *= p_fac
                            end
                        end
                    else
                        total_rejections += M
                        alive = false
                        log_W = -Inf
                        r_t = 1.0
                    end
                else
                    # Hybrid threshold: h_t > h_cap -> single unconditioned step (exact M = 1)
                    new_tot = _draw_step!(
                        n_next, n_next_int, m, U_buf, F_buf, n_curr, n_curr_int, demo_rng
                    )
                    if new_tot > nx
                        r_t = log_W == 0.0 ? 0.0 : clamp(-expm1(log_W), 0.0, 1.0)
                        copyto!(n_curr, n_next)
                        copyto!(n_curr_int, n_next_int)
                        if eco_params !== nothing && new_tot > 0.0
                            ne_t = max(1.0, eco_params.ne_nc_ratio * new_tot)
                            F_prev = F_curr
                            F_curr = 1.0 -
                                (1.0 - F_curr) * (1.0 - 1.0 / (2.0 * ne_t))^eco_params.inv_G
                            if eco_params.purging_rate > 0.0
                                dF = max(0.0, F_curr - F_prev)
                                p_fac = exp(-eco_params.purging_rate * dF)
                                Bs_curr *= p_fac
                                Bf_curr *= p_fac
                            end
                        end
                    else
                        alive = false
                        log_W = -Inf
                        r_t = 1.0
                    end
                end

                _welford_push!(mean_vec, m2_vec, t + 1, r_t, rep)
                if t == H
                    r_H = r_t
                elseif alive && rf > 0.0
                    W_curr = exp(log_W)
                    if W_curr < rf
                        p_rr = W_curr / rr_target
                        if rand(demo_rng) < p_rr
                            log_W = log(rr_target)
                        else
                            alive = false
                            log_W = -Inf
                            roulette_terms += 1
                        end
                    end
                end
            end
            rep_est[rep] = r_H
        elseif method === :last_step
            hit = false
            r_H = 0.0
            for t in 1:H
                if hit
                    _welford_push!(mean_vec, m2_vec, t + 1, 1.0, rep)
                    if t == H
                        r_H = 1.0
                    end
                    continue
                end
                w_fec = 1.0
                if eco_params !== nothing && surv_mult !== nothing
                    w_surv = exp(-Bs_curr * F_curr)
                    w_fec = exp(-Bf_curr * F_curr)
                    for j in 1:S
                        surv_mult[j] = eco_params.affected_mask[j] ? w_surv : 1.0
                    end
                end
                N_tot = 0.0
                for j in 1:S
                    N_tot += n_curr[j]
                end
                has_pop = _realised_rates!(
                    U_buf, F_buf, z_env, eps_buf, m, N_tot, env_rng,
                    surv_mult, w_fec
                )
                if t == H
                    h_H = has_pop ?
                        _step_hit_probability(
                            m, U_buf, F_buf, n_curr, n_curr_int, nx, hit_bufs
                        ) : 1.0
                    _welford_push!(mean_vec, m2_vec, H + 1, h_H, rep)
                    r_H = h_H
                else
                    new_tot = has_pop ?
                        _draw_step!(
                            n_next, n_next_int, m, U_buf, F_buf,
                            n_curr, n_curr_int, demo_rng
                        ) : 0.0
                    if !has_pop
                        fill!(n_next, 0.0)
                        fill!(n_next_int, 0)
                    end
                    if eco_params !== nothing && new_tot > 0.0
                        ne_t = max(1.0, eco_params.ne_nc_ratio * new_tot)
                        F_prev = F_curr
                        F_curr = 1.0 -
                            (1.0 - F_curr) * (1.0 - 1.0 / (2.0 * ne_t))^eco_params.inv_G
                        if eco_params.purging_rate > 0.0
                            dF = max(0.0, F_curr - F_prev)
                            p_fac = exp(-eco_params.purging_rate * dF)
                            Bs_curr *= p_fac
                            Bf_curr *= p_fac
                        end
                    end
                    if new_tot <= nx
                        hit = true
                    end
                    _welford_push!(mean_vec, m2_vec, t + 1, hit ? 1.0 : 0.0, rep)
                    copyto!(n_curr, n_next)
                    copyto!(n_curr_int, n_next_int)
                end
            end
            rep_est[rep] = r_H
        else # :indicator
            hit = false
            for t in 1:H
                w_fec = 1.0
                if eco_params !== nothing && surv_mult !== nothing
                    w_surv = exp(-Bs_curr * F_curr)
                    w_fec = exp(-Bf_curr * F_curr)
                    for j in 1:S
                        surv_mult[j] = eco_params.affected_mask[j] ? w_surv : 1.0
                    end
                end
                new_tot = _step_mechanistic!(
                    n_next, n_next_int, U_buf, F_buf, z_env, eps_buf,
                    m, n_curr, n_curr_int, env_rng, demo_rng,
                    surv_mult, w_fec
                )
                if eco_params !== nothing && new_tot > 0.0
                    ne_t = max(1.0, eco_params.ne_nc_ratio * new_tot)
                    F_prev = F_curr
                    F_curr = 1.0 -
                        (1.0 - F_curr) * (1.0 - 1.0 / (2.0 * ne_t))^eco_params.inv_G
                    if eco_params.purging_rate > 0.0
                        dF = max(0.0, F_curr - F_prev)
                        p_fac = exp(-eco_params.purging_rate * dF)
                        Bs_curr *= p_fac
                        Bf_curr *= p_fac
                    end
                end
                if new_tot <= nx
                    hit = true
                    for idx in (t + 1):(H + 1)
                        ind_counts[idx] += 1
                    end
                    break
                end
                copyto!(n_curr, n_next)
                copyto!(n_curr_int, n_next_int)
            end
            rep_est[rep] = hit ? 1.0 : 0.0
        end
    end

    sample_var = Vector{Float64}(undef, H + 1)
    ext_se = Vector{Float64}(undef, H + 1)
    if method === :indicator
        @inbounds for idx in 1:(H + 1)
            k = ind_counts[idx]
            mean_vec[idx] = k / R
            if R >= 2
                sv = (Float64(k) * Float64(R - k)) / (Float64(R) * Float64(R - 1))
                sample_var[idx] = sv
                ext_se[idx] = sqrt(sv / R)
            else
                sample_var[idx] = NaN
                ext_se[idx] = NaN
            end
        end
    else
        @inbounds for idx in 1:(H + 1)
            if R >= 2
                sv = max(0.0, m2_vec[idx] / (R - 1))
                sample_var[idx] = sv
                ext_se[idx] = sqrt(sv / R)
            else
                sample_var[idx] = NaN
                ext_se[idx] = NaN
            end
        end
    end
    mean_rej = n_forced_steps > 0 ? total_rejections / n_forced_steps : 0.0
    return ExtinctionRiskEstimate(
        mean_vec, ext_se, sample_var, mean_vec[end], ext_se[end],
        H, R, nx, method, mean_rej, roulette_terms, rf, rep_est
    )
end

"""
    estimate_extinction_risk(model::Union{StochasticPVAModel,EcoEvoPVAModel};
                             n0, horizon=50, n_reps=1000,
                             quasi_extinction_threshold=1,
                             method=:forced_survival,
                             roulette_floor=1e-6, max_rejections=200,
                             forced_survival_cap=0.85,
                             rng=Xoshiro(42)) -> ExtinctionRiskEstimate

Estimate cumulative quasi-extinction risk ``P(\\tau_b \\le t)`` over `t = 0:horizon` using
exact one-step hazard conditioning, backward probability generating functions, or raw
indicator Monte Carlo.

# Methods
- `:forced_survival` (default): hybrid forced-survival product estimator. At each step
  ``t < H`` where the exact one-step hit probability ``h_t \\le h_{\\max}``
  (`forced_survival_cap`, default `0.85`), draws the next state conditioned on survival
  ``N_t > b`` via bounded rejection sampling (up to `max_rejections`) with the exact
  unbiased weight update ``W_t = W_{t-1}(1 - h_t)/(1 - h_t^M) \\in [0, 1]``; when
  ``h_t > h_{\\max}``, performs a single unconditioned demographic step (`M = 1`, zero cost
  explosion); at the terminal step ``t = H``, multiplies directly by ``1 - h_H`` without
  drawing ``N_H``. Paths whose survival weight falls below `roulette_floor` undergo unbiased
  Russian roulette keeping ``W_t \\in [0, 1]`` strictly so Maurer–Pontil empirical-Bernstein
  bounds hold unconditionally.
- `:last_step`: runs standard trajectories over `1:(horizon - 1)` and replaces the terminal
  indicator on surviving paths with the exact one-step hit probability ``h_H``.
- `:pgf`: exact backward multitype branching-process probability generating function
  recursion for density-independent, Allee-free `StochasticPVAModel`s at exact extinction
  (`quasi_extinction_threshold < 1`). Uses an exact `n_reps = 1` analytical shortcut when
  all environmental SDs and `catastrophe_prob` are zero; otherwise integrates demographic
  stochasticity analytically across `n_reps` environmental realisations without touching
  `demo_rng`. Throws [`PVADomainError`](@ref) if gating conditions are violated.
- `:indicator`: standard `0/1` hit indicator under the identical interface and per-replicate
  CRN seeding, enabling paired variance-reduction comparisons.
"""
function estimate_extinction_risk(
        model::StochasticPVAModel; n0, horizon::Integer = 50,
        n_reps::Integer = 1000, quasi_extinction_threshold::Real = 1,
        method::Symbol = :forced_survival, roulette_floor::Real = 1.0e-6,
        max_rejections::Integer = 200,
        forced_survival_cap::Real = _FORCED_SURVIVAL_H_MAX,
        rng::AbstractRNG = Xoshiro(42)
    )
    return _estimate_extinction_risk_core(
        model; n0, horizon, n_reps, quasi_extinction_threshold, method,
        roulette_floor, max_rejections, forced_survival_cap, rng
    )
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
- `growth_sensitivity::Vector{Float64}`: ``\\partial \\hat{r}_s / \\partial \\theta`` (`NaN` when computed with a risk-only estimator).
- `growth_elasticity::Vector{Float64}`: ``(\\theta / |\\hat{r}_s|) \\partial \\hat{r}_s / \\partial \\theta`` (`NaN` when computed with a risk-only estimator).
- `tte_sensitivity::Vector{Float64}`: ``\\partial \\bar{T}_{\\text{ext}} / \\partial \\theta`` (`NaN` when computed with a risk-only estimator).
- `baseline_result::Union{PVAResult,ExtinctionRiskEstimate}`: unperturbed baseline simulation.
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
    baseline_result::Union{PVAResult, ExtinctionRiskEstimate}
    delta::Float64
end

function _rebuild_stochastic_model(
        m::StochasticPVAModel; U = m.U, F = m.F,
        env_sd_survival = m.env_sd_survival,
        env_sd_fecundity = m.env_sd_fecundity,
        catastrophe_prob = m.catastrophe_prob,
        carrying_capacity = m.carrying_capacity,
        allee_threshold = m.allee_threshold
    )
    # Reconstruct exact correlation matrix R = L * L'
    R = m.env_chol * m.env_chol'
    # Clamp diagonal to 1.0 cleanly for floating-point hygiene
    for i in axes(R, 1)
        R[i, i] = 1.0
    end
    R = 0.5 .* (R .+ R')
    return StochasticPVAModel(
        U, F; stage_names = m.stage_names,
        demographic_stochasticity = m.demographic_stochasticity,
        env_sd_survival, env_sd_fecundity, env_corr = R,
        env_autocorr = m.env_autocorr, catastrophe_prob,
        catastrophe_survival_mult = m.catastrophe_survival_mult,
        catastrophe_fecundity_mult = m.catastrophe_fecundity_mult,
        density_dependence = m.density_dependence, carrying_capacity,
        theta = m.theta, allee_threshold, allee_type = m.allee_type,
        allee_min_factor = m.allee_min_factor
    )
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

function _crn_central_diff(
        eval_fn, val0::Float64, lo_model, hi_model, lo_val::Float64,
        hi_val::Float64, base_res::PVAResult
    )
    h = hi_val - lo_val
    res_lo = eval_fn(lo_model)
    res_hi = eval_fn(hi_model)
    d_pext = (res_hi.final_extinction_prob - res_lo.final_extinction_prob) / h
    e_pext = base_res.final_extinction_prob > 0.0 ?
        (val0 / base_res.final_extinction_prob) * d_pext : NaN
    d_rs = (res_hi.stochastic_growth_rate - res_lo.stochastic_growth_rate) / h
    e_rs = (
            isfinite(base_res.stochastic_growth_rate) &&
            abs(base_res.stochastic_growth_rate) > 1.0e-12
        ) ?
        (val0 / abs(base_res.stochastic_growth_rate)) * d_rs : NaN
    d_tte = (
            isfinite(res_hi.mean_time_to_extinction) &&
            isfinite(res_lo.mean_time_to_extinction)
        ) ?
        (res_hi.mean_time_to_extinction - res_lo.mean_time_to_extinction) / h : NaN
    return d_pext, e_pext, d_rs, e_rs, d_tte
end

function _crn_central_diff(
        eval_fn, val0::Float64, lo_model, hi_model, lo_val::Float64,
        hi_val::Float64, base_res::ExtinctionRiskEstimate
    )
    h = hi_val - lo_val
    res_lo = eval_fn(lo_model)
    res_hi = eval_fn(hi_model)
    d_pext = (res_hi.final_extinction_prob - res_lo.final_extinction_prob) / h
    e_pext = base_res.final_extinction_prob > 0.0 ?
        (val0 / base_res.final_extinction_prob) * d_pext : NaN
    return d_pext, e_pext, NaN, NaN, NaN
end

struct _PVACRNRunner{M, N}
    n0::N
    horizon::Int
    n_reps::Int
    nx::Float64
    seed::UInt64
end

function (r::_PVACRNRunner)(model)
    return simulate_pva(
        model; n0 = r.n0, horizon = r.horizon, n_reps = r.n_reps,
        quasi_extinction_threshold = r.nx, rng = Xoshiro(r.seed)
    )
end

struct _PVARiskCRNRunner{M, N}
    n0::N
    horizon::Int
    n_reps::Int
    nx::Float64
    method::Symbol
    roulette_floor::Float64
    max_rejections::Int
    seed::UInt64
end

function (r::_PVARiskCRNRunner)(model)
    return estimate_extinction_risk(
        model; n0 = r.n0, horizon = r.horizon, n_reps = r.n_reps,
        quasi_extinction_threshold = r.nx, method = r.method,
        roulette_floor = r.roulette_floor, max_rejections = r.max_rejections,
        rng = Xoshiro(r.seed)
    )
end

"""
    pva_elasticity(model::StochasticPVAModel; n0, horizon=50, n_reps=1000,
                   quasi_extinction_threshold=1, delta=0.05,
                   method=:indicator, roulette_floor=1e-6, max_rejections=200,
                   rng=Xoshiro(1)) -> PVAElasticityResult

Compute Common Random Numbers (CRN) finite-difference sensitivities and elasticities of
final quasi-extinction probability ``P_{\\text{ext}}(T)``, stochastic growth rate
``\\hat{r}_s``, and conditional mean time to extinction with respect to active vital rates
and threat parameters (`:survival`, `:fecundity`, `:env_sd_survival`, `:env_sd_fecundity`,
`:catastrophe_prob`, `:carrying_capacity`, `:allee_threshold`).

The default `method = :indicator` uses [`simulate_pva`](@ref) and populates all sensitivity
fields. Setting `method = :forced_survival`, `:last_step`, or `:pgf` routes extinction-risk
evaluations through [`estimate_extinction_risk`](@ref) for smooth, low-variance CRN
extinction sensitivities and elasticities (with `growth_sensitivity`, `growth_elasticity`,
and `tte_sensitivity` set to `NaN`).
"""
function pva_elasticity(
        model::StochasticPVAModel; n0, horizon::Integer = 50,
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
        runner = _PVACRNRunner{StochasticPVAModel, typeof(n0)}(
            n0, Int(horizon), Int(n_reps),
            Float64(quasi_extinction_threshold),
            seed
        )
        return _pva_elasticity_stochastic_loop(model, runner, δ)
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
        runner = _PVARiskCRNRunner{StochasticPVAModel, typeof(n0)}(
            n0, Int(horizon), Int(n_reps),
            Float64(quasi_extinction_threshold),
            method, rf, M, seed
        )
        return _pva_elasticity_stochastic_loop(model, runner, δ)
    end
end

function _pva_elasticity_stochastic_loop(model::StochasticPVAModel, runner, δ::Float64)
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
        lo_m = _rebuild_stochastic_model(model; U = _scale_U_clamped(model.U, 1.0 - δ))
        hi_m = _rebuild_stochastic_model(model; U = _scale_U_clamped(model.U, 1.0 + δ))
        lo_s = mean(lo_m.base_stage_survival)
        hi_s = mean(hi_m.base_stage_survival)
        if hi_s > lo_s
            ds, de, rs, re, ts = _crn_central_diff(
                runner, s0, lo_m, hi_m, lo_s, hi_s,
                base_res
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

    # 2. Fecundity
    f0 = mean(sum(model.F; dims = 1))
    if f0 > 0.0
        lo_m = _rebuild_stochastic_model(model; F = model.F .* (1.0 - δ))
        hi_m = _rebuild_stochastic_model(model; F = model.F .* (1.0 + δ))
        ds, de, rs, re, ts = _crn_central_diff(
            runner, f0, lo_m, hi_m, f0 * (1.0 - δ),
            f0 * (1.0 + δ), base_res
        )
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
        lo_m = _rebuild_stochastic_model(
            model;
            env_sd_survival = model.env_sd_survival .* (1.0 - δ)
        )
        hi_m = _rebuild_stochastic_model(
            model;
            env_sd_survival = model.env_sd_survival .* (1.0 + δ)
        )
        ds, de, rs, re, ts = _crn_central_diff(
            runner, es0, lo_m, hi_m, es0 * (1.0 - δ),
            es0 * (1.0 + δ), base_res
        )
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
        lo_m = _rebuild_stochastic_model(
            model;
            env_sd_fecundity = model.env_sd_fecundity .*
                (1.0 - δ)
        )
        hi_m = _rebuild_stochastic_model(
            model;
            env_sd_fecundity = model.env_sd_fecundity .*
                (1.0 + δ)
        )
        ds, de, rs, re, ts = _crn_central_diff(
            runner, ef0, lo_m, hi_m, ef0 * (1.0 - δ),
            ef0 * (1.0 + δ), base_res
        )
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
            lo_m = _rebuild_stochastic_model(model; catastrophe_prob = lo_p)
            hi_m = _rebuild_stochastic_model(model; catastrophe_prob = hi_p)
            ds, de, rs, re, ts = _crn_central_diff(
                runner, pc0, lo_m, hi_m, lo_p, hi_p,
                base_res
            )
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
        lo_m = _rebuild_stochastic_model(model; carrying_capacity = K0 * (1.0 - δ))
        hi_m = _rebuild_stochastic_model(model; carrying_capacity = K0 * (1.0 + δ))
        ds, de, rs, re, ts = _crn_central_diff(
            runner, K0, lo_m, hi_m, K0 * (1.0 - δ),
            K0 * (1.0 + δ), base_res
        )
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
        lo_m = _rebuild_stochastic_model(model; allee_threshold = A0 * (1.0 - δ))
        hi_m = _rebuild_stochastic_model(model; allee_threshold = A0 * (1.0 + δ))
        ds, de, rs, re, ts = _crn_central_diff(
            runner, A0, lo_m, hi_m, A0 * (1.0 - δ),
            A0 * (1.0 + δ), base_res
        )
        push!(params, :allee_threshold)
        push!(base_vals, A0)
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
