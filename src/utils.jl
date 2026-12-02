# Shared validation, numerical, and stochastic sampling helpers for PopulationViability.jl.

@inline function _check_prob(
        x::Real, field::Symbol; strict_lower::Bool = false,
        strict_upper::Bool = false, errtype = PVADomainError
    )
    fx = Float64(x)
    lo_ok = strict_lower ? (fx > 0.0) : (fx >= 0.0)
    hi_ok = strict_upper ? (fx < 1.0) : (fx <= 1.0)
    if !(isfinite(fx) && lo_ok && hi_ok)
        lo_s = strict_lower ? "(" : "["
        hi_s = strict_upper ? ")" : "]"
        throw(errtype(field, x, "$(field) must be finite and lie in $(lo_s)0, 1$(hi_s)"))
    end
    return fx
end

@inline function _check_pos(x::Real, field::Symbol; errtype = PVADomainError)
    fx = Float64(x)
    (isfinite(fx) && fx > 0.0) ||
        throw(errtype(field, x, "$(field) must be finite and > 0"))
    return fx
end

@inline function _check_nonneg(
        x::Real, field::Symbol; allow_inf::Bool = false,
        errtype = PVADomainError
    )
    fx = Float64(x)
    ok = allow_inf ? (!isnan(fx) && fx >= 0.0) : (isfinite(fx) && fx >= 0.0)
    ok || throw(errtype(field, x, "$(field) must be >= 0"))
    return fx
end

@inline function _check_conf(conf::Real)
    return _check_prob(conf, :conf; strict_lower = true, strict_upper = true)
end

@inline function _logit(p::Float64)
    pc = clamp(p, 1.0e-12, 1.0 - 1.0e-12)
    return log(pc / (1.0 - pc))
end

@inline function _logistic(x::Float64)
    if x >= 0.0
        z = exp(-x)
        return 1.0 / (1.0 + z)
    else
        z = exp(x)
        return z / (1.0 + z)
    end
end

@inline function _std_normal_cdf(z::Float64)
    return 0.5 * erfc(-z / sqrt(2.0))
end

# Exact Clopper-Pearson (1 - alpha) binomial confidence interval for k events in n trials.
function _clopper_pearson_ci(k::Int, n::Int, conf::Float64 = 0.95)
    n >= 1 || throw(PVADomainError(:n_reps, n, "number of trials must be >= 1"))
    (0 <= k <= n) || throw(PVADomainError(:k, k, "event count must lie in 0:$n"))
    α = 1.0 - conf
    lo = k == 0 ? 0.0 : quantile(Beta(Float64(k), Float64(n - k + 1)), 0.5 * α)
    hi = k == n ? 1.0 : quantile(Beta(Float64(k + 1), Float64(n - k)), 1.0 - 0.5 * α)
    return (lo, hi)
end

# Dominant real eigenvalue (spectral radius) of a nonnegative square matrix.
function _spectral_radius(A::AbstractMatrix{Float64})
    n = size(A, 1)
    n == 1 && return max(0.0, A[1, 1])
    vals = eigvals(A)
    best = 0.0
    for v in vals
        a = abs(v)
        if a > best
            best = a
        end
    end
    return best
end

# Right Perron eigenvector (normalised to sum to 1) for a nonnegative square matrix.
function _stable_distribution_vec(A::AbstractMatrix{Float64})
    n = size(A, 1)
    n == 1 && return Float64[1.0]
    F = eigen(A)
    idx = argmax(abs.(F.values))
    v = real.(F.vectors[:, idx])
    if sum(v) < 0.0
        v .= .-v
    end
    v .= max.(v, 0.0)
    s = sum(v)
    return s > 0.0 ? (v ./ s) : fill(1.0 / n, n)
end

function _validate_stage_matrices(U::AbstractMatrix{<:Real}, F::AbstractMatrix{<:Real})
    n = size(U, 1)
    (n >= 1 && size(U, 2) == n) ||
        throw(
        PVADomainError(
            :U, size(U),
            "survival/transition matrix U must be non-empty square"
        )
    )
    size(F) == (n, n) ||
        throw(
        PVADomainError(
            :F, size(F),
            "fecundity matrix F must match U dimensions $(size(U))"
        )
    )
    Um = Matrix{Float64}(U)
    Fm = Matrix{Float64}(F)
    all(x -> isfinite(x) && x >= 0.0, Um) ||
        throw(PVADomainError(:U, U, "all entries of U must be finite and >= 0"))
    all(x -> isfinite(x) && x >= 0.0, Fm) ||
        throw(PVADomainError(:F, F, "all entries of F must be finite and >= 0"))
    for j in 1:n
        col_sum = 0.0
        for i in 1:n
            col_sum += Um[i, j]
        end
        col_sum <= 1.0 + 1.0e-10 ||
            throw(
            PVADomainError(
                :U, col_sum,
                "column $j of U sums to $(col_sum) > 1; survival transitions cannot exceed 1"
            )
        )
        if col_sum > 1.0
            for i in 1:n
                Um[i, j] /= col_sum
            end
        end
    end
    return Um, Fm
end

function _normalize_stage_vector(n0, n_stages::Int, stable_dist::Vector{Float64})
    if n0 isa Real
        val = _check_nonneg(n0, :n0)
        return n_stages == 1 ? Float64[val] : val .* stable_dist
    elseif n0 isa AbstractVector{<:Real}
        length(n0) == n_stages ||
            throw(
            PVADomainError(
                :n0, length(n0),
                "initial stage vector length $(length(n0)) must equal n_stages = $n_stages"
            )
        )
        v = collect(Float64, n0)
        all(x -> isfinite(x) && x >= 0.0, v) ||
            throw(
            PVADomainError(
                :n0, n0,
                "all initial stage abundances must be finite and >= 0"
            )
        )
        return v
    else
        throw(
            PVADomainError(
                :n0, n0,
                "n0 must be a nonnegative Real or AbstractVector{<:Real}"
            )
        )
    end
end

function _normalize_integer_stages(n0_vec::Vector{Float64})
    n_stages = length(n0_vec)
    n_stages == 1 && return Int[round(Int, n0_vec[1])]
    tot = round(Int, sum(n0_vec))
    tot == 0 && return zeros(Int, n_stages)
    raw = floor.(Int, n0_vec)
    rem_count = tot - sum(raw)
    if rem_count > 0
        fracs = n0_vec .- raw
        ord = sortperm(fracs; rev = true)
        for k in 1:min(rem_count, n_stages)
            raw[ord[k]] += 1
        end
    elseif rem_count < 0
        ord = sortperm(raw; rev = true)
        k = 1
        while rem_count < 0 && k <= n_stages
            if raw[ord[k]] > 0
                raw[ord[k]] -= 1
                rem_count += 1
            end
            k += 1
        end
    end
    return raw
end

@inline function _safe_poisson(rng::AbstractRNG, λ::Float64)
    λ <= 0.0 && return 0
    if λ > 1.0e8
        return max(0, round(Int, λ + sqrt(λ) * randn(rng)))
    end
    return rand(rng, Poisson(λ))
end

@inline function _safe_binomial(rng::AbstractRNG, n::Int, p::Float64)
    (n <= 0 || p <= 0.0) && return 0
    p >= 1.0 && return n
    return rand(rng, Binomial(n, p))
end

# In-place draw of stage-transition counts from n individuals in column j of survival
# matrix U_t using exact sequential Binomial decomposition (equivalent to Multinomial with
# death category 1 - sum(U_t[:, j]), zero heap allocations).
function _add_multinomial_transitions!(
        dest::Vector{Int}, rng::AbstractRNG, n::Int,
        U_t::Matrix{Float64}, j::Int
    )
    n <= 0 && return nothing
    n_stages = size(U_t, 1)
    rem_n = n
    rem_p = 1.0
    @inbounds for i in 1:n_stages
        rem_n <= 0 && break
        pij = U_t[i, j]
        pij <= 0.0 && continue
        cond_p = clamp(pij / rem_p, 0.0, 1.0)
        drawn = _safe_binomial(rng, rem_n, cond_p)
        dest[i] += drawn
        rem_n -= drawn
        rem_p = max(0.0, rem_p - pij)
        rem_p <= 1.0e-15 && break
    end
    return nothing
end

function _build_env_cholesky(n_stages::Int, env_corr)
    dim = 2 * n_stages
    if env_corr === nothing
        return Matrix{Float64}(I, dim, dim)
    elseif env_corr isa Real
        ρ = Float64(env_corr)
        (isfinite(ρ) && -1.0 <= ρ <= 1.0) ||
            throw(
            PVADomainError(
                :env_corr, env_corr,
                "scalar env_corr must lie in [-1, 1]"
            )
        )
        R = Matrix{Float64}(I, dim, dim)
        # Apply correlation between survival and fecundity blocks (and within each pair)
        for j in 1:n_stages
            R[j, n_stages + j] = ρ
            R[n_stages + j, j] = ρ
        end
        return _safe_cholesky_lower(R, :env_corr)
    elseif env_corr isa AbstractMatrix{<:Real}
        size(env_corr) == (dim, dim) ||
            throw(
            PVADomainError(
                :env_corr, size(env_corr),
                "matrix env_corr must be $(dim)×$(dim) (survival stages then fecundity stages)"
            )
        )
        R = Matrix{Float64}(env_corr)
        all(isfinite, R) ||
            throw(PVADomainError(:env_corr, env_corr, "env_corr entries must be finite"))
        maximum(abs.(R .- R')) <= 1.0e-10 ||
            throw(PVADomainError(:env_corr, env_corr, "env_corr must be symmetric"))
        for i in 1:dim
            abs(R[i, i] - 1.0) <= 1.0e-8 ||
                throw(
                PVADomainError(
                    :env_corr, R[i, i],
                    "diagonal of correlation matrix env_corr must equal 1"
                )
            )
        end
        return _safe_cholesky_lower(Symmetric(0.5 .* (R .+ R')), :env_corr)
    else
        throw(
            PVADomainError(
                :env_corr, env_corr,
                "env_corr must be nothing, a scalar correlation in [-1, 1], or a (2S)×(2S) correlation matrix"
            )
        )
    end
end

function _safe_cholesky_lower(R, field::Symbol)
    S = Symmetric(Matrix{Float64}(R))
    F = cholesky(S; check = false)
    if issuccess(F)
        return Matrix{Float64}(F.L)
    end
    # Allow boundary positive semidefinite correlation matrices (e.g. ρ = ±1) via eigen
    ev = eigen(S)
    min_val = minimum(ev.values)
    min_val >= -1.0e-10 ||
        throw(
        PVADomainError(
            field, min_val,
            "correlation matrix must be positive semidefinite (min eigenvalue = $(min_val))"
        )
    )
    clamped = max.(ev.values, 0.0)
    return ev.vectors * Diagonal(sqrt.(clamped))
end

# Solve for the unique scalar fecundity multiplier c in (0, 1] such that rho(U + c F) = 1
# whenever rho(U) < 1 < rho(U + F). Returns nothing when no positive equilibrium exists.
function _calibrate_fecundity_multiplier(U::Matrix{Float64}, F::Matrix{Float64})
    λ0 = _spectral_radius(U .+ F)
    λ_surv = _spectral_radius(U)
    (λ0 > 1.0 + 1.0e-12 && λ_surv < 1.0 - 1.0e-12) || return nothing
    lo = 0.0
    hi = 1.0
    for _ in 1:64
        mid = 0.5 * (lo + hi)
        if _spectral_radius(U .+ mid .* F) > 1.0
            hi = mid
        else
            lo = mid
        end
    end
    return 0.5 * (lo + hi)
end

function _expand_stage_sd(val, n_stages::Int, field::Symbol)
    if val isa Real
        v = _check_nonneg(val, field)
        return fill(v, n_stages)
    elseif val isa AbstractVector{<:Real}
        length(val) == n_stages ||
            throw(
            PVADomainError(
                field, length(val),
                "$(field) vector length must equal n_stages = $n_stages"
            )
        )
        out = collect(Float64, val)
        all(x -> isfinite(x) && x >= 0.0, out) ||
            throw(
            PVADomainError(
                field, val,
                "all $(field) entries must be finite and >= 0"
            )
        )
        return out
    else
        throw(
            PVADomainError(
                field, val,
                "$(field) must be a nonnegative Real or Vector{<:Real}"
            )
        )
    end
end
