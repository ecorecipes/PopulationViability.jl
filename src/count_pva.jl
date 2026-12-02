# Count-based stochastic diffusion PVA (Dennis, Munholland & Scott 1991; Morris & Doak 2002)
# and state-space exponential growth PVA separating process variance from observation error
# (Dennis et al. 2006; Humbert et al. 2009).

# ==============================================================================
# 1. Dennis, Munholland & Scott (1991) diffusion PVA
# ==============================================================================

"""
    DennisPVAFit

Fitted Dennis, Munholland & Scott (1991) / Morris & Doak (2002) stochastic exponential
diffusion population viability model for census count data (possibly with unequal
inter-census intervals).

# Fields
- `years::Vector{Float64}`: observed census times ``t_0 < t_1 < \\dots < t_q``.
- `counts::Vector{Float64}`: positive observed abundances ``N_0, \\dots, N_q``.
- `intervals::Vector{Float64}`: inter-census intervals ``\\tau_i = t_i - t_{i-1}``.
- `mu::Float64`: MLE/unbiased infinitesimal mean log growth rate ``\\hat{\\mu}``.
- `mu_se::Float64`: standard error ``\\sqrt{\\hat{\\sigma}^2 / (t_q - t_0)}``.
- `mu_ci::Tuple{Float64,Float64}`: exact ``t_{q-1}`` confidence interval for ``\\mu``.
- `sigma2::Float64`: unbiased infinitesimal variance ``\\hat{\\sigma}^2`` (divisor ``q - 1``).
- `sigma2_mle::Float64`: MLE infinitesimal variance ``\\hat{\\sigma}^2_{\\mathrm{MLE}}`` (divisor ``q``).
- `sigma2_ci::Tuple{Float64,Float64}`: exact ``\\chi^2_{q-1}`` confidence interval for ``\\sigma^2``.
- `lambda_g::Float64`: stochastic geometric growth rate ``\\exp(\\hat{\\mu})``.
- `lambda_a::Float64`: arithmetic mean growth rate ``\\exp(\\hat{\\mu} + \\hat{\\sigma}^2 / 2)``.
- `n_transitions::Int`: number of transitions ``q``.
- `total_duration::Float64`: total elapsed time ``t_q - t_0``.
- `conf::Float64`: confidence level used for intervals.
- `residuals::Vector{Float64}`: standardised transition residuals ``(Y_i - \\hat{\\mu} X_i)``.
- `lag1_autocorr::Float64`: lag-1 autocorrelation of transition residuals (diagnostic).
"""
struct DennisPVAFit
    years::Vector{Float64}
    counts::Vector{Float64}
    intervals::Vector{Float64}
    mu::Float64
    mu_se::Float64
    mu_ci::Tuple{Float64, Float64}
    sigma2::Float64
    sigma2_mle::Float64
    sigma2_ci::Tuple{Float64, Float64}
    lambda_g::Float64
    lambda_a::Float64
    n_transitions::Int
    total_duration::Float64
    conf::Float64
    residuals::Vector{Float64}
    lag1_autocorr::Float64
end

function _extract_observed_series(years::AbstractVector{<:Real}, counts::AbstractVector)
    length(years) == length(counts) ||
        throw(
        PVADomainError(
            :counts, length(counts),
            "years (length $(length(years))) and counts (length $(length(counts))) must have equal length"
        )
    )
    t_all = Float64[]
    t_obs = Float64[]
    n_obs = Float64[]
    obs_mask = Bool[]
    for i in eachindex(years, counts)
        ti = Float64(years[i])
        isfinite(ti) || throw(PVADomainError(:years, years[i], "years must be finite"))
        if !isempty(t_all) && ti <= t_all[end]
            throw(PVADomainError(:years, ti, "years must be strictly increasing"))
        end
        push!(t_all, ti)
        ci = counts[i]
        if ci === missing || (ci isa Real && isnan(Float64(ci)))
            push!(obs_mask, false)
        elseif ci isa Real
            fc = Float64(ci)
            (isfinite(fc) && fc > 0.0) ||
                throw(
                PVADomainError(
                    :counts, ci,
                    "observed counts must be finite and strictly positive (> 0)"
                )
            )
            push!(t_obs, ti)
            push!(n_obs, fc)
            push!(obs_mask, true)
        else
            throw(
                PVADomainError(
                    :counts, ci,
                    "counts must contain positive reals or missing"
                )
            )
        end
    end
    return t_all, t_obs, n_obs, obs_mask
end

"""
    fit_dennis_pva(years, counts; conf=0.95) -> DennisPVAFit

Fit the Dennis, Munholland & Scott (1991) / Morris & Doak (2002) count-based stochastic
diffusion model to census abundances `counts` recorded at strictly increasing times `years`.

Missing entries (`missing` or `NaN`) in `counts` are omitted automatically so unequal
inter-census intervals ``\\tau_i = t_i - t_{i-1}`` are handled exactly via the transformed
regression through the origin:

```math
X_i = \\sqrt{\\tau_i}, \\qquad Y_i = \\frac{\\ln(N_i / N_{i-1})}{\\sqrt{\\tau_i}},
```

yielding ``\\hat{\\mu} = \\ln(N_q / N_0) / (t_q - t_0)``, unbiased variance
``\\hat{\\sigma}^2 = \\frac{1}{q-1}\\sum_{i=1}^q (Y_i - \\hat{\\mu} X_i)^2``, and exact
``t``- and ``\\chi^2``-based confidence intervals.
"""
function fit_dennis_pva(
        years::AbstractVector{<:Real}, counts::AbstractVector;
        conf::Real = 0.95
    )
    c = _check_conf(conf)
    _, t_obs, n_obs, _ = _extract_observed_series(years, counts)
    m = length(t_obs)
    m >= 3 ||
        throw(
        PVADomainError(
            :counts, m,
            "need at least 3 observed counts (2 transitions) to estimate variance"
        )
    )
    q = m - 1
    intervals = Vector{Float64}(undef, q)
    X = Vector{Float64}(undef, q)
    Y = Vector{Float64}(undef, q)
    @inbounds for i in 1:q
        τ = t_obs[i + 1] - t_obs[i]
        intervals[i] = τ
        sτ = sqrt(τ)
        X[i] = sτ
        Y[i] = log(n_obs[i + 1] / n_obs[i]) / sτ
    end
    total_dur = t_obs[end] - t_obs[1]
    mu = log(n_obs[end] / n_obs[1]) / total_dur
    residuals = Vector{Float64}(undef, q)
    rss = 0.0
    @inbounds for i in 1:q
        r = Y[i] - mu * X[i]
        residuals[i] = r
        rss += r * r
    end
    sigma2_mle = rss / q
    sigma2 = rss / (q - 1)
    mu_se = sqrt(sigma2 / total_dur)
    α = 1.0 - c
    t_crit = quantile(TDist(q - 1), 1.0 - 0.5 * α)
    mu_ci = (mu - t_crit * mu_se, mu + t_crit * mu_se)
    chi_hi = quantile(Chisq(q - 1), 1.0 - 0.5 * α)
    chi_lo = quantile(Chisq(q - 1), 0.5 * α)
    sigma2_ci = sigma2 == 0.0 ? (0.0, 0.0) :
        ((q - 1) * sigma2 / chi_hi, (q - 1) * sigma2 / chi_lo)
    lambda_g = exp(mu)
    lambda_a = exp(mu + 0.5 * sigma2)
    lag1 = if q >= 3
        r1 = @view residuals[1:(q - 1)]
        r2 = @view residuals[2:q]
        s1 = std(r1)
        s2 = std(r2)
        (s1 > 0.0 && s2 > 0.0) ? cor(r1, r2) : 0.0
    else
        NaN
    end
    return DennisPVAFit(
        t_obs, n_obs, intervals, mu, mu_se, mu_ci, sigma2, sigma2_mle,
        sigma2_ci, lambda_g, lambda_a, q, total_dur, c, residuals, lag1
    )
end

# ==============================================================================
# 2. Exact Inverse-Gaussian / Brownian hitting-time CDF
# ==============================================================================

"""
    quasi_extinction_prob(mu, sigma2, n0, nx, t) -> Float64

Exact closed-form cumulative probability ``G(t \\mid \\mu, \\sigma^2, d)`` that a geometric
Brownian-motion population starting at `n0` reaches or crosses the quasi-extinction
threshold `nx` at or before time `t`, where ``d = \\ln(n_0 / n_x)`` (Dennis et al. 1991,
eq. 16; Morris & Doak 2002, eq. 3.5):

```math
G(t \\mid \\mu, \\sigma^2, d) =
\\Phi\\!\\left(\\frac{-d - \\mu t}{\\sqrt{\\sigma^2 t}}\\right) +
\\exp\\!\\left(\\frac{-2\\mu d}{\\sigma^2}\\right)
\\Phi\\!\\left(\\frac{-d + \\mu t}{\\sqrt{\\sigma^2 t}}\\right).
```

Uses the scaled complementary error function `erfcx` whenever ``-d + \\mu t \\le 0`` so that
extreme negative drift never overflows IEEE floating-point arithmetic. Handles the
deterministic limit ``\\sigma^2 = 0``, ``t = 0``, and ``n_0 \\le n_x`` exactly.
"""
function quasi_extinction_prob(mu::Real, sigma2::Real, n0::Real, nx::Real, t::Real)
    μ = Float64(mu)
    isfinite(μ) || throw(PVADomainError(:mu, mu, "drift mu must be finite"))
    σ2 = _check_nonneg(sigma2, :sigma2)
    n0_f = _check_pos(n0, :n0)
    nx_f = _check_pos(nx, :nx)
    tf = _check_nonneg(t, :t; allow_inf = true)

    d = log(n0_f / nx_f)
    d <= 0.0 && return 1.0
    tf == 0.0 && return 0.0

    if σ2 == 0.0
        if μ < 0.0
            hit_t = -d / μ
            return tf >= hit_t ? 1.0 : 0.0
        else
            return 0.0
        end
    end

    if isinf(tf)
        return μ <= 0.0 ? 1.0 : exp(-2.0 * μ * d / σ2)
    end

    denom = sqrt(σ2 * tf)
    z1 = (-d - μ * tf) / denom
    z2 = (-d + μ * tf) / denom
    term1 = _std_normal_cdf(z1)
    # Overflow-free evaluation of exp(-2 * mu * d / sigma2) * Phi(z2):
    # Note the exact identity (-2*mu*d/sigma2) - z2^2/2 = -z1^2/2.
    term2 = if z2 <= 0.0
        0.5 * exp(-0.5 * z1 * z1) * erfcx(-z2 / sqrt(2.0))
    else
        # Here z2 > 0 implies mu * t > d > 0 => mu > 0 => exponent <= 0 (never overflows)
        exp(-2.0 * μ * d / σ2) * _std_normal_cdf(z2)
    end
    return clamp(term1 + term2, 0.0, 1.0)
end

"""
    QuasiExtinctionCDF

Cumulative quasi-extinction probability curve ``G(t)`` over horizons ``t \\in 1:t_{\\max}``
under the Dennis et al. (1991) diffusion model, optionally accompanied by parametric
bootstrap confidence bands (Morris & Doak 2002, Box 3.3).

# Fields
- `times::Vector{Float64}`: evaluation horizons.
- `probs::Vector{Float64}`: point-estimate hitting-time CDF ``G(t)``.
- `lower::Union{Nothing,Vector{Float64}}`: lower pointwise confidence band (if `n_boot > 0`).
- `upper::Union{Nothing,Vector{Float64}}`: upper pointwise confidence band (if `n_boot > 0`).
- `ultimate_prob::Float64`: asymptotic probability ``\\lim_{t \\to \\infty} G(t)``.
- `conditional_mean_time::Float64`: ``\\mathbb{E}[T \\mid T < \\infty] = d / |\\mu|`` (or `Inf` when ``\\mu = 0``).
- `conditional_var_time::Float64`: ``\\mathrm{Var}(T \\mid T < \\infty) = d \\sigma^2 / |\\mu|^3``.
- `mu::Float64`, `sigma2::Float64`, `n0::Float64`, `nx::Float64`: model parameters.
- `conf::Float64`, `n_boot::Int`: bootstrap confidence level and replicate count.
- `boot_mu::Union{Nothing,Vector{Float64}}`, `boot_sigma2::Union{Nothing,Vector{Float64}}`:
  bootstrap parameter draws (for `EcologicalInterfaces.parameter_draws`).
"""
struct QuasiExtinctionCDF
    times::Vector{Float64}
    probs::Vector{Float64}
    lower::Union{Nothing, Vector{Float64}}
    upper::Union{Nothing, Vector{Float64}}
    ultimate_prob::Float64
    conditional_mean_time::Float64
    conditional_var_time::Float64
    mu::Float64
    sigma2::Float64
    n0::Float64
    nx::Float64
    conf::Float64
    n_boot::Int
    boot_mu::Union{Nothing, Vector{Float64}}
    boot_sigma2::Union{Nothing, Vector{Float64}}
end

"""
    quasi_extinction_cdf(mu, sigma2, n0, nx, tmax;
                         n_transitions=nothing, total_duration=nothing,
                         n_boot=0, conf=0.95, rng=Xoshiro(1)) -> QuasiExtinctionCDF
    quasi_extinction_cdf(fit::DennisPVAFit, nx, tmax;
                         n0=fit.counts[end], n_boot=500, conf=fit.conf,
                         rng=Xoshiro(1)) -> QuasiExtinctionCDF
    quasi_extinction_cdf(fit::StateSpacePVAFit, nx, tmax;
                         n0=fit.smoothed_counts[end], n_boot=0, conf=0.95,
                         rng=Xoshiro(1)) -> QuasiExtinctionCDF

Evaluate the Dennis et al. (1991) / Morris & Doak (2002) cumulative quasi-extinction
probability curve across horizons `1:tmax` (or an explicit vector of nonnegative times).

When `n_boot > 0` (requiring `n_transitions >= 2`), computes exact parametric fiducial /
Jeffreys-posterior bootstrap confidence bands consistent with Dennis et al. (1991) and
Morris & Doak (2002, Box 3.4):

```math
\\sigma^{2(b)} \\sim \\frac{(q - 1)\\hat{\\sigma}^2}{\\chi^2_{q-1}},
\\qquad
\\mu^{(b)} \\mid \\sigma^{2(b)} \\sim \\mathcal{N}\\!\\left(\\hat{\\mu},\\; \\frac{\\sigma^{2(b)}}{t_q}\\right),
```

whose marginals recover the exact ``\\chi^2_{q-1}`` interval for ``\\sigma^2`` and exact
Student-``t_{q-1}`` interval for ``\\mu``, where ``q = \\text{n\\_transitions}`` and
``t_q = \\text{total\\_duration}`` (defaulting to ``q`` for annual censuses).
"""
function quasi_extinction_cdf(
        mu::Real, sigma2::Real, n0::Real, nx::Real,
        tmax::Union{Integer, AbstractVector{<:Real}};
        n_transitions::Union{Nothing, Integer} = nothing,
        total_duration::Union{Nothing, Real} = nothing,
        n_boot::Integer = 0, conf::Real = 0.95,
        rng::AbstractRNG = Xoshiro(1)
    )
    μ = Float64(mu)
    isfinite(μ) || throw(PVADomainError(:mu, mu, "drift mu must be finite"))
    σ2 = _check_nonneg(sigma2, :sigma2)
    n0_f = _check_pos(n0, :n0)
    nx_f = _check_pos(nx, :nx)
    c = _check_conf(conf)
    nb = Int(n_boot)
    nb >= 0 || throw(PVADomainError(:n_boot, n_boot, "n_boot must be >= 0"))

    times = if tmax isa Integer
        tmax >= 1 || throw(PVADomainError(:tmax, tmax, "tmax must be >= 1"))
        Float64[float(t) for t in 1:Int(tmax)]
    else
        isempty(tmax) &&
            throw(PVADomainError(:tmax, tmax, "times vector must be non-empty"))
        tv = collect(Float64, tmax)
        all(x -> isfinite(x) && x >= 0.0, tv) ||
            throw(PVADomainError(:tmax, tmax, "times must be finite and >= 0"))
        tv
    end

    probs = [quasi_extinction_prob(μ, σ2, n0_f, nx_f, t) for t in times]
    d = log(n0_f / nx_f)
    ult = quasi_extinction_prob(μ, σ2, n0_f, nx_f, Inf)
    cond_mean = if d <= 0.0
        0.0
    elseif μ == 0.0
        Inf
    else
        d / abs(μ)
    end
    cond_var = if d <= 0.0
        0.0
    elseif μ == 0.0
        Inf
    else
        d * σ2 / (abs(μ)^3)
    end

    if nb == 0
        return QuasiExtinctionCDF(
            times, probs, nothing, nothing, ult, cond_mean, cond_var,
            μ, σ2, n0_f, nx_f, c, 0, nothing, nothing
        )
    end

    n_transitions === nothing &&
        throw(
        PVADomainError(
            :n_transitions, nothing,
            "n_transitions (>= 2) is required when n_boot > 0"
        )
    )
    q = Int(n_transitions)
    q >= 2 || throw(PVADomainError(:n_transitions, q, "n_transitions must be >= 2"))
    tq = total_duration === nothing ? Float64(q) :
        _check_pos(total_duration, :total_duration)

    df = q - 1
    chi_dist = Chisq(df)
    boot_mu = Vector{Float64}(undef, nb)
    boot_s2 = Vector{Float64}(undef, nb)
    nt = length(times)
    draws = Matrix{Float64}(undef, nb, nt)
    @inbounds for b in 1:nb
        # Exact Jeffreys/fiducial sampling distribution (Dennis et al. 1991; Morris & Doak 2002):
        # sigma2^(b) ~ df * sigma2 / Chisq(df) (inverse chi-squared),
        # mu^(b) | sigma2^(b) ~ Normal(mu, sqrt(sigma2^(b) / tq)) => marginal Student-t(df).
        s2b = σ2 > 0.0 ? (df * σ2 / rand(rng, chi_dist)) : 0.0
        mu_sd_b = sqrt(s2b / tq)
        mb = mu_sd_b > 0.0 ? (μ + mu_sd_b * randn(rng)) : μ
        boot_mu[b] = mb
        boot_s2[b] = s2b
        for i in 1:nt
            draws[b, i] = quasi_extinction_prob(mb, s2b, n0_f, nx_f, times[i])
        end
    end
    α = 1.0 - c
    lower = Vector{Float64}(undef, nt)
    upper = Vector{Float64}(undef, nt)
    col_buf = Vector{Float64}(undef, nb)
    @inbounds for i in 1:nt
        for b in 1:nb
            col_buf[b] = draws[b, i]
        end
        lower[i] = quantile(col_buf, 0.5 * α)
        upper[i] = quantile(col_buf, 1.0 - 0.5 * α)
    end
    return QuasiExtinctionCDF(
        times, probs, lower, upper, ult, cond_mean, cond_var, μ, σ2,
        n0_f, nx_f, c, nb, boot_mu, boot_s2
    )
end

function quasi_extinction_cdf(
        fit::DennisPVAFit, nx::Real,
        tmax::Union{Integer, AbstractVector{<:Real}};
        n0::Real = fit.counts[end], n_boot::Integer = 500,
        conf::Real = fit.conf, rng::AbstractRNG = Xoshiro(1)
    )
    return quasi_extinction_cdf(
        fit.mu, fit.sigma2, n0, nx, tmax;
        n_transitions = fit.n_transitions,
        total_duration = fit.total_duration, n_boot, conf, rng
    )
end

# ==============================================================================
# 3. Dennis et al. (2006) State-Space Exponential Growth PVA (Kalman MLE & REML)
# ==============================================================================

"""
    StateSpacePVAFit

Fitted Dennis et al. (2006) / Humbert et al. (2009) state-space exponential growth model
separating true environmental **process variance** ``\\sigma^2_{\\text{proc}}`` from
survey **observation error variance** ``\\tau^2_{\\text{obs}}``:

```math
X_t = X_{t-1} + \\mu + \\epsilon_t, \\quad \\epsilon_t \\sim \\mathcal{N}(0, \\sigma^2_{\\text{proc}}),
\\qquad
Y_t = X_t + \\eta_t, \\quad \\eta_t \\sim \\mathcal{N}(0, \\tau^2_{\\text{obs}}),
```

where ``Y_t = \\ln N_t^{\\text{obs}}`` (missing census years handled exactly by the Kalman
filter and Rauch–Tung–Striebel smoother).

# Fields
- `years::Vector{Float64}`: full census time grid.
- `counts::Vector{Union{Missing,Float64}}`: observed counts (preserving `missing` entries).
- `observed_mask::Vector{Bool}`: indicator of non-missing observations.
- `mu::Float64`: estimated log growth drift ``\\hat{\\mu}``.
- `mu_se::Float64`: standard error of ``\\hat{\\mu}``.
- `sigma2_proc::Float64`: estimated environmental process variance ``\\hat{\\sigma}^2_{\\text{proc}}``.
- `tau2_obs::Float64`: estimated observation error variance ``\\hat{\\tau}^2_{\\text{obs}}``.
- `x0::Float64`: estimated initial log-state ``\\hat{x}_0`` one unit before `years[first_obs]`.
- `filtered_log_counts::Vector{Float64}`: Kalman-filtered log abundances ``\\hat{X}_{t|t}``.
- `smoothed_log_counts::Vector{Float64}`: RTS-smoothed log abundances ``\\hat{X}_{t|T}``.
- `smoothed_counts::Vector{Float64}`: back-transformed ``\\exp(\\hat{X}_{t|T})``.
- `smoothed_se::Vector{Float64}`: RTS-smoothed log-state standard errors ``\\sqrt{P_{t|T}}``.
- `loglik::Float64`: exact Kalman-filter log-likelihood at the fitted parameters.
- `objective_value::Float64`: maximised MLE or REML log-likelihood.
- `aic::Float64`, `aicc::Float64`: information criteria (`k = 4` parameters).
- `n_obs::Int`: number of non-missing census observations.
- `method::Symbol`: `:reml` or `:mle`.
- `converged::Bool`: whether the 1D global profile optimisation converged.
"""
struct StateSpacePVAFit
    years::Vector{Float64}
    counts::Vector{Union{Missing, Float64}}
    observed_mask::Vector{Bool}
    mu::Float64
    mu_se::Float64
    sigma2_proc::Float64
    tau2_obs::Float64
    x0::Float64
    filtered_log_counts::Vector{Float64}
    smoothed_log_counts::Vector{Float64}
    smoothed_counts::Vector{Float64}
    smoothed_se::Vector{Float64}
    loglik::Float64
    objective_value::Float64
    aic::Float64
    aicc::Float64
    n_obs::Int
    method::Symbol
    converged::Bool
end

# Exact O(m) Kalman whitening for GLS MLE with unit scale s = 1 (sigma2 = 1 - ω, tau2 = ω).
function _kalman_profile_mle(t_obs::Vector{Float64}, y_obs::Vector{Float64}, ω::Float64)
    m = length(y_obs)
    σ2 = 1.0 - ω
    τ2 = ω
    x_y = 0.0
    x_1 = 0.0
    x_t = 0.0
    P = 0.0
    logdet = 0.0
    # Accumulate normal equations W_D' W_D (2x2), W_D' w_y (2), w_y' w_y (1)
    a11 = 0.0
    a12 = 0.0
    a22 = 0.0
    b1 = 0.0
    b2 = 0.0
    yy = 0.0
    t0 = t_obs[1] - 1.0
    @inbounds for k in 1:m
        Δ = k == 1 ? 1.0 : (t_obs[k] - t_obs[k - 1])
        P_pred = P + σ2 * Δ
        F = P_pred + τ2
        F <= 0.0 && return (; loglik = -Inf, x0 = 0.0, mu = 0.0, s = NaN, mu_var_unit = Inf)
        inv_sqrt_F = 1.0 / sqrt(F)
        logdet += log(F)
        τk = t_obs[k] - t0
        vy = y_obs[k] - x_y
        v1 = 1.0 - x_1
        vt = τk - x_t
        wy = vy * inv_sqrt_F
        w1 = v1 * inv_sqrt_F
        wt = vt * inv_sqrt_F
        a11 += w1 * w1
        a12 += w1 * wt
        a22 += wt * wt
        b1 += w1 * wy
        b2 += wt * wy
        yy += wy * wy
        K = P_pred / F
        x_y += K * vy
        x_1 += K * v1
        x_t += K * vt
        P = (1.0 - K) * P_pred
    end
    detA = a11 * a22 - a12 * a12
    detA <= 1.0e-18 && return (; loglik = -Inf, x0 = 0.0, mu = 0.0, s = NaN, mu_var_unit = Inf)
    x0 = (a22 * b1 - a12 * b2) / detA
    mu = (-a12 * b1 + a11 * b2) / detA
    # Exact quadratic form Q = ||w_y - W_D * beta||^2 = yy - beta' b
    Q = max(0.0, yy - (x0 * b1 + mu * b2))
    s = Q / m
    if s <= 1.0e-30
        return (; loglik = Inf, x0, mu, s = 0.0, mu_var_unit = a11 / detA)
    end
    ll = -0.5 * (m * log(2.0 * pi) + logdet + m * log(s) + m)
    return (; loglik = ll, x0, mu, s, mu_var_unit = a11 / detA)
end

# Exact O(m) tridiagonal first-difference REML profile likelihood (Dennis et al. 2006).
function _tridiag_profile_reml(Δ::Vector{Float64}, W::Vector{Float64}, ω::Float64)
    q = length(W)
    σ2 = 1.0 - ω
    τ2 = ω
    # SymTridiagonal matrix C_tilde: d[k] = σ2 * Δ[k] + 2 * τ2, e[k] = -τ2
    # Compute LDL' factorisation in O(q) with zero matrix allocations!
    L_sub = Vector{Float64}(undef, max(0, q - 1))
    D_diag = Vector{Float64}(undef, q)
    logdet = 0.0
    @inbounds for k in 1:q
        dk = σ2 * Δ[k] + 2.0 * τ2
        if k > 1
            prev_e = -τ2
            lk = prev_e / D_diag[k - 1]
            L_sub[k - 1] = lk
            dk -= lk * prev_e
        end
        dk <= 1.0e-18 && return (; loglik = -Inf, mu = 0.0, s = NaN, info_unit = 0.0)
        D_diag[k] = dk
        logdet += log(dk)
    end
    # Forward solve L * z_W = W and L * z_Δ = Δ
    zW = Vector{Float64}(undef, q)
    zΔ = Vector{Float64}(undef, q)
    @inbounds begin
        zW[1] = W[1]
        zΔ[1] = Δ[1]
        for k in 2:q
            lk = L_sub[k - 1]
            zW[k] = W[k] - lk * zW[k - 1]
            zΔ[k] = Δ[k] - lk * zΔ[k - 1]
        end
    end
    # Inner products under C_tilde^{-1} = L^{-T} D^{-1} L^{-1}
    dCd = 0.0
    dCW = 0.0
    WCW = 0.0
    @inbounds for k in 1:q
        inv_d = 1.0 / D_diag[k]
        dCd += zΔ[k] * zΔ[k] * inv_d
        dCW += zΔ[k] * zW[k] * inv_d
        WCW += zW[k] * zW[k] * inv_d
    end
    dCd <= 1.0e-18 && return (; loglik = -Inf, mu = 0.0, s = NaN, info_unit = 0.0)
    mu = dCW / dCd
    Q = max(0.0, WCW - mu * dCW)
    df = q - 1 # = m - 2
    s = Q / df
    if s <= 1.0e-30
        return (; loglik = Inf, mu, s = 0.0, info_unit = dCd)
    end
    ll = -0.5 * (df * log(2.0 * pi) + logdet + log(dCd) + df * log(s) + df)
    return (; loglik = ll, mu, s, info_unit = dCd)
end

struct _MLEProfileObj
    t_obs::Vector{Float64}
    y_obs::Vector{Float64}
end
(f::_MLEProfileObj)(ω::Float64) = -_kalman_profile_mle(f.t_obs, f.y_obs, ω).loglik

struct _REMLProfileObj
    Δ::Vector{Float64}
    W::Vector{Float64}
end
(f::_REMLProfileObj)(ω::Float64) = -_tridiag_profile_reml(f.Δ, f.W, ω).loglik

function _optimize_unit_interval(obj; n_grid::Int = 101)
    best_ω = 0.0
    best_val = obj(0.0)
    grid = Vector{Float64}(undef, n_grid)
    vals = Vector{Float64}(undef, n_grid)
    @inbounds for i in 1:n_grid
        ω = (i - 1) / (n_grid - 1)
        grid[i] = ω
        v = obj(ω)
        vals[i] = v
        if v < best_val
            best_val = v
            best_ω = ω
        end
    end
    best_idx = argmin(vals)
    lo = best_idx == 1 ? 0.0 : grid[best_idx - 1]
    hi = best_idx == n_grid ? 1.0 : grid[best_idx + 1]
    res = Optim.optimize(obj, lo, hi, Optim.Brent(); abs_tol = 1.0e-12, rel_tol = 1.0e-12)
    ω_opt = Optim.minimizer(res)
    v_opt = Optim.minimum(res)
    if v_opt < best_val
        best_ω = ω_opt
        best_val = v_opt
    end
    # Explicitly test exact boundaries 0.0 and 1.0 so pure-process / pure-obs are exact
    for b in (0.0, 1.0)
        vb = obj(b)
        if vb < best_val
            best_val = vb
            best_ω = b
        end
    end
    return best_ω, Optim.converged(res)
end

# Exact Kalman filter + Rauch-Tung-Striebel smoother on the full time grid t_all (possibly
# with missing observations in y_all), matching tinitx = 0, V0 = 0 at t_all[1] - 1.
function _kalman_filter_smoother(
        t_all::Vector{Float64},
        y_all::Vector{Union{Missing, Float64}},
        x0::Float64, mu::Float64, σ2::Float64, τ2::Float64
    )
    T = length(t_all)
    x_pred = Vector{Float64}(undef, T)
    P_pred = Vector{Float64}(undef, T)
    x_filt = Vector{Float64}(undef, T)
    P_filt = Vector{Float64}(undef, T)
    ll = 0.0

    # Anchor x0 one unit before the first observed timestamp
    first_obs = findfirst(v -> v !== missing, y_all)
    first_obs === nothing && error("no observations")

    @inbounds for k in 1:T
        if k == 1
            Δ1 = t_all[1] - (t_all[first_obs] - 1.0)
            # If first_obs == 1, Δ1 == 1.0; if leading missing, keep positive step 1.0
            Δ = max(1.0, Δ1)
            xp = x0 + mu * Δ
            Pp = σ2 * Δ
        else
            Δ = t_all[k] - t_all[k - 1]
            xp = x_filt[k - 1] + mu * Δ
            Pp = P_filt[k - 1] + σ2 * Δ
        end
        x_pred[k] = xp
        P_pred[k] = Pp
        yk = y_all[k]
        if yk === missing
            x_filt[k] = xp
            P_filt[k] = Pp
        else
            v = yk - xp
            F = Pp + τ2
            if F > 0.0
                ll += -0.5 * (log(2.0 * pi) + log(F) + (v * v) / F)
                K = Pp / F
                x_filt[k] = xp + K * v
                P_filt[k] = max(0.0, (1.0 - K) * Pp)
            else
                x_filt[k] = yk
                P_filt[k] = 0.0
            end
        end
    end

    x_smooth = copy(x_filt)
    P_smooth = copy(P_filt)
    @inbounds for k in (T - 1):-1:1
        J = P_pred[k + 1] > 1.0e-18 ? (P_filt[k] / P_pred[k + 1]) : 0.0
        x_smooth[k] = x_filt[k] + J * (x_smooth[k + 1] - x_pred[k + 1])
        P_smooth[k] = max(0.0, P_filt[k] + J * J * (P_smooth[k + 1] - P_pred[k + 1]))
    end
    return (; x_filt, P_filt, x_smooth, P_smooth, loglik = ll)
end

"""
    fit_state_space_pva(years, counts; method=:reml) -> StateSpacePVAFit

Fit the Dennis et al. (2006) / Humbert et al. (2009) state-space exponential growth model
separating environmental **process variance** ``\\sigma^2_{\\text{proc}}`` from survey
**observation error variance** ``\\tau^2_{\\text{obs}}``.

- `method = :reml` (default): Restricted Maximum Likelihood (Dennis et al. 2006) on exact
  tridiagonal first-differences ``W_k = \\ln N_{t_{k+1}} - \\ln N_{t_k}``; unbiased at
  ``\\tau^2_{\\text{obs}} = 0`` (recovering exact Dennis 1991 ``\\hat{\\sigma}^2``) and free
  of boundary singularities.
- `method = :mle`: Exact Kalman-filter Maximum Likelihood (matching `MARSS` with
  `B = 1, Z = 1, V0 = 0, tinitx = 0`) solved globally via exact ``O(m)`` 1D profile
  optimisation over the observation-error variance share ``\\omega = \\tau^2 / (\\sigma^2 + \\tau^2)``.

Handles unequal census intervals and explicit `missing` counts seamlessly, and returns
exact Rauch–Tung–Striebel Kalman-smoothed latent log-abundances.
"""
function fit_state_space_pva(
        years::AbstractVector{<:Real}, counts::AbstractVector;
        method::Symbol = :reml
    )
    method in (:reml, :mle) ||
        throw(PVADomainError(:method, method, "method must be :reml or :mle"))
    t_all, t_obs, n_obs, obs_mask = _extract_observed_series(years, counts)
    m = length(t_obs)
    m >= 4 ||
        throw(
        PVADomainError(
            :counts, m,
            "need at least 4 observed positive counts to separate process and observation variance"
        )
    )
    y_obs = log.(n_obs)
    y_all = Union{Missing, Float64}[
        obs_mask[i] ? log(Float64(counts[i])) : missing
            for i in eachindex(years)
    ]
    c_all = Union{Missing, Float64}[
        obs_mask[i] ? Float64(counts[i]) : missing
            for i in eachindex(years)
    ]

    if method === :mle
        obj = _MLEProfileObj(t_obs, y_obs)
        ω_hat, conv = _optimize_unit_interval(obj)
        est = _kalman_profile_mle(t_obs, y_obs, ω_hat)
        σ2_proc = est.s * (1.0 - ω_hat)
        τ2_obs = est.s * ω_hat
        mu = est.mu
        x0 = est.x0
        mu_se = sqrt(max(0.0, est.s * est.mu_var_unit))
        obj_val = est.loglik
    else
        q = m - 1
        Δ = [t_obs[i + 1] - t_obs[i] for i in 1:q]
        W = [y_obs[i + 1] - y_obs[i] for i in 1:q]
        obj = _REMLProfileObj(Δ, W)
        ω_hat, conv = _optimize_unit_interval(obj)
        est = _tridiag_profile_reml(Δ, W, ω_hat)
        σ2_proc = est.s * (1.0 - ω_hat)
        τ2_obs = est.s * ω_hat
        mu = est.mu
        mu_se = sqrt(max(0.0, est.s / est.info_unit))
        obj_val = est.loglik
        # Recover GLS initial state x0 conditional on (mu, ω_hat)
        mle_at_ω = _kalman_profile_mle(t_obs, y_obs, ω_hat)
        x0 = mle_at_ω.x0
    end

    # Trim leading missings only for anchor; _kalman_filter_smoother handles full grid
    kf = _kalman_filter_smoother(t_all, y_all, x0, mu, σ2_proc, τ2_obs)
    k_params = 4
    aic = 2.0 * k_params - 2.0 * kf.loglik
    aicc = m > k_params + 1 ?
        aic + 2.0 * k_params * (k_params + 1) / (m - k_params - 1) : Inf

    return StateSpacePVAFit(
        t_all, c_all, obs_mask, mu, mu_se, σ2_proc, τ2_obs, x0,
        kf.x_filt, kf.x_smooth, exp.(kf.x_smooth), sqrt.(kf.P_smooth),
        kf.loglik, obj_val, aic, aicc, m, method, conv
    )
end

function quasi_extinction_cdf(
        fit::StateSpacePVAFit, nx::Real,
        tmax::Union{Integer, AbstractVector{<:Real}};
        n0::Real = fit.smoothed_counts[end], n_boot::Integer = 0,
        conf::Real = 0.95, rng::AbstractRNG = Xoshiro(1)
    )
    q = fit.n_obs - 1
    first_i = findfirst(fit.observed_mask)
    last_i = findlast(fit.observed_mask)
    (first_i === nothing || last_i === nothing) &&
        throw(
        PVADomainError(
            :observed_mask, fit.observed_mask,
            "StateSpacePVAFit has no observed counts"
        )
    )
    tq = fit.years[last_i] - fit.years[first_i]
    return quasi_extinction_cdf(
        fit.mu, fit.sigma2_proc, n0, nx, tmax;
        n_transitions = q, total_duration = tq, n_boot, conf, rng
    )
end
