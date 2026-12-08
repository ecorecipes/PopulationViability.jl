# Internal exact numerical oracles for verifying PopulationViability.jl stochastic
# estimators without external dependencies.

using SpecialFunctions: logfactorial

# Exact one-step scalar transition PMF P(N_{t+1} = m | N_t = n, is_cat) over m in 0:n_max
# for a 1-stage StochasticPVAModel with zero continuous environmental SD (catastrophes allowed).
function _oracle_scalar_step_pmf(
        m::StochasticPVAModel, n::Int, is_cat::Bool, n_max::Int
    )
    size(m.U, 1) == 1 || error("scalar oracle requires a 1-stage model")
    m.demographic_stochasticity || error("scalar oracle requires demographic_stochasticity = true")
    pmf = zeros(Float64, n_max + 1)
    if n <= 0
        pmf[1] = 1.0
        return pmf
    end

    dd_m = PopulationViability._dd_fecundity_multiplier(m, Float64(n))
    al_m = PopulationViability._allee_multiplier(m, Float64(n))
    cat_s = is_cat ? m.catastrophe_survival_mult : 1.0
    cat_f = is_cat ? m.catastrophe_fecundity_mult : 1.0

    s = clamp(m.U[1, 1] * cat_s, 0.0, 1.0)
    λ = Float64(n) * m.F[1, 1] * dd_m * al_m * cat_f

    # Binomial(n, s) PMF
    b_pmf = zeros(Float64, n + 1)
    if s <= 0.0
        b_pmf[1] = 1.0
    elseif s >= 1.0
        b_pmf[n + 1] = 1.0
    else
        log_nf = logfactorial(n)
        log_s = log(s)
        log_1ms = log1p(-s)
        for k in 0:n
            b_pmf[k + 1] = exp(
                log_nf - logfactorial(k) - logfactorial(n - k) +
                    k * log_s + (n - k) * log_1ms
            )
        end
    end

    # Raw convolution with Poisson(λ) up to n_max (and ceiling cap if :ceiling)
    is_ceil = m.density_dependence === :ceiling
    k_cap = is_ceil ? round(Int, m.carrying_capacity) : n_max
    raw_max = is_ceil ? max(n_max, k_cap + 60) : n_max

    p_pmf = zeros(Float64, raw_max + 1)
    if λ <= 0.0
        p_pmf[1] = 1.0
    else
        log_λ = log(λ)
        for r in 0:raw_max
            p_pmf[r + 1] = exp(-λ + r * log_λ - logfactorial(r))
        end
    end

    for k in 0:n
        bk = b_pmf[k + 1]
        bk == 0.0 && continue
        for r in 0:(raw_max - k)
            tot = k + r
            dest = (is_ceil && tot > m.carrying_capacity) ? k_cap : tot
            if dest <= n_max
                pmf[dest + 1] += bk * p_pmf[r + 1]
            end
        end
    end
    return pmf
end

# Exact scalar absorbing DP oracle returning P(τ_b <= t | N_0 = n0) for t = 0:T.
# Integrates i.i.d. catastrophes, density dependence (:none, :ceiling, :ricker,
# :beverton_holt, :theta_logistic), and Allee effects exactly to machine precision.
function oracle_scalar_absorbing_dp(
        m::StochasticPVAModel, n0::Int, T::Int, nx::Real; n_max::Int = 80
    )
    size(m.U, 1) == 1 || error("oracle_scalar_absorbing_dp requires a 1-stage model")
    all(==(0.0), m.env_sd_survival) && all(==(0.0), m.env_sd_fecundity) ||
        error("oracle_scalar_absorbing_dp requires zero continuous environmental SD")
    b = floor(Int, Float64(nx))
    max_state = m.density_dependence === :ceiling ?
        max(n0, round(Int, m.carrying_capacity)) : max(n0, n_max)
    p_cat = m.catastrophe_prob

    # Precompute full transition matrix P[n + 1, m + 1] = P(N_{t+1} = m | N_t = n)
    P = zeros(Float64, max_state + 1, max_state + 1)
    for n in 0:max_state
        if n <= b
            P[n + 1, n + 1] = 1.0 # absorbing once hit
        else
            pmf_no = _oracle_scalar_step_pmf(m, n, false, max_state)
            if p_cat > 0.0
                pmf_yes = _oracle_scalar_step_pmf(m, n, true, max_state)
                for dest in 0:max_state
                    P[n + 1, dest + 1] = (1.0 - p_cat) * pmf_no[dest + 1] +
                        p_cat * pmf_yes[dest + 1]
                end
            else
                for dest in 0:max_state
                    P[n + 1, dest + 1] = pmf_no[dest + 1]
                end
            end
        end
    end

    # Forward state distribution from delta_{n0} with absorption on {0..b}
    dist = zeros(Float64, max_state + 1)
    dist[n0 + 1] = 1.0
    probs = Vector{Float64}(undef, T + 1)
    probs[1] = sum(dist[1:min(b + 1, max_state + 1)])
    next_dist = zeros(Float64, max_state + 1)
    for t in 1:T
        fill!(next_dist, 0.0)
        for n in 0:max_state
            dn = dist[n + 1]
            dn == 0.0 && continue
            for dest in 0:max_state
                next_dist[dest + 1] += dn * P[n + 1, dest + 1]
            end
        end
        copyto!(dist, next_dist)
        probs[t + 1] = sum(dist[1:min(b + 1, max_state + 1)])
    end
    return probs
end
