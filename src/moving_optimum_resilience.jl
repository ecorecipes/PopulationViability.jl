# Moving-optimum stochastic eco-evolutionary PVA (Bürger–Lynch / Gomulkiewicz–Holt;
# coupled abundance, mean phenotype, additive genetic variance, and pluggable effective
# population size definitions) and `EcologicalInterfaces` effective-size & resilience
# evaluation verbs (`PersistenceResilience`, `EvolutionaryRescueResilience`,
# `CriticalSpeedResilience`, `RecoveryDebtResilience`).

# ==============================================================================
# 1. Moving-Optimum Eco-Evolutionary PVA Model
# ==============================================================================

"""
    MovingOptimumPVAModel(; r_max=0.35, carrying_capacity=200.0, omega2=4.0,
                          V_E=0.5, V_A0=0.5, V_M=0.005, optimum_speed=0.1,
                          initial_lag=0.0, env_sd=0.0,
                          demographic_stochasticity=true, lethal_equivalents=0.0,
                          ne_definition=ProportionalEffectiveSize(0.2),
                          selection_variance_erosion=false)

Immutable finite-population stochastic moving-optimum eco-evolutionary model coupling
population abundance ``N_t``, mean phenotype ``\\bar{z}_t``, additive genetic variance
``V_{A,t}``, inbreeding ``F_t``, and a linearly shifting environmental optimum
``\\theta_t = \\theta_0 + c t``:

```math
r_t = r_{\\max} - \\frac{(\\bar{z}_t - \\theta_t)^2 + V_{A,t} + V_E}{2 \\omega^2}
      - B F_t + \\sigma_e \\varepsilon_t,
```
```math
\\Delta \\bar{z}_t = \\frac{V_{A,t}}{\\omega^2 + V_{A,t} + V_E} (\\theta_t - \\bar{z}_t),
\\qquad
V_{A,t+1} = \\max\\!\\left(0, V_{A,t}\\!\\left(1 - \\frac{1}{2 N_e(t)}\\right) + V_M - \\mathcal{S}_A(t)\\right),
```

where ``N_e(t)`` is evaluated through the pluggable
`EcologicalInterfaces.AbstractEffectiveSizeDefinition` `ne_definition` (such as
`ProportionalEffectiveSize`, `InbreedingEffectiveSize`, `AdditiveVarianceEffectiveSize`,
`TemporalHarmonicEffectiveSize`, or any user-defined subtype).
"""
struct MovingOptimumPVAModel{D<:AbstractEffectiveSizeDefinition}
    r_max::Float64
    carrying_capacity::Float64
    omega2::Float64
    V_E::Float64
    V_A0::Float64
    V_M::Float64
    optimum_speed::Float64
    initial_lag::Float64
    env_sd::Float64
    demographic_stochasticity::Bool
    lethal_equivalents::Float64
    ne_definition::D
    selection_variance_erosion::Bool
end

function MovingOptimumPVAModel(; r_max::Real=0.35, carrying_capacity::Real=200.0,
                               omega2::Real=4.0, V_E::Real=0.5, V_A0::Real=0.5,
                               V_M::Real=0.005, optimum_speed::Real=0.1,
                               initial_lag::Real=0.0, env_sd::Real=0.0,
                               demographic_stochasticity::Bool=true,
                               lethal_equivalents::Real=0.0,
                               ne_definition::D=ProportionalEffectiveSize(0.2),
                               selection_variance_erosion::Bool=false) where {D<:AbstractEffectiveSizeDefinition}
    rm = _check_pos(r_max, :r_max)
    K = _check_pos(carrying_capacity, :carrying_capacity)
    w2 = _check_pos(omega2, :omega2)
    ve = _check_nonneg(V_E, :V_E; errtype=GeneticsDomainError)
    va = _check_nonneg(V_A0, :V_A0; errtype=GeneticsDomainError)
    vm = _check_nonneg(V_M, :V_M; errtype=GeneticsDomainError)
    c = Float64(optimum_speed)
    isfinite(c) || throw(PVADomainError(:optimum_speed, optimum_speed, "must be finite"))
    lag0 = Float64(initial_lag)
    isfinite(lag0) || throw(PVADomainError(:initial_lag, initial_lag, "must be finite"))
    esd = _check_nonneg(env_sd, :env_sd)
    B = _check_nonneg(lethal_equivalents, :lethal_equivalents; errtype=GeneticsDomainError)
    return MovingOptimumPVAModel{D}(rm, K, w2, ve, va, vm, c, lag0, esd,
                                    demographic_stochasticity, B, ne_definition,
                                    selection_variance_erosion)
end

"""
    moving_optimum_critical_speed(model::MovingOptimumPVAModel) -> Float64

Deterministic critical speed of environmental optimum shift
```math
|c_{\\text{crit}}| = \\frac{V_{A,0}}{\\omega^2} \\sqrt{\\max(0, 2 r_{\\max} \\omega^2 - V_{P,0})},
```
with ``V_{P,0} = V_{A,0} + V_E``.
"""
function moving_optimum_critical_speed(m::MovingOptimumPVAModel)
    vp = m.V_A0 + m.V_E
    disc = 2.0 * m.r_max * m.omega2 - vp
    return disc > 0.0 ? (m.V_A0 / m.omega2) * sqrt(disc) : 0.0
end

"""
    MovingOptimumPVAResult

Immutable output of [`simulate_moving_optimum`](@ref), containing evolving persistence
trajectories, optional matched non-evolving counterfactual (`counterfactual`), mean
phenotypic lag, additive variance ``\\bar{V}_A(t)``, effective population size
``\\bar{N}_e(t)``, mean inbreeding ``\\bar{F}(t)``, and evolutionary-rescue benefit.
"""
struct MovingOptimumPVAResult{D<:AbstractEffectiveSizeDefinition}
    pva::PVAResult
    counterfactual::Union{Nothing,PVAResult}
    times::Vector{Int}
    mean_lag::Vector{Float64}
    mean_va::Vector{Float64}
    mean_ne::Vector{Float64}
    mean_inbreeding::Vector{Float64}
    mean_min_abundance::Float64
    critical_speed::Float64
    persistence_prob::Float64
    counterfactual_persistence_prob::Float64
    rescue_benefit::Float64
    ne_definition::D
end

function _simulate_moving_optimum_pass(m::MovingOptimumPVAModel, n0::Float64, horizon::Int,
                                       n_reps::Int, nx::Float64, conf::Float64,
                                       q_probs::Vector{Float64}, base_seed::UInt64,
                                       evolving::Bool)
    tot_mat = Matrix{Float64}(undef, n_reps, horizon + 1)
    hit_times = fill(-1, n_reps)
    r_rep_means = Vector{Float64}(undef, n_reps)
    n_valid_r = 0

    lag_sum = zeros(Float64, horizon + 1)
    va_sum = zeros(Float64, horizon + 1)
    ne_sum = zeros(Float64, horizon + 1)
    F_sum = zeros(Float64, horizon + 1)
    surv_cnt = zeros(Int, horizon + 1)
    min_ab_sum = 0.0

    n0_start = m.demographic_stochasticity ? Float64(round(Int, n0)) : n0
    K = m.carrying_capacity
    w2 = m.omega2
    ve = m.V_E
    fallback_rho = m.ne_definition isa ProportionalEffectiveSize ? m.ne_definition.rho :
                   (m.ne_definition isa TemporalHarmonicEffectiveSize &&
                    m.ne_definition.inner isa ProportionalEffectiveSize ?
                    m.ne_definition.inner.rho : 0.2)

    @inbounds for rep in 1:n_reps
        env_rng = Xoshiro(hash((base_seed, rep, UInt64(0x9e3779b97f4a7c15))))
        demo_rng = Xoshiro(hash((base_seed, rep, UInt64(0xbf58476d1ce4e5b9))))
        N_curr = n0_start
        zbar = -m.initial_lag
        theta = 0.0
        va = m.V_A0
        F_curr = 0.0
        ne_hist = Float64[]

        ne0 = _eval_step_ne(m.ne_definition, max(1.0, N_curr), fallback_rho)
        push!(ne_hist, ne0)

        tot_mat[rep, 1] = N_curr
        min_ab = N_curr
        if N_curr > 0.0
            lag_sum[1] += abs(theta - zbar)
            va_sum[1] += evolving ? va : 0.0
            ne_sum[1] += ne0
            F_sum[1] += F_curr
            surv_cnt[1] += 1
        end
        extinct = N_curr <= nx
        if extinct
            hit_times[rep] = 0
        end
        log_r_sum = 0.0
        log_r_cnt = 0

        for t in 1:horizon
            eps_env = randn(env_rng)
            theta = m.optimum_speed * Float64(t)
            if N_curr <= 0.0
                tot_mat[rep, t + 1] = 0.0
                continue
            end

            lag = theta - zbar
            vp = va + ve
            r_eff = m.r_max - (lag * lag + vp) / (2.0 * w2) -
                    m.lethal_equivalents * F_curr +
                    m.env_sd * eps_env
            lam = exp(clamp(r_eff, -40.0, 10.0))
            # Beverton-Holt density regulation capping equilibrium near carrying capacity K
            exp_next = if lam <= 1.0
                N_curr * lam
            else
                (lam * N_curr) / (1.0 + (lam - 1.0) * (N_curr / K))
            end

            N_next = m.demographic_stochasticity ?
                     Float64(_safe_poisson(demo_rng, exp_next)) :
                     max(0.0, exp_next)
            tot_mat[rep, t + 1] = N_next
            if N_next < min_ab
                min_ab = N_next
            end
            if N_curr > 0.0 && N_next > 0.0
                log_r_sum += log(N_next / N_curr)
                log_r_cnt += 1
            end

            if N_next > 0.0
                ne_step = _eval_step_ne(m.ne_definition, N_next, fallback_rho)
                push!(ne_hist, ne_step)

                # Evolutionary response & additive variance update
                va_prev = va
                if evolving && va > 0.0
                    zbar += (va / (w2 + vp)) * lag
                    drift_ret = isfinite(ne_step) ? max(0.0, 1.0 - 1.0 / (2.0 * ne_step)) :
                                1.0
                    sel_loss = m.selection_variance_erosion ?
                               (va * va) / (2.0 * (w2 + vp)) : 0.0
                    va = max(0.0, va * drift_ret + m.V_M - sel_loss)
                elseif evolving
                    va = m.V_M
                end

                F_prev = F_curr
                if isfinite(ne_step)
                    F_curr = F_curr + (1.0 - F_curr) / (2.0 * ne_step)
                end

                # Report Ne under the user's chosen pluggable definition
                ne_rep = if m.ne_definition isa InbreedingEffectiveSize
                    est = effective_size(m.ne_definition, F_prev, F_curr)
                    isfinite(est.value) ? est.value : ne_step
                elseif m.ne_definition isa AdditiveVarianceEffectiveSize && evolving
                    est = effective_size(m.ne_definition, va_prev, va)
                    isfinite(est.value) ? est.value : ne_step
                elseif m.ne_definition isa TemporalHarmonicEffectiveSize
                    est = effective_size(m.ne_definition, ne_hist)
                    isfinite(est.value) ? est.value : ne_step
                else
                    ne_step
                end

                lag_sum[t + 1] += abs(theta - zbar)
                va_sum[t + 1] += evolving ? va : 0.0
                ne_sum[t + 1] += ne_rep
                F_sum[t + 1] += F_curr
                surv_cnt[t + 1] += 1
            end

            if !extinct && N_next <= nx
                extinct = true
                hit_times[rep] = t
            end
            N_curr = N_next
        end
        min_ab_sum += min_ab
        if log_r_cnt > 0
            n_valid_r += 1
            r_rep_means[n_valid_r] = log_r_sum / log_r_cnt
        end
    end

    mean_lag = Vector{Float64}(undef, horizon + 1)
    mean_va = Vector{Float64}(undef, horizon + 1)
    mean_ne = Vector{Float64}(undef, horizon + 1)
    mean_F = Vector{Float64}(undef, horizon + 1)
    @inbounds for i in 1:(horizon + 1)
        c = surv_cnt[i]
        if c > 0
            mean_lag[i] = lag_sum[i] / c
            mean_va[i] = va_sum[i] / c
            mean_ne[i] = ne_sum[i] / c
            mean_F[i] = F_sum[i] / c
        else
            mean_lag[i] = NaN
            mean_va[i] = NaN
            mean_ne[i] = NaN
            mean_F[i] = i > 1 ? mean_F[i - 1] : 0.0
        end
    end
    pva = _summarize_pva_runs(tot_mat, hit_times, r_rep_means, n_valid_r,
                              Float64[n0_start], nx, conf, q_probs, false, mean_F)
    return (; pva, mean_lag, mean_va, mean_ne, mean_F,
            mean_min_abundance=min_ab_sum / n_reps)
end

"""
    simulate_moving_optimum(model::MovingOptimumPVAModel; n0, horizon=100, n_reps=500,
                            quasi_extinction_threshold=1, conf=0.95,
                            include_counterfactual=true,
                            rng=Xoshiro(1)) -> MovingOptimumPVAResult

Simulate `n_reps` stochastic finite-population trajectories of `model` under a moving
environmental optimum, optionally paired with a Common Random Numbers non-evolving
counterfactual (`include_counterfactual = true`) holding mean phenotype fixed at its
initial value.
"""
function simulate_moving_optimum(model::MovingOptimumPVAModel{D}; n0::Real,
                                 horizon::Integer=100, n_reps::Integer=500,
                                 quasi_extinction_threshold::Real=1, conf::Real=0.95,
                                 include_counterfactual::Bool=true,
                                 rng::AbstractRNG=Xoshiro(1)) where {D<:AbstractEffectiveSizeDefinition}
    n0_f = _check_nonneg(n0, :n0)
    H = Int(horizon)
    H >= 1 || throw(PVADomainError(:horizon, horizon, "horizon must be >= 1"))
    R = Int(n_reps)
    R >= 1 || throw(PVADomainError(:n_reps, n_reps, "n_reps must be >= 1"))
    nx = _check_nonneg(quasi_extinction_threshold, :quasi_extinction_threshold)
    c = _check_conf(conf)
    q_probs = Float64[0.05, 0.25, 0.5, 0.75, 0.95]
    base_seed = rand(rng, UInt64)

    evo_run = _simulate_moving_optimum_pass(model, n0_f, H, R, nx, c, q_probs, base_seed,
                                            true)
    cf_pva = if include_counterfactual
        _simulate_moving_optimum_pass(model, n0_f, H, R, nx, c, q_probs, base_seed,
                                      false).pva
    else
        nothing
    end
    p_evo = 1.0 - evo_run.pva.final_extinction_prob
    p_cf = cf_pva === nothing ? NaN : (1.0 - cf_pva.final_extinction_prob)
    benefit = cf_pva === nothing ? NaN : (p_evo - p_cf)

    return MovingOptimumPVAResult{D}(evo_run.pva, cf_pva, copy(evo_run.pva.times),
                                     evo_run.mean_lag, evo_run.mean_va, evo_run.mean_ne,
                                     evo_run.mean_F, evo_run.mean_min_abundance,
                                     moving_optimum_critical_speed(model), p_evo, p_cf,
                                     benefit, model.ne_definition)
end

Tables.istable(::Type{<:MovingOptimumPVAResult}) = true
Tables.rowaccess(::Type{<:MovingOptimumPVAResult}) = true
function Tables.rows(r::MovingOptimumPVAResult)
    return [(; time=r.times[i], extinction_prob=r.pva.extinction_prob[i],
             mean_abundance=r.pva.mean_abundance[i], mean_lag=r.mean_lag[i],
             mean_va=r.mean_va[i], mean_ne=r.mean_ne[i],
             mean_inbreeding=r.mean_inbreeding[i]) for i in eachindex(r.times)]
end

function Base.show(io::IO, ::MIME"text/plain", r::MovingOptimumPVAResult)
    println(io, "MovingOptimumPVAResult (horizon = ", r.pva.horizon, ", n_reps = ",
            r.pva.n_reps, ", c_crit = ", _fmt_num(r.critical_speed), "):")
    println(io, "  P_persist(evo) = ", _fmt_num(r.persistence_prob),
            isnan(r.counterfactual_persistence_prob) ? "" :
            ", P_persist(no-evo) = " * _fmt_num(r.counterfactual_persistence_prob) *
            ", rescue benefit = " * _fmt_num(r.rescue_benefit))
    println(io, "  final mean N = ", _fmt_num(r.pva.mean_abundance[end]; digits=2),
            ", final mean V_A = ", _fmt_num(r.mean_va[end]), ", final mean lag = ",
            _fmt_num(r.mean_lag[end]))
    return nothing
end

# ==============================================================================
# 2. EcologicalInterfaces.effective_size Methods
# ==============================================================================

function _finite_positive(v::AbstractVector{Float64})
    out = Float64[]
    for x in v
        if isfinite(x) && x > 0.0
            push!(out, x)
        end
    end
    return out
end

function EcologicalInterfaces.effective_size(def::InbreedingEffectiveSize,
                                             tr::InbreedingTrajectory;
                                             scope::Symbol=:local, ploidy::Int=2)
    T = length(tr.F) - 1
    T >= 1 || return EffectiveSizeEstimate(NaN, NaN, def; scope, ploidy,
                                 notes="trajectory has fewer than two points")
    if T == 1
        return effective_size(def, tr.F[1], tr.F[2]; scope, timescale=:contemporary,
                              source=:analytical, ploidy)
    end
    step_nes = Float64[]
    for t in 1:T
        est = effective_size(def, tr.F[t], tr.F[t + 1]; ploidy)
        if isfinite(est.value) && est.value > 0.0
            push!(step_nes, est.value)
        end
    end
    isempty(step_nes) &&
        return EffectiveSizeEstimate(NaN, NaN, def; scope, timescale=:multi_generation,
                                     source=:analytical, ploidy,
                                     notes="no positive inbreeding increments in trajectory")
    return cumulative_effective_size(step_nes; exact=true, ploidy, definition=def, scope,
                                     source=:analytical)
end

function EcologicalInterfaces.effective_size(def::TemporalHarmonicEffectiveSize,
                                             tr::InbreedingTrajectory;
                                             scope::Symbol=:local, ploidy::Int=2)
    return cumulative_effective_size(tr.ne_series; exact=def.exact, ploidy, definition=def,
                                     scope, source=:analytical)
end

function EcologicalInterfaces.effective_size(def::InbreedingEffectiveSize,
                                             res::ExtinctionVortexResult;
                                             scope::Symbol=:local, ploidy::Int=2)
    F = res.mean_inbreeding
    idx = Int[]
    for i in eachindex(F)
        if isfinite(F[i])
            push!(idx, i)
        end
    end
    length(idx) >= 2 ||
        return EffectiveSizeEstimate(NaN, NaN, def; scope, timescale=:multi_generation,
                                     source=:estimated, ploidy,
                                     notes="fewer than two finite inbreeding observations")
    i0 = idx[1]
    i1 = idx[end]
    dt = i1 - i0
    F0 = F[i0]
    F1 = F[i1]
    if F0 >= 1.0 || F1 <= F0
        return effective_size(def, clamp(F0, 0.0, 1.0), clamp(F1, 0.0, 1.0); scope,
                              timescale=:multi_generation, source=:estimated, ploidy)
    end
    # Exact constant per-step N_{e,I} matching (1 - F1)/(1 - F0) = (1 - 1/(ploidy*Ne))^dt
    per_step_ret = ((1.0 - F1) / (1.0 - F0))^(1.0 / dt)
    ne = per_step_ret >= 1.0 ? Inf : 1.0 / (ploidy * (1.0 - per_step_ret))
    return EffectiveSizeEstimate(ne, per_step_ret, def; scope,
                                 timescale=:multi_generation, source=:estimated, ploidy)
end

function EcologicalInterfaces.effective_size(def::TemporalHarmonicEffectiveSize,
                                             res::ExtinctionVortexResult;
                                             scope::Symbol=:local, ploidy::Int=2)
    nes = _finite_positive(res.mean_ne)
    isempty(nes) &&
        return EffectiveSizeEstimate(NaN, NaN, def; scope, timescale=:multi_generation,
                                     source=:estimated, ploidy,
                                     notes="no finite positive Ne observations")
    return cumulative_effective_size(nes; exact=def.exact, ploidy, definition=def, scope,
                                     source=:estimated)
end

function EcologicalInterfaces.effective_size(def::ProportionalEffectiveSize,
                                             res::PVAResult; scope::Symbol=:local,
                                             ploidy::Int=2)
    nes = Float64[]
    for n in res.mean_abundance
        if isfinite(n) && n > 0.0
            push!(nes, max(1.0, def.rho * n))
        end
    end
    isempty(nes) &&
        return EffectiveSizeEstimate(NaN, NaN, def; scope, timescale=:multi_generation,
                                     source=:imposed, ploidy,
                                     notes="no positive abundance observations")
    return cumulative_effective_size(nes; exact=true, ploidy, definition=def, scope,
                                     source=:imposed,
                                     notes="provisional closure N_e = rho * N over trajectory")
end

function EcologicalInterfaces.effective_size(def::AdditiveVarianceEffectiveSize,
                                             res::MovingOptimumPVAResult;
                                             scope::Symbol=:local, ploidy::Int=2)
    va = res.mean_va
    idx = Int[]
    for i in eachindex(va)
        if isfinite(va[i]) && va[i] > 0.0
            push!(idx, i)
        end
    end
    length(idx) >= 2 ||
        return EffectiveSizeEstimate(NaN, NaN, def; scope, timescale=:multi_generation,
                                     source=:estimated, ploidy,
                                     notes="fewer than two positive V_A observations")
    i0 = idx[1]
    i1 = idx[end]
    dt = i1 - i0
    per_step_ret = (va[i1] / va[i0])^(1.0 / dt)
    if per_step_ret > 1.0
        return EffectiveSizeEstimate(NaN, per_step_ret, def; scope,
                                     timescale=:multi_generation, source=:estimated,
                                     ploidy,
                                     notes="mean additive variance increased over trajectory")
    elseif per_step_ret == 1.0
        return EffectiveSizeEstimate(Inf, 1.0, def; scope, timescale=:multi_generation,
                                     source=:estimated, ploidy,
                                     notes="zero net loss of additive variance")
    end
    ne = 1.0 / (ploidy * (1.0 - per_step_ret))
    return EffectiveSizeEstimate(ne, per_step_ret, def; scope,
                                 timescale=:multi_generation, source=:estimated, ploidy)
end

function EcologicalInterfaces.effective_size(def::TemporalHarmonicEffectiveSize,
                                             res::MovingOptimumPVAResult;
                                             scope::Symbol=:local, ploidy::Int=2)
    nes = _finite_positive(res.mean_ne)
    isempty(nes) &&
        return EffectiveSizeEstimate(NaN, NaN, def; scope, timescale=:multi_generation,
                                     source=:estimated, ploidy,
                                     notes="no finite positive Ne observations")
    return cumulative_effective_size(nes; exact=def.exact, ploidy, definition=def, scope,
                                     source=:estimated)
end

# ==============================================================================
# 3. EcologicalInterfaces.evaluate_resilience Methods
# ==============================================================================

# --- PersistenceResilience ---

function EcologicalInterfaces.evaluate_resilience(def::PersistenceResilience,
                                                  model::StochasticPVAModel; n0,
                                                  n_reps::Integer=500,
                                                  rng::AbstractRNG=Xoshiro(1))
    H = max(1, round(Int, def.horizon))
    res = simulate_pva(model; n0, horizon=H, n_reps,
                       quasi_extinction_threshold=def.threshold, rng)
    return ResilienceEstimate(1.0 - res.final_extinction_prob, def,
                              :persistence_probability; horizon=Float64(H),
                              metadata=(; extinction_prob=res.final_extinction_prob,
                                        extinction_ci=res.final_extinction_ci,
                                        mean_final_abundance=res.mean_abundance[end]))
end

function EcologicalInterfaces.evaluate_resilience(def::PersistenceResilience,
                                                  eco::EcoEvoPVAModel; n0,
                                                  n_reps::Integer=500,
                                                  rng::AbstractRNG=Xoshiro(1))
    H = max(1, round(Int, def.horizon))
    vres = extinction_vortex_pva(eco; n0, horizon=H, n_reps,
                                 quasi_extinction_threshold=def.threshold, rng)
    return ResilienceEstimate(1.0 - vres.final_extinction_prob, def,
                              :persistence_probability; horizon=Float64(H),
                              counterfactual=1.0 - vres.baseline_extinction_prob,
                              metadata=(; extinction_prob=vres.final_extinction_prob,
                                        vortex_acceleration_ratio=vres.vortex_acceleration_ratio,
                                        final_inbreeding=vres.mean_inbreeding[end]))
end

function EcologicalInterfaces.evaluate_resilience(def::PersistenceResilience,
                                                  spec::ExtinctionVortexSpec;
                                                  rng::AbstractRNG=Xoshiro(1))
    H = max(1, round(Int, def.horizon))
    eff_spec = ExtinctionVortexSpec(spec.demography; genetics=spec.genetics, n0=spec.n0,
                                    horizon=H, n_reps=spec.n_reps,
                                    quasi_extinction_threshold=def.threshold,
                                    affected_survival_stages=spec.affected_survival_stages,
                                    conf=spec.conf,
                                    store_trajectories=spec.store_trajectories)
    vres = simulate_extinction_vortex(eff_spec; rng)
    return ResilienceEstimate(1.0 - vres.final_extinction_prob, def,
                              :persistence_probability; horizon=Float64(H),
                              counterfactual=1.0 - vres.baseline_extinction_prob,
                              metadata=(; extinction_prob=vres.final_extinction_prob,
                                        vortex_acceleration_ratio=vres.vortex_acceleration_ratio,
                                        final_inbreeding=vres.mean_inbreeding[end]))
end

function EcologicalInterfaces.evaluate_resilience(def::PersistenceResilience,
                                                  model::MovingOptimumPVAModel; n0::Real,
                                                  n_reps::Integer=500,
                                                  rng::AbstractRNG=Xoshiro(1))
    H = max(1, round(Int, def.horizon))
    res = simulate_moving_optimum(model; n0, horizon=H, n_reps,
                                  quasi_extinction_threshold=def.threshold,
                                  include_counterfactual=true, rng)
    return ResilienceEstimate(res.persistence_prob, def, :persistence_probability;
                              horizon=Float64(H),
                              counterfactual=res.counterfactual_persistence_prob,
                              metadata=(; rescue_benefit=res.rescue_benefit,
                                        critical_speed=res.critical_speed,
                                        mean_final_abundance=res.pva.mean_abundance[end],
                                        mean_min_abundance=res.mean_min_abundance))
end

function EcologicalInterfaces.evaluate_resilience(def::PersistenceResilience,
                                                  res::PVAResult)
    H = min(res.horizon, max(0, round(Int, def.horizon)))
    p_ext = res.extinction_prob[H + 1]
    return ResilienceEstimate(1.0 - p_ext, def, :persistence_probability;
                              horizon=Float64(H),
                              metadata=(; extinction_prob=p_ext,
                                        mean_abundance=res.mean_abundance[H + 1]))
end

function EcologicalInterfaces.evaluate_resilience(def::PersistenceResilience,
                                                  fit::DennisPVAFit; n0::Real)
    p_ext = quasi_extinction_prob(fit.mu, fit.sigma2, n0, def.threshold, def.horizon)
    return ResilienceEstimate(1.0 - p_ext, def, :persistence_probability;
                              horizon=def.horizon,
                              metadata=(; extinction_prob=p_ext, mu=fit.mu,
                                        sigma2=fit.sigma2))
end

# --- EvolutionaryRescueResilience ---

function EcologicalInterfaces.evaluate_resilience(def::EvolutionaryRescueResilience,
                                                  model::MovingOptimumPVAModel; n0::Real,
                                                  n_reps::Integer=500,
                                                  rng::AbstractRNG=Xoshiro(1))
    H = max(1, round(Int, def.horizon))
    res = simulate_moving_optimum(model; n0, horizon=H, n_reps,
                                  quasi_extinction_threshold=def.threshold,
                                  include_counterfactual=true, rng)
    return ResilienceEstimate(res.persistence_prob, def,
                              :evolutionary_rescue_probability; horizon=Float64(H),
                              counterfactual=res.counterfactual_persistence_prob,
                              metadata=(; rescue_benefit=res.rescue_benefit,
                                        critical_speed=res.critical_speed,
                                        mean_final_lag=res.mean_lag[end],
                                        mean_final_va=res.mean_va[end],
                                        mean_min_abundance=res.mean_min_abundance))
end

function EcologicalInterfaces.evaluate_resilience(def::EvolutionaryRescueResilience,
                                                  spec::GeneticRescueSpec;
                                                  rng::AbstractRNG=Xoshiro(1))
    H = max(1, round(Int, def.horizon))
    mtimes = Int[t for t in spec.migrant_times if t <= H]
    eff_spec = GeneticRescueSpec(spec.demography; genetics=spec.genetics, n0=spec.n0,
                                 horizon=H, n_reps=spec.n_reps,
                                 quasi_extinction_threshold=def.threshold,
                                 recovery_threshold=spec.recovery_threshold,
                                 pulse_size=spec.pulse_size, migrant_times=mtimes,
                                 frequency=spec.frequency,
                                 start_time=min(spec.start_time, H),
                                 trigger_n=spec.trigger_n, trigger_f=spec.trigger_f,
                                 cooldown=spec.cooldown, max_events=spec.max_events,
                                 migrant_stage=spec.migrant_stage,
                                 outbreeding_penalty=spec.outbreeding_penalty,
                                 affected_survival_stages=spec.affected_survival_stages,
                                 conf=spec.conf)
    r = simulate_genetic_rescue(eff_spec; rng)
    return ResilienceEstimate(1.0 - r.rescued_extinction_prob, def,
                              :evolutionary_rescue_probability; horizon=Float64(H),
                              counterfactual=1.0 - r.baseline_extinction_prob,
                              metadata=(;
                                        extinction_prob_reduction=r.extinction_prob_reduction,
                                        rescued_recovery_prob=r.rescued_recovery_prob,
                                        inbreeding_reduction=r.inbreeding_reduction,
                                        mean_rescue_events=r.mean_rescue_events))
end

function EcologicalInterfaces.evaluate_resilience(def::EvolutionaryRescueResilience,
                                                  spec::ExtinctionVortexSpec;
                                                  rng::AbstractRNG=Xoshiro(1))
    H = max(1, round(Int, def.horizon))
    eff_spec = ExtinctionVortexSpec(spec.demography; genetics=spec.genetics, n0=spec.n0,
                                    horizon=H, n_reps=spec.n_reps,
                                    quasi_extinction_threshold=def.threshold,
                                    affected_survival_stages=spec.affected_survival_stages,
                                    conf=spec.conf,
                                    store_trajectories=spec.store_trajectories)
    vres = simulate_extinction_vortex(eff_spec; rng)
    return ResilienceEstimate(1.0 - vres.final_extinction_prob, def,
                              :evolutionary_rescue_probability; horizon=Float64(H),
                              counterfactual=1.0 - vres.baseline_extinction_prob,
                              metadata=(;
                                        vortex_acceleration_ratio=vres.vortex_acceleration_ratio,
                                        final_inbreeding=vres.mean_inbreeding[end],
                                        mean_final_abundance=vres.mean_abundance[end]))
end

# --- CriticalSpeedResilience ---

function EcologicalInterfaces.evaluate_resilience(def::CriticalSpeedResilience,
                                                  model::MovingOptimumPVAModel)
    vp = model.V_A0 + model.V_E
    base = evaluate_resilience(def,
                               (; r_max=model.r_max, omega2=model.omega2, V_P=vp,
                                V_A=model.V_A0))
    c_crit = base.value
    speed = abs(model.optimum_speed)
    steady_lag = model.V_A0 > 0.0 ? speed * model.omega2 / model.V_A0 : Inf
    return ResilienceEstimate(c_crit, def, :critical_speed;
                              metadata=(; optimum_speed=model.optimum_speed,
                                        speed_margin=c_crit - speed,
                                        sustainable=speed < c_crit, steady_lag,
                                        heritability=vp > 0.0 ? model.V_A0 / vp : NaN))
end

# --- RecoveryDebtResilience ---

function _compute_recovery_debt(series::AbstractVector{Float64}, ref_val::Float64,
                                horizon_steps::Int, normalized::Bool)
    T = min(horizon_steps, length(series) - 1)
    debt = 0.0
    @inbounds for t in 1:T
        # Trapezoidal integration over discrete steps [t-1, t]
        d0 = max(0.0, ref_val - series[t])
        d1 = max(0.0, ref_val - series[t + 1])
        debt += 0.5 * (d0 + d1)
    end
    if normalized
        denom = Float64(T) * ref_val
        return denom > 0.0 ? debt / denom : 0.0
    end
    return debt
end

function EcologicalInterfaces.evaluate_resilience(def::RecoveryDebtResilience,
                                                  res::PVAResult;
                                                  baseline::Union{Nothing,Real}=nothing)
    ref_val = baseline === nothing ? res.mean_abundance[1] : Float64(baseline)
    H = def.horizon === nothing ? res.horizon :
        min(res.horizon, max(1, round(Int, def.horizon)))
    debt = _compute_recovery_debt(res.mean_abundance, ref_val, H, def.normalized)
    return ResilienceEstimate(debt, def, :recovery_debt; horizon=Float64(H),
                              metadata=(; reference_abundance=ref_val,
                                        normalized=def.normalized,
                                        final_abundance=res.mean_abundance[H + 1]))
end

function EcologicalInterfaces.evaluate_resilience(def::RecoveryDebtResilience,
                                                  res::ExtinctionVortexResult;
                                                  baseline::Union{Nothing,Real}=nothing)
    ref_val = baseline === nothing ? res.mean_abundance[1] : Float64(baseline)
    H = def.horizon === nothing ? res.vortex.horizon :
        min(res.vortex.horizon, max(1, round(Int, def.horizon)))
    debt_v = _compute_recovery_debt(res.mean_abundance, ref_val, H, def.normalized)
    debt_b = _compute_recovery_debt(res.baseline.mean_abundance, ref_val, H, def.normalized)
    return ResilienceEstimate(debt_v, def, :recovery_debt; horizon=Float64(H),
                              counterfactual=debt_b,
                              metadata=(; excess_debt=debt_v - debt_b,
                                        reference_abundance=ref_val,
                                        normalized=def.normalized))
end

function EcologicalInterfaces.evaluate_resilience(def::RecoveryDebtResilience,
                                                  res::GeneticRescuePolicyResult;
                                                  baseline::Union{Nothing,Real}=nothing)
    ref_val = baseline === nothing ? res.rescued.mean_abundance[1] : Float64(baseline)
    H = def.horizon === nothing ? res.rescued.horizon :
        min(res.rescued.horizon, max(1, round(Int, def.horizon)))
    debt_r = _compute_recovery_debt(res.rescued.mean_abundance, ref_val, H, def.normalized)
    debt_b = _compute_recovery_debt(res.baseline.mean_abundance, ref_val, H, def.normalized)
    return ResilienceEstimate(debt_r, def, :recovery_debt; horizon=Float64(H),
                              counterfactual=debt_b,
                              metadata=(; debt_saved=debt_b - debt_r,
                                        reference_abundance=ref_val,
                                        normalized=def.normalized))
end

function EcologicalInterfaces.evaluate_resilience(def::RecoveryDebtResilience,
                                                  res::MovingOptimumPVAResult;
                                                  baseline::Union{Nothing,Real}=nothing)
    ref_val = baseline === nothing ? res.pva.mean_abundance[1] : Float64(baseline)
    H = def.horizon === nothing ? res.pva.horizon :
        min(res.pva.horizon, max(1, round(Int, def.horizon)))
    debt_e = _compute_recovery_debt(res.pva.mean_abundance, ref_val, H, def.normalized)
    debt_cf = res.counterfactual === nothing ? nothing :
              _compute_recovery_debt(res.counterfactual.mean_abundance, ref_val, H,
                                     def.normalized)
    return ResilienceEstimate(debt_e, def, :recovery_debt; horizon=Float64(H),
                              counterfactual=debt_cf,
                              metadata=(; reference_abundance=ref_val,
                                        normalized=def.normalized))
end
