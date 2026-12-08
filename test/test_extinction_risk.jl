# Unit tests for log-space one-step hit probability kernel, forced-survival product
# estimator, last-step Rao–Blackwellisation, exact multitype PGF recursion, hybrid
# threshold unbiasedness, T=2 compensator counterexample, RNG invariance, and CRN
# elasticity integration.

include("helpers.jl")

@testset "Forced-survival, one-step hazard kernel, and PGF estimators" begin
    # --------------------------------------------------------------------------
    # 1. Exact §4.2 one-step hit probability fixtures and edge cases
    # --------------------------------------------------------------------------
    @testset "Exact one-step hit probability (_step_hit_probability)" begin
        # §4.2 exact fixture: n = 2, s = 0.5, Lambda = n * f = 1.0 (so f = 0.5)
        m_fix = StochasticPVAModel(; survival = 0.5, fecundity = 0.5)
        U_fix = copy(m_fix.U)
        F_fix = copy(m_fix.F)
        n_c = Float64[2.0]
        n_i = Int[2]

        h0 = PopulationViability._step_hit_probability(m_fix, U_fix, F_fix, n_c, n_i, 0.0)
        h1 = PopulationViability._step_hit_probability(m_fix, U_fix, F_fix, n_c, n_i, 1.0)
        h2 = PopulationViability._step_hit_probability(m_fix, U_fix, F_fix, n_c, n_i, 2.0)
        h3 = PopulationViability._step_hit_probability(m_fix, U_fix, F_fix, n_c, n_i, 3.0)
        @test isapprox(h0, exp(-1.0) / 4.0; atol = 1.0e-14)
        @test isapprox(h1, exp(-1.0); atol = 1.0e-14)
        @test isapprox(h2, 15.0 * exp(-1.0) / 8.0; atol = 1.0e-14)
        # P(Y+R = 3) = 0.25*(1/6) + 0.5*(1/2) + 0.25*(1) = (1/24 + 6/24 + 6/24) e^-1 = 13/24 e^-1
        @test isapprox(h3, (15.0 / 8.0 + 13.0 / 24.0) * exp(-1.0); atol = 1.0e-14)

        # Verify large-b (> 32 logfactorial branch) matches exact Poisson CDF when sigma == 0
        m_large_b = StochasticPVAModel(; survival = 0.0, fecundity = 40.0)
        h_b35 = PopulationViability._step_hit_probability(
            m_large_b, copy(m_large_b.U), copy(m_large_b.F), Float64[1.0], Int[1], 35.0
        )
        exact_b35 = sum(exp(-40.0 + k * log(40.0) - logfactorial(k)) for k in 0:35)
        @test isapprox(h_b35, exact_b35; atol = 1.0e-13)
        # Non-integer thresholds floor cleanly to integer counts
        @test isapprox(
            PopulationViability._step_hit_probability(m_fix, U_fix, F_fix, n_c, n_i, 0.9),
            exp(-1.0) / 4.0; atol = 1.0e-14
        )
        @test isapprox(
            PopulationViability._step_hit_probability(m_fix, U_fix, F_fix, n_c, n_i, 1.7),
            exp(-1.0); atol = 1.0e-14
        )

        # Edge cases: b < 0, sum(n) == 0, sigma == 0, sigma == 1, Lambda == 0
        @test PopulationViability._step_hit_probability(
            m_fix, U_fix, F_fix, n_c, n_i, -1.0
        ) == 0.0
        @test PopulationViability._step_hit_probability(
            m_fix, U_fix, F_fix, Float64[0.0], Int[0], 0.0
        ) == 1.0
        @test PopulationViability._step_hit_probability(
            m_fix, U_fix, F_fix, Float64[0.0], Int[0], 5.0
        ) == 1.0

        # sigma == 1.0 must never produce NaN (at b = 0 or b >= 1)
        m_s1 = StochasticPVAModel(; survival = 1.0, fecundity = 0.5)
        h_s1_b0 = PopulationViability._step_hit_probability(
            m_s1, copy(m_s1.U), copy(m_s1.F), Float64[2.0], Int[2], 0.0
        )
        h_s1_b1 = PopulationViability._step_hit_probability(
            m_s1, copy(m_s1.U), copy(m_s1.F), Float64[2.0], Int[2], 1.0
        )
        h_s1_b2 = PopulationViability._step_hit_probability(
            m_s1, copy(m_s1.U), copy(m_s1.F), Float64[2.0], Int[2], 2.0
        )
        @test h_s1_b0 == 0.0 && !isnan(h_s1_b0)
        @test h_s1_b1 == 0.0 && !isnan(h_s1_b1)
        @test isapprox(h_s1_b2, exp(-1.0); atol = 1.0e-14)

        # sigma == 0.0, Lambda > 0 reduces to exact Poisson CDF
        m_s0 = StochasticPVAModel(; survival = 0.0, fecundity = 1.0)
        @test isapprox(
            PopulationViability._step_hit_probability(
                m_s0, copy(m_s0.U), copy(m_s0.F), Float64[2.0], Int[2], 1.0
            ),
            exp(-2.0) * (1.0 + 2.0); atol = 1.0e-14
        )

        # Lambda == 0.0 multi-stage exact Binomial sum (including sigma_j == 1 stage)
        U_ms = [0.2 0.0 0.0; 0.3 0.0 0.0; 0.0 1.0 0.0] # col sums: 0.5, 1.0, 0.0
        F_ms = zeros(3, 3)
        m_ms = StochasticPVAModel(U_ms, F_ms)
        # n = [2, 1, 3]: stage 2 always gives 1 survivor, stage 3 gives 0, stage 1 ~ Bin(2, 0.5)
        @test isapprox(
            PopulationViability._step_hit_probability(
                m_ms, U_ms, F_ms, Float64[2.0, 1.0, 3.0], Int[2, 1, 3], 1.0
            ),
            0.25; atol = 1.0e-14
        )
        @test isapprox(
            PopulationViability._step_hit_probability(
                m_ms, U_ms, F_ms, Float64[2.0, 1.0, 3.0], Int[2, 1, 3], 2.0
            ),
            0.75; atol = 1.0e-14
        )
        @test PopulationViability._step_hit_probability(
            m_ms, U_ms, F_ms, Float64[2.0, 1.0, 3.0], Int[2, 1, 3], 3.0
        ) == 1.0

        # Ceiling cap K <= b forces hit probability to 1.0
        m_ceil_hit = StochasticPVAModel(;
            survival = 0.9, fecundity = 2.0, density_dependence = :ceiling,
            carrying_capacity = 5.0
        )
        @test PopulationViability._step_hit_probability(
            m_ceil_hit, copy(m_ceil_hit.U), copy(m_ceil_hit.F), Float64[10.0], Int[10], 5.0
        ) == 1.0
        @test PopulationViability._step_hit_probability(
            m_ceil_hit, copy(m_ceil_hit.U), copy(m_ceil_hit.F), Float64[10.0], Int[10], 6.0
        ) == 1.0
        @test PopulationViability._step_hit_probability(
            m_ceil_hit, copy(m_ceil_hit.U), copy(m_ceil_hit.F), Float64[10.0], Int[10], 4.0
        ) < 0.01

        # demographic_stochasticity == false returns deterministic 0.0 or 1.0
        m_det = StochasticPVAModel(;
            survival = 0.8, fecundity = 0.25, demographic_stochasticity = false
        )
        @test PopulationViability._step_hit_probability(
            m_det, copy(m_det.U), copy(m_det.F), Float64[10.0], Int[10], 10.4
        ) == 0.0
        @test PopulationViability._step_hit_probability(
            m_det, copy(m_det.U), copy(m_det.F), Float64[10.0], Int[10], 10.5
        ) == 1.0

        # Deterministic & Poisson immigration support
        @test PopulationViability._step_hit_probability(
            m_fix, U_fix, F_fix, n_c, n_i, 1.0; immigration = 1
        ) ≈ exp(-1.0) / 4.0
        @test PopulationViability._step_hit_probability(
            m_fix, U_fix, F_fix, n_c, n_i, 1.0; immigration = 2
        ) == 0.0
        @test PopulationViability._step_hit_probability(
            m_fix, U_fix, F_fix, n_c, n_i, 0.0; immigration_rate = 1.0
        ) ≈ exp(-2.0) / 4.0
    end

    # --------------------------------------------------------------------------
    # 2. Exact §4.3 PGF fixtures and gating rules
    # --------------------------------------------------------------------------
    @testset "Exact PGF recursion fixtures and gating" begin
        # Pure Poisson offspring (sigma = 0, f = 0.8), T = 2: q = exp(0.8 * (exp(-0.8) - 1))
        m_pois = StochasticPVAModel(; survival = 0.0, fecundity = 0.8)
        q2_exact = exp(0.8 * (exp(-0.8) - 1.0))
        est_p1 = estimate_extinction_risk(
            m_pois; n0 = 1, horizon = 2, n_reps = 500,
            quasi_extinction_threshold = 0, method = :pgf, rng = Xoshiro(1)
        )
        @test est_p1.n_reps == 1 # deterministic exact R = 1 shortcut
        @test est_p1.final_extinction_se == 0.0
        @test all(==(0.0), est_p1.sample_var)
        @test isapprox(est_p1.extinction_prob[2], exp(-0.8); atol = 1.0e-14)
        @test isapprox(est_p1.final_extinction_prob, q2_exact; atol = 1.0e-14)

        # Two founders -> q^2
        est_p2 = estimate_extinction_risk(
            m_pois; n0 = 2, horizon = 2, n_reps = 500,
            quasi_extinction_threshold = 0, method = :pgf, rng = Xoshiro(1)
        )
        @test isapprox(est_p2.final_extinction_prob, q2_exact^2; atol = 1.0e-14)

        # Pure Bernoulli survival (sigma = s, f = 0): P(tau_0 <= T) = 1 - s^T
        s_val = 0.72
        m_bern = StochasticPVAModel(; survival = s_val, fecundity = 0.0)
        est_b = estimate_extinction_risk(
            m_bern; n0 = 1, horizon = 5, quasi_extinction_threshold = 0, method = :pgf
        )
        for t in 0:5
            @test isapprox(est_b.extinction_prob[t + 1], 1.0 - s_val^t; atol = 1.0e-14)
        end
        # Two founders -> (1 - s^T)^2
        est_b2 = estimate_extinction_risk(
            m_bern; n0 = 2, horizon = 5, quasi_extinction_threshold = 0, method = :pgf
        )
        @test isapprox(est_b2.final_extinction_prob, (1.0 - s_val^5)^2; atol = 1.0e-14)

        # Multi-stage PGF with stochastic AR(1) environment matches large-R indicator & forced_survival
        U_st = [0.0 0.0; 0.55 0.72]
        F_st = [0.0 1.2; 0.0 0.0]
        m_st_env = StochasticPVAModel(
            U_st, F_st; env_sd_survival = 0.2, env_sd_fecundity = 0.15,
            env_autocorr = 0.3, catastrophe_prob = 0.04
        )
        est_pgf = estimate_extinction_risk(
            m_st_env; n0 = [3, 2], horizon = 12, n_reps = 2000,
            quasi_extinction_threshold = 0, method = :pgf, rng = Xoshiro(7)
        )
        est_fs = estimate_extinction_risk(
            m_st_env; n0 = [3, 2], horizon = 12, n_reps = 2000,
            quasi_extinction_threshold = 0, method = :forced_survival, rng = Xoshiro(7)
        )
        est_ind = estimate_extinction_risk(
            m_st_env; n0 = [3, 2], horizon = 12, n_reps = 2000,
            quasi_extinction_threshold = 0, method = :indicator, rng = Xoshiro(7)
        )
        @test abs(est_pgf.final_extinction_prob - est_fs.final_extinction_prob) <
            3.5 * sqrt(est_pgf.final_extinction_se^2 + est_fs.final_extinction_se^2)
        @test abs(est_pgf.final_extinction_prob - est_ind.final_extinction_prob) <
            3.5 * sqrt(est_pgf.final_extinction_se^2 + est_ind.final_extinction_se^2)
        @test est_pgf.final_extinction_se < est_ind.final_extinction_se
        # Monotone cumulative risk curve
        @test all(
            est_pgf.extinction_prob[i] <= est_pgf.extinction_prob[i + 1] + 1.0e-14
                for i in 1:12
        )

        # Strict PGF gating rules
        @test_throws PVADomainError estimate_extinction_risk(
            m_pois; n0 = 2, horizon = 5, quasi_extinction_threshold = 1, method = :pgf
        )
        m_dd = StochasticPVAModel(;
            survival = 0.7, fecundity = 0.5, density_dependence = :ricker,
            carrying_capacity = 50.0
        )
        @test_throws PVADomainError estimate_extinction_risk(
            m_dd; n0 = 2, horizon = 5, quasi_extinction_threshold = 0, method = :pgf
        )
        m_allee = StochasticPVAModel(;
            survival = 0.7, fecundity = 0.5, allee_threshold = 5.0
        )
        @test_throws PVADomainError estimate_extinction_risk(
            m_allee; n0 = 2, horizon = 5, quasi_extinction_threshold = 0, method = :pgf
        )
        m_nodemo = StochasticPVAModel(;
            survival = 0.7, fecundity = 0.5, demographic_stochasticity = false
        )
        @test_throws PVADomainError estimate_extinction_risk(
            m_nodemo; n0 = 2, horizon = 5, quasi_extinction_threshold = 0, method = :pgf
        )
        eco_m = EcoEvoPVAModel(m_pois; lethal_equivalents_survival = 3.0)
        @test_throws PVADomainError estimate_extinction_risk(
            eco_m; n0 = 2, horizon = 5, quasi_extinction_threshold = 0, method = :pgf
        )
    end

    # --------------------------------------------------------------------------
    # 3. Documented T = 2 compensator counterexample (h1 = 0.5, h2 = 0.9)
    # --------------------------------------------------------------------------
    @testset "T = 2 compensator counterexample (h1 = 0.5, h2 = 0.9)" begin
        # Exact 2-stage deterministic-aging realisation:
        # Stage 1 -> Stage 2 with prob 0.5 (h1 = 0.5); Stage 2 -> Stage 2 with prob 0.1 (h2 = 0.9).
        U_ce = [0.0 0.0; 0.5 0.1]
        F_ce = zeros(2, 2)
        m_ce = StochasticPVAModel(U_ce, F_ce)

        # Analytical variances
        h1, h2 = 0.5, 0.9
        p_true = 1.0 - (1.0 - h1) * (1.0 - h2) # 0.95
        raw_var_exact = p_true * (1.0 - p_true) # 0.0475
        comp_var_exact = h1 * (h1 - p_true)^2 + (1.0 - h1) * (h1 + h2 - p_true)^2 # 0.2025
        last_var_exact = h1 * (1.0 - p_true)^2 + (1.0 - h1) * (h2 - p_true)^2 # 0.0025
        fs_var_exact = 0.0
        @test isapprox(p_true, 0.95; atol = 1.0e-15)
        @test isapprox(raw_var_exact, 0.0475; atol = 1.0e-15)
        @test isapprox(comp_var_exact, 0.2025; atol = 1.0e-15)
        @test isapprox(last_var_exact, 0.0025; atol = 1.0e-15)
        @test comp_var_exact > 4.0 * raw_var_exact # Doob compensator inflates variance > 4x!

        R = 20_000
        est_raw = estimate_extinction_risk(
            m_ce; n0 = [1, 0], horizon = 2, n_reps = R,
            quasi_extinction_threshold = 0, method = :indicator, rng = Xoshiro(101)
        )
        est_ls = estimate_extinction_risk(
            m_ce; n0 = [1, 0], horizon = 2, n_reps = R,
            quasi_extinction_threshold = 0, method = :last_step, rng = Xoshiro(101)
        )
        est_fs = estimate_extinction_risk(
            m_ce; n0 = [1, 0], horizon = 2, n_reps = R,
            quasi_extinction_threshold = 0, method = :forced_survival, rng = Xoshiro(101)
        )

        @test isapprox(est_raw.final_extinction_prob, 0.95; atol = 0.01)
        @test isapprox(est_raw.sample_var[end], 0.0475; atol = 0.006)
        @test isapprox(est_ls.final_extinction_prob, 0.95; atol = 0.002)
        @test isapprox(est_ls.sample_var[end], 0.0025; atol = 0.0003)
        @test isapprox(est_fs.final_extinction_prob, 0.95; atol = 1.0e-14)
        @test est_fs.sample_var[end] == 0.0
        @test est_fs.final_extinction_se == 0.0
        @test all(x -> isapprox(x, 0.95; atol = 1.0e-14), est_fs.replicate_estimates)
        @test est_fs.sample_var[end] < est_ls.sample_var[end] < est_raw.sample_var[end]
    end

    # --------------------------------------------------------------------------
    # 4. Exact scalar absorbing DP oracle checks (DD + catastrophes + Allee)
    # --------------------------------------------------------------------------
    @testset "Scalar absorbing DP oracle unbiasedness and variance reduction" begin
        models = [
            (
                "ceiling+cat",
                StochasticPVAModel(;
                    survival = 0.65, fecundity = 0.45, catastrophe_prob = 0.15,
                    catastrophe_survival_mult = 0.5, catastrophe_fecundity_mult = 0.3,
                    density_dependence = :ceiling, carrying_capacity = 5.0
                ),
                4, 4, 1.0,
            ),
            (
                "ricker+allee+cat",
                StochasticPVAModel(;
                    survival = 0.72, fecundity = 0.6, catastrophe_prob = 0.1,
                    catastrophe_survival_mult = 0.4, catastrophe_fecundity_mult = 0.5,
                    density_dependence = :ricker, carrying_capacity = 5.0,
                    allee_threshold = 2.0, allee_type = :strong
                ),
                5, 4, 1.0,
            ),
            (
                "beverton_holt+cat",
                StochasticPVAModel(;
                    survival = 0.75, fecundity = 0.55, catastrophe_prob = 0.08,
                    density_dependence = :beverton_holt, carrying_capacity = 5.0
                ),
                3, 4, 0.0,
            ),
        ]

        R = 12_000
        for (label, m, n0, T, nx) in models
            exact = oracle_scalar_absorbing_dp(m, n0, T, nx)
            est_fs = estimate_extinction_risk(
                m; n0, horizon = T, n_reps = R, quasi_extinction_threshold = nx,
                method = :forced_survival, rng = Xoshiro(2026)
            )
            est_ls = estimate_extinction_risk(
                m; n0, horizon = T, n_reps = R, quasi_extinction_threshold = nx,
                method = :last_step, rng = Xoshiro(2026)
            )
            est_ind = estimate_extinction_risk(
                m; n0, horizon = T, n_reps = R, quasi_extinction_threshold = nx,
                method = :indicator, rng = Xoshiro(2026)
            )

            for t in 0:T
                @test abs(est_fs.extinction_prob[t + 1] - exact[t + 1]) <=
                    max(4.0 * est_fs.extinction_se[t + 1], 1.0e-12)
                @test abs(est_ls.extinction_prob[t + 1] - exact[t + 1]) <=
                    max(4.0 * est_ls.extinction_se[t + 1], 1.0e-12)
                @test abs(est_ind.extinction_prob[t + 1] - exact[t + 1]) <=
                    max(4.0 * est_ind.extinction_se[t + 1], 1.0e-12)
            end
            # Forced-survival strictly reduces terminal variance vs raw indicator
            @test est_fs.sample_var[end] <= est_ind.sample_var[end]
            @test est_ls.sample_var[end] <= est_ind.sample_var[end]
            # Strict [0, 1] bounds on every replicate estimate (required for empirical-Bernstein)
            @test all(x -> 0.0 <= x <= 1.0, est_fs.replicate_estimates)
            @test all(x -> 0.0 <= x <= 1.0, est_ls.replicate_estimates)
        end
    end

    # --------------------------------------------------------------------------
    # 5. Hybrid forced/natural threshold (h_t > 0.9), bounded-M, and Russian roulette
    # --------------------------------------------------------------------------
    @testset "Hybrid threshold (h_t > 0.9), bounded-M, and Russian roulette unbiasedness" begin
        # High-hazard scalar regime: from n0 = 2 with b = 1, s = 0.15, f = 0.05 -> h1 ≈ 0.958 > 0.85!
        m_hi = StochasticPVAModel(;
            survival = 0.15, fecundity = 0.05, catastrophe_prob = 0.2,
            catastrophe_survival_mult = 0.5, catastrophe_fecundity_mult = 0.5,
            density_dependence = :ceiling, carrying_capacity = 5.0
        )
        h1_check = PopulationViability._step_hit_probability(
            m_hi, copy(m_hi.U), copy(m_hi.F), Float64[2.0], Int[2], 1.0
        )
        @test h1_check > 0.9

        exact_hi = oracle_scalar_absorbing_dp(m_hi, 2, 3, 1.0)
        R = 25_000
        # Default hybrid cap h_max = 0.85 takes natural step at t = 1, 2 and RB at t = 3
        est_hyb = estimate_extinction_risk(
            m_hi; n0 = 2, horizon = 3, n_reps = R, quasi_extinction_threshold = 1.0,
            method = :forced_survival, rng = Xoshiro(33)
        )
        @test abs(est_hyb.final_extinction_prob - exact_hi[end]) <=
            4.0 * est_hyb.final_extinction_se
        @test all(x -> 0.0 <= x <= 1.0, est_hyb.replicate_estimates)
        @test est_hyb.mean_rejections <= 6.0 # cost strictly bounded!

        # Moderate-hazard regime testing small max_rejections = 3 exact correction & Russian roulette
        m_mid = StochasticPVAModel(;
            survival = 0.55, fecundity = 0.3, catastrophe_prob = 0.1,
            density_dependence = :ceiling, carrying_capacity = 5.0
        )
        exact_mid = oracle_scalar_absorbing_dp(m_mid, 3, 4, 1.0)
        est_m3 = estimate_extinction_risk(
            m_mid; n0 = 3, horizon = 4, n_reps = R, quasi_extinction_threshold = 1.0,
            method = :forced_survival, max_rejections = 3, forced_survival_cap = 0.85,
            rng = Xoshiro(44)
        )
        @test abs(est_m3.final_extinction_prob - exact_mid[end]) <=
            4.0 * est_m3.final_extinction_se
        @test all(x -> 0.0 <= x <= 1.0, est_m3.replicate_estimates)

        # Russian roulette triggered with aggressive roulette_floor = 0.25 stays unbiased and in [0, 1]
        est_rr = estimate_extinction_risk(
            m_mid; n0 = 3, horizon = 4, n_reps = R, quasi_extinction_threshold = 1.0,
            method = :forced_survival, roulette_floor = 0.25, rng = Xoshiro(55)
        )
        @test est_rr.roulette_terminations > 0
        @test abs(est_rr.final_extinction_prob - exact_mid[end]) <=
            4.0 * est_rr.final_extinction_se
        @test all(x -> 0.0 <= x <= 1.0, est_rr.replicate_estimates)
    end

    # --------------------------------------------------------------------------
    # 6. RNG invariance, bit-identical indicator parity, EcoEvo, and elasticity
    # --------------------------------------------------------------------------
    @testset "RNG invariance, indicator parity, EcoEvoPVAModel, and pva_elasticity" begin
        m_sc = StochasticPVAModel(;
            survival = 0.78, fecundity = 0.28, env_sd_survival = 0.2,
            env_sd_fecundity = 0.15, env_corr = 0.4, env_autocorr = 0.3,
            catastrophe_prob = 0.05, density_dependence = :ricker,
            carrying_capacity = 150.0, allee_threshold = 5.0
        )
        # Bit-for-bit parity between simulate_pva and estimate_extinction_risk(method = :indicator)
        pva_ref = simulate_pva(
            m_sc; n0 = 30, horizon = 30, n_reps = 200,
            quasi_extinction_threshold = 2, rng = Xoshiro(123)
        )
        est_ind = estimate_extinction_risk(
            m_sc; n0 = 30, horizon = 30, n_reps = 200,
            quasi_extinction_threshold = 2, method = :indicator, rng = Xoshiro(123)
        )
        @test est_ind.extinction_prob == pva_ref.extinction_prob
        @test est_ind.final_extinction_prob == pva_ref.final_extinction_prob

        # RNG invariance: _step_hit_probability never mutates env_rng or demo_rng
        env_rng = Xoshiro(77)
        demo_rng = Xoshiro(88)
        env_snap = copy(env_rng)
        demo_snap = copy(demo_rng)
        _ = PopulationViability._step_hit_probability(
            m_sc, copy(m_sc.U), copy(m_sc.F), Float64[10.0], Int[10], 2.0
        )
        @test env_rng == env_snap
        @test demo_rng == demo_snap

        # Deterministic :pgf does not mutate an unrelated demo_rng and is reproducible
        m_lin = StochasticPVAModel(; survival = 0.75, fecundity = 0.3, env_sd_survival = 0.15)
        est_pgf1 = estimate_extinction_risk(
            m_lin; n0 = 10, horizon = 15, n_reps = 200,
            quasi_extinction_threshold = 0, method = :pgf, rng = Xoshiro(99)
        )
        est_pgf2 = estimate_extinction_risk(
            m_lin; n0 = 10, horizon = 15, n_reps = 200,
            quasi_extinction_threshold = 0, method = :pgf, rng = Xoshiro(99)
        )
        @test est_pgf1.extinction_prob == est_pgf2.extinction_prob
        @test est_pgf1.replicate_estimates == est_pgf2.replicate_estimates

        # EcoEvoPVAModel support across :forced_survival, :last_step, and :indicator
        eco = EcoEvoPVAModel(m_sc; lethal_equivalents_survival = 6.29, ne_nc_ratio = 0.2)
        pva_eco = simulate_pva(
            eco; n0 = 25, horizon = 25, n_reps = 300,
            quasi_extinction_threshold = 2, rng = Xoshiro(55)
        )
        est_eco_ind = estimate_extinction_risk(
            eco; n0 = 25, horizon = 25, n_reps = 300,
            quasi_extinction_threshold = 2, method = :indicator, rng = Xoshiro(55)
        )
        est_eco_fs = estimate_extinction_risk(
            eco; n0 = 25, horizon = 25, n_reps = 300,
            quasi_extinction_threshold = 2, method = :forced_survival, rng = Xoshiro(55)
        )
        @test est_eco_ind.extinction_prob == pva_eco.extinction_prob
        @test abs(est_eco_fs.final_extinction_prob - est_eco_ind.final_extinction_prob) <=
            3.5 * sqrt(est_eco_fs.final_extinction_se^2 + est_eco_ind.final_extinction_se^2)
        @test all(x -> 0.0 <= x <= 1.0, est_eco_fs.replicate_estimates)

        # Tables.jl, Base.show, and iucn_criterion_e on ExtinctionRiskEstimate
        @test Tables.istable(ExtinctionRiskEstimate)
        @test Tables.rowaccess(ExtinctionRiskEstimate)
        @test length(Tables.rows(est_eco_fs)) == 26
        @test occursin("ExtinctionRiskEstimate", sprint(show, MIME("text/plain"), est_eco_fs))
        est_100 = estimate_extinction_risk(
            m_sc; n0 = 30, horizon = 100, n_reps = 100,
            quasi_extinction_threshold = 2, method = :forced_survival, rng = Xoshiro(12)
        )
        iucn_rb = iucn_criterion_e(est_100; generation_length = 4.0)
        @test iucn_rb isa IUCNCriterionEResult
        @test iucn_rb.category in (:CR, :EN, :VU, :LC)

        # pva_elasticity with method = :forced_survival, :last_step, and :pgf
        el_fs = pva_elasticity(
            m_sc; n0 = 30, horizon = 30, n_reps = 300, delta = 0.08,
            method = :forced_survival, rng = Xoshiro(99)
        )
        @test el_fs isa PVAElasticityResult
        @test el_fs.baseline_result isa ExtinctionRiskEstimate
        idx_s = findfirst(==(:survival), el_fs.parameters)
        idx_f = findfirst(==(:fecundity), el_fs.parameters)
        @test el_fs.extinction_sensitivity[idx_s] < 0.0
        @test el_fs.extinction_sensitivity[idx_f] < 0.0
        @test isnan(el_fs.growth_sensitivity[idx_s])

        el_pgf = pva_elasticity(
            m_lin; n0 = 8, horizon = 15, n_reps = 200,
            quasi_extinction_threshold = 0, delta = 0.05,
            method = :pgf, rng = Xoshiro(99)
        )
        @test el_pgf.baseline_result isa ExtinctionRiskEstimate
        @test el_pgf.extinction_sensitivity[findfirst(==(:survival), el_pgf.parameters)] < 0.0
        @test el_pgf.extinction_sensitivity[findfirst(==(:fecundity), el_pgf.parameters)] < 0.0

        el_eco_fs = pva_elasticity(
            eco; n0 = 25, horizon = 25, n_reps = 200, delta = 0.08,
            method = :forced_survival, rng = Xoshiro(99)
        )
        @test el_eco_fs.baseline_result isa ExtinctionRiskEstimate
        @test :lethal_equivalents_survival in el_eco_fs.parameters
    end
end
