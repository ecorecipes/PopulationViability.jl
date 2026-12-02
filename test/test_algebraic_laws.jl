# Categorical and algebraic law verification (corresponding to docs/src/categorical.md):
#   1. Diffusion hitting times as monotone risk functors & exact asymptotic identities
#   2. Inbreeding contraction monoid & extinction-vortex monotonicity
#   3. Eradication stopping as Bayesian filtering coalgebra in FinStoch

@testset "Categorical and algebraic laws" begin
    # --------------------------------------------------------------------------
    # 1. Diffusion Hitting Times: Monotone Risk Functor & Asymptotic Limits
    # --------------------------------------------------------------------------
    @testset "Diffusion hitting-time monotonicity and limits" begin
        # Monotonically non-decreasing in horizon t
        ts = [0.0, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 500.0]
        for (μ, σ2) in ((-0.05, 0.04), (0.0, 0.04), (0.03, 0.06))
            vals = [quasi_extinction_prob(μ, σ2, 80.0, 10.0, t) for t in ts]
            @test all(vals[i] <= vals[i + 1] + 1.0e-15 for i in 1:(length(vals) - 1))
        end

        # Monotonically non-increasing in initial abundance N0
        n0s = [10.0, 20.0, 40.0, 80.0, 160.0, 320.0]
        p_n0 = [quasi_extinction_prob(-0.02, 0.05, n0, 10.0, 40.0) for n0 in n0s]
        @test all(p_n0[i] >= p_n0[i + 1] - 1.0e-15 for i in 1:(length(p_n0) - 1))

        # Monotonically non-decreasing in quasi-extinction threshold Nx
        nxs = [1.0, 5.0, 10.0, 25.0, 50.0, 80.0]
        p_nx = [quasi_extinction_prob(0.01, 0.05, 80.0, nx, 40.0) for nx in nxs]
        @test all(p_nx[i] <= p_nx[i + 1] + 1.0e-15 for i in 1:(length(p_nx) - 1))

        # Monotonically non-increasing in drift μ
        mus = [-0.15, -0.05, 0.0, 0.02, 0.08, 0.2]
        p_mu = [quasi_extinction_prob(μ, 0.05, 80.0, 10.0, 40.0) for μ in mus]
        @test all(p_mu[i] >= p_mu[i + 1] - 1.0e-15 for i in 1:(length(p_mu) - 1))

        # Scale invariance in ratio d = ln(N0 / Nx)
        for k in (0.5, 2.0, 10.0, 100.0)
            @test isapprox(
                quasi_extinction_prob(0.01, 0.04, 50.0 * k, 10.0 * k, 30.0),
                quasi_extinction_prob(0.01, 0.04, 50.0, 10.0, 30.0); atol = 1.0e-14
            )
        end

        # Exact asymptotic limit: lim_{t -> Inf} G(t) = 1 for μ <= 0, exp(-2μd/σ^2) for μ > 0
        d = log(80.0 / 10.0)
        @test quasi_extinction_prob(-0.04, 0.05, 80.0, 10.0, Inf) == 1.0
        @test quasi_extinction_prob(0.0, 0.05, 80.0, 10.0, Inf) == 1.0
        @test isapprox(
            quasi_extinction_prob(0.03, 0.05, 80.0, 10.0, Inf),
            exp(-2.0 * 0.03 * d / 0.05); atol = 1.0e-14
        )
        # Finite large-t approaches exact ultimate probability
        @test isapprox(
            quasi_extinction_prob(0.03, 0.05, 80.0, 10.0, 1.0e6),
            exp(-2.0 * 0.03 * d / 0.05); atol = 1.0e-8
        )
        @test isapprox(quasi_extinction_prob(-0.04, 0.05, 80.0, 10.0, 1.0e5), 1.0; atol = 1.0e-12)
    end

    # --------------------------------------------------------------------------
    # 2. Inbreeding Contraction Monoid & Extinction-Vortex Monotonicity
    # --------------------------------------------------------------------------
    @testset "Inbreeding contraction monoid and vortex monotonicity" begin
        # Semigroup composition law: propagating Ne1 then Ne2 equals concatenated Ne series
        s1 = [30.0, 20.0, 15.0]
        s2 = [25.0, 40.0]
        tr_all = inbreeding_trajectory(vcat(s1, s2); F0 = 0.05)
        tr_1 = inbreeding_trajectory(s1; F0 = 0.05)
        tr_2 = inbreeding_trajectory(s2; F0 = tr_1.F[end])
        @test isapprox(tr_2.F[end], tr_all.F[end]; atol = 1.0e-15)

        # Strictly increasing F_t in [0, 1) for finite Ne > 0.5
        @test all(
            0.0 <= tr_all.F[i] < tr_all.F[i + 1] < 1.0
                for i in 1:(length(tr_all.F) - 1)
        )

        # AM-HM inequality for fluctuating Ne
        @test effective_population_size(vcat(s1, s2)) <= mean(vcat(s1, s2)) + 1.0e-12

        # Genetic rescue with zero outbreeding penalty strictly reduces F and increases fitness
        for F in (0.05, 0.2, 0.5), m in (0.05, 0.2, 0.5)
            gr = genetic_rescue_effect(F, m; B = 6.29, outbreeding_penalty = 0.0)
            @test gr.F_after < F
            @test gr.fitness_after > gr.fitness_before
        end

        # Monotonicity in lethal equivalents B under paired CRN
        demo = StochasticPVAModel(;
            survival = 0.8, fecundity = 0.28, env_sd_survival = 0.1,
            density_dependence = :ceiling, carrying_capacity = 120.0
        )
        Bs = [0.0, 3.0, 6.29, 12.3]
        pexts = [
            simulate_pva(
                EcoEvoPVAModel(
                    demo; lethal_equivalents_survival = B,
                    ne_nc_ratio = 0.15
                ); n0 = 25, horizon = 50,
                n_reps = 500, rng = Xoshiro(77)
            ).final_extinction_prob
                for B in Bs
        ]
        @test all(pexts[i] <= pexts[i + 1] + 0.02 for i in 1:(length(pexts) - 1))
        @test pexts[end] > pexts[1] + 0.15
    end

    # --------------------------------------------------------------------------
    # 3. Eradication Stopping as Bayesian Filtering Coalgebra in FinStoch
    # --------------------------------------------------------------------------
    @testset "Bayesian filtering coalgebra and stopping monotonicity" begin
        # Exact Chapman-Kolmogorov / coalgebra composition:
        # updating n1 + n2 times equals updating n1 times then n2 times from posterior
        for (p0, pd, s) in ((0.6, 0.3, 1.0), (0.8, 0.25, 0.85), (0.95, 0.15, 0.9))
            p_after_3 = 1.0 - rout_posterior_eradication(p0, pd, s, 3)
            erad_3_then_4 = rout_posterior_eradication(p_after_3, pd, s, 4)
            erad_7 = rout_posterior_eradication(p0, pd, s, 7)
            @test isapprox(erad_3_then_4, erad_7; atol = 1.0e-14)
        end

        # Monotone convergence P(absent | 0^n) -> 1 strictly as n -> Inf
        rt = rout_stopping_rule(0.8, 0.25, 0.9; target_confidence = 0.999)
        c = rt.posterior_eradicated_curve
        @test all(c[i] < c[i + 1] for i in 1:(length(c) - 1))
        @test c[end] >= 0.999

        # Exact multiplicative odds-ratio identity when p_persist == 1.0
        p0, pd = 0.7, 0.35
        for n in 0:10
            p_ext = 1.0 - rout_posterior_eradication(p0, pd, 1.0, n)
            lhs_odds = p_ext / (1.0 - p_ext)
            rhs_odds = (p0 / (1.0 - p0)) * (1.0 - pd)^n
            @test isapprox(lhs_odds, rhs_odds; rtol = 1.0e-13)
        end

        # Regan cost function J(n) is strictly unimodal around n*
        reg = regan_stopping_rule(0.6, 0.3, 1500.0, 200_000.0; discount = 0.04)
        nstar = reg.optimal_surveys
        for k in 1:nstar
            @test reg.cost_curve[k] >= reg.cost_curve[k + 1] - 1.0e-10
        end
        for k in (nstar + 1):(length(reg.cost_curve) - 1)
            @test reg.cost_curve[k] <= reg.cost_curve[k + 1] + 1.0e-10
        end
    end
end
