# Unit tests for count-based diffusion PVA (Dennis et al. 1991; Morris & Doak 2002)
# and Kalman-filter state-space PVA (Dennis et al. 2006).

@testset "Count-based diffusion and state-space PVA" begin
    # Exact deterministic exponential growth series: N(t) = 50 * exp(0.05 * t)
    years = collect(2000:2020)
    counts = [50.0 * exp(0.05 * (y - 2000)) for y in years]
    fit = fit_dennis_pva(years, counts)
    @test isapprox(fit.mu, 0.05; atol = 1.0e-12)
    @test isapprox(fit.sigma2, 0.0; atol = 1.0e-12)
    @test isapprox(fit.sigma2_mle, 0.0; atol = 1.0e-12)
    @test isapprox(fit.lambda_g, exp(0.05); atol = 1.0e-12)
    @test fit.n_transitions == 20
    @test fit.total_duration == 20.0
    @test occursin("DennisPVAFit", sprint(show, MIME("text/plain"), fit))

    # Unequal inter-census intervals with missing entries produce identical exact drift
    counts_miss = Union{Missing, Float64}[
        i in (3, 7, 8, 14) ? missing : counts[i]
            for i in eachindex(counts)
    ]
    fit_miss = fit_dennis_pva(years, counts_miss)
    @test isapprox(fit_miss.mu, 0.05; atol = 1.0e-12)
    @test isapprox(fit_miss.sigma2, 0.0; atol = 1.0e-12)
    @test fit_miss.n_transitions == 16
    @test fit_miss.total_duration == 20.0

    # Noisy series with unequal intervals & bootstrap CDF
    rng = Xoshiro(101)
    y_noisy = [1980, 1981, 1982, 1984, 1985, 1988, 1989, 1990, 1991, 1993, 1995, 1996]
    c_noisy = Float64[100.0]
    for i in 2:length(y_noisy)
        dt = y_noisy[i] - y_noisy[i - 1]
        push!(c_noisy, c_noisy[end] * exp(-0.03 * dt + sqrt(0.04 * dt) * randn(rng)))
    end
    fit_n = fit_dennis_pva(y_noisy, c_noisy)
    @test fit_n.sigma2 > fit_n.sigma2_mle > 0.0
    @test fit_n.mu_ci[1] < fit_n.mu < fit_n.mu_ci[2]
    @test fit_n.sigma2_ci[1] < fit_n.sigma2 < fit_n.sigma2_ci[2]
    cdf_n = quasi_extinction_cdf(fit_n, 10.0, 50; n_boot = 400, rng = Xoshiro(7))
    @test length(cdf_n.times) == 50
    @test all(0.0 .<= cdf_n.lower .<= cdf_n.upper .<= 1.0)
    @test occursin("QuasiExtinctionCDF", sprint(show, MIME("text/plain"), cdf_n))
    @test Tables.istable(QuasiExtinctionCDF)
    @test length(Tables.rows(cdf_n)) == 50

    # Parameter draws and weights via EcologicalInterfaces
    draws = parameter_draws(cdf_n)
    wts = draw_weights(cdf_n)
    @test length(draws.mu) == 400
    @test length(draws.sigma2) == 400
    @test isapprox(sum(wts), 1.0; atol = 1.0e-12)

    # Edge cases of quasi_extinction_prob
    @test quasi_extinction_prob(-0.1, 0.05, 10.0, 20.0, 10.0) == 1.0
    @test quasi_extinction_prob(-0.1, 0.05, 50.0, 10.0, 0.0) == 0.0
    @test quasi_extinction_prob(-0.1, 0.0, 100.0, 10.0, 20.0) == 0.0
    @test quasi_extinction_prob(-0.1, 0.0, 100.0, 10.0, 25.0) == 1.0
    @test quasi_extinction_prob(0.1, 0.0, 100.0, 10.0, 500.0) == 0.0
    # Extreme negative drift must never produce NaN/Inf
    p_ext_hard = quasi_extinction_prob(-1.0, 0.005, 10000.0, 1.0, 10.0)
    @test isfinite(p_ext_hard) && 0.0 <= p_ext_hard <= 1.0

    # State-space PVA: separating process noise vs observation noise
    rng_ss = Xoshiro(2026)
    T_ss = 60
    x_true = Vector{Float64}(undef, T_ss)
    x_true[1] = log(250.0)
    for t in 2:T_ss
        x_true[t] = x_true[t - 1] - 0.02 + sqrt(0.004) * randn(rng_ss)
    end
    y_obs = x_true .+ sqrt(0.05) .* randn(rng_ss, T_ss)
    c_obs = exp.(y_obs)
    ss_reml = fit_state_space_pva(1:T_ss, c_obs; method = :reml)
    ss_mle = fit_state_space_pva(1:T_ss, c_obs; method = :mle)
    den_naive = fit_dennis_pva(1:T_ss, c_obs)
    @test ss_reml.converged && ss_mle.converged
    # Naive Dennis variance must dramatically exceed separated process variance!
    @test den_naive.sigma2 > 3.0 * ss_reml.sigma2_proc
    @test ss_reml.tau2_obs > 0.01
    @test ss_mle.tau2_obs > 0.01
    @test length(ss_reml.smoothed_counts) == T_ss
    @test all(>(0.0), ss_reml.smoothed_counts)
    @test occursin("StateSpacePVAFit", sprint(show, MIME("text/plain"), ss_reml))
    @test Tables.istable(StateSpacePVAFit)
    @test length(Tables.rows(ss_reml)) == T_ss

    # State-space CDF dispatch uses process variance, yielding lower risk than naive fit
    cdf_ss = quasi_extinction_cdf(ss_reml, 20.0, 30; n0 = 100.0)
    cdf_naive = quasi_extinction_cdf(den_naive.mu, den_naive.sigma2, 100.0, 20.0, 30)
    @test cdf_ss.sigma2 == ss_reml.sigma2_proc
    @test cdf_ss.probs[10] < cdf_naive.probs[10]

    # Missing counts in state-space PVA
    c_obs_miss = Union{Missing, Float64}[
        t in (5, 15, 25, 35) ? missing : c_obs[t]
            for t in 1:T_ss
    ]
    ss_miss = fit_state_space_pva(1:T_ss, c_obs_miss; method = :reml)
    @test ss_miss.n_obs == T_ss - 4
    @test all(isfinite, ss_miss.smoothed_log_counts)
    # Missing years have strictly higher smoothed uncertainty than neighbouring observed years
    @test ss_miss.smoothed_se[15] > ss_miss.smoothed_se[14]
end
