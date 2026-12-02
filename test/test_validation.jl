# Pure-Julia cross-language validation against provenance-stamped JSON fixtures generated
# by R (popbio 2.8, MARSS 3.11.10) and Python (NumPy 2.0.2, SciPy 1.13.1).
# Runs 100% pure Julia with zero R or Python runtime dependency.

const FIXTURE_DIR = joinpath(@__DIR__, "fixtures", "validation")

@testset "Cross-language validation fixtures (R popbio, R MARSS, Python SciPy)" begin
    # --------------------------------------------------------------------------
    # 1. R popbio 2.8: Dennis (1991) & Morris & Doak (2002) countCDFxt
    # --------------------------------------------------------------------------
    @testset "R popbio 2.8 count-based diffusion PVA" begin
        f = JSON.parsefile(joinpath(FIXTURE_DIR, "popbio_dennis_pva.json"))

        for key in ("grizzly_1959_1997", "grizzly_1959_1987", "grizzly_unequal_intervals")
            d = f[key]
            years = Float64.(d["years"])
            counts = Float64.(d["counts"])
            fit = fit_dennis_pva(years, counts)
            @test isapprox(fit.mu, d["mu"]; atol = 1.0e-10)
            @test isapprox(fit.mu_se, d["mu_se"]; atol = 1.0e-10)
            @test isapprox(fit.mu_ci[1], d["mu_ci"][1]; atol = 1.0e-10)
            @test isapprox(fit.mu_ci[2], d["mu_ci"][2]; atol = 1.0e-10)
            @test isapprox(fit.sigma2, d["sigma2"]; atol = 1.0e-10)
            @test isapprox(fit.sigma2_mle, d["sigma2_mle"]; atol = 1.0e-10)
            @test isapprox(fit.sigma2_ci[1], d["sigma2_ci"][1]; atol = 1.0e-10)
            @test isapprox(fit.sigma2_ci[2], d["sigma2_ci"][2]; atol = 1.0e-10)
            @test fit.n_transitions == Int(d["n_transitions"])
            @test isapprox(fit.total_duration, d["total_duration"]; atol = 1.0e-12)

            if haskey(d, "Gbest")
                cdf = quasi_extinction_cdf(
                    fit, Float64(d["nx"]), Int(d["tmax"]);
                    n0 = Float64(d["n0"]), n_boot = 4000,
                    rng = Xoshiro(2026)
                )
                gbest = Float64.(d["Gbest"])
                @test maximum(abs.(cdf.probs .- gbest)) < 1.0e-10
                # Exact Jeffreys/fiducial bootstrap marginals match fit.mu_ci & fit.sigma2_ci
                @test abs(quantile(cdf.boot_mu, 0.025) - fit.mu_ci[1]) < 0.004
                @test abs(quantile(cdf.boot_mu, 0.975) - fit.mu_ci[2]) < 0.004
                @test abs(quantile(cdf.boot_sigma2, 0.025) - fit.sigma2_ci[1]) < 0.003
                @test abs(quantile(cdf.boot_sigma2, 0.975) - fit.sigma2_ci[2]) < 0.003
                # Band encloses point estimate and agrees closely with R popbio::countCDFxt
                gup = Float64.(d["Gup"])
                glo = Float64.(d["Glo"])
                @test all(cdf.lower .<= cdf.probs .+ 1.0e-12)
                @test all(cdf.probs .<= cdf.upper .+ 1.0e-12)
                @test abs(cdf.upper[end] - gup[end]) < 0.06
                @test abs(cdf.lower[end] - glo[end]) < 0.02
            end
        end

        for bname in ("declining", "growing", "zero_drift")
            b = f["benchmarks"][bname]
            cdf = quasi_extinction_cdf(
                Float64(b["mu"]), Float64(b["sigma2"]),
                Float64(b["n0"]), Float64(b["nx"]), Int(b["tmax"])
            )
            gbest = Float64.(b["Gbest"])
            @test maximum(abs.(cdf.probs .- gbest)) < 1.0e-10
        end
    end

    # --------------------------------------------------------------------------
    # 2. R MARSS 3.11.10: State-space exponential growth Kalman MLE & smoother
    # --------------------------------------------------------------------------
    @testset "R MARSS 3.11.10 state-space PVA MLE" begin
        f = JSON.parsefile(joinpath(FIXTURE_DIR, "marss_statespace_pva.json"))
        for key in (
                "grizzly_complete", "grizzly_missing", "wilddogs",
                "synthetic_high_obs_error",
            )
            d = f[key]
            years = Float64.(d["years"])
            counts = Union{Missing, Float64}[
                c === nothing ? missing : Float64(c)
                    for c in d["counts"]
            ]
            fit = fit_state_space_pva(years, counts; method = :mle)
            @test fit.converged
            @test isapprox(fit.mu, d["mu"]; atol = 1.0e-4)
            @test isapprox(fit.sigma2_proc, d["sigma2_proc"]; atol = 2.0e-4)
            @test isapprox(fit.tau2_obs, d["tau2_obs"]; atol = 2.0e-4)
            @test isapprox(fit.x0, d["x0"]; atol = 5.0e-4)
            @test isapprox(fit.loglik, d["logLik"]; atol = 1.0e-4)
            sm_ref = Float64.(d["smoothed_log_counts"])
            se_ref = Float64.(d["smoothed_se"])
            @test maximum(abs.(fit.smoothed_log_counts .- sm_ref)) < 1.0e-3
            @test maximum(abs.(fit.smoothed_se .- se_ref)) < 1.0e-3
        end
    end

    # --------------------------------------------------------------------------
    # 3. R popbio 2.8: stage-structured deterministic lambda & stable stage
    # --------------------------------------------------------------------------
    @testset "R popbio 2.8 stage-structured matrix benchmarks" begin
        f = JSON.parsefile(joinpath(FIXTURE_DIR, "popbio_stoch_growth.json"))
        ts = f["three_stage_mean"]
        # JSON stores R matrices column-major or row-major as nested arrays; reconstruct via reduce(hcat)
        U = permutedims(reduce(hcat, [Float64.(row) for row in ts["U_mean"]]))
        F = permutedims(reduce(hcat, [Float64.(row) for row in ts["F_mean"]]))
        m = StochasticPVAModel(U, F; demographic_stochasticity = false)
        @test isapprox(deterministic_growth_rate(m), Float64(ts["lambda_mean"]); atol = 1.0e-10)
        @test maximum(abs.(stable_stage_distribution(m) .- Float64.(ts["ssd_mean"]))) <
            1.0e-10
    end

    # --------------------------------------------------------------------------
    # 4. Python SciPy 1.13.1 / NumPy 2.0.2: CDF, REML, genetics, IUCN, stopping
    # --------------------------------------------------------------------------
    @testset "Python SciPy/NumPy reference validation" begin
        f = JSON.parsefile(joinpath(FIXTURE_DIR, "scipy_pva_genetics_stopping.json"))

        # Exact Inverse-Gaussian CDF including overflow-prone extreme negative drift
        for case in f["quasi_extinction_cdf"]
            μ = Float64(case["mu"])
            σ2 = Float64(case["sigma2"])
            n0 = Float64(case["n0"])
            nx = Float64(case["nx"])
            for (t, p_ref) in zip(case["times"], case["probs"])
                @test isapprox(
                    quasi_extinction_prob(μ, σ2, n0, nx, Float64(t)),
                    Float64(p_ref); atol = 1.0e-12
                )
            end
            @test isapprox(
                quasi_extinction_prob(μ, σ2, n0, nx, Inf),
                Float64(case["ultimate_prob"]); atol = 1.0e-12
            )
        end

        # Dennis et al. (2006) REML state-space estimates
        for key in ("grizzly_complete", "grizzly_missing")
            d = f["dennis2006_reml"][key]
            years = Float64.(d["years"])
            counts = Union{Missing, Float64}[
                c === nothing ? missing : Float64(c)
                    for c in d["counts"]
            ]
            fit = fit_state_space_pva(years, counts; method = :reml)
            @test isapprox(fit.mu, d["mu"]; atol = 1.0e-9)
            @test isapprox(fit.mu_se, d["mu_se"]; atol = 1.0e-9)
            @test isapprox(fit.sigma2_proc, d["sigma2_proc"]; atol = 1.0e-8)
            @test isapprox(fit.tau2_obs, d["tau2_obs"]; atol = 1.0e-8)
            @test isapprox(fit.objective_value, d["reml_loglik"]; atol = 1.0e-9)
        end

        # Conservation genetics
        g = f["genetics"]
        for c in g["sex_ratio"]
            @test isapprox(
                effective_population_size(;
                    n_males = c["n_males"],
                    n_females = c["n_females"]
                ),
                Float64(c["ne"]); atol = 1.0e-12
            )
        end
        fl = g["fluctuating"]
        @test isapprox(
            effective_population_size(Float64.(fl["sizes"])), Float64(fl["ne"]);
            atol = 1.0e-12
        )
        for c in g["reproductive_variance"]
            @test isapprox(
                effective_population_size(;
                    n = c["n"], mean_k = c["mean_k"],
                    var_k = c["var_k"]
                ),
                Float64(c["ne"]); atol = 1.0e-12
            )
        end
        it = g["inbreeding_trajectory"]
        tr = inbreeding_trajectory(Float64.(it["ne_series"]); F0 = Float64(it["F0"]))
        @test maximum(abs.(tr.F .- Float64.(it["F"]))) < 1.0e-14
        @test maximum(
            abs.(
                tr.heterozygosity_ratio .-
                    Float64.(it["heterozygosity_ratio"])
            )
        ) < 1.0e-14
        for c in g["inbreeding_depression"]
            @test isapprox(
                inbreeding_depression_factor(c["F"], c["B"]),
                Float64(c["factor"]); atol = 1.0e-14
            )
        end
        for c in g["genetic_rescue"]
            gr = genetic_rescue_effect(
                c["F"], c["m"]; B = c["B"],
                outbreeding_penalty = c["outbreeding_penalty"]
            )
            @test isapprox(gr.F_after, Float64(c["F_after"]); atol = 1.0e-14)
            @test isapprox(gr.fitness_after, Float64(c["fitness_after"]); atol = 1.0e-14)
        end

        # Clopper-Pearson exact binomial CIs
        for c in f["clopper_pearson"]
            lo, hi = PopulationViability._clopper_pearson_ci(
                Int(c["k"]), Int(c["n"]),
                Float64(c["conf"])
            )
            @test isapprox(lo, Float64(c["lower"]); atol = 1.0e-12)
            @test isapprox(hi, Float64(c["upper"]); atol = 1.0e-12)
        end

        # IUCN Criterion E
        for c in f["iucn_criterion_e"]
            res = iucn_criterion_e(
                c["prob_cr"], c["prob_en"], c["prob_vu"];
                generation_length = c["generation_length"]
            )
            @test res.category === Symbol(c["category"])
            @test res.horizon_cr == Float64(c["horizon_cr"])
            @test res.horizon_en == Float64(c["horizon_en"])
            @test res.horizon_vu == Float64(c["horizon_vu"])
        end

        # Regan et al. (2006) optimal stopping rule
        for c in f["regan_stopping"]
            r = regan_stopping_rule(
                c["prior_extant"], c["p_detect"], c["survey_cost"],
                c["damage_cost"]; discount = c["discount"]
            )
            @test r.optimal_surveys == Int(c["optimal_surveys"])
            @test isapprox(
                r.expected_total_cost, Float64(c["expected_total_cost"]);
                rtol = 1.0e-10
            )
            @test isapprox(
                r.expected_survey_cost, Float64(c["expected_survey_cost"]);
                rtol = 1.0e-10
            )
            @test isapprox(
                r.expected_escape_cost, Float64(c["expected_escape_cost"]);
                rtol = 1.0e-10
            )
            @test isapprox(
                r.posterior_eradicated_at_stop,
                Float64(c["posterior_eradicated_at_stop"]); atol = 1.0e-12
            )
        end

        # Rout et al. (2009/2014) Bayesian HMM eradication stopping rule
        for c in f["rout_stopping"]
            r = rout_stopping_rule(
                c["prior_extant"], c["p_detect"], c["p_persist"];
                target_confidence = c["target_confidence"]
            )
            @test r.required_surveys == Int(c["required_surveys"])
            @test isapprox(
                r.posterior_eradicated_at_stop,
                Float64(c["posterior_eradicated_at_stop"]); atol = 1.0e-12
            )
            ref_curve = Float64.(c["posterior_eradicated_curve"])
            @test maximum(
                abs.(
                    r.posterior_eradicated_curve[1:length(ref_curve)] .-
                        ref_curve
                )
            ) < 1.0e-12
        end
    end
end
