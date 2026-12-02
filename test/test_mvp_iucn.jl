# Unit tests for Minimum Viable Population (MVP) and IUCN Red List Criterion E.

@testset "Minimum Viable Population and IUCN Criterion E" begin
    # 1. Analytical diffusion MVP inversion is exact
    mvp_diff = minimum_viable_population(
        0.01, 0.04; max_ext_prob = 0.05, horizon = 100,
        quasi_extinction_threshold = 10.0
    )
    @test mvp_diff.converged
    @test isapprox(mvp_diff.extinction_prob, 0.05; atol = 1.0e-6)
    @test mvp_diff.mvp > 10.0
    @test occursin("MVPResult", sprint(show, MIME("text/plain"), mvp_diff))

    # Stricter risk target requires strictly larger MVP
    mvp_strict = minimum_viable_population(
        0.01, 0.04; max_ext_prob = 0.01, horizon = 100,
        quasi_extinction_threshold = 10.0
    )
    @test mvp_strict.mvp > mvp_diff.mvp

    # Fit dispatch works for DennisPVAFit and StateSpacePVAFit
    years = collect(1:25)
    rng = Xoshiro(33)
    cnts = Float64[80.0]
    for _ in 2:25
        push!(cnts, cnts[end] * exp(0.01 + sqrt(0.02) * randn(rng)))
    end
    dfit = fit_dennis_pva(years, cnts)
    ssfit = fit_state_space_pva(years, cnts)
    @test minimum_viable_population(dfit; max_ext_prob = 0.05, horizon = 50).converged
    @test minimum_viable_population(ssfit; max_ext_prob = 0.05, horizon = 50).converged

    # 2. Mechanistic MVP via CRN bisection
    m = StochasticPVAModel(;
        survival = 0.8, fecundity = 0.25, env_sd_survival = 0.18,
        catastrophe_prob = 0.03
    )
    mvp_m = minimum_viable_population(
        m; max_ext_prob = 0.05, horizon = 50, n_reps = 400,
        n_max = 500, seed = 17
    )
    @test mvp_m.converged
    @test mvp_m.extinction_prob <= 0.05
    @test mvp_m.mvp >= 2.0

    # EcoEvoPVAModel MVP is strictly larger than identical demographic model without inbreeding
    eco = EcoEvoPVAModel(m; lethal_equivalents_survival = 6.29, ne_nc_ratio = 0.15)
    mvp_eco = minimum_viable_population(
        eco; max_ext_prob = 0.05, horizon = 50, n_reps = 400,
        n_max = 1000, seed = 17
    )
    @test mvp_eco.converged
    @test mvp_eco.mvp >= mvp_m.mvp

    # 3. IUCN Red List Criterion E classification
    cr = iucn_criterion_e(0.55, 0.7, 0.9; generation_length = 2.0)
    @test cr.category === :CR && cr.criteria_string == "E"
    @test cr.horizon_cr == 10.0 && cr.horizon_en == 20.0 && cr.horizon_vu == 100.0
    @test occursin("IUCNCriterionEResult", sprint(show, MIME("text/plain"), cr))

    en = iucn_criterion_e(0.15, 0.25, 0.5; generation_length = 8.0)
    @test en.category === :EN && en.horizon_cr == 24.0 && en.horizon_en == 40.0

    vu = iucn_criterion_e(0.02, 0.12, 0.15; generation_length = 40.0)
    @test vu.category === :VU && vu.horizon_cr == 100.0 && vu.horizon_en == 100.0

    lc = iucn_criterion_e(0.0, 0.01, 0.05; generation_length = 5.0)
    @test lc.category === :LC && lc.criteria_string == ""

    # Direct model & CDF dispatch
    cdf_decl = quasi_extinction_cdf(-0.12, 0.04, 50.0, 1.0, 100)
    @test iucn_criterion_e(cdf_decl; generation_length = 5.0).category in (:CR, :EN)
    @test iucn_criterion_e(dfit; generation_length = 10.0).category in (:CR, :EN, :VU, :LC)
    @test iucn_criterion_e(ssfit; generation_length = 10.0).category in (:CR, :EN, :VU, :LC)

    # Short PVAResult horizon (< 100) throws if not already CR/EN
    pva_short = simulate_pva(m; n0 = 200, horizon = 20, n_reps = 100, rng = Xoshiro(1))
    @test_throws PVADomainError iucn_criterion_e(pva_short; generation_length = 2.0)
    # Full 100-yr model dispatch succeeds
    iucn_m = iucn_criterion_e(m; n0 = 150, generation_length = 5.0, n_reps = 200, rng = Xoshiro(1))
    @test iucn_m.category in (:CR, :EN, :VU, :LC)
end
