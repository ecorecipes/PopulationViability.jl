# Unloaded weak-dependency extension stubs and domain exception tests.
# Must execute BEFORE weak dependencies are loaded in test_extensions.jl.

@testset "Errors and unloaded extension stubs" begin
    # Verify exception hierarchy
    @test PVADomainError <: ViabilityError
    @test GeneticsDomainError <: ViabilityError
    @test MissingViabilityExtensionError <: ViabilityError
    @test ViabilityError <: Exception

    # Verify Base.showerror formatting
    e1 = PVADomainError(:mu, NaN, "must be finite")
    @test occursin("PVADomainError", sprint(showerror, e1))
    e2 = GeneticsDomainError(:F, 1.5, "must lie in [0, 1]")
    @test occursin("GeneticsDomainError", sprint(showerror, e2))
    e3 = MissingViabilityExtensionError(:stage_pva_from_mpm, :MatrixProjectionModels)
    @test occursin("MatrixProjectionModels", sprint(showerror, e3))

    # Unloaded weak-dependency stubs must throw MissingViabilityExtensionError
    @test_throws MissingViabilityExtensionError stage_pva_from_mpm(nothing)
    @test_throws MissingViabilityExtensionError pva_utility(:persistence)
    m = StochasticPVAModel(; survival = 0.8, fecundity = 0.3)
    prob = PVAScenarioProblem(m, (;); n0 = 50, horizon = 10)
    @test_throws MissingViabilityExtensionError pva_decision_problem(prob, [:bau])
    tprob = TranslocationScenarioProblem(m, (;); recipient_n0 = 0, horizon = 10)
    @test_throws MissingViabilityExtensionError translocation_decision_problem(
        tprob,
        [:bau]
    )
    @test_throws MissingViabilityExtensionError eradication_stopping_from_occupancy(
        (;
            psi = 0.5,
            p = 0.3,
        )
    )

    # Count PVA domain checks
    @test_throws PVADomainError fit_dennis_pva([1, 2], [10, 12])
    @test_throws PVADomainError fit_dennis_pva([1, 2, 2], [10, 12, 15])
    @test_throws PVADomainError fit_dennis_pva([1, 2, 3], [10, 0, 15])
    @test_throws PVADomainError fit_dennis_pva([1, 2, 3], [10, -5, 15])
    @test_throws PVADomainError quasi_extinction_prob(NaN, 0.01, 50, 10, 20)
    @test_throws PVADomainError quasi_extinction_prob(0.0, -0.01, 50, 10, 20)
    @test_throws PVADomainError quasi_extinction_prob(0.0, 0.01, 0, 10, 20)
    @test_throws PVADomainError quasi_extinction_cdf(0.0, 0.01, 50, 10, 20; n_boot = 10)
    @test_throws PVADomainError fit_state_space_pva([1, 2, 3], [10, 12, 14])
    @test_throws PVADomainError fit_state_space_pva(
        [1, 2, 3, 4], [10, 12, 14, 16];
        method = :bad
    )

    # Mechanistic PVA domain checks
    @test_throws PVADomainError StochasticPVAModel(; survival = 1.2, fecundity = 0.3)
    @test_throws PVADomainError StochasticPVAModel(; survival = 0.8, fecundity = -0.1)
    @test_throws PVADomainError StochasticPVAModel([0.7 0.0; 0.5 0.8], zeros(2, 2))
    @test_throws PVADomainError StochasticPVAModel(;
        survival = 0.8, fecundity = 0.3,
        env_autocorr = 1.0
    )
    @test_throws PVADomainError StochasticPVAModel(;
        survival = 0.8, fecundity = 0.3,
        density_dependence = :ricker,
        carrying_capacity = Inf
    )
    @test_throws PVADomainError StochasticPVAModel(;
        survival = 0.8, fecundity = 0.3,
        density_dependence = :unknown,
        carrying_capacity = 100
    )
    @test_throws PVADomainError StochasticPVAModel(;
        survival = 0.8, fecundity = 0.3,
        allee_type = :invalid
    )
    @test_throws PVADomainError simulate_pva(m; n0 = 50, horizon = 0)
    @test_throws PVADomainError simulate_pva(m; n0 = [50, 10], horizon = 10)
    @test_throws PVADomainError estimate_extinction_risk(m; n0 = 20, horizon = 10, method = :bad)
    @test_throws PVADomainError estimate_extinction_risk(
        m; n0 = 20, horizon = 10, roulette_floor = 1.0
    )
    @test_throws PVADomainError estimate_extinction_risk(
        m; n0 = 20, horizon = 10, max_rejections = 0
    )
    @test_throws PVADomainError estimate_extinction_risk(
        m; n0 = 20, horizon = 10, quasi_extinction_threshold = 1, method = :pgf
    )
    @test_throws PVADomainError pva_elasticity(m; n0 = 20, horizon = 10, method = :bad)
    @test_throws PVADomainError PVAScenarioProblem(
        m, (;); n0 = 20, horizon = 10, risk_estimator = :bad
    )

    # Genetics domain checks
    @test_throws GeneticsDomainError effective_population_size(Float64[])
    @test_throws GeneticsDomainError effective_population_size([10.0, 0.0])
    @test_throws GeneticsDomainError effective_population_size(; n_males = -1, n_females = 10)
    @test_throws GeneticsDomainError effective_population_size(; n = 1, mean_k = 0.5, var_k = 0.0)
    @test_throws GeneticsDomainError ne_nc_ratio(10, 0)
    @test_throws GeneticsDomainError inbreeding_trajectory([0.5, 10.0])
    @test_throws GeneticsDomainError inbreeding_trajectory(10.0, 5; F0 = 1.0)
    @test_throws GeneticsDomainError inbreeding_depression_factor(1.1, 6.29)
    @test_throws GeneticsDomainError inbreeding_depression_factor(0.1, -1.0)
    @test_throws GeneticsDomainError genetic_rescue_effect(0.2, 1.2)
    @test_throws GeneticsDomainError genetic_rescue_effect(
        0.2, 0.2;
        outbreeding_penalty = 1.0
    )
    @test_throws GeneticsDomainError ParametricInbreedingCoupling(;
        lethal_equivalents_survival = -1.0
    )
    @test_throws GeneticsDomainError ParametricInbreedingCoupling(; ne_nc_ratio = 0.0)
    @test_throws GeneticsDomainError ParametricInbreedingCoupling(; purging_rate = -0.2)
    @test_throws PVADomainError ExtinctionVortexSpec(m; n0 = 20, horizon = 0)
    @test_throws PVADomainError GeneticRescueSpec(
        m; n0 = 20, horizon = 10,
        migrant_times = [15]
    )
    @test_throws PVADomainError GeneticRescueSpec(m; n0 = 20, horizon = 10, cooldown = 0)

    # Stopping rule domain checks
    @test_throws PVADomainError regan_stopping_rule(0.0, 0.3, 100.0, 10000.0)
    @test_throws PVADomainError regan_stopping_rule(0.5, 1.0, 100.0, 10000.0)
    @test_throws PVADomainError regan_stopping_rule(0.5, 0.3, -10.0, 10000.0)
    @test_throws PVADomainError rout_stopping_rule(1.0, 0.3, 1.0)
    @test_throws PVADomainError rout_stopping_rule(0.5, 0.0, 1.0)
    @test_throws PVADomainError rout_stopping_rule(0.5, 0.3, 0.0)
end
