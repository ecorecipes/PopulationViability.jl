# Unit tests for conservation genetics, inbreeding trajectories, O'Grady lethal equivalents,
# coupled EcoEvoPVAModel extinction vortex, and genetic rescue / assisted gene flow.

@testset "Conservation genetics and eco-evolutionary coupling" begin
    # 1. Effective population sizes
    @test isapprox(effective_population_size(; n_males=25, n_females=25), 50.0; atol=1e-12)
    @test isapprox(effective_population_size(; n_males=10, n_females=40), 32.0; atol=1e-12)
    @test effective_population_size(; n_males=0, n_females=40) == 0.0
    @test isapprox(effective_population_size([20.0, 20.0, 20.0]), 20.0; atol=1e-12)
    @test isapprox(effective_population_size([10.0, 100.0]), 2.0 / (0.1 + 0.01); atol=1e-12)
    # Crow-Kimura variance in reproductive success
    @test isapprox(effective_population_size(; n=50, mean_k=2.0, var_k=2.0), 49.5;
                   atol=1e-12)
    @test effective_population_size(; n=50, mean_k=2.0, var_k=8.0) <
          effective_population_size(; n=50, mean_k=2.0, var_k=2.0)
    @test isapprox(ne_nc_ratio(14.0, 100.0), 0.14; atol=1e-12)

    # 2. Inbreeding trajectory matches exact closed-form Wright-Fisher decay
    tr = inbreeding_trajectory(25.0, 20; F0=0.0)
    @test tr.generations == collect(0:20)
    @test tr.F[1] == 0.0
    @test isapprox(tr.heterozygosity_ratio[end], (1.0 - 1.0 / 50.0)^20; atol=1e-12)
    @test isapprox(tr.F[end], 1.0 - (1.0 - 1.0 / 50.0)^20; atol=1e-12)
    @test Tables.istable(InbreedingTrajectory)
    @test length(Tables.rows(tr)) == 21

    # 3. Lethal equivalents & genetic rescue
    @test LETHAL_EQUIVALENTS_JUVENILE == 6.29
    @test LETHAL_EQUIVALENTS_TOTAL == 12.3
    @test inbreeding_depression_factor(0.0, 6.29) == 1.0
    @test isapprox(inbreeding_depression_factor(0.25, 6.29), exp(-6.29 * 0.25); atol=1e-12)
    gr = genetic_rescue_effect(0.30, 0.20; B=6.29, outbreeding_penalty=0.0)
    @test isapprox(gr.F_after, 0.64 * 0.30; atol=1e-12)
    @test gr.fitness_after > gr.fitness_before
    @test gr.fitness_ratio > 1.0
    gr_out = genetic_rescue_effect(0.30, 0.20; B=6.29, outbreeding_penalty=0.20)
    @test gr_out.fitness_after < gr.fitness_after

    # 4. Coupled EcoEvoPVAModel extinction vortex vs non-inbred demographic PVA
    # Two-stage vertebrate life cycle (O'Grady et al. 2006 juvenile survival B = 6.29)
    U_vg = [0.0 0.0; 0.50 0.78]
    F_vg = [0.0 0.90; 0.0 0.0]
    demo = StochasticPVAModel(U_vg, F_vg; stage_names=[:juvenile, :adult],
                              env_sd_survival=0.14, density_dependence=:ceiling,
                              carrying_capacity=200.0)
    eco_zero = EcoEvoPVAModel(demo; lethal_equivalents_survival=0.0,
                              lethal_equivalents_fecundity=0.0, ne_nc_ratio=0.22,
                              generation_length=3.5, affected_survival_stages=[1])
    eco_vortex = EcoEvoPVAModel(demo;
                                lethal_equivalents_survival=LETHAL_EQUIVALENTS_JUVENILE,
                                lethal_equivalents_fecundity=0.0, ne_nc_ratio=0.22,
                                generation_length=3.5, affected_survival_stages=[1])
    r0 = simulate_pva(eco_zero; n0=45, horizon=60, n_reps=600, rng=Xoshiro(5))
    rv = simulate_pva(eco_vortex; n0=45, horizon=60, n_reps=600, rng=Xoshiro(5))
    @test rv.mean_inbreeding !== nothing
    @test rv.mean_inbreeding[1] == 0.0
    @test isfinite(rv.mean_inbreeding[end]) && rv.mean_inbreeding[end] > 0.1
    # Extinction vortex strictly elevates extinction risk
    @test rv.final_extinction_prob > r0.final_extinction_prob + 0.10

    # 5. Assisted gene flow reduces inbreeding and extinction risk
    agf = assisted_gene_flow(eco_vortex; n0=45, horizon=60,
                             migrant_times=[10, 20, 30, 40, 50], n_migrants=6,
                             migrant_stage=2, n_reps=600, rng=Xoshiro(11))
    @test agf.extinction_prob_reduction > 0.10
    @test agf.final_inbreeding_rescued < agf.final_inbreeding_baseline

    # 6. EcoEvoPVAModel elasticity includes lethal equivalents and ne_nc_ratio
    el_eco = pva_elasticity(eco_vortex; n0=45, horizon=50, n_reps=400, delta=0.1,
                            rng=Xoshiro(12))
    @test :lethal_equivalents_survival in el_eco.parameters
    @test :ne_nc_ratio in el_eco.parameters
    idx_b = findfirst(==(:lethal_equivalents_survival), el_eco.parameters)
    @test el_eco.extinction_sensitivity[idx_b] >= 0.0
end
