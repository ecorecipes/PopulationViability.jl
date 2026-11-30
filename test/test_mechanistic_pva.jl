# Unit tests for mechanistic stochastic PVA (scalar and stage-structured, demographic &
# correlated/AR(1) environmental stochasticity, catastrophes, density dependence, Allee
# effects, and CRN elasticity analysis).

@testset "Mechanistic stochastic PVA" begin
    # 1. Deterministic scalar baseline reproduces exact exponential growth
    m_det = StochasticPVAModel(; survival=0.8, fecundity=0.25,
                               demographic_stochasticity=false)
    @test isapprox(deterministic_growth_rate(m_det), 1.05; atol=1e-12)
    r_det = simulate_pva(m_det; n0=100, horizon=20, n_reps=10,
                         quasi_extinction_threshold=1, store_trajectories=true,
                         rng=Xoshiro(1))
    @test isapprox(r_det.mean_abundance[end], 100.0 * 1.05^20; rtol=1e-10)
    @test r_det.final_extinction_prob == 0.0
    @test isapprox(r_det.stochastic_growth_rate, log(1.05); atol=1e-10)
    @test size(r_det.trajectories) == (10, 21)
    @test occursin("StochasticPVAModel", sprint(show, MIME("text/plain"), m_det))
    @test occursin("PVAResult", sprint(show, MIME("text/plain"), r_det))

    # 2. All four density-dependence modes equilibrate exactly at carrying capacity K
    for dd in (:ceiling, :ricker, :beverton_holt, :theta_logistic)
        m_dd = StochasticPVAModel(; survival=0.75, fecundity=0.45,
                                  demographic_stochasticity=false, density_dependence=dd,
                                  carrying_capacity=200.0, theta=1.5)
        res_dd = simulate_pva(m_dd; n0=40, horizon=120, n_reps=2, rng=Xoshiro(1))
        @test isapprox(res_dd.mean_abundance[end], 200.0; rtol=0.02)
    end

    # 3. Stage-structured model with demographic + correlated AR(1) environmental noise
    U = [0.0 0.0 0.0;
         0.55 0.25 0.0;
         0.0 0.50 0.82]
    F = [0.0 0.0 1.8;
         0.0 0.0 0.0;
         0.0 0.0 0.0]
    m_st = StochasticPVAModel(U, F; stage_names=[:juvenile, :subadult, :adult],
                              demographic_stochasticity=true, env_sd_survival=0.25,
                              env_sd_fecundity=0.20, env_corr=0.6, env_autocorr=0.4,
                              catastrophe_prob=0.04, catastrophe_survival_mult=0.5,
                              catastrophe_fecundity_mult=0.3, density_dependence=:ricker,
                              carrying_capacity=300.0)
    ssd = stable_stage_distribution(m_st)
    @test length(ssd) == 3
    @test isapprox(sum(ssd), 1.0; atol=1e-12)
    res_st = simulate_pva(m_st; n0=40, horizon=40, n_reps=600,
                          quasi_extinction_threshold=5, rng=Xoshiro(42))
    @test 0.0 <= res_st.final_extinction_prob <= 1.0
    @test res_st.final_extinction_ci[1] <= res_st.final_extinction_prob <=
          res_st.final_extinction_ci[2]
    @test Tables.istable(PVAResult)
    @test length(Tables.rows(res_st)) == 41

    # Seeded reproducibility
    res_st2 = simulate_pva(m_st; n0=40, horizon=40, n_reps=600,
                           quasi_extinction_threshold=5, rng=Xoshiro(42))
    @test res_st.extinction_prob == res_st2.extinction_prob
    @test res_st.mean_abundance == res_st2.mean_abundance

    # 4. Strong Allee effect drives low initial density extinct while high density persists
    m_allee = StochasticPVAModel(; survival=0.75, fecundity=0.50,
                                 demographic_stochasticity=false,
                                 density_dependence=:beverton_holt,
                                 carrying_capacity=500.0, allee_threshold=50.0,
                                 allee_type=:strong)
    # Critical Allee threshold: 0.75 + 0.50 * N / (N + 50) = 1 => N = 50 (approx, with DD)
    r_low = simulate_pva(m_allee; n0=15, horizon=60, n_reps=2,
                         quasi_extinction_threshold=1, rng=Xoshiro(1))
    r_high = simulate_pva(m_allee; n0=200, horizon=60, n_reps=2,
                          quasi_extinction_threshold=1, rng=Xoshiro(1))
    @test r_low.mean_abundance[end] < 5.0
    @test r_high.mean_abundance[end] > 200.0

    # Weak Allee effect still grows from low density when baseline fecundity is high
    m_weak = StochasticPVAModel(; survival=0.80, fecundity=0.60,
                                demographic_stochasticity=false, allee_threshold=50.0,
                                allee_type=:weak, allee_min_factor=0.5)
    # At N -> 0, lambda -> 0.80 + 0.5 * 0.60 = 1.10 > 1
    r_weak = simulate_pva(m_weak; n0=5, horizon=20, n_reps=2, rng=Xoshiro(1))
    @test r_weak.mean_abundance[end] > 20.0

    # 5. Catastrophes strictly increase extinction risk
    m_nocat = StochasticPVAModel(; survival=0.78, fecundity=0.25,
                                 env_sd_survival=0.15, catastrophe_prob=0.0)
    m_cat = StochasticPVAModel(; survival=0.78, fecundity=0.25,
                               env_sd_survival=0.15, catastrophe_prob=0.12,
                               catastrophe_survival_mult=0.4,
                               catastrophe_fecundity_mult=0.3)
    p_nocat = simulate_pva(m_nocat; n0=30, horizon=40, n_reps=800, rng=Xoshiro(10)).final_extinction_prob
    p_cat = simulate_pva(m_cat; n0=30, horizon=40, n_reps=800, rng=Xoshiro(10)).final_extinction_prob
    @test p_cat > p_nocat + 0.15

    # 6. CRN vital-rate elasticity signs are ecologically coherent
    m_el = StochasticPVAModel(; survival=0.76, fecundity=0.26, env_sd_survival=0.2,
                              env_sd_fecundity=0.2, catastrophe_prob=0.05,
                              density_dependence=:ricker, carrying_capacity=150.0,
                              allee_threshold=10.0, allee_type=:strong)
    el = pva_elasticity(m_el; n0=35, horizon=40, n_reps=800, delta=0.08, rng=Xoshiro(99))
    @test Tables.istable(PVAElasticityResult)
    @test length(Tables.rows(el)) == length(el.parameters)
    idx_s = findfirst(==(:survival), el.parameters)
    idx_f = findfirst(==(:fecundity), el.parameters)
    idx_cat = findfirst(==(:catastrophe_prob), el.parameters)
    @test el.extinction_sensitivity[idx_s] < 0.0
    @test el.extinction_sensitivity[idx_f] < 0.0
    @test el.growth_sensitivity[idx_s] > 0.0
    @test el.extinction_sensitivity[idx_cat] >= 0.0
end
