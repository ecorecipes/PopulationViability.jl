# Unit tests for translocation/reintroduction modelling and invasive-species eradication
# stopping rules (Regan et al. 2006; Rout et al. 2009/2014).

@testset "Translocation, reintroduction, and eradication stopping rules" begin
    # 1. Ex-situ reintroduction with acclimation survival & head-starting boost
    rec_model = StochasticPVAModel(; survival=0.78, fecundity=0.30, env_sd_survival=0.15,
                                   density_dependence=:ricker, carrying_capacity=200.0)
    tr_base = simulate_translocation(rec_model; recipient_n0=0,
                                     release_times=[1, 2, 3], release_sizes=15,
                                     acclimation_survival=0.65,
                                     headstart_survival_boost=1.0, horizon=40, n_reps=600,
                                     rng=Xoshiro(10))
    tr_headstart = simulate_translocation(rec_model; recipient_n0=0,
                                          release_times=[1, 2, 3], release_sizes=15,
                                          acclimation_survival=0.85,
                                          headstart_survival_boost=1.20, horizon=40,
                                          n_reps=600, rng=Xoshiro(10))
    @test tr_base.source === nothing
    @test tr_base.total_harvested == 0.0
    @test tr_headstart.establishment_prob >= tr_base.establishment_prob
    @test tr_headstart.total_released > tr_base.total_released
    @test occursin("TranslocationResult", sprint(show, MIME("text/plain"), tr_base))
    @test Tables.istable(TranslocationResult)
    @test length(Tables.rows(tr_base)) == 41

    # 2. Coupled wild source-recipient translocation shows harvesting trade-off
    src_model = StochasticPVAModel(; survival=0.80, fecundity=0.26, env_sd_survival=0.15,
                                   density_dependence=:ricker, carrying_capacity=150.0)
    tr_wild = simulate_translocation(rec_model; source_model=src_model, source_n0=60,
                                     recipient_n0=0,
                                     release_schedule=[1 => 12, 2 => 12, 3 => 12],
                                     acclimation_survival=0.80, horizon=40, n_reps=600,
                                     rng=Xoshiro(21))
    @test tr_wild.source !== nothing
    @test tr_wild.total_harvested > 0.0
    # Metapopulation extinction probability is bounded above by min(src, rec) extinction prob
    @test tr_wild.metapopulation_extinction_prob[end] <=
          min(tr_wild.recipient.final_extinction_prob,
              tr_wild.source.final_extinction_prob) + 1e-12

    # 3. Regan et al. (2006) optimal stopping rule
    reg = regan_stopping_rule(0.5, 0.3, 1000.0, 100_000.0; discount=0.0)
    @test reg.optimal_surveys > 0
    # Verify exact global optimality over cost_curve
    @test reg.expected_total_cost == minimum(reg.cost_curve)
    @test reg.posterior_extant_at_stop <= reg.threshold_belief
    @test occursin("ReganStoppingResult", sprint(show, MIME("text/plain"), reg))
    @test Tables.istable(ReganStoppingResult)
    @test length(Tables.rows(reg)) == length(reg.cost_curve)

    # Higher damage cost requires >= as many surveys; higher survey cost requires <=
    reg_hi_dmg = regan_stopping_rule(0.5, 0.3, 1000.0, 500_000.0; discount=0.0)
    reg_hi_srv = regan_stopping_rule(0.5, 0.3, 10_000.0, 100_000.0; discount=0.0)
    @test reg_hi_dmg.optimal_surveys >= reg.optimal_surveys
    @test reg_hi_srv.optimal_surveys <= reg.optimal_surveys

    # Discounted Regan rule still achieves global minimum of exact discounted J(n)
    reg_disc = regan_stopping_rule(0.7, 0.25, 2500.0, 250_000.0; discount=0.05)
    @test reg_disc.expected_total_cost <= minimum(reg_disc.cost_curve) + 1e-10

    # Immediate stopping when survey cost exceeds expected marginal damage reduction
    reg_zero = regan_stopping_rule(0.1, 0.1, 5000.0, 20_000.0)
    @test reg_zero.optimal_surveys == 0

    # 4. Rout et al. (2009/2014) Bayesian eradication stopping rule
    rt_static = rout_stopping_rule(0.5, 0.3, 1.0; target_confidence=0.95)
    rt_decay = rout_stopping_rule(0.5, 0.3, 0.85; target_confidence=0.95)
    @test rt_static.posterior_eradicated_at_stop >= 0.95
    @test rt_static.posterior_eradicated_curve[rt_static.required_surveys] < 0.95
    # Natural mortality (p_persist < 1) strictly reduces or equals required surveys
    @test rt_decay.required_surveys <= rt_static.required_surveys
    @test occursin("RoutStoppingResult", sprint(show, MIME("text/plain"), rt_decay))
    @test Tables.istable(RoutStoppingResult)

    # Time-varying detection & persistence vector matches scalar recursion when constant
    vec_erad = rout_posterior_eradication(0.6, fill(0.3, 10), fill(0.9, 10))
    @test isapprox(vec_erad[end], rout_posterior_eradication(0.6, 0.3, 0.9, 10); atol=1e-12)
end
