# Unit tests for conservation genetics, inbreeding trajectories, O'Grady lethal equivalents,
# coupled EcoEvoPVAModel extinction vortex, and genetic rescue / assisted gene flow.

struct _ToyGeneticCoupling <: AbstractGeneticCoupling
    decay::Float64
end

mutable struct _ToyGeneticState <: AbstractGeneticState
    F::Float64
    Ne::Float64
    decay::Float64
end

function PopulationViability.init_genetic_state(c::_ToyGeneticCoupling, n0::Real,
                                                ::AbstractRNG)
    return _ToyGeneticState(0.0, Float64(n0), c.decay)
end

function PopulationViability.step_genetics!(s::_ToyGeneticState, n::Real, ::AbstractRNG)
    s.Ne = max(1.0, 0.5 * Float64(n))
    s.F = min(0.99, s.F + s.decay * (1.0 - s.F))
    return s
end

PopulationViability.genetic_fitness_factor(s::_ToyGeneticState) = exp(-5.0 * s.F)

function PopulationViability.apply_gene_flow!(s::_ToyGeneticState, m::Real, n::Real,
                                              ::AbstractRNG; outbreeding_penalty::Real=0.0)
    frac = Float64(m) / (Float64(n) + Float64(m))
    s.F *= (1.0 - frac)^2
    return 1.0 - 2.0 * frac * (1.0 - frac) * Float64(outbreeding_penalty)
end

function PopulationViability.genetic_summary(s::_ToyGeneticState)
    return (; F=s.F, Ne=s.Ne, fitness_factor=exp(-5.0 * s.F))
end

struct _CustomFixedNeDef <: AbstractEffectiveSizeDefinition
    ne_val::Float64
end

function EcologicalInterfaces.effective_size(def::_CustomFixedNeDef, ::Real)
    return EffectiveSizeEstimate(def.ne_val, 1.0 - 1.0 / (2.0 * def.ne_val), def;
                                 source=:imposed)
end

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

    # 7. ParametricInbreedingCoupling hook protocol & exact recurrence
    coup = ParametricInbreedingCoupling(;
                                        lethal_equivalents_survival=LETHAL_EQUIVALENTS_JUVENILE,
                                        lethal_equivalents_fecundity=1.0,
                                        ne_nc_ratio=0.25, generation_length=1.0,
                                        initial_inbreeding=0.05, purging_rate=0.5)
    @test coup isa AbstractGeneticCoupling
    @test isapprox(genetic_fitness_factor(coup, 0.2), exp(-6.29 * 0.2); atol=1e-12)
    st = init_genetic_state(coup, 80, Xoshiro(1))
    @test st isa AbstractGeneticState
    @test st.F == 0.05
    @test isapprox(st.Ne, 20.0; atol=1e-12)
    @test isapprox(genetic_fitness_factor(st), exp(-6.29 * 0.05); atol=1e-12)
    @test isapprox(genetic_fecundity_factor(st), exp(-1.0 * 0.05); atol=1e-12)
    step_genetics!(st, 80, Xoshiro(2))
    expected_F1 = 0.05 + (1.0 - 0.05) / (2.0 * 20.0)
    @test isapprox(st.F, expected_F1; atol=1e-12)
    # Purging decreases lethal equivalents monotonically with dF > 0
    @test st.Bs < LETHAL_EQUIVALENTS_JUVENILE
    @test st.Bf < 1.0
    gs = genetic_summary(st)
    @test isapprox(gs.F, expected_F1; atol=1e-12)
    @test isapprox(gs.Ne, 20.0; atol=1e-12)
    @test isapprox(gs.fitness_factor, genetic_fitness_factor(st); atol=1e-12)
    # Gene flow reduces F via (1 - m)^2 F and applies outbreeding penalty
    F_pre = st.F
    out_m = apply_gene_flow!(st, 20, 80, Xoshiro(3); outbreeding_penalty=0.10)
    @test isapprox(st.F, (1.0 - 0.2)^2 * F_pre; atol=1e-12)
    @test isapprox(out_m, 1.0 - 2.0 * 0.2 * 0.8 * 0.10; atol=1e-12)

    # Baseline coupling disables inbreeding depression cleanly
    bc = baseline_coupling(coup)
    bst = init_genetic_state(bc, 80, Xoshiro(1))
    @test genetic_fitness_factor(bst) == 1.0
    @test genetic_fecundity_factor(bst) == 1.0

    # 8. ExtinctionVortexSpec & simulate_extinction_vortex / extinction_vortex_pva
    # Joint demographic + environmental + catastrophe + Allee + inbreeding vortex
    vortex_demo = StochasticPVAModel(U_vg, F_vg; stage_names=[:juvenile, :adult],
                                     env_sd_survival=0.12, catastrophe_prob=0.02,
                                     catastrophe_survival_mult=0.70,
                                     density_dependence=:ceiling, carrying_capacity=200.0,
                                     allee_threshold=5.0, allee_type=:weak)
    vortex_gen = ParametricInbreedingCoupling(;
                                              lethal_equivalents_survival=LETHAL_EQUIVALENTS_JUVENILE,
                                              ne_nc_ratio=0.22, generation_length=3.5,
                                              affected_survival_stages=[1])
    vspec = ExtinctionVortexSpec(vortex_demo; genetics=vortex_gen, n0=45, horizon=60,
                                 n_reps=400, quasi_extinction_threshold=2)
    vres = simulate_extinction_vortex(vspec; rng=Xoshiro(21))
    @test vres isa ExtinctionVortexResult
    @test length(vres.times) == 61
    @test length(vres.mean_abundance) == 61
    @test length(vres.mean_inbreeding) == 61
    @test length(vres.mean_ne) == 61
    @test length(vres.mean_fitness_factor) == 61
    @test vres.final_extinction_prob > vres.baseline_extinction_prob + 0.08
    @test vres.vortex_acceleration_ratio > 1.2
    @test !isempty(vres.time_to_extinction)
    @test isapprox(mean(vres.time_to_extinction), vres.mean_time_to_extinction; atol=1e-12)
    @test Tables.istable(ExtinctionVortexResult)
    @test length(Tables.rows(vres)) == 61
    @test occursin("ExtinctionVortexResult", sprint(show, MIME"text/plain"(), vres))

    # Convenience wrapper extinction_vortex_pva reproduces simulate_extinction_vortex
    vres2 = extinction_vortex_pva(vortex_demo; genetics=vortex_gen, n0=45, horizon=60,
                                  n_reps=400, quasi_extinction_threshold=2,
                                  rng=Xoshiro(21))
    @test vres2.final_extinction_prob == vres.final_extinction_prob
    @test vres2.vortex_acceleration_ratio == vres.vortex_acceleration_ratio

    # Purging reduces vortex severity relative to zero purging under CRN
    vgen_purge = ParametricInbreedingCoupling(;
                                              lethal_equivalents_survival=LETHAL_EQUIVALENTS_JUVENILE,
                                              ne_nc_ratio=0.22, generation_length=3.5,
                                              purging_rate=2.0,
                                              affected_survival_stages=[1])
    vres_purge = extinction_vortex_pva(vortex_demo; genetics=vgen_purge, n0=45, horizon=60,
                                       n_reps=400, quasi_extinction_threshold=2,
                                       rng=Xoshiro(21))
    @test vres_purge.final_extinction_prob <= vres.final_extinction_prob + 0.02

    # 9. GeneticRescueSpec & simulate_genetic_rescue / genetic_rescue_pva
    # (a) Periodic policy
    rspec_per = GeneticRescueSpec(vortex_demo; genetics=vortex_gen, n0=45, horizon=60,
                                  n_reps=400, quasi_extinction_threshold=2,
                                  recovery_threshold=80.0, pulse_size=6, frequency=10,
                                  start_time=10, migrant_stage=2)
    rres_per = simulate_genetic_rescue(rspec_per; rng=Xoshiro(31))
    @test rres_per isa GeneticRescuePolicyResult
    @test rres_per.extinction_prob_reduction > 0.10
    @test rres_per.inbreeding_reduction > 0.05
    @test rres_per.rescued_recovery_prob >= rres_per.baseline_recovery_prob
    @test rres_per.mean_rescue_events > 0.0
    @test rres_per.mean_total_migrants > 0.0
    @test Tables.istable(GeneticRescuePolicyResult)
    @test length(Tables.rows(rres_per)) == 61
    @test occursin("GeneticRescuePolicyResult", sprint(show, MIME"text/plain"(), rres_per))

    # (b) Threshold-triggered rescue (triggered by low N or high F)
    rres_trig = genetic_rescue_pva(vortex_demo; genetics=vortex_gen, n0=45, horizon=60,
                                   n_reps=400, quasi_extinction_threshold=2,
                                   recovery_threshold=80.0, pulse_size=6, trigger_n=30.0,
                                   trigger_f=0.10, cooldown=8, max_events=6,
                                   migrant_stage=2, rng=Xoshiro(32))
    @test rres_trig.extinction_prob_reduction > 0.10
    @test rres_trig.inbreeding_reduction > 0.03
    @test 0.0 < rres_trig.mean_rescue_events <= 6.0

    # 10. Custom third-party AbstractGeneticCoupling implementation (hook protocol check)
    toy_vortex = extinction_vortex_pva(demo; genetics=_ToyGeneticCoupling(0.02), n0=35,
                                       horizon=45, n_reps=200, affected_survival_stages=[1],
                                       rng=Xoshiro(41))
    @test toy_vortex.final_extinction_prob > toy_vortex.baseline_extinction_prob
    @test isfinite(toy_vortex.mean_inbreeding[end]) && toy_vortex.mean_inbreeding[end] > 0.2
    toy_rescue = genetic_rescue_pva(demo; genetics=_ToyGeneticCoupling(0.02), n0=35,
                                    horizon=45, n_reps=200, pulse_size=8,
                                    migrant_times=[8, 16, 24, 32], migrant_stage=2,
                                    affected_survival_stages=[1], rng=Xoshiro(41))
    @test toy_rescue.extinction_prob_reduction > 0.05
    @test isfinite(toy_rescue.inbreeding_reduction) &&
          toy_rescue.inbreeding_reduction > 0.05

    # 11. Pluggable EcologicalInterfaces AbstractEffectiveSizeDefinition across workflows
    for nedef in (ProportionalEffectiveSize(0.22), InbreedingEffectiveSize(),
                  TemporalHarmonicEffectiveSize(ProportionalEffectiveSize(0.22);
                                                exact=true),
                  TemporalHarmonicEffectiveSize(ProportionalEffectiveSize(0.22);
                                                exact=false), _CustomFixedNeDef(12.0))
        cg = ParametricInbreedingCoupling(;
                                          lethal_equivalents_survival=LETHAL_EQUIVALENTS_JUVENILE,
                                          ne_nc_ratio=0.22, ne_definition=nedef,
                                          generation_length=3.5,
                                          affected_survival_stages=[1])
        vr = extinction_vortex_pva(vortex_demo; genetics=cg, n0=45, horizon=30, n_reps=100,
                                   rng=Xoshiro(51))
        @test isfinite(vr.final_extinction_prob)
        @test isfinite(vr.mean_ne[1]) && vr.mean_ne[1] > 0.0
    end

    # effective_size verbs on PopulationViability types
    est_tr_i = effective_size(InbreedingEffectiveSize(), tr)
    @test est_tr_i isa EffectiveSizeEstimate
    @test isapprox(est_tr_i.value, 25.0; rtol=1e-10)
    est_tr_th = effective_size(TemporalHarmonicEffectiveSize(; exact=true), tr)
    @test isapprox(est_tr_th.value, 25.0; rtol=1e-10)
    est_vr_i = effective_size(InbreedingEffectiveSize(), vres)
    @test est_vr_i isa EffectiveSizeEstimate && est_vr_i.value > 0.0
    est_vr_th = effective_size(TemporalHarmonicEffectiveSize(; exact=true), vres)
    @test est_vr_th isa EffectiveSizeEstimate && est_vr_th.value > 0.0
    est_pva_prop = effective_size(ProportionalEffectiveSize(0.15), r0)
    @test est_pva_prop.source === :imposed && est_pva_prop.value > 0.0

    # 12. MovingOptimumPVAModel & EcologicalInterfaces.evaluate_resilience
    mo = MovingOptimumPVAModel(; r_max=0.40, carrying_capacity=200.0, omega2=4.0, V_E=0.4,
                               V_A0=0.6, V_M=0.01, optimum_speed=0.12, env_sd=0.05,
                               ne_definition=ProportionalEffectiveSize(0.3))
    c_crit = moving_optimum_critical_speed(mo)
    expected_ccrit = (0.6 / 4.0) * sqrt(2.0 * 0.40 * 4.0 - 1.0)
    @test isapprox(c_crit, expected_ccrit; atol=1e-12)
    @test mo.optimum_speed < c_crit

    # CriticalSpeedResilience
    cs_est = evaluate_resilience(CriticalSpeedResilience(), mo)
    @test cs_est isa ResilienceEstimate
    @test cs_est.endpoint === :critical_speed
    @test isapprox(cs_est.value, expected_ccrit; atol=1e-12)
    @test cs_est.metadata.sustainable == true

    # EvolutionaryRescueResilience: evolving population rescues viability vs non-evolving counterfactual!
    er_est = evaluate_resilience(EvolutionaryRescueResilience(; horizon=60, threshold=2),
                                 mo; n0=80, n_reps=250, rng=Xoshiro(61))
    @test er_est isa ResilienceEstimate
    @test er_est.endpoint === :evolutionary_rescue_probability
    @test er_est.counterfactual !== nothing
    @test er_est.value > er_est.counterfactual + 0.30
    @test er_est.metadata.rescue_benefit > 0.30

    # MovingOptimumPVAResult effective_size & Tables / show
    mo_res = simulate_moving_optimum(mo; n0=80, horizon=40, n_reps=150, rng=Xoshiro(62))
    @test Tables.istable(typeof(mo_res))
    @test length(Tables.rows(mo_res)) == 41
    @test occursin("MovingOptimumPVAResult", sprint(show, MIME"text/plain"(), mo_res))
    est_mo_th = effective_size(TemporalHarmonicEffectiveSize(), mo_res)
    @test est_mo_th isa EffectiveSizeEstimate && est_mo_th.value > 0.0
    # Neutral V_A drift (V_M = 0) yields positive AdditiveVarianceEffectiveSize
    mo_drift = MovingOptimumPVAModel(; r_max=0.40, carrying_capacity=120.0, omega2=10.0,
                                     V_E=0.4, V_A0=0.6, V_M=0.0, optimum_speed=0.0,
                                     ne_definition=ProportionalEffectiveSize(0.25))
    mo_drift_res = simulate_moving_optimum(mo_drift; n0=80, horizon=25, n_reps=100,
                                           include_counterfactual=false, rng=Xoshiro(63))
    est_mo_av = effective_size(AdditiveVarianceEffectiveSize(), mo_drift_res)
    @test est_mo_av isa EffectiveSizeEstimate && isfinite(est_mo_av.value) &&
          est_mo_av.value > 0.0

    # PersistenceResilience across models & fits
    pr_demo = evaluate_resilience(PersistenceResilience(; horizon=40, threshold=2), demo;
                                  n0=45, n_reps=200, rng=Xoshiro(71))
    @test pr_demo.endpoint === :persistence_probability && 0.0 <= pr_demo.value <= 1.0
    pr_vspec = evaluate_resilience(PersistenceResilience(; horizon=40, threshold=2), vspec;
                                   rng=Xoshiro(72))
    @test pr_vspec.counterfactual !== nothing &&
          pr_vspec.value <= pr_vspec.counterfactual + 0.05
    pr_pva = evaluate_resilience(PersistenceResilience(; horizon=30, threshold=1), r0)
    @test isapprox(pr_pva.value, 1.0 - r0.extinction_prob[31]; atol=1e-12)
    dfit = fit_dennis_pva(collect(1:10),
                          [40.0, 42.0, 39.0, 44.0, 46.0, 43.0, 48.0, 50.0, 49.0, 52.0])
    pr_den = evaluate_resilience(PersistenceResilience(; horizon=20, threshold=5), dfit;
                                 n0=50)
    @test isapprox(pr_den.value,
                   1.0 - quasi_extinction_prob(dfit.mu, dfit.sigma2, 50, 5, 20);
                   atol=1e-12)

    # EvolutionaryRescueResilience on GeneticRescueSpec
    er_gr = evaluate_resilience(EvolutionaryRescueResilience(; horizon=60, threshold=2),
                                rspec_per; rng=Xoshiro(73))
    @test er_gr.counterfactual !== nothing && er_gr.value > er_gr.counterfactual + 0.10

    # RecoveryDebtResilience on PVAResult, ExtinctionVortexResult, GeneticRescuePolicyResult, MovingOptimumPVAResult
    rd_v = evaluate_resilience(RecoveryDebtResilience(; normalized=true), vres)
    @test rd_v.endpoint === :recovery_debt && rd_v.value >= 0.0
    @test rd_v.counterfactual !== nothing && rd_v.value >= rd_v.counterfactual
    rd_r = evaluate_resilience(RecoveryDebtResilience(; normalized=false), rres_per)
    @test rd_r.counterfactual !== nothing && rd_r.value <= rd_r.counterfactual
    rd_m = evaluate_resilience(RecoveryDebtResilience(; horizon=20, normalized=true),
                               mo_res)
    @test rd_m.value >= 0.0 && rd_m.counterfactual !== nothing

    # 13. Diploid-to-haploid lethal-equivalents helpers (backward-compatible defaults preserved)
    @test haploid_lethal_equivalents(LETHAL_EQUIVALENTS_JUVENILE) ≈ 3.145 atol = 1e-12
    @test haploid_lethal_equivalents(LETHAL_EQUIVALENTS_TOTAL) ≈ 6.15 atol = 1e-12
    @test haploid_lethal_equivalents(0.0) == 0.0
    @test_throws GeneticsDomainError haploid_lethal_equivalents(-0.5)

    c_def = ParametricInbreedingCoupling()
    @test c_def.lethal_equivalents_survival == LETHAL_EQUIVALENTS_JUVENILE
    @test c_def.affected_survival_stages === nothing

    c_hap = from_diploid_lethal_equivalents()
    @test c_hap isa ParametricInbreedingCoupling
    @test c_hap.lethal_equivalents_survival ≈ 3.145 atol = 1e-12
    @test c_hap.lethal_equivalents_fecundity == 0.0
    @test c_hap.affected_survival_stages == [1]

    c_hap_custom = from_diploid_lethal_equivalents(; diploid_survival=4.0,
                                                   diploid_fecundity=2.0,
                                                   affected_survival_stages=[1, 2],
                                                   ne_nc_ratio=0.15, generation_length=2.5,
                                                   purging_rate=0.4)
    @test c_hap_custom.lethal_equivalents_survival ≈ 2.0 atol = 1e-12
    @test c_hap_custom.lethal_equivalents_fecundity ≈ 1.0 atol = 1e-12
    @test c_hap_custom.affected_survival_stages == [1, 2]
    @test c_hap_custom.ne_nc_ratio == 0.15
    @test c_hap_custom.generation_length == 2.5
    @test_throws GeneticsDomainError from_diploid_lethal_equivalents(;
                                                                     diploid_survival=-1.0)
    @test_throws GeneticsDomainError from_diploid_lethal_equivalents(;
                                                                     diploid_fecundity=-1.0)

    # 14. 100%-extinction finite inbreeding regression tests (never silently NaN!)
    doomed = StochasticPVAModel(; survival=0.25, fecundity=0.05,
                                demographic_stochasticity=true)
    vortex_doomed = extinction_vortex_pva(doomed;
                                          genetics=ParametricInbreedingCoupling(;
                                                                                initial_inbreeding=0.05),
                                          n0=10, horizon=40, n_reps=40, rng=Xoshiro(801))
    @test vortex_doomed.final_extinction_prob == 1.0
    @test all(isfinite, vortex_doomed.mean_inbreeding)
    @test isfinite(vortex_doomed.mean_inbreeding[end])
    @test vortex_doomed.mean_inbreeding[end] >= 0.05

    rescue_doomed = genetic_rescue_pva(doomed;
                                       genetics=ParametricInbreedingCoupling(;
                                                                             initial_inbreeding=0.05),
                                       n0=10, horizon=40, n_reps=40, pulse_size=2,
                                       migrant_times=[2], rng=Xoshiro(802))
    @test rescue_doomed.baseline_extinction_prob == 1.0
    @test rescue_doomed.rescued_extinction_prob == 1.0
    @test all(isfinite, rescue_doomed.mean_inbreeding_baseline)
    @test all(isfinite, rescue_doomed.mean_inbreeding_rescued)
    @test isfinite(rescue_doomed.inbreeding_reduction)

    eco_doomed = EcoEvoPVAModel(doomed; initial_inbreeding=0.05)
    pva_doomed = simulate_pva(eco_doomed; n0=10, horizon=40, n_reps=40, rng=Xoshiro(803))
    @test pva_doomed.final_extinction_prob == 1.0
    @test all(isfinite, pva_doomed.mean_inbreeding)
    @test isfinite(pva_doomed.mean_inbreeding[end])

    agf_doomed = assisted_gene_flow(eco_doomed; n0=10, horizon=40, migrant_times=[2],
                                    n_migrants=2, n_reps=40, rng=Xoshiro(804))
    @test agf_doomed.baseline.final_extinction_prob == 1.0
    @test isfinite(agf_doomed.final_inbreeding_baseline)
    @test isfinite(agf_doomed.final_inbreeding_rescued)

    mo_doomed = MovingOptimumPVAModel(; r_max=0.05, carrying_capacity=20.0, omega2=1.0,
                                      V_E=0.5, V_A0=0.01, V_M=0.0, optimum_speed=4.0)
    mo_doomed_res = simulate_moving_optimum(mo_doomed; n0=5, horizon=30, n_reps=30,
                                            include_counterfactual=false, rng=Xoshiro(805))
    @test mo_doomed_res.persistence_prob == 0.0
    @test all(isfinite, mo_doomed_res.mean_inbreeding)
    @test isfinite(mo_doomed_res.mean_inbreeding[end])

    # Zero-initial-abundance edge case carries F0 cleanly
    vortex_n0_zero = extinction_vortex_pva(doomed;
                                           genetics=ParametricInbreedingCoupling(;
                                                                                 initial_inbreeding=0.12),
                                           n0=0, horizon=5, n_reps=10, rng=Xoshiro(806))
    @test all(x -> isapprox(x, 0.12; atol=1e-12), vortex_n0_zero.mean_inbreeding)

    # 15. CSD diploid-male genetic load & CSDDiploidMaleCoupling (Zayed & Packer 2005)
    ld10 = csd_diploid_male_load(10.0; sex_ratio_female=0.5, penalty_scale=1.0)
    @test ld10.matched_mating_prob ≈ 0.1 atol = 1e-12
    @test ld10.diploid_male_fraction ≈ 0.05 atol = 1e-12
    @test ld10.fecundity_factor ≈ 0.95 atol = 1e-12
    @test ld10.load ≈ 0.05 atol = 1e-12

    ld1 = csd_diploid_male_load(1.0; sex_ratio_female=1.0, penalty_scale=1.0)
    @test ld1.matched_mating_prob == 1.0
    @test ld1.diploid_male_fraction == 1.0
    @test ld1.fecundity_factor == 0.0
    @test ld1.load == 1.0

    ld_inf = csd_diploid_male_load(Inf)
    @test ld_inf.matched_mating_prob == 0.0
    @test ld_inf.fecundity_factor == 1.0
    @test ld_inf.load == 0.0

    @test csd_diploid_male_load(4.0).fecundity_factor <
          csd_diploid_male_load(12.0).fecundity_factor
    @test csd_diploid_male_load(5.0; sex_ratio_female=0.8).fecundity_factor <
          csd_diploid_male_load(5.0; sex_ratio_female=0.3).fecundity_factor
    @test csd_diploid_male_load(5.0; penalty_scale=2.0).fecundity_factor <
          csd_diploid_male_load(5.0; penalty_scale=1.0).fecundity_factor
    @test_throws GeneticsDomainError csd_diploid_male_load(0.5)
    @test_throws GeneticsDomainError csd_diploid_male_load(5.0; sex_ratio_female=1.2)
    @test_throws GeneticsDomainError csd_diploid_male_load(5.0; penalty_scale=-0.1)

    csd_coup = CSDDiploidMaleCoupling(; initial_alleles=6.0, sex_ratio_female=0.5,
                                      penalty_scale=2.0,
                                      ne_definition=_CustomFixedNeDef(10.0),
                                      generation_length=1.0)
    @test csd_coup isa AbstractGeneticCoupling
    csd_st = init_genetic_state(csd_coup, 50, Xoshiro(1))
    @test csd_st isa CSDDiploidMaleState
    @test csd_st isa AbstractGeneticState
    @test genetic_fitness_factor(csd_st) == 1.0
    @test genetic_fecundity_factor(csd_st) ≈ 1.0 - 1.0 / 6.0 atol = 1e-12

    step_genetics!(csd_st, 50, Xoshiro(2))
    expected_H1 = (1.0 - 1.0 / 6.0) * (1.0 - 1.0 / 20.0)
    @test csd_st.k_eff ≈ 1.0 / (1.0 - expected_H1) atol = 1e-12
    @test csd_st.k_eff < 6.0
    @test csd_st.k_eff >= 1.0
    @test genetic_fecundity_factor(csd_st) < 1.0 - 1.0 / 6.0

    gs_csd = genetic_summary(csd_st)
    @test isapprox(gs_csd.k_eff, csd_st.k_eff; atol=1e-12)
    @test isapprox(gs_csd.matched_mating_prob, 1.0 / csd_st.k_eff; atol=1e-12)
    @test isapprox(gs_csd.fecundity_factor, genetic_fecundity_factor(csd_st); atol=1e-12)

    # Gene flow increases k_eff and lowers inbreeding F
    k_pre = csd_st.k_eff
    F_pre_csd = csd_st.F
    out_csd = apply_gene_flow!(csd_st, 10, 40, Xoshiro(3); outbreeding_penalty=0.05)
    @test csd_st.k_eff > k_pre
    @test csd_st.F < F_pre_csd
    @test isapprox(out_csd, 1.0 - 2.0 * 0.2 * 0.8 * 0.05; atol=1e-12)

    # Baseline coupling disables CSD fecundity load cleanly
    csd_base = baseline_coupling(csd_coup)
    csd_bst = init_genetic_state(csd_base, 50, Xoshiro(1))
    @test genetic_fitness_factor(csd_bst) == 1.0
    @test genetic_fecundity_factor(csd_bst) == 1.0

    # Coupled CSD diploid-male vortex raises extinction risk vs demographic baseline
    bee_demo = StochasticPVAModel(; survival=0.45, fecundity=0.72, env_sd_survival=0.10,
                                  density_dependence=:ceiling, carrying_capacity=120.0)
    csd_vortex_gen = CSDDiploidMaleCoupling(; initial_alleles=8.0, sex_ratio_female=0.6,
                                            penalty_scale=1.0, ne_nc_ratio=0.35,
                                            donor_alleles=20.0)
    csd_vres = extinction_vortex_pva(bee_demo; genetics=csd_vortex_gen, n0=30, horizon=50,
                                     n_reps=250, rng=Xoshiro(901))
    @test csd_vres.final_extinction_prob > csd_vres.baseline_extinction_prob + 0.50
    @test all(isfinite, csd_vres.mean_inbreeding)

    csd_rres = genetic_rescue_pva(bee_demo; genetics=csd_vortex_gen, n0=30, horizon=50,
                                  n_reps=250, pulse_size=8, frequency=8, start_time=6,
                                  rng=Xoshiro(902))
    @test csd_rres.extinction_prob_reduction > 0.50
    @test isfinite(csd_rres.inbreeding_reduction) && csd_rres.inbreeding_reduction > 0.20
end
