# Integration tests for all four weak-dependency extensions:
#   1. PopulationViabilityMPMExt (MatrixProjectionModels)
#   2. PopulationViabilityDecisionAnalysisExt (DecisionAnalysis)
#   3. PopulationViabilityResilienceCoreExt (ResilienceCore)
#   4. PopulationViabilityMonitoringExt (EcologicalMonitoring)

using MatrixProjectionModels: MatrixProjectionModel, gen_time, lambda
using DecisionAnalysis: DecisionProblem, MaxExpectedUtility, MinimaxRegret, SampleBelief,
    decide, evpi, first_choice
using ResilienceCore: CoarseningBound, DerivationEvent, ModelLedger, coarsening_bound,
    compose_bounds, derivation_events, derivation_ledger,
    total_error_bound
using EcologicalMonitoring: DynamicOccupancyData, OccupancyData, fit_dynamic_occupancy,
    fit_occupancy, simulate_dynamic_occupancy, simulate_occupancy

@testset "Weak-dependency extensions" begin
    # --------------------------------------------------------------------------
    # 1. MatrixProjectionModels extension
    # --------------------------------------------------------------------------
    @testset "PopulationViabilityMPMExt" begin
        U = [
            0.0 0.0 0.0;
            0.55 0.3 0.0;
            0.0 0.48 0.85
        ]
        F = [
            0.0 0.0 1.6;
            0.0 0.0 0.0;
            0.0 0.0 0.0
        ]
        mpm = MatrixProjectionModel(U, F; stage_names = [:juvenile, :subadult, :adult])
        pva_m = stage_pva_from_mpm(
            mpm; env_sd_survival = 0.18, env_sd_fecundity = 0.15,
            catastrophe_prob = 0.04, density_dependence = :ricker,
            carrying_capacity = 250.0, allee_threshold = 8.0
        )
        @test pva_m isa StochasticPVAModel
        @test pva_m.stage_names == [:juvenile, :subadult, :adult]
        @test isapprox(deterministic_growth_rate(pva_m), lambda(mpm); atol = 1.0e-10)
        res = simulate_pva(pva_m; n0 = 50, horizon = 40, n_reps = 300, rng = Xoshiro(1))
        @test 0.0 <= res.final_extinction_prob <= 1.0

        # Eco-evolutionary lifting uses MPM generation time automatically
        eco_m = stage_pva_from_mpm(
            mpm; eco_evo = true, lethal_equivalents_survival = 6.29,
            ne_nc_ratio = 0.15, env_sd_survival = 0.15
        )
        @test eco_m isa EcoEvoPVAModel
        @test isapprox(eco_m.generation_length, gen_time(U, F; method = :cohort); atol = 1.0e-10)
        res_eco = simulate_pva(eco_m; n0 = 35, horizon = 40, n_reps = 200, rng = Xoshiro(2))
        @test res_eco.mean_inbreeding !== nothing

        # Explicit lethal_equivalents_survival = 0.0 with eco_evo = true is respected!
        eco_zero_m = stage_pva_from_mpm(
            mpm; eco_evo = true,
            lethal_equivalents_survival = 0.0, ne_nc_ratio = 0.15
        )
        @test eco_zero_m isa EcoEvoPVAModel
        @test eco_zero_m.lethal_equivalents_survival == 0.0

        # Direct zero-piracy StochasticPVAModel(mpm; kwargs...) constructor
        pva_direct = StochasticPVAModel(
            mpm; env_sd_survival = 0.18, env_sd_fecundity = 0.15,
            catastrophe_prob = 0.04, density_dependence = :ricker,
            carrying_capacity = 250.0, allee_threshold = 8.0
        )
        @test pva_direct isa StochasticPVAModel
        @test pva_direct.U == pva_m.U
        @test pva_direct.F == pva_m.F
        @test pva_direct.stage_names == [:juvenile, :subadult, :adult]
        @test isapprox(deterministic_growth_rate(pva_direct), lambda(mpm); atol = 1.0e-10)
        pva_renamed = StochasticPVAModel(mpm; stage_names = [:j, :s, :a])
        @test pva_renamed.stage_names == [:j, :s, :a]

        # Undecomposed A-only MPM with column sum > 1 throws clear PVADomainError
        bad_mpm = MatrixProjectionModel(U .+ F)
        @test_throws PVADomainError stage_pva_from_mpm(bad_mpm)
        @test_throws PVADomainError StochasticPVAModel(bad_mpm)
    end

    # --------------------------------------------------------------------------
    # 2. DecisionAnalysis extension
    # --------------------------------------------------------------------------
    @testset "PopulationViabilityDecisionAnalysisExt" begin
        base_m = StochasticPVAModel(;
            survival = 0.76, fecundity = 0.26, env_sd_survival = 0.15,
            catastrophe_prob = 0.04, density_dependence = :ricker,
            carrying_capacity = 150.0
        )

        function pva_action_fn(m, θ, action)
            s_base = θ.survival
            p_cat = θ.catastrophe_prob
            if action === :habitat_restore
                m_new = StochasticPVAModel(;
                    survival = min(0.95, s_base + 0.06),
                    fecundity = 0.3, env_sd_survival = 0.12,
                    catastrophe_prob = p_cat * 0.5,
                    density_dependence = :ricker,
                    carrying_capacity = 220.0
                )
                return (; model = m_new, cost = 0.15)
            elseif action === :predator_control
                m_new = StochasticPVAModel(;
                    survival = min(0.95, s_base + 0.04),
                    fecundity = 0.28, env_sd_survival = 0.14,
                    catastrophe_prob = p_cat,
                    density_dependence = :ricker,
                    carrying_capacity = 150.0
                )
                return (; model = m_new, cost = 0.06)
            else
                m_new = StochasticPVAModel(;
                    survival = s_base, fecundity = 0.26,
                    env_sd_survival = 0.15, catastrophe_prob = p_cat,
                    density_dependence = :ricker,
                    carrying_capacity = 150.0
                )
                return (; model = m_new, cost = 0.0)
            end
        end

        prob = PVAScenarioProblem(
            base_m, (; survival = 0.76, catastrophe_prob = 0.04); n0 = 30,
            horizon = 30, n_reps = 40, action_effect = pva_action_fn
        )
        draws = (;
            survival = [0.72, 0.76, 0.8, 0.74, 0.78],
            catastrophe_prob = [0.06, 0.04, 0.02, 0.05, 0.03],
        )
        u_net = pva_utility(
            :net_benefit; benefit_key = :persistence, benefit_weight = 1.0,
            cost_weight = 1.0
        )
        @test u_net isa AbstractUtility
        @test occursin("PVAUtil", sprint(show, u_net))

        dp = pva_decision_problem(
            prob,
            [
                :bau => no_intervention,
                :predator_control => :predator_control,
                :habitat_restore => :habitat_restore,
            ];
            draws, utility = u_net, replicates = 1, seed = 7,
            baseline = :bau
        )
        @test dp isa DecisionProblem
        sol_eu = decide(dp, MaxExpectedUtility())
        sol_mr = decide(dp, MinimaxRegret())
        @test first_choice(sol_eu) in (:bau, :predator_control, :habitat_restore)
        @test first_choice(sol_mr) in (:bau, :predator_control, :habitat_restore)
        @test evpi(dp) >= -1.0e-12

        # Other utility modes
        u_w = pva_utility(:weighted; weights = (; persistence = 1.0, log_abundance = 0.1))
        @test u_w((; persistence = 0.8, log_abundance = 4.0)) ≈ 1.2
        u_c = pva_utility(:custom; fn = o -> o.persistence - 0.5 * o.cost)
        @test u_c((; persistence = 0.9, cost = 0.2)) ≈ 0.8
        u_ext = pva_utility(:extinction_risk)
        @test u_ext((; extinction_risk = 0.25)) ≈ -0.25
        u_ext_cond = pva_utility(:extinction_risk_conditional)
        @test u_ext_cond((; extinction_risk_conditional = 0.25)) ≈ -0.25

        # Opt-in risk_estimator on PVAScenarioProblem adds conditional risk columns alongside unchanged extinction_risk
        sol_ind = simulate(prob; rng = Xoshiro(19))
        out_ind = outcome(prob, sol_ind)
        @test !haskey(out_ind, :extinction_risk_conditional)

        prob_rb = PVAScenarioProblem(
            base_m, (; survival = 0.76, catastrophe_prob = 0.04); n0 = 30,
            horizon = 30, n_reps = 40, risk_estimator = :forced_survival,
            action_effect = pva_action_fn
        )
        sol_rb = simulate(prob_rb; rng = Xoshiro(19))
        out_rb = outcome(prob_rb, sol_rb)
        @test haskey(out_rb, :extinction_risk)
        @test haskey(out_rb, :extinction_risk_conditional)
        @test haskey(out_rb, :persistence_conditional)
        @test 0.0 <= out_rb.extinction_risk_conditional <= 1.0
        @test isapprox(
            out_rb.persistence_conditional, 1.0 - out_rb.extinction_risk_conditional;
            atol = 1.0e-14
        )
        dp_rb = pva_decision_problem(
            prob_rb,
            [
                :bau => no_intervention,
                :predator_control => :predator_control,
                :habitat_restore => :habitat_restore,
            ];
            draws, replicates = 1, seed = 7, baseline = :bau
        )
        @test dp_rb isa DecisionProblem
        @test first_choice(decide(dp_rb, MaxExpectedUtility())) in
            (:bau, :predator_control, :habitat_restore)
        @test evpi(dp_rb) >= -1.0e-12

        # Translocation decision problem
        rec_m = StochasticPVAModel(;
            survival = 0.79, fecundity = 0.28, env_sd_survival = 0.14,
            density_dependence = :ricker, carrying_capacity = 180.0
        )
        src_m = StochasticPVAModel(;
            survival = 0.8, fecundity = 0.26, env_sd_survival = 0.14,
            density_dependence = :ricker, carrying_capacity = 140.0
        )

        function trans_strategy(src, rec, θ, action)
            if action === :headstart_release
                return (;
                    release_times = [1, 2, 3], release_sizes = 10,
                    acclimation_survival = θ.p_acc, headstart_survival_boost = 1.2,
                    cost = 0.12,
                )
            elseif action === :direct_release
                return (;
                    release_times = [1, 2, 3], release_sizes = 10,
                    acclimation_survival = θ.p_acc * 0.75, headstart_survival_boost = 1.0,
                    cost = 0.05,
                )
            else
                return (; release_schedule = Dict{Int, Float64}(), cost = 0.0)
            end
        end

        tprob = TranslocationScenarioProblem(
            rec_m, (; p_acc = 0.8); source_model = src_m,
            source_n0 = 60, recipient_n0 = 0, horizon = 25,
            n_reps = 30, strategy_effect = trans_strategy
        )
        tdraws = (; p_acc = [0.65, 0.75, 0.85, 0.9])
        tdp = translocation_decision_problem(
            tprob,
            [
                :no_release => no_intervention,
                :direct_release => :direct_release,
                :headstart_release => :headstart_release,
            ];
            draws = tdraws,
            utility = pva_utility(
                :net_benefit;
                benefit_key = :metapopulation_persistence,
                benefit_weight = 1.0,
                cost_weight = 0.5
            ),
            replicates = 1, seed = 11, baseline = :no_release
        )
        @test tdp isa DecisionProblem
        @test first_choice(decide(tdp, MaxExpectedUtility())) in
            (:no_release, :direct_release, :headstart_release)
    end

    # --------------------------------------------------------------------------
    # 3. ResilienceCore extension
    # --------------------------------------------------------------------------
    @testset "PopulationViabilityResilienceCoreExt" begin
        m = StochasticPVAModel(; survival = 0.8, fecundity = 0.24, env_sd_survival = 0.15)
        res = simulate_pva(m; n0 = 40, horizon = 30, n_reps = 500, rng = Xoshiro(3))

        # DKW, Hoeffding, and Clopper-Pearson CoarseningBounds
        cb_dkw = coarsening_bound(res; confidence = 0.95, method = :dkw)
        cb_hoef = coarsening_bound(res; confidence = 0.95, method = :hoeffding)
        cb_cp = coarsening_bound(res; confidence = 0.95, method = :clopper_pearson)
        @test cb_dkw isa CoarseningBound
        @test cb_dkw.metric === :tv
        @test isapprox(cb_dkw.error_bound, sqrt(log(2.0 / 0.05) / (2.0 * 500)); atol = 1.0e-12)
        @test isapprox(cb_hoef.error_bound, cb_dkw.error_bound; atol = 1.0e-12)
        @test 0.0 <= cb_cp.error_bound <= 1.0

        # Diffusion approximation CoarseningBound + bound composition
        cdf = quasi_extinction_cdf(0.01, 0.04, 40.0, 1.0, 30)
        cb_diff = coarsening_bound(res, cdf; confidence = 0.95)
        @test cb_diff isa CoarseningBound
        @test cb_diff.error_bound >= cb_dkw.error_bound - 1.0e-12

        # Compose MC -> diffusion chain seamlessly
        cb_step1 = coarsening_bound(
            res; fine_model = :true_stochastic_pva,
            coarse_model = :mechanistic_pva
        )
        cb_chain = compose_bounds(cb_step1, cb_diff)
        @test isapprox(
            cb_chain.error_bound, cb_step1.error_bound + cb_diff.error_bound;
            atol = 1.0e-12
        )

        # Certified Maurer-Pontil empirical-Bernstein and Hoeffding bounds on ExtinctionRiskEstimate
        est_fs = estimate_extinction_risk(
            m; n0 = 40, horizon = 30, n_reps = 500,
            quasi_extinction_threshold = 1, method = :forced_survival, rng = Xoshiro(3)
        )
        cb_eb = coarsening_bound(est_fs; confidence = 0.95, method = :empirical_bernstein)
        cb_h_rb = coarsening_bound(est_fs; confidence = 0.95, method = :hoeffding)
        @test cb_eb isa CoarseningBound
        @test cb_eb.metric === :tv
        log_t = log(2.0 / 0.05)
        expected_eb = min(
            1.0,
            sqrt(2.0 * est_fs.sample_var[end] * log_t / 500) + (7.0 * log_t) / (3.0 * 499)
        )
        @test isapprox(cb_eb.error_bound, expected_eb; atol = 1.0e-12)
        @test isapprox(cb_h_rb.error_bound, sqrt(log_t / 1000.0); atol = 1.0e-12)
        # Empirical-Bernstein exploits low variance of forced-survival to beat Hoeffding!
        @test cb_eb.error_bound < cb_h_rb.error_bound

        # Deterministic exact :pgf (n == 1) certifies exact 0.0 error bound
        m_det_pgf = StochasticPVAModel(; survival = 0.7, fecundity = 0.4)
        est_det_pgf = estimate_extinction_risk(
            m_det_pgf; n0 = 3, horizon = 10, quasi_extinction_threshold = 0, method = :pgf
        )
        cb_pgf = coarsening_bound(est_det_pgf; confidence = 0.95, method = :empirical_bernstein)
        @test cb_pgf.error_bound == 0.0

        # Stochastic n == 1 cannot use :empirical_bernstein
        est_n1 = estimate_extinction_risk(
            m; n0 = 40, horizon = 10, n_reps = 1, method = :forced_survival, rng = Xoshiro(3)
        )
        @test_throws PVADomainError coarsening_bound(est_n1; method = :empirical_bernstein)

        # Explicitly reject invalid :clopper_pearson and :dkw on continuous RB estimates
        @test_throws PVADomainError coarsening_bound(est_fs; method = :clopper_pearson)
        @test_throws PVADomainError coarsening_bound(est_fs; method = :dkw)
        @test_throws PVADomainError coarsening_bound(est_fs; method = :unknown)

        # Provenance events & ModelLedgers across result types
        years = collect(1:20)
        counts = [50.0 * exp(0.02 * t + 0.05 * sin(t)) for t in years]
        dfit = fit_dennis_pva(years, counts)
        ssfit = fit_state_space_pva(years, counts)
        cdf_b = quasi_extinction_cdf(dfit, 10.0, 20; n_boot = 100, rng = Xoshiro(1))
        mvp = minimum_viable_population(dfit; horizon = 50)
        iucn = iucn_criterion_e(dfit; generation_length = 5.0)
        reg = regan_stopping_rule(0.5, 0.3, 1000.0, 100_000.0)
        rt = rout_stopping_rule(0.5, 0.3, 0.9)
        eco = EcoEvoPVAModel(m; lethal_equivalents_survival = 6.29)
        agf = assisted_gene_flow(
            eco; n0 = 30, horizon = 20, migrant_times = [5, 10],
            n_migrants = 5, n_reps = 100, rng = Xoshiro(4)
        )
        evx = extinction_vortex_pva(eco; n0 = 30, horizon = 20, n_reps = 100, rng = Xoshiro(6))
        grp = genetic_rescue_pva(
            eco; n0 = 30, horizon = 20, migrant_times = [5, 10],
            pulse_size = 5, n_reps = 100, rng = Xoshiro(7)
        )
        tr = simulate_translocation(
            m; recipient_n0 = 0, release_times = [1, 2],
            release_sizes = 10, horizon = 20, n_reps = 100,
            rng = Xoshiro(5)
        )

        for obj in (dfit, ssfit, cdf_b, res, est_fs, est_det_pgf, mvp, iucn, reg, rt, agf, evx, grp, tr)
            evs = derivation_events(obj)
            @test !isempty(evs)
            @test all(e -> e isa DerivationEvent, evs)
            led = derivation_ledger(obj)
            @test led isa ModelLedger
            @test led.metadata[:package] === :PopulationViability
            @test total_error_bound(led) >= 0.0
        end
    end

    # --------------------------------------------------------------------------
    # 4. EcologicalMonitoring extension
    # --------------------------------------------------------------------------
    @testset "PopulationViabilityMonitoringExt" begin
        # Single-season occupancy -> Rout & Regan stopping rules
        sim_occ = simulate_occupancy(60, 4, 0.45, 0.35; seed = 42)
        occ_fit = fit_occupancy(sim_occ.data)
        rt_occ = eradication_stopping_from_occupancy(
            occ_fit; rule = :rout,
            target_confidence = 0.95,
            visits_per_survey = 1
        )
        @test rt_occ isa RoutStoppingResult
        @test isapprox(rt_occ.p_detect, occ_fit.mean_p; atol = 1.0e-10)
        @test isapprox(rt_occ.prior_extant, occ_fit.mean_psi; atol = 1.0e-10)
        @test rt_occ.posterior_eradicated_at_stop >= 0.95

        # Multi-visit per survey increases effective p_detect and lowers required surveys
        rt_occ3 = eradication_stopping_from_occupancy(
            occ_fit; rule = :rout,
            target_confidence = 0.95,
            visits_per_survey = 3
        )
        @test rt_occ3.p_detect > rt_occ.p_detect
        @test rt_occ3.required_surveys <= rt_occ.required_surveys

        # Regan rule via OccupancyModel
        reg_occ = eradication_stopping_from_occupancy(
            occ_fit; rule = :regan,
            survey_cost = 2000.0,
            damage_cost = 250_000.0
        )
        @test reg_occ isa ReganStoppingResult
        @test reg_occ.optimal_surveys >= 0

        # Dynamic occupancy automatically propagates persistence probability (1 - epsilon)!
        sim_dyn = simulate_dynamic_occupancy(50, 4, 3, 0.5, 0.05, 0.25, 0.4; seed = 99)
        dyn_fit = fit_dynamic_occupancy(sim_dyn.data)
        rt_dyn = eradication_stopping_from_occupancy(
            dyn_fit; rule = :rout,
            target_confidence = 0.95
        )
        @test rt_dyn isa RoutStoppingResult
        @test isapprox(rt_dyn.p_persist, 1.0 - dyn_fit.epsilon[end]; atol = 1.0e-10)
        @test isapprox(rt_dyn.p_detect, dyn_fit.p[end]; atol = 1.0e-10)

        # NamedTuple convenience works seamlessly too
        rt_nt = eradication_stopping_from_occupancy(
            (; psi = 0.5, p = 0.3, epsilon = 0.1);
            rule = :rout, target_confidence = 0.95
        )
        rt_ref = rout_stopping_rule(0.5, 0.3, 0.9; target_confidence = 0.95)
        @test rt_nt.required_surveys == rt_ref.required_surveys
        @test isapprox(
            rt_nt.posterior_eradicated_at_stop,
            rt_ref.posterior_eradicated_at_stop; atol = 1.0e-14
        )
        @test rt_nt.posterior_eradicated_curve == rt_ref.posterior_eradicated_curve
    end
end
