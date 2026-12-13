# Invasive eradication stopping rules and translocation decision analysis
Simon Frost

- [About this case study](#about-this-case-study)
- [1. Linking `EcologicalMonitoring.jl` occupancy models to eradication
  stopping
  rules](#1-linking-ecologicalmonitoringjl-occupancy-models-to-eradication-stopping-rules)
- [2. Translocation and head-starting optimisation via
  `DecisionAnalysis.jl`](#2-translocation-and-head-starting-optimisation-via-decisionanalysisjl)
- [3. Fidelity certification via
  `ResilienceCore.CoarseningBound`](#3-fidelity-certification-via-resiliencecorecoarseningbound)

## About this case study

Conservation managers routinely confront two mirror-image decision
problems under stochasticity and imperfect observation:

1.  **When to stop looking for an invasive species** after consecutive
    zero-detection surveys (Regan et al. 2006, *Ecological Applications*
    16:1098–1105; Rout, Salomon & McCarthy 2009, *Journal of Applied
    Ecology* 46:1303–1309; Rout et al. 2014, *Conservation Letters*
    7:392–398), where survey detection probabilities $p$ and site
    persistence $1 - \epsilon$ must be estimated from
    imperfect-detection monitoring data (`EcologicalMonitoring.jl`).
2.  **How to design a reintroduction / head-starting translocation
    programme** balancing source harvest risk, post-release acclimation
    mortality, and management costs under parameter uncertainty
    (`DecisionAnalysis.jl`), while certifying Monte Carlo and
    diffusion-surrogate extinction-risk fidelity via
    `ResilienceCore.CoarseningBound`.

``` julia
using DecisionAnalysis
using EcologicalInterfaces
using EcologicalMonitoring
using PopulationViability
using Plots
using Random
using ResilienceCore
using Statistics
include(joinpath("..", "_common.jl"))
```

## 1. Linking `EcologicalMonitoring.jl` occupancy models to eradication stopping rules

Suppose a biosecurity team conducts multi-season occupancy monitoring
across 50 management blocks (4 seasons, 3 repeat visits per season)
following control of an invasive mammal or weed. We simulate and fit a
MacKenzie et al. (2003) dynamic occupancy model using
`EcologicalMonitoring.jl` and pass the fitted object directly to
`eradication_stopping_from_occupancy`
(`PopulationViabilityMonitoringExt`), which extracts the latest
occupancy $\hat{\psi}_T$, per-visit detection $\hat{p}_T$, and natural
persistence $1 - \hat{\epsilon}_T$ automatically:

``` julia
sim_dyn = simulate_dynamic_occupancy(50, 4, 3, 0.45, 0.03, 0.22, 0.35; seed=2026)
dyn_fit = fit_dynamic_occupancy(sim_dyn.data)

# Rout et al. (2009/2014) Bayesian eradication stopping across survey effort K = 1, 2, 3 visits
rout_k1 = eradication_stopping_from_occupancy(dyn_fit; rule=:rout, target_confidence=0.95,
                                              visits_per_survey=1)
rout_k2 = eradication_stopping_from_occupancy(dyn_fit; rule=:rout, target_confidence=0.95,
                                              visits_per_survey=2)
rout_k3 = eradication_stopping_from_occupancy(dyn_fit; rule=:rout, target_confidence=0.95,
                                              visits_per_survey=3)
# Compare against static Rout (ignoring natural extinction, p_persist = 1.0)
rout_static = eradication_stopping_from_occupancy(dyn_fit; rule=:rout,
                                                  target_confidence=0.95, p_persist=1.0,
                                                  visits_per_survey=1)

# Regan et al. (2006) cost-optimal stopping rule ($15k/survey vs $1.5M escape damage)
regan_k1 = eradication_stopping_from_occupancy(dyn_fit; rule=:regan, survey_cost=15_000.0,
                                               damage_cost=1_500_000.0, discount=0.03,
                                               visits_per_survey=1)
regan_k2 = eradication_stopping_from_occupancy(dyn_fit; rule=:regan, survey_cost=26_000.0,
                                               damage_cost=1_500_000.0, discount=0.03,
                                               visits_per_survey=2)

stop_rows = [
    ["Rout (K=1 visit, dynamic persist)", rout_k1.p_detect, rout_k1.p_persist,
     rout_k1.required_surveys, rout_k1.posterior_eradicated_at_stop, nothing],
    ["Rout (K=1 visit, static s=1)", rout_static.p_detect, rout_static.p_persist,
     rout_static.required_surveys, rout_static.posterior_eradicated_at_stop, nothing],
    ["Rout (K=2 visits, dynamic persist)", rout_k2.p_detect, rout_k2.p_persist,
     rout_k2.required_surveys, rout_k2.posterior_eradicated_at_stop, nothing],
    ["Rout (K=3 visits, dynamic persist)", rout_k3.p_detect, rout_k3.p_persist,
     rout_k3.required_surveys, rout_k3.posterior_eradicated_at_stop, nothing],
    ["Regan (K=1, Cs=15k, Ce=1.5M, r=3%)", regan_k1.p_detect, 1.0,
     regan_k1.optimal_surveys, regan_k1.posterior_eradicated_at_stop,
     regan_k1.expected_total_cost],
    ["Regan (K=2, Cs=26k, Ce=1.5M, r=3%)", regan_k2.p_detect, 1.0,
     regan_k2.optimal_surveys, regan_k2.posterior_eradicated_at_stop,
     regan_k2.expected_total_cost],
]
md_table(["Stopping rule", "p_detect", "p_persist", "Stop n*", "P(erad)", "Min E[Cost]"],
         stop_rows; digits=3)
```

| Stopping rule | p_detect | p_persist | Stop n\* | P(erad) | Min E\[Cost\] |
|:---|---:|---:|---:|---:|---:|
| Rout (K=1 visit, dynamic persist) | 0.289 | 0.897 | 5 | 0.959 | \- |
| Rout (K=1 visit, static s=1) | 0.289 | 1.0 | 7 | 0.96 | \- |
| Rout (K=2 visits, dynamic persist) | 0.495 | 0.897 | 3 | 0.963 | \- |
| Rout (K=3 visits, dynamic persist) | 0.641 | 0.897 | 2 | 0.958 | \- |
| Regan (K=1, Cs=15k, Ce=1.5M, r=3%) | 0.289 | 1.0 | 8 | 0.972 | 112927.888 |
| Regan (K=2, Cs=26k, Ce=1.5M, r=3%) | 0.495 | 1.0 | 4 | 0.972 | 110465.447 |

Ignoring natural local extinction ($\hat{\epsilon} \approx 0.103$, so
$s = 1 - \hat{\epsilon} \approx 0.897$) requires two extra unnecessary
survey years under Rout’s rule ($n^* = 7$ vs $5$), while doubling
within-season survey visits from $K = 1$ to $K = 2$ boosts per-season
detection from `0.289` to `0.495`, halving Regan’s optimal stopping
horizon ($n^* = 8 \to 4$) and lowering expected total biosecurity
expenditure!

``` julia
e1 = plot(; xlabel="Consecutive zero-detection surveys (n)",
          ylabel="Posterior P(eradicated | 0^n)",
          title="Rout (2009/2014) Bayesian eradication curves", ylims=(0.4, 1.01))
plot!(e1, 0:(length(rout_static.posterior_eradicated_curve) - 1),
      rout_static.posterior_eradicated_curve; color=:grey45, ls=:dash, lw=2,
      label="K=1 (static s=1)")
plot!(e1, 0:(length(rout_k1.posterior_eradicated_curve) - 1),
      rout_k1.posterior_eradicated_curve; color=:steelblue, lw=2.5,
      label="K=1 (dynamic s=1-eps)")
plot!(e1, 0:(length(rout_k2.posterior_eradicated_curve) - 1),
      rout_k2.posterior_eradicated_curve; color=:forestgreen, lw=2.5,
      label="K=2 (dynamic s=1-eps)")
hline!(e1, [0.95]; color=:firebrick, ls=:dot, lw=1.5, label="95% target")

n_grid = 0:(length(regan_k1.cost_curve) - 1)
e2 = plot(n_grid, regan_k1.cost_curve ./ 1000.0; color=:steelblue, lw=2.5,
          label="K=1 (Cs=\$15k/yr)", xlabel="Stopping rule n (consecutive zeros)",
          ylabel="Expected total cost (\$k)", title="Regan (2006) cost-optimal stopping")
plot!(e2, 0:(length(regan_k2.cost_curve) - 1), regan_k2.cost_curve ./ 1000.0;
      color=:forestgreen, lw=2.5, label="K=2 (Cs=\$26k/yr)")
scatter!(e2, [regan_k1.optimal_surveys], [regan_k1.expected_total_cost / 1000.0];
         color=:steelblue, ms=6, label="Optimum K=1 (n*=$(regan_k1.optimal_surveys))")
scatter!(e2, [regan_k2.optimal_surveys], [regan_k2.expected_total_cost / 1000.0];
         color=:forestgreen, ms=6, label="Optimum K=2 (n*=$(regan_k2.optimal_surveys))")

png_figure(plot(e1, e2; layout=(1, 2), size=(880, 380), legend=:bottomright))
```

![](03_ecology_reintroduction_and_eradication_stopping_files/figure-commonmark/cell-4-output-1.png)

## 2. Translocation and head-starting optimisation via `DecisionAnalysis.jl`

We now evaluate four candidate conservation recovery strategies for a
threatened vertebrate with a single vulnerable wild source population
($N_0 = 65$, subject to rare catastrophes) and an unoccupied restored
habitat reserve ($N_0 = 0$):

1.  `no_release`: leave the single source population unharvested
    (`no_intervention`, cost 0).
2.  `wild_direct`: harvest 12 wild individuals per year for 3 years for
    direct hard release (acclimation survival
    $p_{\text{acc}} \approx 0.55$, low cost).
3.  `wild_headstart`: harvest 12 wild individuals per year for 3 years
    with soft-release head-starting (acclimation survival
    $p_{\text{acc}} \approx 0.85$ and $1.20\times$ release-year survival
    boost, moderate cost).
4.  `ex_situ_headstart`: release 15 captive-bred head-started
    individuals per year for 4 years with zero wild harvest impact
    (higher cost).

First we run paired direct translocation simulations
(`simulate_translocation`) to inspect the source–recipient trade-off:

``` julia
src_model = StochasticPVAModel(; survival=0.79, fecundity=0.27, env_sd_survival=0.16,
                               catastrophe_prob=0.05, catastrophe_survival_mult=0.45,
                               catastrophe_fecundity_mult=0.40, density_dependence=:ricker,
                               carrying_capacity=140.0)
rec_model = StochasticPVAModel(; survival=0.80, fecundity=0.29, env_sd_survival=0.15,
                               catastrophe_prob=0.03, catastrophe_survival_mult=0.55,
                               catastrophe_fecundity_mult=0.45, density_dependence=:ricker,
                               carrying_capacity=180.0)

tr_none = simulate_translocation(rec_model; source_model=src_model, source_n0=65,
                                 recipient_n0=0, release_schedule=Dict{Int,Float64}(),
                                 horizon=40, n_reps=600, rng=Xoshiro(10))
tr_direct = simulate_translocation(rec_model; source_model=src_model, source_n0=65,
                                   recipient_n0=0, release_times=[1, 2, 3],
                                   release_sizes=12, acclimation_survival=0.55,
                                   headstart_survival_boost=1.0, horizon=40, n_reps=600,
                                   rng=Xoshiro(10))
tr_hs = simulate_translocation(rec_model; source_model=src_model, source_n0=65,
                               recipient_n0=0, release_times=[1, 2, 3], release_sizes=12,
                               acclimation_survival=0.85, headstart_survival_boost=1.20,
                               horizon=40, n_reps=600, rng=Xoshiro(10))
tr_captive = simulate_translocation(rec_model; source_model=src_model, source_n0=65,
                                    recipient_n0=0, release_schedule=Dict{Int,Float64}(),
                                    horizon=40, n_reps=600, rng=Xoshiro(10))
# Ex-situ recipient established independently of wild source harvest:
tr_exsitu_rec = simulate_translocation(rec_model; source_model=nothing, recipient_n0=0,
                                       release_times=[1, 2, 3, 4], release_sizes=15,
                                       acclimation_survival=0.80,
                                       headstart_survival_boost=1.20, horizon=40,
                                       n_reps=600, rng=Xoshiro(11))
meta_exsitu = tr_none.source.final_extinction_prob *
              tr_exsitu_rec.recipient.final_extinction_prob

tr_rows = [
    ["No release (single pop)", 0.0, tr_none.source.final_extinction_prob,
     tr_none.metapopulation_extinction_prob[end], tr_none.total_harvested],
    ["Wild direct release", tr_direct.establishment_prob,
     tr_direct.source.final_extinction_prob, tr_direct.metapopulation_extinction_prob[end],
     tr_direct.total_harvested],
    ["Wild head-start release", tr_hs.establishment_prob,
     tr_hs.source.final_extinction_prob, tr_hs.metapopulation_extinction_prob[end],
     tr_hs.total_harvested],
    ["Ex-situ captive head-start", tr_exsitu_rec.establishment_prob,
     tr_none.source.final_extinction_prob, meta_exsitu, 0.0],
]
md_table(["Strategy", "Recipient P(est)", "Source P_ext", "Metapop P_ext",
          "Wild harvested"], tr_rows; digits=3)
```

| Strategy | Recipient P(est) | Source P_ext | Metapop P_ext | Wild harvested |
|:---|---:|---:|---:|---:|
| No release (single pop) | 0.0 | 0.07 | 0.07 | 0.0 |
| Wild direct release | 0.973 | 0.208 | 0.012 | 35.893 |
| Wild head-start release | 0.998 | 0.208 | 0.0 | 35.893 |
| Ex-situ captive head-start | 1.0 | 0.07 | 0.0 | 0.0 |

Next we wrap the translocation decision under ecological uncertainty
(uncertain post-release acclimation survival
$p_{\text{acc}} \in [0.30, 0.85]$ and recipient catastrophe frequency)
into a `TranslocationScenarioProblem` and solve it live in
`DecisionAnalysis.jl`:

``` julia
function recovery_strategy(src, rec, θ, action)
    rec_θ = StochasticPVAModel(; survival=0.80, fecundity=0.29, env_sd_survival=0.15,
                               catastrophe_prob=θ.rec_cat, catastrophe_survival_mult=0.55,
                               catastrophe_fecundity_mult=0.45, density_dependence=:ricker,
                               carrying_capacity=180.0)
    if action === :wild_direct
        return (; recipient_model=rec_θ, release_times=[1, 2, 3], release_sizes=12,
                acclimation_survival=θ.p_acc_direct, headstart_survival_boost=1.0,
                cost=0.06)
    elseif action === :wild_headstart
        return (; recipient_model=rec_θ, release_times=[1, 2, 3], release_sizes=12,
                acclimation_survival=min(0.95, θ.p_acc_direct + 0.25),
                headstart_survival_boost=1.20, cost=0.14)
    elseif action === :ex_situ_headstart
        return (; source_model=nothing, recipient_model=rec_θ,
                release_times=[1, 2, 3, 4], release_sizes=15,
                acclimation_survival=min(0.95, θ.p_acc_direct + 0.22),
                headstart_survival_boost=1.20, cost=0.24)
    else
        return (; recipient_model=rec_θ, release_schedule=Dict{Int,Float64}(), cost=0.0)
    end
end

tprob = TranslocationScenarioProblem(rec_model, (; p_acc_direct=0.55, rec_cat=0.03);
                                     source_model=src_model, source_n0=65, recipient_n0=0,
                                     horizon=35, n_reps=2000,
                                     strategy_effect=recovery_strategy)

rng_d = Xoshiro(77)
n_states = 16
draws = (; p_acc_direct=clamp.(0.55 .+ 0.14 .* randn(rng_d, n_states), 0.30, 0.85),
         rec_cat=clamp.(0.035 .+ 0.015 .* randn(rng_d, n_states), 0.005, 0.08))

util = pva_utility(:net_benefit; benefit_key=:metapopulation_persistence,
                   benefit_weight=1.0, cost_weight=0.5)
dp = translocation_decision_problem(tprob,
                                    [:no_release => no_intervention,
                                     :wild_direct => :wild_direct,
                                     :wild_headstart => :wild_headstart,
                                     :ex_situ_headstart => :ex_situ_headstart];
                                    draws, utility=util, replicates=1, seed=2026,
                                    baseline=:no_release)

res_eu = decide(dp, MaxExpectedUtility())
res_mr = decide(dp, MinimaxRegret())
res_mm = decide(dp, Maximin())
val_info = evpi(dp)

da_rows = [[res_eu.actions[i], res_eu.scores[i], res_mr.scores[i], res_mm.scores[i]]
           for i in eachindex(res_eu.actions)]
println("Recommended: MaxEU = ", first_choice(res_eu),
        ", MinimaxRegret = ", first_choice(res_mr),
        ", Maximin = ", first_choice(res_mm),
        ", EVPI = ", round(val_info; digits=4))
md_table(["Strategy", "Expected Utility", "Max Regret", "Worst-Case Utility"], da_rows;
         digits=4)
```

    Recommended: MaxEU = wild_direct, MinimaxRegret = no_release, Maximin = no_release, EVPI = 0.0033

| Strategy            | Expected Utility | Max Regret | Worst-Case Utility |
|:--------------------|-----------------:|-----------:|-------------------:|
| `no_release`        |            0.959 |      0.013 |              0.954 |
| `wild_direct`       |           0.9617 |     0.0235 |             0.9375 |
| `wild_headstart`    |           0.9288 |       0.04 |             0.9245 |
| `ex_situ_headstart` |           0.8786 |       0.09 |             0.8735 |

``` julia
t1 = plot(tr_none.recipient.times, tr_none.metapopulation_extinction_prob; color=:grey40,
          lw=2.5, label="No release (single pop)", xlabel="Year",
          ylabel="Metapopulation P(extinction)", title="Metapopulation risk over 40 years")
plot!(t1, tr_direct.recipient.times, tr_direct.metapopulation_extinction_prob;
      color=:darkorange, lw=2.2, label="Wild direct release")
plot!(t1, tr_hs.recipient.times, tr_hs.metapopulation_extinction_prob; color=:steelblue,
      lw=2.5, label="Wild head-start release")

t2 = bar([String(a) for a in res_eu.actions], res_eu.scores; legend=false,
         color=[:grey55, :darkorange, :steelblue, :forestgreen],
         xlabel="Recovery strategy", ylabel="Expected net utility",
         title="DecisionAnalysis.jl strategy ranking", xrotation=15)

png_figure(plot(t1, t2; layout=(1, 2), size=(880, 380)))
```

![](03_ecology_reintroduction_and_eradication_stopping_files/figure-commonmark/cell-7-output-1.png)

Three features of Part 2 merit careful interpretation before acting on
the decision table:

1.  **Source harvest risk vs. metapopulation insurance.** In the direct
    translocation table above, harvesting 12 wild individuals per year
    for three years roughly triples the source population’s 40-year
    extinction risk (from 0.07 under `no_release` to 0.208 under
    `wild_direct` and `wild_headstart`), even though establishing a
    second population reduces overall metapopulation extinction risk
    from 0.07 to 0.012 (`wild_direct`) or 0.0 (`wild_headstart`).
    Managers who weight source persistence separately from
    metapopulation persistence would therefore view wild harvest more
    cautiously than a pure metapopulation-persistence utility implies.
2.  **Illustrative cost weights drive the ranking.** The net-benefit
    objective (`benefit_weight = 1.0`, `cost_weight = 0.5`) penalises
    the illustrative action costs (`0.0`, `0.06`, `0.14`, `0.24`) by
    `0.00`, `0.03`, `0.07`, and `0.12` utility units. Although
    `wild_headstart` and `ex_situ_headstart` achieve slightly higher
    metapopulation persistence than `wild_direct`, those persistence
    gains are smaller than their assumed cost penalties, placing
    `wild_direct` first on expected utility (0.9617 vs. 0.959 for
    `no_release`) while `wild_headstart` (0.9288) and
    `ex_situ_headstart` (0.8786) trail behind.
3.  **Monte Carlo precision, robustness, and EVPI.** Because the
    expected-utility margin between `wild_direct` and `no_release` is
    narrow (0.0027 utility units), we use `n_reps = 2000` replicates per
    state (Monte Carlo SE $\approx 0.004$ per state and $\approx 0.001$
    averaged across the 16 states) so the ranking is reproducible across
    random seeds. Under this precision, `MaxExpectedUtility` selects
    wild_direct, whereas both worst-case criteria (`MinimaxRegret` and
    `Maximin`) choose no_release because in unfavourable states (low
    acclimation survival and elevated catastrophe risk) wild harvest
    incurs cost and source risk without guaranteeing recipient
    establishment. The Expected Value of Perfect Information is modest
    (`EVPI` = 0.0033), comparable in scale to the narrow gap between the
    top two options.

## 3. Fidelity certification via `ResilienceCore.CoarseningBound`

Finally, we certify both the Monte Carlo sampling error
(Dvoretzky–Kiefer–Wolfowitz uniform total-variation bound) and the
diffusion-surrogate discrepancy on our recipient viability projection,
composing them into a single auditable `ResilienceCore.ModelLedger`:

``` julia
cb_mc = coarsening_bound(tr_hs.recipient; confidence=0.95, method=:dkw,
                         fine_model=:true_stochastic_pva, coarse_model=:mechanistic_pva)
cdf_surr = quasi_extinction_cdf(tr_hs.recipient.stochastic_growth_rate, 0.04, 30.0, 1.0, 40)
cb_surr = coarsening_bound(tr_hs.recipient, cdf_surr; confidence=0.95,
                           fine_model=:mechanistic_pva, coarse_model=:diffusion_pva)
cb_total = compose_bounds(cb_mc, cb_surr)
led = derivation_ledger(tr_hs; model_name=:wild_headstart_translocation)

println("DKW Monte Carlo TV bound (n=600, 95%): ", round(cb_mc.error_bound; digits=4))
println("Diffusion surrogate TV bound:          ", round(cb_surr.error_bound; digits=4))
println("Composed chain TV bound:               ", round(cb_total.error_bound; digits=4))
println(led)
```

    DKW Monte Carlo TV bound (n=600, 95%): 0.0554
    Diffusion surrogate TV bound:          0.0571
    Composed chain TV bound:               0.1126
    ModelLedger(:wild_headstart_translocation, 1 event)

Together with [Case Study
1](../01_ecology_dennis1991_grizzly_and_statespace_pva/01_ecology_dennis1991_grizzly_and_statespace_pva.qmd)
and [Case Study
2](../02_ecology_extinction_vortex_genetics_and_mvp/02_ecology_extinction_vortex_genetics_and_mvp.qmd),
this completes an end-to-end conservation pipeline from
imperfect-detection monitoring and matrix demography through genetic
viability to certified decision analysis.
