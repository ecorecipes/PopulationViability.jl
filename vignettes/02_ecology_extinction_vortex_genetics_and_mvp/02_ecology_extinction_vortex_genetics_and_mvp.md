# The extinction vortex: conservation genetics, stage-structured PVA, MVP, and IUCN Criterion E
Simon Frost

- [About this case study](#about-this-case-study)
- [1. Effective population size bottlenecks and inbreeding
  accumulation](#1-effective-population-size-bottlenecks-and-inbreeding-accumulation)
- [2. Lifting a `MatrixProjectionModel` into an eco-evolutionary
  extinction
  vortex](#2-lifting-a-matrixprojectionmodel-into-an-eco-evolutionary-extinction-vortex)
- [3. Assisted gene flow, Minimum Viable Population, and vital-rate
  elasticity](#3-assisted-gene-flow-minimum-viable-population-and-vital-rate-elasticity)

## About this case study

Classical demographic PVA often omits inbreeding depression, yet O’Grady
et al. (2006, *Biological Conservation* 133:42–51) demonstrated across
wild vertebrates that realistic genetic loads — median diploid lethal
equivalents $B \approx 6.29$ for juvenile survival to sexual maturity
and $B \approx 12.3$ across total lifetime fitness — create a potent
feedback loop between small population size, pedigree inbreeding
accumulation, reduced vital rates, and accelerated extinction: the
**extinction vortex** (Gilpin & Soulé 1986). Conversely, Frankham (2015,
*Molecular Ecology* 24:2610–2618) showed that introducing small numbers
of unrelated migrants (**assisted gene flow / genetic rescue**)
dramatically restores viability.

Here we couple `MatrixProjectionModels.jl` stage-structured demography
with `PopulationViability.jl` conservation genetics, quantify how
inbreeding depression inflates extinction risk, Minimum Viable
Population (MVP), and IUCN Red List Criterion E status, compute
vital-rate elasticities via Common Random Numbers, and evaluate assisted
gene flow with and without $F_1$ outbreeding depression.

``` julia
using MatrixProjectionModels
using PopulationViability
using Plots
using Random
using Statistics
include(joinpath("..", "_common.jl"))
```

## 1. Effective population size bottlenecks and inbreeding accumulation

In wild populations, unequal breeding sex ratios, reproductive skew
(Crow & Kimura 1970), and demographic bottlenecks depress effective
population size $N_e$ far below census size $N_c$ (typically
$N_e / N_c \approx 0.10\text{–}0.20$; Frankham 1995):

``` julia
ne_equal = effective_population_size(; n_males=50, n_females=50)
ne_harem = effective_population_size(; n_males=10, n_females=90)
ne_skew = effective_population_size(; n=100, mean_k=2.0, var_k=8.0)
ne_bottle = effective_population_size([100.0, 100.0, 12.0, 15.0, 80.0, 100.0])

ne_rows = [
    ["Equal sex ratio (50 M, 50 F)", 100.0, ne_equal, ne_nc_ratio(ne_equal, 100.0)],
    ["Skewed harem (10 M, 90 F)", 100.0, ne_harem, ne_nc_ratio(ne_harem, 100.0)],
    ["High reproductive variance (Vk=8)", 100.0, ne_skew, ne_nc_ratio(ne_skew, 100.0)],
    ["6-gen bottleneck (100->12->100)", mean([100, 100, 12, 15, 80, 100]), ne_bottle,
     ne_nc_ratio(ne_bottle, mean([100, 100, 12, 15, 80, 100]))],
]
md_table(["Demographic regime", "Mean Nc", "Effective Ne", "Ne / Nc"], ne_rows; digits=3)
```

| Demographic regime                | Mean Nc | Effective Ne | Ne / Nc |
|:----------------------------------|--------:|-------------:|--------:|
| Equal sex ratio (50 M, 50 F)      |   100.0 |        100.0 |     1.0 |
| Skewed harem (10 M, 90 F)         |   100.0 |         36.0 |    0.36 |
| High reproductive variance (Vk=8) |   100.0 |         39.8 |   0.398 |
| 6-gen bottleneck (100-\>12-\>100) |  67.833 |       31.169 |   0.459 |

Over 15 generations at $N_e = 25$, Wright–Fisher inbreeding rises to
$F_{15} = 1 - (1 - 1/50)^{15}
\approx 0.262$, cutting juvenile survival under O’Grady et al.’s
$B = 6.29$ lethal equivalents to
$\exp(-6.29 \times 0.262) \approx 0.193$ of outbred baseline!

``` julia
traj_25 = inbreeding_trajectory(25.0, 15)
w_juv = inbreeding_depression_factor(traj_25.F[end], LETHAL_EQUIVALENTS_JUVENILE)
w_tot = inbreeding_depression_factor(traj_25.F[end], LETHAL_EQUIVALENTS_TOTAL)
gr_20 = genetic_rescue_effect(traj_25.F[end], 0.20; B=LETHAL_EQUIVALENTS_JUVENILE)
gr_20_out = genetic_rescue_effect(traj_25.F[end], 0.20; B=LETHAL_EQUIVALENTS_JUVENILE,
                                  outbreeding_penalty=0.15)

gen_rows = [
    ["Inbred baseline (gen 15, Ne=25)", traj_25.F[end], w_juv, w_tot],
    ["Single rescue pulse (m=0.20, no outbreeding)", gr_20.F_after, gr_20.fitness_after,
     inbreeding_depression_factor(gr_20.F_after, LETHAL_EQUIVALENTS_TOTAL)],
    ["Single rescue pulse (m=0.20, 15% F1 penalty)", gr_20_out.F_after,
     gr_20_out.fitness_after,
     (1 - 2 * 0.2 * 0.8 * 0.15) *
     inbreeding_depression_factor(gr_20_out.F_after, LETHAL_EQUIVALENTS_TOTAL)],
]
md_table(["Genetic state", "Inbreeding F", "Juvenile w(F) [B=6.29]",
          "Lifetime w(F) [B=12.3]"], gen_rows; digits=3)
```

| Genetic state | Inbreeding F | Juvenile w(F) \[B=6.29\] | Lifetime w(F) \[B=12.3\] |
|:---|---:|---:|---:|
| Inbred baseline (gen 15, Ne=25) | 0.261 | 0.193 | 0.04 |
| Single rescue pulse (m=0.20, no outbreeding) | 0.167 | 0.349 | 0.128 |
| Single rescue pulse (m=0.20, 15% F1 penalty) | 0.167 | 0.332 | 0.122 |

## 2. Lifting a `MatrixProjectionModel` into an eco-evolutionary extinction vortex

We define a three-stage threatened mammal/raptor life cycle
(`:juvenile`, `:subadult`, `:adult`) in `MatrixProjectionModels.jl`,
verify its deterministic asymptotic growth rate $\lambda_0$ and cohort
generation time $G$, and lift it directly into `PopulationViability` via
`stage_pva_from_mpm` (`PopulationViabilityMPMExt`):

``` julia
U_mat = [0.00 0.00 0.00;
         0.52 0.22 0.00;
         0.00 0.56 0.84]
F_mat = [0.00 0.00 1.45;
         0.00 0.00 0.00;
         0.00 0.00 0.00]
mpm = MatrixProjectionModel(U_mat, F_mat; stage_names=[:juvenile, :subadult, :adult])
lam0 = lambda(mpm)
gen_len = gen_time(U_mat, F_mat; method=:cohort)

# Lift MPM across four diploid lethal-equivalent scenarios (O'Grady et al. 2006)
B_grid = [0.0, 3.14, LETHAL_EQUIVALENTS_JUVENILE, LETHAL_EQUIVALENTS_TOTAL]
B_labels = ["B = 0 (demography only)", "B = 3.14 (captive median)",
            "B = 6.29 (wild juvenile)", "B = 12.3 (total lifetime)"]

pva_models = [stage_pva_from_mpm(mpm;
                                 eco_evo=true,
                                 lethal_equivalents_survival=(B <= 6.29 ? B : 6.29),
                                 lethal_equivalents_fecundity=(B > 6.29 ? B - 6.29 : 0.0),
                                 ne_nc_ratio=0.22,
                                 affected_survival_stages=[1],
                                 demographic_stochasticity=true,
                                 env_sd_survival=0.14,
                                 env_sd_fecundity=0.16,
                                 env_corr=0.4,
                                 env_autocorr=0.25,
                                 catastrophe_prob=0.02,
                                 catastrophe_survival_mult=0.65,
                                 catastrophe_fecundity_mult=0.50,
                                 density_dependence=:ricker,
                                 carrying_capacity=250.0,
                                 allee_threshold=5.0,
                                 allee_type=:strong) for B in B_grid]

pva_runs = [simulate_pva(m; n0=50, horizon=100, n_reps=800,
                         quasi_extinction_threshold=2, rng=Xoshiro(2026))
            for m in pva_models]
iucn_runs = [iucn_criterion_e(r; generation_length=gen_len) for r in pva_runs]

vortex_rows = map(1:4) do i
    r = pva_runs[i]
    f_end = r.mean_inbreeding === nothing ? 0.0 : r.mean_inbreeding[end]
    return Any[B_labels[i], r.final_extinction_prob,
               isnan(r.mean_time_to_extinction) ? nothing : r.mean_time_to_extinction,
               isnan(f_end) ? nothing : f_end, r.mean_abundance[end], iucn_runs[i].category]
end
println("MPM deterministic lambda_0 = ", round(lam0; digits=4),
        ", cohort generation time G = ", round(gen_len; digits=2), " yr")
md_table(["Scenario", "P_ext(100 yr)", "Mean T_ext", "Final mean F", "Final mean N",
          "IUCN E"], vortex_rows; digits=3)
```

    MPM deterministic lambda_0 = 1.1994, cohort generation time G = 7.09 yr

| Scenario | P_ext(100 yr) | Mean T_ext | Final mean F | Final mean N | IUCN E |
|:---|---:|---:|---:|---:|---:|
| B = 0 (demography only) | 0.0 | \- | 0.169 | 225.33 | `LC` |
| B = 3.14 (captive median) | 0.006 | 85.0 | 0.246 | 94.601 | `LC` |
| B = 6.29 (wild juvenile) | 0.872 | 80.401 | 0.651 | 1.554 | `VU` |
| B = 12.3 (total lifetime) | 1.0 | 45.892 | \- | 0.0 | `VU` |

Even with a healthy deterministic low-density growth rate
($\lambda_0 = 1.20$) and $K = 250$, coupling realistic wild juvenile
lethal equivalents ($B = 6.29$) and total lifetime load ($B = 12.3$)
transforms an apparently secure `:LC` population (`P_ext = 0.0`) into a
severe extinction vortex (`P_ext = 0.873` to `1.0`)!

## 3. Assisted gene flow, Minimum Viable Population, and vital-rate elasticity

We now test whether introducing 6 unrelated adults every 15 years
(`assisted_gene_flow`) breaks the $B = 6.29$ extinction vortex, and
compare 100-year Minimum Viable Population ($\alpha = 0.05$, $K = 2000$)
across $B = 0$, $B = 6.29$, and $B = 12.3$:

``` julia
eco_wild = pva_models[3] # B = 6.29 wild juvenile lethal equivalents
agf_clean = assisted_gene_flow(eco_wild; n0=50, horizon=100,
                               migrant_times=[15, 30, 45, 60, 75], n_migrants=6,
                               migrant_stage=3, outbreeding_penalty=0.0, n_reps=800,
                               quasi_extinction_threshold=2, rng=Xoshiro(2026))
agf_out = assisted_gene_flow(eco_wild; n0=50, horizon=100,
                             migrant_times=[15, 30, 45, 60, 75], n_migrants=6,
                             migrant_stage=3, outbreeding_penalty=0.15, n_reps=800,
                             quasi_extinction_threshold=2, rng=Xoshiro(2026))

# MVP comparison at K = 2000 so carrying-capacity ceiling does not cap large populations
m_mvp_demo = stage_pva_from_mpm(mpm; eco_evo=true, lethal_equivalents_survival=0.0,
                                ne_nc_ratio=0.22, affected_survival_stages=[1],
                                env_sd_survival=0.14, env_sd_fecundity=0.16, env_corr=0.4,
                                catastrophe_prob=0.02, catastrophe_survival_mult=0.65,
                                catastrophe_fecundity_mult=0.50,
                                density_dependence=:ricker, carrying_capacity=2000.0,
                                allee_threshold=5.0, allee_type=:strong)
m_mvp_wild = stage_pva_from_mpm(mpm; eco_evo=true,
                                lethal_equivalents_survival=LETHAL_EQUIVALENTS_JUVENILE,
                                ne_nc_ratio=0.22, affected_survival_stages=[1],
                                env_sd_survival=0.14, env_sd_fecundity=0.16, env_corr=0.4,
                                catastrophe_prob=0.02, catastrophe_survival_mult=0.65,
                                catastrophe_fecundity_mult=0.50,
                                density_dependence=:ricker, carrying_capacity=2000.0,
                                allee_threshold=5.0, allee_type=:strong)
m_mvp_tot = stage_pva_from_mpm(mpm; eco_evo=true,
                               lethal_equivalents_survival=LETHAL_EQUIVALENTS_JUVENILE,
                               lethal_equivalents_fecundity=LETHAL_EQUIVALENTS_TOTAL -
                                                            LETHAL_EQUIVALENTS_JUVENILE,
                               ne_nc_ratio=0.22, affected_survival_stages=[1],
                               env_sd_survival=0.14, env_sd_fecundity=0.16, env_corr=0.4,
                               catastrophe_prob=0.02, catastrophe_survival_mult=0.65,
                               catastrophe_fecundity_mult=0.50,
                               density_dependence=:ricker, carrying_capacity=2000.0,
                               allee_threshold=5.0, allee_type=:strong)
mvp_demo = minimum_viable_population(m_mvp_demo; max_ext_prob=0.05, horizon=100,
                                     quasi_extinction_threshold=2, n_reps=400, n_max=400,
                                     seed=7)
mvp_wild = minimum_viable_population(m_mvp_wild; max_ext_prob=0.05, horizon=100,
                                     quasi_extinction_threshold=2, n_reps=400, n_max=500,
                                     seed=7)
mvp_tot = minimum_viable_population(m_mvp_tot; max_ext_prob=0.05, horizon=100,
                                    quasi_extinction_threshold=2, n_reps=400, n_max=500,
                                    seed=7)

agf_rows = [
    ["Isolated population (B=6.29)", agf_clean.baseline.final_extinction_prob,
     agf_clean.final_inbreeding_baseline, agf_clean.baseline.mean_abundance[end]],
    ["Assisted gene flow (6 adults / 15 yr, no penalty)",
     agf_clean.rescued.final_extinction_prob, agf_clean.final_inbreeding_rescued,
     agf_clean.rescued.mean_abundance[end]],
    ["Assisted gene flow (6 adults / 15 yr, 15% F1 penalty)",
     agf_out.rescued.final_extinction_prob, agf_out.final_inbreeding_rescued,
     agf_out.rescued.mean_abundance[end]],
]
md_table(["Management", "P_ext(100 yr)", "Final mean F", "Final mean N"], agf_rows;
         digits=3)
```

| Management | P_ext(100 yr) | Final mean F | Final mean N |
|:---|---:|---:|---:|
| Isolated population (B=6.29) | 0.872 | 0.651 | 1.554 |
| Assisted gene flow (6 adults / 15 yr, no penalty) | 0.264 | 0.392 | 18.444 |
| Assisted gene flow (6 adults / 15 yr, 15% F1 penalty) | 0.252 | 0.393 | 18.035 |

``` julia
println("100-yr MVP (P_ext <= 0.05, Nx = 2, K = 2000): ",
        "B=0 -> N_min = ", Int(mvp_demo.mvp),
        ", B=6.29 -> N_min = ", Int(mvp_wild.mvp),
        ", B=12.3 -> N_min = ", Int(mvp_tot.mvp))

# Plot extinction-vortex curves + genetic rescue alongside inbreeding trajectories
cols = [:steelblue, :teal, :darkorange, :firebrick]
v1 = plot(; xlabel="Year", ylabel="Cumulative P(quasi-extinction)",
          title="Extinction vortex & genetic rescue (N0=50)", ylims=(0, 1))
for i in 1:4
    plot!(v1, pva_runs[i].times, pva_runs[i].extinction_prob; color=cols[i], lw=2.2,
          label=B_labels[i])
end
plot!(v1, agf_clean.rescued.times, agf_clean.rescued.extinction_prob; color=:forestgreen,
      lw=2.5, ls=:dash, label="B=6.29 + AGF (6 / 15 yr)")

v2 = plot(; xlabel="Year", ylabel="Mean inbreeding coefficient F(t)",
          title="Inbreeding accumulation vs genetic rescue", ylims=(0, 0.75))
plot!(v2, agf_clean.baseline.times, agf_clean.baseline.mean_inbreeding; color=:darkorange,
      lw=2.5, label="Isolated (B=6.29)")
plot!(v2, agf_clean.rescued.times, agf_clean.rescued.mean_inbreeding; color=:forestgreen,
      lw=2.5, label="AGF (6 adults / 15 yr)")
plot!(v2, agf_out.rescued.times, agf_out.rescued.mean_inbreeding; color=:purple, lw=2.0,
      ls=:dot, label="AGF + 15% outbreeding penalty")

png_figure(plot(v1, v2; layout=(1, 2), size=(880, 380), legend=:topleft))
```

    100-yr MVP (P_ext <= 0.05, Nx = 2, K = 2000): B=0 -> N_min = 11, B=6.29 -> N_min = 38, B=12.3 -> N_min = 70

![](02_ecology_extinction_vortex_genetics_and_mvp_files/figure-commonmark/cell-7-output-2.png)

Finally, we run a Common Random Numbers vital-rate sensitivity and
elasticity analysis (`pva_elasticity`) on the $B = 6.29$
eco-evolutionary model to identify which levers most strongly reduce
extinction probability:

``` julia
el = pva_elasticity(eco_wild; n0=50, horizon=80, n_reps=600,
                    quasi_extinction_threshold=2, delta=0.08, rng=Xoshiro(19))
el_rows = [[el.parameters[i], el.baseline_values[i], el.extinction_sensitivity[i],
            el.extinction_elasticity[i], el.growth_sensitivity[i]]
           for i in eachindex(el.parameters)]
md_table(["Parameter", "Baseline", "dP_ext/dtheta", "Elasticity(P_ext)", "dr_s/dtheta"],
         el_rows; digits=3)
```

| Parameter | Baseline | dP_ext/dtheta | Elasticity(P_ext) | dr_s/dtheta |
|:---|---:|---:|---:|---:|
| `survival` | 0.713 | -8.747 | -16.277 | 0.817 |
| `fecundity` | 0.483 | -4.289 | -5.408 | 0.247 |
| `lethal_equivalents_survival` | 6.29 | 0.283 | 4.647 | -0.016 |
| `ne_nc_ratio` | 0.22 | -7.67 | -4.402 | 0.442 |

``` julia
bar_labels = [String(p) for p in el.parameters]
bar_vals = [isnan(v) ? 0.0 : v for v in el.extinction_elasticity]
p_el = bar(bar_labels, bar_vals; legend=false,
           color=[v < 0 ? :steelblue : :firebrick for v in bar_vals],
           xlabel="Parameter", ylabel="Extinction-risk elasticity",
           title="CRN extinction-risk elasticity (B = 6.29)", xrotation=20)
hline!(p_el, [0.0]; color=:black, lw=1)
png_figure(p_el)
```

![](02_ecology_extinction_vortex_genetics_and_mvp_files/figure-commonmark/cell-9-output-1.png)

Adult/stage survival exhibits the largest negative elasticity (highest
leverage to lower extinction risk), whereas diploid lethal equivalents
$B_s$ exerts positive elasticity, quantifying the value of combining
survival management with periodic genetic rescue.

See [Case Study
1](../01_ecology_dennis1991_grizzly_and_statespace_pva/01_ecology_dennis1991_grizzly_and_statespace_pva.qmd)
for count-based diffusion and state-space PVA, and [Case Study
3](../03_ecology_reintroduction_and_eradication_stopping/03_ecology_reintroduction_and_eradication_stopping.qmd)
for invasive eradication stopping and translocation decision analysis.
