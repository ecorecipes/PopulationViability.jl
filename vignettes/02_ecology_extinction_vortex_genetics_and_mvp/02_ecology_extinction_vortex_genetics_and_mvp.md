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
equivalents $2B \approx 6.29$ (haploid $B = 3.145$) for juvenile
survival to sexual maturity and $2B \approx 12.3$ (haploid $B = 6.15$)
across total lifetime fitness — create a potent feedback loop between
small population size, pedigree inbreeding accumulation, reduced vital
rates, and accelerated extinction: the **extinction vortex** (Gilpin &
Soulé 1986). Conversely, Frankham (2015, *Molecular Ecology*
24:2610–2618) showed that introducing small numbers of unrelated
migrants (**assisted gene flow / genetic rescue**) dramatically restores
viability.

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
$F_{15} = 1 - (1 - 1/50)^{15} \approx 0.261$. Under the
Morton–Crow–Muller survival model $w(F) = \exp(-B F)$ with haploid
lethal equivalents $B = (2B)/2$ (matching `src/genetics.jl`, where
`haploid_lethal_equivalents(LETHAL_EQUIVALENTS_JUVENILE) == 3.145` is
the default), O’Grady et al.’s diploid juvenile load $2B = 6.29$
($B = 3.145$) reduces juvenile survival to
$\exp(-3.145 \times 0.261) \approx 0.440$ of the outbred baseline, while
total lifetime load $2B = 12.3$ ($B = 6.15$) reduces lifetime fitness to
$\exp(-6.15 \times 0.261) \approx 0.200$:

``` julia
B_juv = haploid_lethal_equivalents(LETHAL_EQUIVALENTS_JUVENILE) # 3.145 (diploid 2B = 6.29)
B_tot = haploid_lethal_equivalents(LETHAL_EQUIVALENTS_TOTAL)    # 6.15  (diploid 2B = 12.3)
traj_25 = inbreeding_trajectory(25.0, 15)
w_juv = inbreeding_depression_factor(traj_25.F[end], B_juv)
w_tot = inbreeding_depression_factor(traj_25.F[end], B_tot)
gr_20 = genetic_rescue_effect(traj_25.F[end], 0.20; B=B_juv)
gr_20_out = genetic_rescue_effect(traj_25.F[end], 0.20; B=B_juv,
                                  outbreeding_penalty=0.15)

gen_rows = [
    ["Inbred baseline (gen 15, Ne=25)", traj_25.F[end], w_juv, w_tot],
    ["Single rescue pulse (m=0.20, no outbreeding)", gr_20.F_after, gr_20.fitness_after,
     inbreeding_depression_factor(gr_20.F_after, B_tot)],
    ["Single rescue pulse (m=0.20, 15% F1 penalty)", gr_20_out.F_after,
     gr_20_out.fitness_after,
     (1 - 2 * 0.2 * 0.8 * 0.15) *
     inbreeding_depression_factor(gr_20_out.F_after, B_tot)],
]
md_table(["Genetic state", "Inbreeding F", "Juvenile w(F) [B=3.145]",
          "Lifetime w(F) [B=6.15]"], gen_rows; digits=3)
```

| Genetic state | Inbreeding F | Juvenile w(F) \[B=3.145\] | Lifetime w(F) \[B=6.15\] |
|:---|---:|---:|---:|
| Inbred baseline (gen 15, Ne=25) | 0.261 | 0.439 | 0.2 |
| Single rescue pulse (m=0.20, no outbreeding) | 0.167 | 0.591 | 0.357 |
| Single rescue pulse (m=0.20, 15% F1 penalty) | 0.167 | 0.562 | 0.34 |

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

# Lift MPM across four haploid lethal-equivalent scenarios (Morton-Crow-Muller B = (2B)/2)
B_scenarios = [
    ("B = 0 (demography only)", 0.0, 0.0),
    ("B = 3.145 (2B = 6.29, wild juvenile)", B_juv, 0.0),
    ("B = 6.15 (2B = 12.3, total lifetime)", B_juv, B_tot - B_juv),
    ("B = 12.3 (2B = 24.6, extreme stress)", B_tot, B_tot),
]
B_labels = first.(B_scenarios)

pva_models = [stage_pva_from_mpm(mpm;
                                 eco_evo=true,
                                 lethal_equivalents_survival=bs,
                                 lethal_equivalents_fecundity=bf,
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
                                 allee_type=:strong) for (_, bs, bf) in B_scenarios]

pva_runs = [simulate_pva(m; n0=50, horizon=100, n_reps=800,
                         quasi_extinction_threshold=2, rng=Xoshiro(2026))
            for m in pva_models]
iucn_runs = [iucn_criterion_e(r; generation_length=gen_len) for r in pva_runs]

vortex_rows = map(1:4) do i
    r = pva_runs[i]
    ic = iucn_runs[i]
    f_end = r.mean_inbreeding === nothing ? 0.0 : r.mean_inbreeding[end]
    return Any[B_labels[i], ic.prob_cr, ic.prob_en, r.final_extinction_prob,
               isnan(r.mean_time_to_extinction) ? nothing : r.mean_time_to_extinction,
               isnan(f_end) ? nothing : f_end, r.mean_abundance[end], ic.category]
end
println("MPM deterministic lambda_0 = ", round(lam0; digits=4),
        ", cohort generation time G = ", round(gen_len; digits=2), " yr",
        " (IUCN E windows: T_CR = ", round(iucn_runs[1].horizon_cr; digits=1),
        " yr, T_EN = ", round(iucn_runs[1].horizon_en; digits=1), " yr, T_VU = 100 yr)")
md_table(["Scenario", "`P_ext(T_CR)`", "`P_ext(T_EN)`", "`P_ext(100 yr)`", "Mean T_ext",
          "Final mean F", "Final mean N", "IUCN E"], vortex_rows; digits=3)
```

    MPM deterministic lambda_0 = 1.1994, cohort generation time G = 7.53 yr (IUCN E windows: T_CR = 22.6 yr, T_EN = 37.7 yr, T_VU = 100 yr)

| Scenario | `P_ext(T_CR)` | `P_ext(T_EN)` | `P_ext(100 yr)` | Mean T_ext | Final mean F | Final mean N | IUCN E |
|:---|---:|---:|---:|---:|---:|---:|---:|
| B = 0 (demography only) | 0.0 | 0.0 | 0.0 | \- | 0.159 | 225.33 | `LC` |
| B = 3.145 (2B = 6.29, wild juvenile) | 0.0 | 0.0 | 0.009 | 81.714 | 0.224 | 101.641 | `LC` |
| B = 6.15 (2B = 12.3, total lifetime) | 0.0 | 0.008 | 0.774 | 82.919 | 0.618 | 2.661 | `VU` |
| B = 12.3 (2B = 24.6, extreme stress) | 0.008 | 0.166 | 1.0 | 47.975 | 0.963 | 0.0 | `VU` |

Even with a healthy deterministic low-density growth rate ($\lambda_0 =$
1.2) and $K = 250$, coupling O’Grady et al.’s total lifetime genetic
load ($B = 6.15$, diploid $2B = 12.3$) and an extreme stress load
($B = 12.3$, diploid $2B = 24.6$) transforms an apparently secure `:LC`
population (`P_ext(100 yr)` = 0.0) into a severe extinction vortex
(`P_ext(100 yr)` = 0.774 to 1.0).

Notice why both the $B = 6.15$ and $B = 12.3$ scenarios are classified
as `:VU` rather than `:EN` or `:CR` under IUCN Red List Criterion E
(v3.1). With cohort generation length $G =$ 7.53 yr, Criterion E
evaluates Critically Endangered ($P_{\text{ext}} \ge 0.50$) within
$T_{\text{CR}} = \min(100, \max(10, 3G)) =$ 22.6 yr, Endangered
($P_{\text{ext}} \ge 0.20$) within
$T_{\text{EN}} = \min(100, \max(20, 5G)) =$ 37.7 yr, and Vulnerable
($P_{\text{ext}} \ge 0.10$) within 100 yr. Because this population
starts outbred ($F_0 = 0$) at $N_0 = 50$ with positive growth
($\lambda_0 \approx 1.20$), inbreeding takes several generations to
build up before triggering collapse (mean $T_{\text{ext}} =$ 48.0 yr for
$B = 12.3$). Cumulative extinction probability at $T_{\text{EN}}$ is
therefore only 0.008 ($B = 6.15$) and 0.166 ($B = 12.3$) — both below
the 0.20 `:EN` threshold — so Criterion E assigns `:VU` despite
near-certain extinction within 100 years.

## 3. Assisted gene flow, Minimum Viable Population, and vital-rate elasticity

We now test whether introducing 6 unrelated adults every 15 years
(`assisted_gene_flow`) breaks the total-lifetime ($B = 6.15$, diploid
$2B = 12.3$) extinction vortex, and compare 100-year Minimum Viable
Population ($\alpha = 0.05$, raised to carrying capacity $K = 2000$ so
the habitat ceiling does not cap large initial sizes) across $B = 0$,
$B = 3.145$, and $B = 6.15$:

``` julia
eco_wild = pva_models[3] # B = 6.15 total lifetime haploid load (2B = 12.3)
agf_clean = assisted_gene_flow(eco_wild; n0=50, horizon=100,
                               migrant_times=[15, 30, 45, 60, 75], n_migrants=6,
                               migrant_stage=3, outbreeding_penalty=0.0, n_reps=1200,
                               quasi_extinction_threshold=2, rng=Xoshiro(2026))
agf_out = assisted_gene_flow(eco_wild; n0=50, horizon=100,
                             migrant_times=[15, 30, 45, 60, 75], n_migrants=6,
                             migrant_stage=3, outbreeding_penalty=0.15, n_reps=1200,
                             quasi_extinction_threshold=2, rng=Xoshiro(2026))

# MVP comparison at K = 2000 so carrying-capacity ceiling does not cap large populations
m_mvp_demo = stage_pva_from_mpm(mpm; eco_evo=true, lethal_equivalents_survival=0.0,
                                ne_nc_ratio=0.22, affected_survival_stages=[1],
                                env_sd_survival=0.14, env_sd_fecundity=0.16, env_corr=0.4,
                                catastrophe_prob=0.02, catastrophe_survival_mult=0.65,
                                catastrophe_fecundity_mult=0.50,
                                density_dependence=:ricker, carrying_capacity=2000.0,
                                allee_threshold=5.0, allee_type=:strong)
m_mvp_juv = stage_pva_from_mpm(mpm; eco_evo=true,
                               lethal_equivalents_survival=B_juv,
                               ne_nc_ratio=0.22, affected_survival_stages=[1],
                               env_sd_survival=0.14, env_sd_fecundity=0.16, env_corr=0.4,
                               catastrophe_prob=0.02, catastrophe_survival_mult=0.65,
                               catastrophe_fecundity_mult=0.50,
                               density_dependence=:ricker, carrying_capacity=2000.0,
                               allee_threshold=5.0, allee_type=:strong)
m_mvp_tot = stage_pva_from_mpm(mpm; eco_evo=true,
                               lethal_equivalents_survival=B_juv,
                               lethal_equivalents_fecundity=B_tot - B_juv,
                               ne_nc_ratio=0.22, affected_survival_stages=[1],
                               env_sd_survival=0.14, env_sd_fecundity=0.16, env_corr=0.4,
                               catastrophe_prob=0.02, catastrophe_survival_mult=0.65,
                               catastrophe_fecundity_mult=0.50,
                               density_dependence=:ricker, carrying_capacity=2000.0,
                               allee_threshold=5.0, allee_type=:strong)
mvp_demo = minimum_viable_population(m_mvp_demo; max_ext_prob=0.05, horizon=100,
                                     quasi_extinction_threshold=2, n_reps=400, n_max=400,
                                     seed=7)
mvp_juv = minimum_viable_population(m_mvp_juv; max_ext_prob=0.05, horizon=100,
                                    quasi_extinction_threshold=2, n_reps=400, n_max=500,
                                    seed=7)
mvp_tot = minimum_viable_population(m_mvp_tot; max_ext_prob=0.05, horizon=100,
                                    quasi_extinction_threshold=2, n_reps=400, n_max=500,
                                    seed=7)

agf_rows = [
    ["Isolated population (B=6.15)", agf_clean.baseline.final_extinction_prob,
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
| Isolated population (B=6.15) | 0.776 | 0.613 | 2.734 |
| Assisted gene flow (6 adults / 15 yr, no penalty) | 0.175 | 0.347 | 24.122 |
| Assisted gene flow (6 adults / 15 yr, 15% F1 penalty) | 0.172 | 0.349 | 24.216 |

Assisted gene flow cuts 100-year extinction probability from 0.776 to
0.175 without an $F_1$ outbreeding penalty and 0.172 with a 15% $F_1$
penalty (any slight difference between the two AGF rows is within Monte
Carlo sampling error at 1,200 replicates, $\text{SE} \approx 0.012$).
Notice also why the 100-year MVP below ($N_{\min} =$ 11 for $B = 0$, 22
for $B = 3.145$, and 35 for $B = 6.15$) is smaller than $N_0 = 50$ even
though $N_0 = 50$ suffered 0.774 extinction above: the MVP models raise
carrying capacity from $K = 250$ to $K = 2000$, allowing the growing
population ($\lambda_0 \approx 1.20$) to expand rapidly to large $N_e$
before inbreeding accumulates.

``` julia
println("100-yr MVP (P_ext <= 0.05, Nx = 2, K = 2000): ",
        "B=0 -> N_min = ", Int(mvp_demo.mvp),
        ", B=3.145 -> N_min = ", Int(mvp_juv.mvp),
        ", B=6.15 -> N_min = ", Int(mvp_tot.mvp))

# Plot extinction-vortex curves + genetic rescue alongside inbreeding trajectories
cols = [:steelblue, :teal, :darkorange, :firebrick]
v1 = plot(; xlabel="Year", ylabel="Cumulative P(quasi-extinction)",
          title="Extinction vortex & genetic rescue (N0=50)", ylims=(0, 1))
for i in 1:4
    plot!(v1, pva_runs[i].times, pva_runs[i].extinction_prob; color=cols[i], lw=2.2,
          label=B_labels[i])
end
plot!(v1, agf_clean.rescued.times, agf_clean.rescued.extinction_prob; color=:forestgreen,
      lw=2.5, ls=:dash, label="B=6.15 + AGF (6 / 15 yr)")

v2 = plot(; xlabel="Year", ylabel="Mean inbreeding coefficient F(t)",
          title="Inbreeding accumulation vs genetic rescue", ylims=(0, 0.75))
plot!(v2, agf_clean.baseline.times, agf_clean.baseline.mean_inbreeding; color=:darkorange,
      lw=2.5, label="Isolated (B=6.15)")
plot!(v2, agf_clean.rescued.times, agf_clean.rescued.mean_inbreeding; color=:forestgreen,
      lw=2.5, label="AGF (6 adults / 15 yr)")
plot!(v2, agf_out.rescued.times, agf_out.rescued.mean_inbreeding; color=:purple, lw=2.0,
      ls=:dot, label="AGF + 15% outbreeding penalty")

png_figure(plot(v1, v2; layout=(1, 2), size=(880, 380), legend=:topleft))
```

    100-yr MVP (P_ext <= 0.05, Nx = 2, K = 2000): B=0 -> N_min = 11, B=3.145 -> N_min = 22, B=6.15 -> N_min = 35

![](02_ecology_extinction_vortex_genetics_and_mvp_files/figure-commonmark/cell-7-output-2.png)

Finally, we run a Common Random Numbers vital-rate sensitivity and
elasticity analysis (`pva_elasticity`) on the $B = 6.15$ (diploid
$2B = 12.3$) eco-evolutionary model to identify which levers most
strongly reduce extinction probability:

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
| `survival` | 0.713 | -8.732 | -19.775 | 0.84 |
| `fecundity` | 0.483 | -3.75 | -5.754 | 0.234 |
| `lethal_equivalents_survival` | 3.145 | 0.291 | 2.91 | -0.017 |
| `lethal_equivalents_fecundity` | 3.005 | 0.312 | 2.976 | -0.016 |
| `ne_nc_ratio` | 0.22 | -6.818 | -4.762 | 0.429 |

``` julia
bar_labels = [String(p) for p in el.parameters]
bar_vals = [isnan(v) ? 0.0 : v for v in el.extinction_elasticity]
p_el = bar(bar_labels, bar_vals; legend=false,
           color=[v < 0 ? :steelblue : :firebrick for v in bar_vals],
           xlabel="Parameter", ylabel="Extinction-risk elasticity",
           title="CRN extinction-risk elasticity (B = 6.15)", xrotation=20)
hline!(p_el, [0.0]; color=:black, lw=1)
png_figure(p_el)
```

![](02_ecology_extinction_vortex_genetics_and_mvp_files/figure-commonmark/cell-9-output-1.png)

Adult/stage survival exhibits the largest negative elasticity (highest
leverage to lower extinction risk), whereas haploid lethal equivalents
$B_s$ exerts positive elasticity, quantifying the value of combining
survival management with periodic genetic rescue.

See [Case Study
1](../01_ecology_dennis1991_grizzly_and_statespace_pva/01_ecology_dennis1991_grizzly_and_statespace_pva.qmd)
for count-based diffusion and state-space PVA, and [Case Study
3](../03_ecology_reintroduction_and_eradication_stopping/03_ecology_reintroduction_and_eradication_stopping.qmd)
for invasive eradication stopping and translocation decision analysis.
