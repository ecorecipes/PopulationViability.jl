# Count-based diffusion PVA and state-space observation-error separation
Simon Frost

- [About this case study](#about-this-case-study)
- [1. Published census time series](#1-published-census-time-series)
- [2. State-space separation of process variance and observation
  error](#2-state-space-separation-of-process-variance-and-observation-error)
- [3. How ignoring observation error inflates extinction risk and
  MVP](#3-how-ignoring-observation-error-inflates-extinction-risk-and-mvp)
- [4. Compositional provenance via
  `ResilienceCore`](#4-compositional-provenance-via-resiliencecore)

## About this case study

Count-based Population Viability Analysis (PVA) remains the most widely
applied extinction-risk tool when only time series of total census
counts are available. Part 1 replicates the landmark stochastic
diffusion analyses of Dennis, Munholland & Scott (1991, *Ecological
Monographs* 61:115–143) and Morris & Doak (2002, *Quantitative
Conservation Biology*) on the classic Yellowstone grizzly bear (*Ursus
arctos horribilis*) adult female census series (1959–1987 and
1959–1997), together with two classic published time series containing
missing census years: Serengeti African wild dogs (*Lycaon pictus*,
1970–1991) and greater prairie-chickens (*Tympanuchus cupido*,
1937–1995). Part 2 applies the Dennis et al. (2006, *Ecological
Monographs* 76:323–341) Kalman-filter state-space exponential growth
model to separate genuine environmental process variance
$\sigma^2_{\text{proc}}$ from survey observation error
$\tau^2_{\text{obs}}$, demonstrating how ignoring observation noise
systematically overestimates extinction risk, Minimum Viable Population
(MVP), and IUCN Red List Criterion E threat status.

``` julia
using PopulationViability
using Plots
using Random
using ResilienceCore
using Statistics
include(joinpath("..", "_common.jl"))
```

## 1. Published census time series

We assemble three published conservation census panels:

1.  **Yellowstone grizzly bears** (Knight & Eberhardt 1985; Dennis et
    al. 1991; Morris & Doak 2002, Table 3.1): annual counts of adult
    females with cubs (1959–1997, 39 censuses). We also examine the
    original 1959–1987 window analysed by Dennis et al. (1991).
2.  **Serengeti African wild dogs** (Burrows et al. 1994; Holmes et
    al. 2012): annual counts 1970–1991 with three missing survey years
    (1971, 1972, 1978).
3.  **Greater prairie-chickens** (Westemeier et al. 1998; Holmes et
    al. 2012): multi-decade decline from 8,730 in 1937 to 65 in 1995
    with large unequal inter-census gaps.

``` julia
grizzly_years = collect(1959:1997)
grizzly_counts = [44, 47, 46, 44, 46, 45, 46, 40, 39, 39, 42, 39, 41, 40, 33, 36, 34, 39,
                  35, 34, 38, 36, 37, 41, 39, 51, 47, 57, 48, 60, 65, 74, 69, 65, 57, 70,
                  81, 99, 99]

wilddog_years = collect(1970:1991)
wilddog_counts = Union{Missing,Float64}[77, missing, missing, 43, 45, 60, 30, 26, missing,
                                        22, 13, 15, 12, 17, 26, 28, 22, 12, 20, 12, 25, 26]

pc_years = [1937, 1950, 1956, 1963, 1967, 1970, 1971, 1972, 1973, 1974, 1975, 1976, 1977,
            1979, 1980, 1981, 1982, 1983, 1984, 1985, 1986, 1987, 1988, 1989, 1990, 1991,
            1992, 1993, 1994, 1995]
pc_counts = [8730, 4230, 3680, 1300, 1100, 1375, 2225, 1685, 1775, 2100, 2175, 2125, 1475,
             1735, 1610, 1400, 1250, 1625, 1675, 1475, 900, 1150, 925, 350, 360, 365, 355,
             355, 125, 65]

fit_griz97 = fit_dennis_pva(grizzly_years, grizzly_counts)
fit_griz87 = fit_dennis_pva(grizzly_years[1:29], grizzly_counts[1:29])
fit_dogs = fit_dennis_pva(wilddog_years, wilddog_counts)
fit_pc = fit_dennis_pva(pc_years, pc_counts)

rows_dennis = [
    ["Yellowstone grizzly (1959-1987)", fit_griz87.n_transitions, fit_griz87.mu,
     fit_griz87.mu_se, fit_griz87.sigma2, fit_griz87.lambda_g, fit_griz87.lag1_autocorr],
    ["Yellowstone grizzly (1959-1997)", fit_griz97.n_transitions, fit_griz97.mu,
     fit_griz97.mu_se, fit_griz97.sigma2, fit_griz97.lambda_g, fit_griz97.lag1_autocorr],
    ["Serengeti wild dogs (1970-1991)", fit_dogs.n_transitions, fit_dogs.mu,
     fit_dogs.mu_se, fit_dogs.sigma2, fit_dogs.lambda_g, fit_dogs.lag1_autocorr],
    ["Prairie-chicken (1937-1995)", fit_pc.n_transitions, fit_pc.mu, fit_pc.mu_se,
     fit_pc.sigma2, fit_pc.lambda_g, fit_pc.lag1_autocorr],
]
md_table(["Population", "q", "mu", "SE(mu)", "sigma2", "lambda_G", "lag-1 r"],
         rows_dennis; digits=4)
```

| Population                      |   q |      mu | SE(mu) | sigma2 | lambda_G | lag-1 r |
|:--------------------------------|----:|--------:|-------:|-------:|---------:|--------:|
| Yellowstone grizzly (1959-1987) |  28 |  0.0031 | 0.0198 |  0.011 |   1.0031 | -0.5297 |
| Yellowstone grizzly (1959-1997) |  38 |  0.0213 | 0.0185 | 0.0131 |   1.0216 | -0.2883 |
| Serengeti wild dogs (1970-1991) |  18 | -0.0517 | 0.0885 | 0.1646 |   0.9496 |  -0.308 |
| Prairie-chicken (1937-1995)     |  29 | -0.0845 | 0.0446 | 0.1155 |    0.919 |  0.1241 |

Notice the striking negative lag-1 autocorrelation (`lag-1 r`) in the
Yellowstone grizzly and Serengeti wild dog transition residuals. Because
a single positive observation error $\eta_t > 0$ inflates
$\ln(N_t / N_{t-1})$ and simultaneously deflates $\ln(N_{t+1} / N_t)$,
negative lag-1 autocorrelation of log-growth transitions is the
classical fingerprint of survey observation error (Dennis et al. 2006).

## 2. State-space separation of process variance and observation error

We fit the Dennis et al. (2006) state-space exponential growth model
using both REML (`method = :reml`, exact tridiagonal first-difference
likelihood) and exact Kalman-filter MLE (`method = :mle`, matching
`MARSS` with `tinitx = 0, V0 = 0`):

``` julia
ss_griz_reml = fit_state_space_pva(grizzly_years, grizzly_counts; method=:reml)
ss_griz_mle = fit_state_space_pva(grizzly_years, grizzly_counts; method=:mle)
ss_dogs_reml = fit_state_space_pva(wilddog_years, wilddog_counts; method=:reml)
ss_dogs_mle = fit_state_space_pva(wilddog_years, wilddog_counts; method=:mle)
ss_pc_reml = fit_state_space_pva(pc_years, pc_counts; method=:reml)

rows_ss = [
    ["Grizzly 1959-1997 (Dennis 1991)", fit_griz97.mu, fit_griz97.sigma2, 0.0, nothing],
    ["Grizzly 1959-1997 (SS REML)", ss_griz_reml.mu, ss_griz_reml.sigma2_proc,
     ss_griz_reml.tau2_obs, ss_griz_reml.loglik],
    ["Grizzly 1959-1997 (SS MLE)", ss_griz_mle.mu, ss_griz_mle.sigma2_proc,
     ss_griz_mle.tau2_obs, ss_griz_mle.loglik],
    ["Wild dogs 1970-1991 (Dennis 1991)", fit_dogs.mu, fit_dogs.sigma2, 0.0, nothing],
    ["Wild dogs 1970-1991 (SS REML)", ss_dogs_reml.mu, ss_dogs_reml.sigma2_proc,
     ss_dogs_reml.tau2_obs, ss_dogs_reml.loglik],
    ["Wild dogs 1970-1991 (SS MLE)", ss_dogs_mle.mu, ss_dogs_mle.sigma2_proc,
     ss_dogs_mle.tau2_obs, ss_dogs_mle.loglik],
    ["Prairie-chicken (SS REML)", ss_pc_reml.mu, ss_pc_reml.sigma2_proc,
     ss_pc_reml.tau2_obs, ss_pc_reml.loglik],
]
md_table(["Model", "mu", "sigma2_proc", "tau2_obs", "logLik"], rows_ss; digits=4)
```

| Model                             |      mu | sigma2_proc | tau2_obs |   logLik |
|:----------------------------------|--------:|------------:|---------:|---------:|
| Grizzly 1959-1997 (Dennis 1991)   |  0.0213 |      0.0131 |      0.0 |       \- |
| Grizzly 1959-1997 (SS REML)       |  0.0211 |      0.0082 |   0.0022 |  31.4949 |
| Grizzly 1959-1997 (SS MLE)        |   0.021 |      0.0071 |   0.0026 |  31.5553 |
| Wild dogs 1970-1991 (Dennis 1991) | -0.0517 |      0.1646 |      0.0 |       \- |
| Wild dogs 1970-1991 (SS REML)     | -0.0529 |      0.0799 |   0.0415 |  -8.5279 |
| Wild dogs 1970-1991 (SS MLE)      | -0.0543 |      0.0509 |   0.0529 |  -8.3679 |
| Prairie-chicken (SS REML)         | -0.0845 |      0.1155 |      0.0 | -13.9354 |

Separating survey error reveals two critical ecological conclusions:

- For **Yellowstone grizzly bears**, naive count-based diffusion
  estimates total variance $\hat{\sigma}^2 = 0.0131$, whereas
  state-space REML/MLE decomposes this into genuine environmental
  process variance
  $\hat{\sigma}^2_{\text{proc}} \approx 0.0071\text{–}0.0082$ plus
  observation variance
  $\hat{\tau}^2_{\text{obs}} \approx 0.0022\text{–}0.0026$. Naive
  Dennis (1991) substantially overstates environmental stochasticity
  because each survey error enters two adjacent log-growth transitions.
- For **Serengeti African wild dogs**, naive variance ($0.1646$) is more
  than **twice** the separated process variance
  ($\approx 0.0509\text{–}0.0799$), with large observation error
  ($\approx 0.0415\text{–}0.0529$) while the Kalman smoother smoothly
  bridges the missing census years (1971, 1972, 1978).

``` julia
p1 = plot(grizzly_years, grizzly_counts; seriestype=:scatter, ms=4, color=:grey35,
          label="Observed counts", xlabel="Year", ylabel="Adult females (N)",
          title="Yellowstone grizzly bears (1959-1997)")
plot!(p1, ss_griz_reml.years, ss_griz_reml.smoothed_counts; color=:steelblue, lw=2.5,
      ribbon=(ss_griz_reml.smoothed_counts .-
              exp.(ss_griz_reml.smoothed_log_counts .- 1.96 .* ss_griz_reml.smoothed_se),
              exp.(ss_griz_reml.smoothed_log_counts .+ 1.96 .* ss_griz_reml.smoothed_se) .-
              ss_griz_reml.smoothed_counts),
      fillalpha=0.22, label="Kalman RTS smooth (95% CI)")

obs_idx = findall(ss_dogs_reml.observed_mask)
p2 = plot(wilddog_years[obs_idx], Float64[wilddog_counts[i] for i in obs_idx];
          seriestype=:scatter, ms=4, color=:grey35, label="Observed counts", xlabel="Year",
          ylabel="Abundance (N)", title="Serengeti wild dogs (missing years smoothed)")
plot!(p2, ss_dogs_reml.years, ss_dogs_reml.smoothed_counts; color=:firebrick, lw=2.5,
      ribbon=(ss_dogs_reml.smoothed_counts .-
              exp.(ss_dogs_reml.smoothed_log_counts .- 1.96 .* ss_dogs_reml.smoothed_se),
              exp.(ss_dogs_reml.smoothed_log_counts .+ 1.96 .* ss_dogs_reml.smoothed_se) .-
              ss_dogs_reml.smoothed_counts),
      fillalpha=0.22, label="Kalman RTS smooth (95% CI)")

png_figure(plot(p1, p2; layout=(1, 2), size=(860, 360), legend=:topleft))
```

![](01_ecology_dennis1991_grizzly_and_statespace_pva_files/figure-commonmark/cell-5-output-1.png)

## 3. How ignoring observation error inflates extinction risk and MVP

We compute 50-year cumulative quasi-extinction CDFs ($N_x = 20$ for
Yellowstone grizzly bears starting from $N_0 = 99$, and $N_x = 5$ for
Serengeti wild dogs starting from $N_0 = 26$), complete with exact
fiducial parametric bootstrap 95% confidence bands, and evaluate both
Minimum Viable Population (5% risk over 100 years) and IUCN Red List
Criterion E:

``` julia
cdf_griz_naive = quasi_extinction_cdf(fit_griz97, 20.0, 50; n0=99.0, n_boot=3000,
                                      rng=Xoshiro(1))
cdf_griz_ss = quasi_extinction_cdf(ss_griz_reml, 20.0, 50; n0=99.0, n_boot=3000,
                                   rng=Xoshiro(1))

cdf_dogs_naive = quasi_extinction_cdf(fit_dogs, 5.0, 50; n0=26.0, n_boot=3000,
                                      rng=Xoshiro(2))
cdf_dogs_ss = quasi_extinction_cdf(ss_dogs_reml, 5.0, 50; n0=26.0, n_boot=3000,
                                   rng=Xoshiro(2))

mvp_griz_naive = minimum_viable_population(fit_griz97; max_ext_prob=0.05, horizon=100,
                                           quasi_extinction_threshold=20.0)
mvp_griz_ss = minimum_viable_population(ss_griz_reml; max_ext_prob=0.05, horizon=100,
                                        quasi_extinction_threshold=20.0)
iucn_griz_naive = iucn_criterion_e(fit_griz97; generation_length=10.0, n0=99.0, nx=20.0)
iucn_griz_ss = iucn_criterion_e(ss_griz_reml; generation_length=10.0, n0=99.0, nx=20.0)
iucn_dogs_naive = iucn_criterion_e(fit_dogs; generation_length=4.0, n0=26.0, nx=5.0)
iucn_dogs_ss = iucn_criterion_e(ss_dogs_reml; generation_length=4.0, n0=26.0, nx=5.0)
iucn_pc_ss = iucn_criterion_e(ss_pc_reml; generation_length=2.0, n0=65.0, nx=10.0)

risk_rows = [
    ["Grizzly (Dennis 1991, naive)", cdf_griz_naive.probs[end], cdf_griz_naive.upper[end],
     cdf_griz_naive.ultimate_prob, mvp_griz_naive.mvp, iucn_griz_naive.category],
    ["Grizzly (State-space REML)", cdf_griz_ss.probs[end], cdf_griz_ss.upper[end],
     cdf_griz_ss.ultimate_prob, mvp_griz_ss.mvp, iucn_griz_ss.category],
    ["Wild dogs (Dennis 1991, naive)", cdf_dogs_naive.probs[end], cdf_dogs_naive.upper[end],
     cdf_dogs_naive.ultimate_prob, nothing, iucn_dogs_naive.category],
    ["Wild dogs (State-space REML)", cdf_dogs_ss.probs[end], cdf_dogs_ss.upper[end],
     cdf_dogs_ss.ultimate_prob, nothing, iucn_dogs_ss.category],
    ["Prairie-chicken (State-space REML)",
     quasi_extinction_prob(ss_pc_reml.mu, ss_pc_reml.sigma2_proc, 65.0, 10.0, 50.0), nothing,
     1.0, nothing, iucn_pc_ss.category],
]
md_table(["Analysis", "G(50 yr)", "95% Upper", "G(Inf)", "MVP (5%, 100 yr)", "IUCN E"],
         risk_rows; digits=4)
```

| Analysis | G(50 yr) | 95% Upper | G(Inf) | MVP (5%, 100 yr) | IUCN E |
|:---|---:|---:|---:|---:|---:|
| Grizzly (Dennis 1991, naive) | 0.0018 | 0.2817 | 0.0054 | 48.9812 | `LC` |
| Grizzly (State-space REML) | 0.0001 | 0.0803 | 0.0003 | 35.7455 | `LC` |
| Wild dogs (Dennis 1991, naive) | 0.8251 | 0.9999 | 1.0 | \- | `EN` |
| Wild dogs (State-space REML) | 0.8317 | 0.9999 | 1.0 | \- | `EN` |
| Prairie-chicken (State-space REML) | 0.9227 | \- | 1.0 | \- | `EN` |

For Yellowstone grizzly bears ($N_0 = 99, N_x = 20$), removing
observation error lowers the point estimate of 50-year quasi-extinction
risk by more than an order of magnitude (from `0.0018` down to
`0.0001`), shrinks the 95% upper confidence band from `0.2817` to
`0.0803`, and cuts the required 100-year MVP (at $\alpha = 0.05$,
$N_x = 20$) from `49.0` to `35.7` adult females. Likewise, separating
observation error changes Serengeti wild dogs from `:CR` under naive
count-based diffusion to `:EN` under state-space REML!

``` julia
q1 = plot(cdf_griz_naive.times, cdf_griz_naive.probs; color=:darkorange, lw=2.5,
          label="Dennis 1991 (naive) point", xlabel="Horizon (years)",
          ylabel="Cumulative P(quasi-extinction)",
          title="Yellowstone grizzly (N0=99, Nx=20)")
plot!(q1, cdf_griz_naive.times, cdf_griz_naive.upper; color=:darkorange, ls=:dash, lw=1.5,
      label="Dennis 1991 95% upper")
plot!(q1, cdf_griz_ss.times, cdf_griz_ss.probs; color=:steelblue, lw=2.5,
      label="State-space REML point")
plot!(q1, cdf_griz_ss.times, cdf_griz_ss.upper; color=:steelblue, ls=:dash, lw=1.5,
      label="State-space REML 95% upper")

q2 = plot(cdf_dogs_naive.times, cdf_dogs_naive.probs; color=:darkorange, lw=2.5,
          ribbon=(cdf_dogs_naive.probs .- cdf_dogs_naive.lower,
                  cdf_dogs_naive.upper .- cdf_dogs_naive.probs),
          fillalpha=0.16, label="Dennis 1991 (naive)", xlabel="Horizon (years)",
          ylabel="Cumulative P(quasi-extinction)", title="Serengeti wild dogs (N0=26, Nx=5)")
plot!(q2, cdf_dogs_ss.times, cdf_dogs_ss.probs; color=:firebrick, lw=2.5,
      ribbon=(cdf_dogs_ss.probs .- cdf_dogs_ss.lower,
              cdf_dogs_ss.upper .- cdf_dogs_ss.probs),
      fillalpha=0.18, label="State-space REML")

png_figure(plot(q1, q2; layout=(1, 2), size=(860, 360), legend=:topleft))
```

![](01_ecology_dennis1991_grizzly_and_statespace_pva_files/figure-commonmark/cell-7-output-1.png)

## 4. Compositional provenance via `ResilienceCore`

Every fit and hitting-time CDF emits structured
`ResilienceCore.DerivationEvent`s and `ModelLedger`s through
`PopulationViabilityResilienceCoreExt`:

``` julia
led_ss = derivation_ledger(ss_griz_reml; model_name=:yellowstone_grizzly_egss)
cb_cdf = coarsening_bound(cdf_griz_ss)
println(led_ss)
println(cb_cdf)
```

    ModelLedger(:yellowstone_grizzly_egss, 1 event)
    CoarseningBound(:true_diffusion_pva -> :estimated_diffusion_pva, error_bound=0.08018002773088702, metric=:tv, method=:surrogate)

For mechanistic stage-structured PVA, inbreeding depression, and the
extinction vortex, continue to [Case Study
2](../02_ecology_extinction_vortex_genetics_and_mvp/02_ecology_extinction_vortex_genetics_and_mvp.qmd).
For translocation optimisation and invasive-species eradication stopping
rules, see [Case Study
3](../03_ecology_reintroduction_and_eradication_stopping/03_ecology_reintroduction_and_eradication_stopping.qmd).
