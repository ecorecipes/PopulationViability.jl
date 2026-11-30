# Cross-Language Validation Suite for `PopulationViability.jl`

`PopulationViability.jl` validates its numerical estimators, closed-form hitting-time CDF,
Kalman-filter state-space MLE/REML, conservation genetics formulas, IUCN Criterion E logic,
and invasive eradication stopping rules against independent R and Python implementations:

- **R `popbio 2.8`** (`validation/popbio_marss_reference.R` ->
  `test/fixtures/validation/popbio_dennis_pva.json`, `popbio_stoch_growth.json`):
  - Exact Dennis, Munholland & Scott (1991) / Morris & Doak (2002) diffusion parameters and
    `countCDFxt` hitting-time CDFs on Yellowstone grizzly bears (1959–1997, 1959–1987, and
    unequal-interval subsampled counts) plus declining, growing, and zero-drift benchmarks.
  - Stage-structured dominant eigenvalue and stable stage distribution.
- **R `MARSS 3.11.10`** (`validation/popbio_marss_reference.R` ->
  `test/fixtures/validation/marss_statespace_pva.json`):
  - Dennis et al. (2006) state-space exponential growth Kalman-filter MLE (`tinitx = 0`,
    `V0 = 0`, BFGS) and Rauch–Tung–Striebel smoothed log-abundances and standard errors
    across Yellowstone grizzly bears (complete and missing census years), Serengeti African
    wild dogs (`wilddogs`, with historical missing years), and a synthetic high-observation-error
    series.
- **Python `NumPy 2.0.2` / `SciPy 1.13.1`** (`validation/scipy_pva_reference.py` ->
  `test/fixtures/validation/scipy_pva_genetics_stopping.json`):
  - Exact overflow-free Inverse-Gaussian CDF (including extreme negative-drift regime).
  - Exact Dennis et al. (2006) tridiagonal first-difference REML state-space estimates.
  - Wright–Fisher / Crow–Kimura effective population sizes, inbreeding trajectories,
    O'Grady et al. (2006) lethal equivalents, and genetic rescue.
  - Clopper–Pearson exact binomial confidence intervals, IUCN Criterion E classification,
    Regan et al. (2006) brute-force-verified optimal stopping rules, and Rout et al.
    (2009/2014) 2-state HMM filtering stopping rules.

`Pkg.test()` remains 100% pure Julia and reads only the provenance-stamped JSON fixtures
in `test/fixtures/validation/`.

## Regenerating Fixtures and Running Diff Report

```sh
Rscript validation/popbio_marss_reference.R
python validation/scipy_pva_reference.py
julia +1.13 --project validation/compare_all.jl
```
