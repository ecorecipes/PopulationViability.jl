#!/usr/bin/env Rscript
# Generate cross-language reference fixtures for PopulationViability.jl using
# R popbio (Dennis 1991 / Morris & Doak 2002 countCDFxt & stoch.growth.rate)
# and R MARSS (Dennis et al. 2006 Kalman state-space exponential growth MLE).
#
# Usage:
#   Rscript validation/popbio_marss_reference.R

user_lib <- "/Users/lshsf3/Library/R/arm64/4.6/library"
if (dir.exists(user_lib)) {
  .libPaths(c(user_lib, .libPaths()))
}

suppressPackageStartupMessages({
  library(popbio)
  library(MARSS)
  library(jsonlite)
})

out_dir <- file.path("test", "fixtures", "validation")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# ------------------------------------------------------------------------------
# 1. Dennis et al. (1991) / Morris & Doak (2002) count-based diffusion PVA
# ------------------------------------------------------------------------------
data(grizzly)

# Exact Dennis 1991 unequal-interval regression formulas via lm(Y ~ X - 1)
fit_dennis_ref <- function(years, counts) {
  keep <- !is.na(counts)
  t_obs <- as.numeric(years[keep])
  n_obs <- as.numeric(counts[keep])
  q <- length(t_obs) - 1
  tau <- diff(t_obs)
  X <- sqrt(tau)
  Y <- log(n_obs[-1] / n_obs[-length(n_obs)]) / X
  mod <- lm(Y ~ X - 1)
  mu <- as.numeric(coef(mod)[1])
  rss <- sum(residuals(mod)^2)
  sigma2 <- rss / (q - 1)
  sigma2_mle <- rss / q
  tq <- t_obs[length(t_obs)] - t_obs[1]
  mu_se <- sqrt(sigma2 / tq)
  tcrit <- qt(0.975, df = q - 1)
  mu_ci <- c(mu - tcrit * mu_se, mu + tcrit * mu_se)
  sigma2_ci <- c((q - 1) * sigma2 / qchisq(0.975, df = q - 1),
                 (q - 1) * sigma2 / qchisq(0.025, df = q - 1))
  list(
    years = t_obs,
    counts = n_obs,
    mu = mu,
    mu_se = mu_se,
    mu_ci = mu_ci,
    sigma2 = sigma2,
    sigma2_mle = sigma2_mle,
    sigma2_ci = sigma2_ci,
    n_transitions = q,
    total_duration = tq
  )
}

griz_full <- fit_dennis_ref(grizzly$year, grizzly$N)
griz_1987 <- fit_dennis_ref(grizzly$year[1:29], grizzly$N[1:29])

# Unequal-interval subsampled grizzly series (omitting 6 census years)
drop_idx <- c(4, 9, 15, 22, 27, 33)
griz_gapped <- fit_dennis_ref(grizzly$year[-drop_idx], grizzly$N[-drop_idx])

set.seed(2026)
cdf_griz_nx20 <- countCDFxt(
  mu = griz_full$mu, sig2 = griz_full$sigma2,
  nt = griz_full$n_transitions, tq = griz_full$total_duration,
  Nc = tail(griz_full$counts, 1), Ne = 20, tmax = 50, Nboot = 4000, plot = FALSE
)
set.seed(2027)
cdf_griz_1987_nx20 <- countCDFxt(
  mu = griz_1987$mu, sig2 = griz_1987$sigma2,
  nt = griz_1987$n_transitions, tq = griz_1987$total_duration,
  Nc = tail(griz_1987$counts, 1), Ne = 20, tmax = 50, Nboot = 4000, plot = FALSE
)

# Morris & Doak synthetic declining and growing diffusion benchmarks
cdf_declining <- countCDFxt(
  mu = -0.05, sig2 = 0.04, nt = 20, tq = 20,
  Nc = 100, Ne = 10, tmax = 100, Nboot = 10, plot = FALSE
)
cdf_growing <- countCDFxt(
  mu = 0.03, sig2 = 0.06, nt = 20, tq = 20,
  Nc = 50, Ne = 10, tmax = 100, Nboot = 10, plot = FALSE
)
cdf_zero_drift <- countCDFxt(
  mu = 0.0, sig2 = 0.05, nt = 20, tq = 20,
  Nc = 50, Ne = 10, tmax = 100, Nboot = 10, plot = FALSE
)

dennis_fixture <- list(
  provenance = list(
    generator = "validation/popbio_marss_reference.R",
    r_version = R.version.string,
    popbio_version = as.character(packageVersion("popbio")),
    jsonlite_version = as.character(packageVersion("jsonlite"))
  ),
  grizzly_1959_1997 = c(griz_full, list(
    nx = 20,
    n0 = tail(griz_full$counts, 1),
    tmax = 50,
    Gbest = as.numeric(cdf_griz_nx20$Gbest),
    Glo = as.numeric(cdf_griz_nx20$Glo),
    Gup = as.numeric(cdf_griz_nx20$Gup)
  )),
  grizzly_1959_1987 = c(griz_1987, list(
    nx = 20,
    n0 = tail(griz_1987$counts, 1),
    tmax = 50,
    Gbest = as.numeric(cdf_griz_1987_nx20$Gbest),
    Glo = as.numeric(cdf_griz_1987_nx20$Glo),
    Gup = as.numeric(cdf_griz_1987_nx20$Gup)
  )),
  grizzly_unequal_intervals = griz_gapped,
  benchmarks = list(
    declining = list(
      mu = -0.05, sigma2 = 0.04, n0 = 100, nx = 10, tmax = 100,
      Gbest = as.numeric(cdf_declining$Gbest)
    ),
    growing = list(
      mu = 0.03, sigma2 = 0.06, n0 = 50, nx = 10, tmax = 100,
      Gbest = as.numeric(cdf_growing$Gbest)
    ),
    zero_drift = list(
      mu = 0.0, sigma2 = 0.05, n0 = 50, nx = 10, tmax = 100,
      Gbest = as.numeric(cdf_zero_drift$Gbest)
    )
  )
)

write_json(dennis_fixture, file.path(out_dir, "popbio_dennis_pva.json"),
           auto_unbox = TRUE, digits = 12, pretty = TRUE)

# ------------------------------------------------------------------------------
# 2. MARSS 3.11.10 State-Space Exponential Growth MLE (tinitx = 0, V0 = 0)
# ------------------------------------------------------------------------------
fit_marss_egss <- function(years, counts) {
  y <- log(as.numeric(counts))
  m <- MARSS(
    y,
    model = list(
      B = matrix(1), U = matrix("u"), Q = matrix("q"),
      Z = matrix(1), A = matrix(0), R = matrix("r"),
      x0 = matrix("x0"), V0 = matrix(0), tinitx = 0
    ),
    method = "BFGS",
    silent = TRUE
  )
  cf <- coef(m, type = "vector")
  list(
    years = as.numeric(years),
    counts = ifelse(is.na(counts), NA, as.numeric(counts)),
    mu = unname(cf["U.u"]),
    sigma2_proc = unname(cf["Q.q"]),
    tau2_obs = unname(cf["R.r"]),
    x0 = unname(cf["x0.x0"]),
    logLik = as.numeric(m$logLik),
    smoothed_log_counts = as.numeric(m$states),
    smoothed_se = as.numeric(m$states.se)
  )
}

data(wilddogs)
griz_counts_miss <- grizzly$N
griz_counts_miss[c(5, 12, 20, 28)] <- NA

# Synthetic high-observation-error declining series
set.seed(42)
T_syn <- 40
x_true <- numeric(T_syn)
x_true[1] <- log(200)
for (t in 2:T_syn) {
  x_true[t] <- x_true[t - 1] - 0.02 + rnorm(1, 0, sqrt(0.005))
}
y_noisy <- x_true + rnorm(T_syn, 0, sqrt(0.04))
counts_noisy <- exp(y_noisy)

marss_fixture <- list(
  provenance = list(
    generator = "validation/popbio_marss_reference.R",
    r_version = R.version.string,
    marss_version = as.character(packageVersion("MARSS")),
    jsonlite_version = as.character(packageVersion("jsonlite"))
  ),
  grizzly_complete = fit_marss_egss(grizzly$year, grizzly$N),
  grizzly_missing = fit_marss_egss(grizzly$year, griz_counts_miss),
  wilddogs = fit_marss_egss(wilddogs[, "Year"], wilddogs[, "Count"]),
  synthetic_high_obs_error = fit_marss_egss(1:T_syn, counts_noisy)
)

write_json(marss_fixture, file.path(out_dir, "marss_statespace_pva.json"),
           auto_unbox = TRUE, digits = 12, pretty = TRUE, na = "null")

# ------------------------------------------------------------------------------
# 3. popbio::stoch.growth.rate stage-structured benchmark
# ------------------------------------------------------------------------------
set.seed(123)
U_good <- matrix(c(0.0, 0.0, 0.0,
                   0.55, 0.25, 0.0,
                   0.0, 0.50, 0.80), nrow = 3, byrow = TRUE)
F_good <- matrix(c(0.0, 0.0, 2.2,
                   0.0, 0.0, 0.0,
                   0.0, 0.0, 0.0), nrow = 3, byrow = TRUE)
U_bad <- matrix(c(0.0, 0.0, 0.0,
                  0.45, 0.20, 0.0,
                  0.0, 0.42, 0.72), nrow = 3, byrow = TRUE)
F_bad <- matrix(c(0.0, 0.0, 1.4,
                  0.0, 0.0, 0.0,
                  0.0, 0.0, 0.0), nrow = 3, byrow = TRUE)
A_good <- U_good + F_good
A_bad <- U_bad + F_bad
A_mean <- 0.5 * (A_good + A_bad)
sgr_res <- stoch.growth.rate(list(A_good, A_bad), maxt = 50000, verbose = FALSE)

data(whale)
whale_lambda <- lambda(whale)
whale_ssd <- stable.stage(whale)

stoch_fixture <- list(
  provenance = list(
    generator = "validation/popbio_marss_reference.R",
    r_version = R.version.string,
    popbio_version = as.character(packageVersion("popbio"))
  ),
  three_stage_mean = list(
    U_mean = 0.5 * (U_good + U_bad),
    F_mean = 0.5 * (F_good + F_bad),
    lambda_mean = lambda(A_mean),
    ssd_mean = as.numeric(stable.stage(A_mean)),
    stoch_log_lambda_approx = as.numeric(sgr_res$approx),
    stoch_log_lambda_sim = as.numeric(sgr_res$sim),
    stoch_log_lambda_ci = as.numeric(sgr_res$sim.CI)
  ),
  whale = list(
    A = unname(whale),
    lambda = whale_lambda,
    stable_stage = as.numeric(whale_ssd)
  )
)

write_json(stoch_fixture, file.path(out_dir, "popbio_stoch_growth.json"),
           auto_unbox = TRUE, digits = 12, pretty = TRUE)

cat("Wrote R popbio/MARSS fixtures to", out_dir, "\n")
