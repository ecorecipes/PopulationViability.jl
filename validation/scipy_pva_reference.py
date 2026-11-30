#!/usr/bin/env python3
"""
Generate cross-language reference fixtures for PopulationViability.jl using
NumPy and SciPy:
  1. Overflow-free Inverse-Gaussian / Brownian hitting-time CDF
  2. Dennis et al. (2006) REML state-space exponential growth model
  3. Wright-Fisher / Crow-Kimura Ne, inbreeding trajectories, O'Grady lethal equivalents,
     and genetic rescue
  4. Exact Clopper-Pearson binomial confidence intervals
  5. IUCN Red List Criterion E classification across generation lengths
  6. Regan et al. (2006) discounted & undiscounted optimal eradication stopping rules
  7. Rout et al. (2009/2014) Bayesian HMM eradication stopping rules

Usage:
  python validation/scipy_pva_reference.py
"""

import json
import math
from pathlib import Path
import numpy as np
import scipy
from scipy import optimize, special, stats


def quasi_extinction_prob_exact(mu: float, sigma2: float, n0: float, nx: float, t: float) -> float:
    d = math.log(n0 / nx)
    if d <= 0.0:
        return 1.0
    if t == 0.0:
        return 0.0
    if sigma2 == 0.0:
        if mu < 0.0:
            return 1.0 if t >= -d / mu else 0.0
        return 0.0
    if math.isinf(t):
        return 1.0 if mu <= 0.0 else math.exp(-2.0 * mu * d / sigma2)
    denom = math.sqrt(sigma2 * t)
    z1 = (-d - mu * t) / denom
    z2 = (-d + mu * t) / denom
    term1 = float(stats.norm.cdf(z1))
    if z2 <= 0.0:
        term2 = 0.5 * math.exp(-0.5 * z1 * z1) * float(special.erfcx(-z2 / math.sqrt(2.0)))
    else:
        term2 = math.exp(-2.0 * mu * d / sigma2) * float(stats.norm.cdf(z2))
    return max(0.0, min(1.0, term1 + term2))


def fit_dennis2006_reml(years, counts):
    """Exact Dennis et al. (2006) / Humbert et al. (2009) REML on first differences."""
    t_obs = np.array([y for y, c in zip(years, counts) if c is not None], dtype=float)
    y_obs = np.log(np.array([c for c in counts if c is not None], dtype=float))
    delta = np.diff(t_obs)
    W = np.diff(y_obs)
    q = len(W)
    df = q - 1

    def eval_omega(omega: float):
        s2 = 1.0 - omega
        t2 = omega
        C = np.diag(s2 * delta + 2.0 * t2)
        if q > 1:
            off = -t2 * np.ones(q - 1)
            C += np.diag(off, 1) + np.diag(off, -1)
        sign, logdet = np.linalg.slogdet(C)
        if sign <= 0:
            return -np.inf, 0.0, np.nan, 0.0
        Cinv_d = np.linalg.solve(C, delta)
        Cinv_W = np.linalg.solve(C, W)
        dCd = float(delta @ Cinv_d)
        mu = float(delta @ Cinv_W) / dCd
        resid = W - mu * delta
        Q = float(resid @ np.linalg.solve(C, resid))
        s = Q / df
        ll = -0.5 * (df * math.log(2.0 * math.pi) + logdet + math.log(dCd) + df * math.log(s) + df)
        return ll, mu, s, dCd

    grid = np.linspace(0.0, 1.0, 101)
    vals = [-eval_omega(float(w))[0] for w in grid]
    idx = int(np.argmin(vals))
    lo = 0.0 if idx == 0 else float(grid[idx - 1])
    hi = 1.0 if idx == len(grid) - 1 else float(grid[idx + 1])
    res = optimize.minimize_scalar(lambda w: -eval_omega(float(w))[0], bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
    candidates = [0.0, 1.0, float(res.x)]
    best_w = max(candidates, key=lambda w: eval_omega(w)[0])
    ll, mu, s, dCd = eval_omega(best_w)
    return {
        "years": [float(x) for x in years],
        "counts": [None if c is None else float(c) for c in counts],
        "mu": float(mu),
        "mu_se": float(math.sqrt(s / dCd)),
        "sigma2_proc": float(s * (1.0 - best_w)),
        "tau2_obs": float(s * best_w),
        "reml_loglik": float(ll),
    }


def regan_brute_force(p0, pd, Cs, Ce, discount=0.0, max_n=500):
    delta = 1.0 / (1.0 + discount)
    q = 1.0 - pd
    costs = []
    for n in range(max_n + 1):
        survey_c = sum((delta ** k) * (p0 * (q ** k) + (1.0 - p0)) * Cs for k in range(n))
        escape_c = (delta ** n) * p0 * (q ** n) * Ce
        costs.append((survey_c + escape_c, survey_c, escape_c))
    n_star = int(np.argmin([c[0] for c in costs]))
    num = p0 * (q ** n_star)
    b_star_post = num / (num + (1.0 - p0))
    return {
        "prior_extant": p0,
        "p_detect": pd,
        "survey_cost": Cs,
        "damage_cost": Ce,
        "discount": discount,
        "optimal_surveys": n_star,
        "expected_total_cost": costs[n_star][0],
        "expected_survey_cost": costs[n_star][1],
        "expected_escape_cost": costs[n_star][2],
        "posterior_extant_at_stop": b_star_post,
        "posterior_eradicated_at_stop": 1.0 - b_star_post,
    }


def rout_hmm_reference(p0, pd, p_persist, target_conf=0.95):
    """Direct 2-state HMM filtering matrix verification in FinStoch."""
    # State 0 = absent, State 1 = extant
    T = np.array([
        [1.0, 1.0 - p_persist],
        [0.0, p_persist],
    ])
    E0 = np.diag([1.0, 1.0 - pd])
    b = np.array([1.0 - p0, p0], dtype=float)
    erad_curve = [float(b[0])]
    n_req = 0
    while b[0] < target_conf:
        b = E0 @ (T @ b)
        b = b / b.sum()
        n_req += 1
        erad_curve.append(float(b[0]))
    return {
        "prior_extant": p0,
        "p_detect": pd,
        "p_persist": p_persist,
        "target_confidence": target_conf,
        "required_surveys": n_req,
        "posterior_eradicated_at_stop": float(b[0]),
        "posterior_extant_at_stop": float(b[1]),
        "posterior_eradicated_curve": erad_curve,
    }


def main():
    out_dir = Path("test/fixtures/validation")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Hitting-time CDF including extreme negative-drift overflow regime
    cdf_cases = [
        {"name": "moderate_decline", "mu": -0.04, "sigma2": 0.03, "n0": 80.0, "nx": 10.0, "times": [1, 5, 10, 25, 50, 100]},
        {"name": "positive_drift", "mu": 0.025, "sigma2": 0.05, "n0": 60.0, "nx": 15.0, "times": [1, 5, 10, 25, 50, 100]},
        {"name": "extreme_negative_drift_no_overflow", "mu": -0.5, "sigma2": 0.01, "n0": 1000.0, "nx": 1.0, "times": [5, 10, 12, 14, 15, 20]},
        {"name": "zero_variance_deterministic", "mu": -0.1, "sigma2": 0.0, "n0": 100.0, "nx": 10.0, "times": [10, 23, 24, 30]},
    ]
    for case in cdf_cases:
        case["probs"] = [
            quasi_extinction_prob_exact(case["mu"], case["sigma2"], case["n0"], case["nx"], float(t))
            for t in case["times"]
        ]
        case["ultimate_prob"] = quasi_extinction_prob_exact(case["mu"], case["sigma2"], case["n0"], case["nx"], math.inf)

    # 2. Dennis et al. (2006) REML on grizzly complete & missing
    grizzly_years = list(range(1959, 1998))
    grizzly_counts = [
        44, 47, 46, 44, 46, 45, 46, 40, 39, 39, 42, 39, 41, 40, 33, 36, 34, 39, 35, 34,
        38, 36, 37, 41, 39, 51, 47, 57, 48, 60, 65, 74, 69, 65, 57, 70, 81, 99, 99,
    ]
    grizzly_miss = [None if i in (4, 11, 19, 27) else c for i, c in enumerate(grizzly_counts)]
    reml_cases = {
        "grizzly_complete": fit_dennis2006_reml(grizzly_years, grizzly_counts),
        "grizzly_missing": fit_dennis2006_reml(grizzly_years, grizzly_miss),
    }

    # 3. Conservation genetics
    ne_series = [40.0, 20.0, 10.0, 25.0, 50.0, 30.0]
    F_traj = [0.05]
    for ne in ne_series:
        F_traj.append(F_traj[-1] + (1.0 - F_traj[-1]) / (2.0 * ne))
    genetics_ref = {
        "sex_ratio": [
            {"n_males": 10, "n_females": 40, "ne": 4.0 * 10 * 40 / (10 + 40)},
            {"n_males": 25, "n_females": 25, "ne": 4.0 * 25 * 25 / (25 + 25)},
            {"n_males": 2, "n_females": 98, "ne": 4.0 * 2 * 98 / (2 + 98)},
        ],
        "fluctuating": {
            "sizes": ne_series,
            "ne": len(ne_series) / sum(1.0 / s for s in ne_series),
        },
        "reproductive_variance": [
            {"n": 50, "mean_k": 2.0, "var_k": 2.0, "ne": (50 * 2.0 - 1.0) / (2.0 - 1.0 + 2.0 / 2.0)},
            {"n": 50, "mean_k": 2.0, "var_k": 6.0, "ne": (50 * 2.0 - 1.0) / (2.0 - 1.0 + 6.0 / 2.0)},
            {"n": 100, "mean_k": 2.5, "var_k": 5.0, "ne": (100 * 2.5 - 1.0) / (2.5 - 1.0 + 5.0 / 2.5)},
        ],
        "inbreeding_trajectory": {
            "F0": 0.05,
            "ne_series": ne_series,
            "F": F_traj,
            "heterozygosity_ratio": [1.0 - f for f in F_traj],
        },
        "inbreeding_depression": [
            {"F": 0.1, "B": 6.29, "factor": math.exp(-6.29 * 0.1)},
            {"F": 0.25, "B": 6.29, "factor": math.exp(-6.29 * 0.25)},
            {"F": 0.25, "B": 12.3, "factor": math.exp(-12.3 * 0.25)},
        ],
        "genetic_rescue": [
            {
                "F": 0.30, "m": 0.20, "B": 6.29, "outbreeding_penalty": 0.0,
                "F_after": ((1.0 - 0.20) ** 2) * 0.30,
                "fitness_after": math.exp(-6.29 * ((1.0 - 0.20) ** 2) * 0.30),
            },
            {
                "F": 0.30, "m": 0.20, "B": 6.29, "outbreeding_penalty": 0.15,
                "F_after": ((1.0 - 0.20) ** 2) * 0.30,
                "fitness_after": (1.0 - 2.0 * 0.20 * 0.80 * 0.15) * math.exp(-6.29 * ((1.0 - 0.20) ** 2) * 0.30),
            },
        ],
    }

    # 4. Clopper-Pearson exact binomial 95% CIs
    cp_cases = []
    for k, n in [(0, 100), (5, 100), (50, 100), (100, 100), (12, 500)]:
        lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
        hi = 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))
        cp_cases.append({"k": k, "n": n, "conf": 0.95, "lower": lo, "upper": hi})

    # 5. IUCN Criterion E cases across generation lengths
    iucn_cases = []
    specs = [
        (1.0, 0.55, 0.65, 0.80, "CR"),
        (1.0, 0.50, 0.50, 0.50, "CR"),
        (1.0, 0.49, 0.25, 0.40, "EN"),
        (1.0, 0.05, 0.19, 0.12, "VU"),
        (1.0, 0.01, 0.04, 0.09, "LC"),
        (8.0, 0.52, 0.60, 0.70, "CR"),   # T_CR = 24, T_EN = 40, T_VU = 100
        (15.0, 0.20, 0.30, 0.50, "EN"),  # T_CR = 45, T_EN = 75, T_VU = 100
        (40.0, 0.15, 0.15, 0.15, "VU"),  # T_CR = 100 (capped), T_EN = 100 (capped), T_VU = 100
    ]
    for g, pcr, pen, pvu, cat in specs:
        iucn_cases.append({
            "generation_length": g,
            "horizon_cr": min(100.0, max(10.0, 3.0 * g)),
            "horizon_en": min(100.0, max(20.0, 5.0 * g)),
            "horizon_vu": 100.0,
            "prob_cr": pcr,
            "prob_en": pen,
            "prob_vu": pvu,
            "category": cat,
        })

    # 6. Regan et al. (2006) optimal stopping rule
    regan_cases = [
        regan_brute_force(0.5, 0.3, 1000.0, 100000.0, 0.0),
        regan_brute_force(0.8, 0.25, 5000.0, 500000.0, 0.05),
        regan_brute_force(0.2, 0.4, 2000.0, 20000.0, 0.0),
        regan_brute_force(0.1, 0.1, 5000.0, 20000.0, 0.0),  # immediate stop n* = 0
        regan_brute_force(0.9, 0.15, 1000.0, 1000000.0, 0.03),
    ]

    # 7. Rout et al. (2009/2014) Bayesian HMM eradication stopping rule
    rout_cases = [
        rout_hmm_reference(0.5, 0.3, 1.0, 0.95),
        rout_hmm_reference(0.5, 0.3, 0.85, 0.95),
        rout_hmm_reference(0.9, 0.2, 0.9, 0.99),
        rout_hmm_reference(1.0, 0.4, 0.7, 0.95),
        rout_hmm_reference(0.03, 0.3, 1.0, 0.95),  # already >= 95% confident -> 0 surveys
    ]

    fixture = {
        "provenance": {
            "generator": "validation/scipy_pva_reference.py",
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
        },
        "quasi_extinction_cdf": cdf_cases,
        "dennis2006_reml": reml_cases,
        "genetics": genetics_ref,
        "clopper_pearson": cp_cases,
        "iucn_criterion_e": iucn_cases,
        "regan_stopping": regan_cases,
        "rout_stopping": rout_cases,
    }

    out_path = out_dir / "scipy_pva_genetics_stopping.json"
    out_path.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Python SciPy/NumPy fixture to {out_path}")


if __name__ == "__main__":
    main()
