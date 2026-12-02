# Print an exact numerical diff table comparing PopulationViability.jl against
# provenance-stamped R (popbio, MARSS) and Python (NumPy, SciPy) JSON fixtures.
#
# Usage:
#   julia +1.13 --project validation/compare_all.jl

using JSON: JSON
using PopulationViability

const FIXTURE_DIR = normpath(joinpath(@__DIR__, "..", "test", "fixtures", "validation"))

function main()
    rows = Tuple{String, String, Float64}[]

    # 1. R popbio 2.8 count-based diffusion PVA
    f_den = JSON.parsefile(joinpath(FIXTURE_DIR, "popbio_dennis_pva.json"))
    for key in ("grizzly_1959_1997", "grizzly_1959_1987", "grizzly_unequal_intervals")
        d = f_den[key]
        fit = fit_dennis_pva(Float64.(d["years"]), Float64.(d["counts"]))
        err = maximum(
            [
                abs(fit.mu - d["mu"]), abs(fit.sigma2 - d["sigma2"]),
                abs(fit.mu_ci[1] - d["mu_ci"][1]),
                abs(fit.sigma2_ci[2] - d["sigma2_ci"][2]),
            ]
        )
        push!(rows, ("R popbio 2.8", "Dennis 1991 ($key) params", err))
        if haskey(d, "Gbest")
            cdf = quasi_extinction_cdf(
                fit, Float64(d["nx"]), Int(d["tmax"]);
                n0 = Float64(d["n0"]), n_boot = 0
            )
            push!(
                rows,
                (
                    "R popbio 2.8", "countCDFxt Gbest ($key)",
                    maximum(abs.(cdf.probs .- Float64.(d["Gbest"]))),
                )
            )
        end
    end
    for bname in ("declining", "growing", "zero_drift")
        b = f_den["benchmarks"][bname]
        cdf = quasi_extinction_cdf(
            Float64(b["mu"]), Float64(b["sigma2"]),
            Float64(b["n0"]), Float64(b["nx"]), Int(b["tmax"])
        )
        push!(
            rows,
            (
                "R popbio 2.8", "countCDFxt benchmark ($bname)",
                maximum(abs.(cdf.probs .- Float64.(b["Gbest"]))),
            )
        )
    end

    # 2. R MARSS 3.11.10 state-space MLE
    f_marss = JSON.parsefile(joinpath(FIXTURE_DIR, "marss_statespace_pva.json"))
    for key in (
            "grizzly_complete", "grizzly_missing", "wilddogs",
            "synthetic_high_obs_error",
        )
        d = f_marss[key]
        counts = Union{Missing, Float64}[
            c === nothing ? missing : Float64(c)
                for c in d["counts"]
        ]
        fit = fit_state_space_pva(Float64.(d["years"]), counts; method = :mle)
        param_err = maximum(
            [
                abs(fit.mu - d["mu"]),
                abs(fit.sigma2_proc - d["sigma2_proc"]),
                abs(fit.tau2_obs - d["tau2_obs"]),
                abs(fit.loglik - d["logLik"]),
            ]
        )
        sm_err = maximum(
            abs.(
                fit.smoothed_log_counts .-
                    Float64.(d["smoothed_log_counts"])
            )
        )
        push!(rows, ("R MARSS 3.11.10", "State-space MLE ($key) params/LL", param_err))
        push!(rows, ("R MARSS 3.11.10", "RTS Kalman smoother ($key)", sm_err))
    end

    # 3. Python SciPy/NumPy
    f_py = JSON.parsefile(joinpath(FIXTURE_DIR, "scipy_pva_genetics_stopping.json"))
    cdf_err = maximum(
        maximum(
            abs(
                quasi_extinction_prob(
                    c["mu"], c["sigma2"], c["n0"],
                    c["nx"], t
                ) - p
            )
                for (t, p) in zip(c["times"], c["probs"])
        )
            for c in f_py["quasi_extinction_cdf"]
    )
    push!(rows, ("Python SciPy 1.13.1", "Exact hitting-time CDF (4 regimes)", cdf_err))

    reml_err = maximum(
        begin
            d = f_py["dennis2006_reml"][k]
            cnts = Union{Missing, Float64}[
                c === nothing ? missing :
                    Float64(c)
                    for c in d["counts"]
            ]
            fit = fit_state_space_pva(
                Float64.(d["years"]), cnts;
                method = :reml
            )
            maximum(
                [
                    abs(fit.mu - d["mu"]),
                    abs(fit.sigma2_proc - d["sigma2_proc"]),
                    abs(fit.tau2_obs - d["tau2_obs"]),
                    abs(fit.objective_value - d["reml_loglik"]),
                ]
            )
        end
            for k in ("grizzly_complete", "grizzly_missing")
    )
    push!(rows, ("Python SciPy 1.13.1", "Dennis 2006 REML (complete + missing)", reml_err))

    g = f_py["genetics"]
    it = g["inbreeding_trajectory"]
    tr = inbreeding_trajectory(Float64.(it["ne_series"]); F0 = Float64(it["F0"]))
    gen_err = maximum(
        vcat(
            [
                abs(
                    effective_population_size(;
                        n_males = c["n_males"],
                        n_females = c["n_females"]
                    ) -
                        c["ne"]
                ) for c in g["sex_ratio"]
            ],
            [
                abs(
                    effective_population_size(;
                        n = c["n"], mean_k = c["mean_k"],
                        var_k = c["var_k"]
                    ) - c["ne"]
                )
                    for c in g["reproductive_variance"]
            ],
            [maximum(abs.(tr.F .- Float64.(it["F"])))],
            [
                abs(inbreeding_depression_factor(c["F"], c["B"]) - c["factor"])
                    for c in g["inbreeding_depression"]
            ],
            [
                abs(
                    genetic_rescue_effect(
                        c["F"], c["m"]; B = c["B"],
                        outbreeding_penalty = c["outbreeding_penalty"]
                    ).fitness_after -
                        c["fitness_after"]
                ) for c in g["genetic_rescue"]
            ]
        )
    )
    push!(rows, ("Python NumPy 2.0.2", "Conservation genetics (Ne, F, B, rescue)", gen_err))

    reg_err = maximum(
        begin
            r = regan_stopping_rule(
                c["prior_extant"], c["p_detect"],
                c["survey_cost"], c["damage_cost"];
                discount = c["discount"]
            )
            max(
                Float64(abs(r.optimal_surveys - Int(c["optimal_surveys"]))),
                abs(r.expected_total_cost - c["expected_total_cost"])
            )
        end
            for c in f_py["regan_stopping"]
    )
    push!(rows, ("Python NumPy 2.0.2", "Regan (2006) optimal stopping (5 cases)", reg_err))

    rt_err = maximum(
        begin
            r = rout_stopping_rule(
                c["prior_extant"], c["p_detect"],
                c["p_persist"];
                target_confidence = c["target_confidence"]
            )
            max(
                Float64(abs(r.required_surveys - Int(c["required_surveys"]))),
                abs(
                    r.posterior_eradicated_at_stop -
                        c["posterior_eradicated_at_stop"]
                )
            )
        end
            for c in f_py["rout_stopping"]
    )
    push!(rows, ("Python NumPy 2.0.2", "Rout (2009/2014) HMM stopping (5 cases)", rt_err))

    println("| Reference | Benchmark | Max Abs Diff |")
    println("|:--|:--|--:|")
    for (ref, name, err) in rows
        println(
            "| ", ref, " | ", name, " | ",
            err == 0.0 ? "0.0" : string(round(err; sigdigits = 3)), " |"
        )
    end
    return nothing
end

main()
