"""
    PopulationViabilityMPMExt

Weak-dependency extension bridging `MatrixProjectionModels.jl` into `PopulationViability.jl`:
lifts any `MatrixProjectionModel` (`A = U + F + C`) directly into a stage-structured
[`StochasticPVAModel`](@ref) or coupled [`EcoEvoPVAModel`](@ref).
"""
module PopulationViabilityMPMExt

using MatrixProjectionModels: MatrixProjectionModel, gen_time
using PopulationViability: PopulationViability, EcoEvoPVAModel, PVADomainError,
                           StochasticPVAModel

function _extract_mpm_uf(mpm::MatrixProjectionModel)
    U = Matrix{Float64}(mpm.U)
    F = Matrix{Float64}(mpm.F .+ mpm.C)
    if all(==(0.0), F) && any(>(1.0 + 1e-10), vec(sum(U; dims=1)))
        throw(PVADomainError(:mpm, size(U),
                             "MatrixProjectionModel appears undecomposed (F + C == 0 and a column of U exceeds 1); construct MatrixProjectionModel(U, F) with separate survival and fecundity matrices"))
    end
    return U, F
end

function PopulationViability.StochasticPVAModel(mpm::MatrixProjectionModel;
                                                stage_names=mpm.stage_names, kwargs...)
    U, F = _extract_mpm_uf(mpm)
    return StochasticPVAModel(U, F; stage_names, kwargs...)
end

function _safe_mpm_gen_time(U::Matrix{Float64}, F::Matrix{Float64})
    g = try
        gen_time(U, F; method=:cohort)
    catch
        NaN
    end
    if isfinite(g) && g > 0.0
        return Float64(g)
    end
    g2 = try
        gen_time(U, F; method=:R0)
    catch
        NaN
    end
    return (isfinite(g2) && g2 > 0.0) ? Float64(g2) : 1.0
end

function _stage_pva_from_mpm(mpm::MatrixProjectionModel; eco_evo::Bool=false,
                             lethal_equivalents_survival::Union{Nothing,Real}=nothing,
                             lethal_equivalents_fecundity::Real=0.0, ne_nc_ratio::Real=0.2,
                             generation_length::Union{Nothing,Real}=nothing,
                             initial_inbreeding::Real=0.0, affected_survival_stages=nothing,
                             purging_rate::Real=0.0, kwargs...)
    demo = StochasticPVAModel(mpm; kwargs...)
    has_genetic = eco_evo ||
                  (lethal_equivalents_survival !== nothing &&
                   lethal_equivalents_survival > 0.0) ||
                  lethal_equivalents_fecundity > 0.0
    if has_genetic
        g = generation_length === nothing ? _safe_mpm_gen_time(demo.U, demo.F) :
            Float64(generation_length)
        Bs = if lethal_equivalents_survival !== nothing
            Float64(lethal_equivalents_survival)
        elseif eco_evo && lethal_equivalents_fecundity == 0.0
            6.29
        else
            0.0
        end
        return EcoEvoPVAModel(demo; lethal_equivalents_survival=Bs,
                              lethal_equivalents_fecundity=Float64(lethal_equivalents_fecundity),
                              ne_nc_ratio, generation_length=g, initial_inbreeding,
                              affected_survival_stages, purging_rate)
    end
    return demo
end

end # module PopulationViabilityMPMExt
