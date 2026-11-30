# Domain-specific exception hierarchy for PopulationViability.jl (ADR 0009/0013).
# Never defines or exports `ConvergenceError` or categorical reserved names.

"""
    ViabilityError <: Exception

Abstract supertype for all domain, genetics, and extension exceptions thrown by
`PopulationViability.jl`.
"""
abstract type ViabilityError <: Exception end

"""
    PVADomainError(field::Symbol, value, message::AbstractString) <: ViabilityError

Exception thrown when a population viability parameter, abundance series, vital rate,
matrix entry, or stopping-rule input lies outside its valid mathematical domain.
"""
struct PVADomainError <: ViabilityError
    field::Symbol
    value::Any
    message::String
    function PVADomainError(field::Symbol, value, message::AbstractString)
        return new(field, value, String(message))
    end
end

function Base.showerror(io::IO, e::PVADomainError)
    return print(io, "PVADomainError on `", e.field, "` (got ", repr(e.value), "): ",
                 e.message)
end

"""
    GeneticsDomainError(field::Symbol, value, message::AbstractString) <: ViabilityError

Exception thrown when a conservation-genetics parameter (effective population size, sex
counts, reproductive variance, inbreeding coefficient, lethal equivalents, or migration
fraction) lies outside its valid biological or mathematical domain.
"""
struct GeneticsDomainError <: ViabilityError
    field::Symbol
    value::Any
    message::String
    function GeneticsDomainError(field::Symbol, value, message::AbstractString)
        return new(field, value, String(message))
    end
end

function Base.showerror(io::IO, e::GeneticsDomainError)
    return print(io, "GeneticsDomainError on `", e.field, "` (got ", repr(e.value), "): ",
                 e.message)
end

"""
    MissingViabilityExtensionError(feature::Symbol, dependency::Symbol) <: ViabilityError

Exception thrown when an optional ecosystem-bridge entry point (`stage_pva_from_mpm`,
`pva_utility`, `pva_decision_problem`, `translocation_decision_problem`, or
`eradication_stopping_from_occupancy`) is called before its weak dependency package has
been loaded with `using`.
"""
struct MissingViabilityExtensionError <: ViabilityError
    feature::Symbol
    dependency::Symbol
end

function Base.showerror(io::IO, e::MissingViabilityExtensionError)
    return print(io, "MissingViabilityExtensionError: `", e.feature, "` requires `using ",
                 e.dependency, "` to activate the PopulationViability weak-dependency ",
                 "extension.")
end
