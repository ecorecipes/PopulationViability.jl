using Test
using PopulationViability
using EcologicalInterfaces: EcologicalInterfaces, AbstractEffectiveSizeDefinition,
                            AbstractUtility, AdditiveVarianceEffectiveSize,
                            CriticalSpeedResilience, EffectiveSizeEstimate,
                            EvolutionaryRescueResilience, InbreedingEffectiveSize,
                            NoIntervention, PersistenceResilience,
                            ProportionalEffectiveSize, RecoveryDebtResilience,
                            ResilienceEstimate, TemporalHarmonicEffectiveSize,
                            apply_action, draw_weights, effective_size,
                            evaluate_resilience, no_intervention, outcome,
                            parameter_draws, simulate, with_parameters
using JSON: JSON
using LinearAlgebra: I
using Random: AbstractRNG, Xoshiro
using Statistics: mean, median, quantile, std
using Tables: Tables

@testset "PopulationViability" begin
    # Verify unloaded weak-dependency stubs BEFORE loading optional sibling packages!
    include("test_errors.jl")
    include("test_count_pva.jl")
    include("test_mechanistic_pva.jl")
    include("test_genetics.jl")
    include("test_mvp_iucn.jl")
    include("test_recovery_eradication.jl")
    include("test_algebraic_laws.jl")
    include("test_validation.jl")
    include("test_extensions.jl")
    include("test_docstrings.jl")
    include("test_aqua.jl")
end
