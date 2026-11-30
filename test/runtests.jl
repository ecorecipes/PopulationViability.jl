using Test
using PopulationViability
using EcologicalInterfaces: EcologicalInterfaces, AbstractUtility, NoIntervention,
                            apply_action, draw_weights, no_intervention, outcome,
                            parameter_draws, simulate, with_parameters
using JSON: JSON
using LinearAlgebra: I
using Random: Xoshiro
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
