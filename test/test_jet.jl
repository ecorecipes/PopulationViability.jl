using JET
using PopulationViability
using Test

@testset "JET static analysis" begin
    JET.test_package(PopulationViability; target_modules = (PopulationViability,), toplevel_logger = nothing)
end
