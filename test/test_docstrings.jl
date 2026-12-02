# Every owned exported symbol has a docstring, zero Catlab/GATlab/ACSets anywhere,
# zero reserved ecosystem names (including :ConvergenceError), and zero Core.Box variables.

function owned_undocumented(M; allow = Symbol[])
    return filter(n -> Base.which(M, n) === M && n ∉ allow, Base.Docs.undocumented_names(M))
end

@testset "Docstrings, ADR 0009 hygiene, and zero Core.Box" begin
    @test isempty(owned_undocumented(PopulationViability))
    @test length(names(PopulationViability)) >= 45

    # ADR 0009 reserved ecosystem names and ConvergenceError must never be defined/exported
    for reserved in (
            :regret, :regrets, :compose, :otimes, :id, :mcopy, :delete, :braid,
            :dom, :codom, :ConvergenceError,
        )
        @test reserved ∉ names(PopulationViability)
        @test !isdefined(PopulationViability, reserved)
    end

    # Strictly Catlab-free across Project.toml, docs/Project.toml, vignettes/Project.toml
    root = normpath(joinpath(@__DIR__, ".."))
    for rel in (
            "Project.toml", joinpath("docs", "Project.toml"),
            joinpath("vignettes", "Project.toml"),
        )
        path = joinpath(root, rel)
        isfile(path) || continue
        txt = read(path, String)
        for forbidden in ("Catlab", "GATlab", "ACSets")
            @test !occursin(forbidden, txt)
        end
    end

    # Zero Core.Box closures across all methods owned by PopulationViability and extensions
    mods = Module[PopulationViability]
    for ext_sym in (
            :PopulationViabilityMPMExt, :PopulationViabilityDecisionAnalysisExt,
            :PopulationViabilityResilienceCoreExt,
            :PopulationViabilityMonitoringExt,
        )
        ext = Base.get_extension(PopulationViability, ext_sym)
        ext === nothing || push!(mods, ext)
    end

    boxed = String[]
    for M in mods
        for name in names(M; all = true)
            isdefined(M, name) || continue
            f = getfield(M, name)
            f isa Function || continue
            for method in methods(f)
                method.module === M || continue
                code = try
                    Base.uncompressed_ir(method)
                catch
                    continue
                end
                for statement in code.code
                    statement isa Expr && statement.head === :(=) || continue
                    target = statement.args[1]
                    target isa Core.SlotNumber || continue
                    occursin("Core.Box", string(statement.args[2])) || continue
                    push!(
                        boxed,
                        string(
                            M, ".", method.name, " (", basename(string(method.file)),
                            ":", method.line, "): ", code.slotnames[target.id]
                        )
                    )
                end
            end
        end
    end
    @test isempty(unique(boxed))
    isempty(boxed) || foreach(println, sort(unique(boxed)))
end
