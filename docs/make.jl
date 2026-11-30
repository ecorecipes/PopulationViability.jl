using Documenter
using EcologicalInterfaces
using PopulationViability

DocMeta.setdocmeta!(PopulationViability, :DocTestSetup, :(using PopulationViability);
                    recursive=true)

function tutorial_pages()
    dir = joinpath(@__DIR__, "src", "tutorials")
    isdir(dir) || return Pair{String,String}[]
    files = sort(filter(f -> endswith(f, ".md"), readdir(dir)))
    return map(files) do f
        title = f
        for line in eachline(joinpath(dir, f))
            m = match(r"^#\s+(.*)", line)
            if m !== nothing
                title = String(strip(m.captures[1]))
                break
            end
        end
        return title => "tutorials/" * f
    end
end

reference = Any["Category-theoretic blueprint" => "categorical.md",
                "API Reference" => ["Count-based and state-space PVA" => "api/count_pva.md",
                                    "Mechanistic stochastic PVA" => "api/mechanistic_pva.md",
                                    "Conservation genetics and extinction vortex" => "api/genetics.md",
                                    "MVP and IUCN Criterion E" => "api/mvp_iucn.md",
                                    "Translocation and eradication stopping" => "api/recovery_eradication.md",
                                    "Ecosystem interfaces and exceptions" => "api/interfaces.md"]]

pages = Any["Home" => "index.md"]
tutorials = tutorial_pages()
in_field(field) = page -> occursin(Regex("/\\d+_" * field * "_"), "/" * last(page))
ecology = filter(in_field("ecology"), tutorials)
tutorials = filter(p -> !(p in ecology), tutorials)
isempty(tutorials) || push!(pages, "Tutorials" => tutorials)
isempty(ecology) || push!(pages, "Case studies" => ["Ecology" => ecology])
append!(pages, reference)

has_commit = success(pipeline(`git -C $(@__DIR__) rev-parse HEAD`; stderr=devnull,
                              stdout=devnull))
ei_dir = pkgdir(EcologicalInterfaces)
remote_kw = if has_commit
    ei_remotes = ei_dir === nothing ? Dict{String,Any}() :
                 Dict{String,Any}(ei_dir => (Remotes.GitHub("ecorecipes",
                                                            "EcologicalInterfaces.jl"),
                                             "main"))
    (; repo=Remotes.GitHub("ecorecipes", "PopulationViability.jl"), remotes=ei_remotes)
else
    (; remotes=nothing)
end

makedocs(;
         remote_kw...,
         modules=[PopulationViability, EcologicalInterfaces],
         checkdocs_ignored_modules=[EcologicalInterfaces],
         sitename="PopulationViability.jl",
         authors="Simon Frost",
         format=Documenter.HTML(;
                                prettyurls=get(ENV, "CI", "false") == "true",
                                canonical="https://ecorecipes.github.io/PopulationViability.jl",
                                repolink="https://github.com/ecorecipes/PopulationViability.jl",
                                edit_link="main"),
         pages=pages)

"--no-deploy" in ARGS || deploydocs(;
                                    repo="github.com/ecorecipes/PopulationViability.jl.git",
                                    devbranch="main")
