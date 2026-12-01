# Generic MIT-licensed eco-evolutionary genetic coupling interface, parametric
# inbreeding coupling, extinction-vortex analysis, and genetic-rescue policy evaluation.
#
# External individual-based or multi-locus genetics engines can subtype
# `AbstractGeneticCoupling` and `AbstractGeneticState` and implement the four hook
# methods (`init_genetic_state`, `step_genetics!`, `genetic_fitness_factor`,
# `apply_gene_flow!`, plus `genetic_summary`) with zero method piracy.

# ==============================================================================
# 1. Generic Genetic Coupling Interface
# ==============================================================================

"""
    AbstractGeneticCoupling

Abstract supertype for immutable eco-evolutionary genetic coupling specifications used by
[`ExtinctionVortexSpec`](@ref) and [`GeneticRescueSpec`](@ref).

Subtypes define the genetic dynamics coupled to demographic survival and reproduction by
implementing:

- [`init_genetic_state`](@ref)`(coupling, n0, rng) -> AbstractGeneticState`
- [`step_genetics!`](@ref)`(state, census_size, rng) -> state`
- [`genetic_fitness_factor`](@ref)`(state) -> Float64`
- [`apply_gene_flow!`](@ref)`(state, n_migrants, census_size, rng; outbreeding_penalty=0.0) -> Float64`
- [`genetic_summary`](@ref)`(state) -> NamedTuple` (must include `:F`, `:Ne`, `:fitness_factor`)

Optional overrides: [`genetic_fecundity_factor`](@ref) (defaults to `1.0`) and
[`baseline_coupling`](@ref) (defaults to [`NoGeneticCoupling`](@ref)`()`).
"""
abstract type AbstractGeneticCoupling end

"""
    AbstractGeneticState

Abstract supertype for per-replicate mutable genetic states created by
[`init_genetic_state`](@ref) during coupled eco-evolutionary viability simulations.
"""
abstract type AbstractGeneticState end

"""
    init_genetic_state(coupling::AbstractGeneticCoupling, n0::Real,
                       rng::AbstractRNG) -> AbstractGeneticState

Initialise a fresh per-replicate mutable genetic state for a population starting at total
census abundance `n0`.
"""
function init_genetic_state(coupling::AbstractGeneticCoupling, ::Real, ::AbstractRNG)
    return throw(MethodError(init_genetic_state, (coupling,)))
end

"""
    step_genetics!(state::AbstractGeneticState, census_size::Real,
                   rng::AbstractRNG) -> AbstractGeneticState

Advance the per-replicate genetic `state` by one demographic time step given post-step
census abundance `census_size` and random stream `rng`.
"""
function step_genetics!(state::AbstractGeneticState, ::Real, ::AbstractRNG)
    return throw(MethodError(step_genetics!, (state,)))
end

"""
    genetic_fitness_factor(state::AbstractGeneticState) -> Float64
    genetic_fitness_factor(coupling::ParametricInbreedingCoupling, F::Real) -> Float64

Return the multiplicative survival fitness factor ``w \\in [0, 1]`` imposed by the current
genetic state (for example ``\\exp(-B F_t)`` under parametric lethal equivalents or the
mean individual fitness multiplier under an individual-based multi-locus model).
"""
function genetic_fitness_factor(state::AbstractGeneticState)
    return throw(MethodError(genetic_fitness_factor, (state,)))
end

"""
    genetic_fecundity_factor(state::AbstractGeneticState) -> Float64

Return the multiplicative fecundity fitness factor ``w_f \\in [0, 1]`` imposed by the
current genetic state. Defaults to `1.0` for couplings that act solely on survival.
"""
genetic_fecundity_factor(::AbstractGeneticState) = 1.0

"""
    apply_gene_flow!(state::AbstractGeneticState, n_migrants::Real, census_size::Real,
                     rng::AbstractRNG; outbreeding_penalty::Real=0.0) -> Float64

Incorporate `n_migrants` unrelated donor migrants into `state` (with current resident
census abundance `census_size`) and return any immediate multiplicative fitness modifier
(such as ``1 - 2 m (1 - m) \\delta_{\\text{out}}`` under an ``F_1`` outbreeding penalty,
or `1.0` when none applies).
"""
function apply_gene_flow!(state::AbstractGeneticState, ::Real, ::Real, ::AbstractRNG;
                          outbreeding_penalty::Real=0.0)
    return throw(MethodError(apply_gene_flow!, (state,)))
end

"""
    genetic_summary(state::AbstractGeneticState) -> NamedTuple

Return a summary `NamedTuple` for `state` containing at least `F::Float64` (inbreeding
coefficient), `Ne::Float64` (effective population size), and `fitness_factor::Float64`.
Extensions may include additional diagnostic fields such as realised load, masked load,
heterozygosity, or mean trait value.
"""
function genetic_summary(state::AbstractGeneticState)
    return throw(MethodError(genetic_summary, (state,)))
end

# ==============================================================================
# 2. Built-in Couplings: NoGeneticCoupling & ParametricInbreedingCoupling
# ==============================================================================

"""
    NoGeneticCoupling(; ne_nc_ratio=0.2, generation_length=1.0, initial_inbreeding=0.0)

Neutral demographic baseline coupling (`genetic_fitness_factor == 1.0`,
`genetic_fecundity_factor == 1.0`) that imposes no inbreeding depression while optionally
tracking neutral Wright–Fisher ``N_e`` and ``F_t``.
"""
struct NoGeneticCoupling <: AbstractGeneticCoupling
    ne_nc_ratio::Float64
    generation_length::Float64
    initial_inbreeding::Float64
end

function NoGeneticCoupling(; ne_nc_ratio::Real=0.2, generation_length::Real=1.0,
                           initial_inbreeding::Real=0.0)
    r_ne = _check_prob(ne_nc_ratio, :ne_nc_ratio; strict_lower=true,
                       errtype=GeneticsDomainError)
    G = _check_pos(generation_length, :generation_length; errtype=GeneticsDomainError)
    F0 = _check_prob(initial_inbreeding, :initial_inbreeding; strict_upper=true,
                     errtype=GeneticsDomainError)
    return NoGeneticCoupling(r_ne, G, F0)
end

"""
    ParametricInbreedingCoupling(; lethal_equivalents_survival=LETHAL_EQUIVALENTS_JUVENILE,
                                 lethal_equivalents_fecundity=0.0,
                                 ne_nc_ratio=0.2,
                                 ne_definition=ProportionalEffectiveSize(ne_nc_ratio),
                                 generation_length=1.0,
                                 initial_inbreeding=0.0,
                                 purging_rate=0.0,
                                 affected_survival_stages=nothing)
    ParametricInbreedingCoupling(eco::EcoEvoPVAModel;
                                 ne_definition=ProportionalEffectiveSize(eco.ne_nc_ratio))

Self-contained parametric lethal-equivalents genetic coupling tracking effective
population size ``N_{e,t}`` via a pluggable `EcologicalInterfaces.AbstractEffectiveSizeDefinition`
(`ProportionalEffectiveSize`, `InbreedingEffectiveSize`, `AdditiveVarianceEffectiveSize`,
`TemporalHarmonicEffectiveSize`, or any user-defined subtype), pedigree inbreeding
accumulation
```math
1 - F_t = (1 - F_{t-1})\\!\\left(1 - \\frac{1}{2 N_{e,t}}\\right)^{1/G}
```
(which reduces identically to ``F_t = F_{t-1} + (1 - F_{t-1}) / (2 N_{e,t})`` when
`generation_length == 1`), survival multiplier ``\\exp(-B_s F_t)``, fecundity multiplier
``\\exp(-B_f F_t)``, and optional purging ``B_t = B_{t-1} \\exp(-d_{\\text{purge}} \\Delta F_t)``.

For backward compatibility, `lethal_equivalents_survival` defaults to
[`LETHAL_EQUIVALENTS_JUVENILE`](@ref) (`6.29`) and `affected_survival_stages` defaults to
`nothing` (all stages). When converting *diploid* lethal equivalents ``2B`` (such as
O'Grady et al. 2006's `2B = 6.29` for juvenile survival) to haploid gamete lethal
equivalents ``B = (2B)/2`` without compounding juvenile depression onto adult stages, use
[`from_diploid_lethal_equivalents`](@ref).
"""
struct ParametricInbreedingCoupling{D<:AbstractEffectiveSizeDefinition} <:
       AbstractGeneticCoupling
    lethal_equivalents_survival::Float64
    lethal_equivalents_fecundity::Float64
    ne_nc_ratio::Float64
    ne_definition::D
    generation_length::Float64
    initial_inbreeding::Float64
    purging_rate::Float64
    affected_survival_stages::Union{Nothing,Vector{Int}}
end

function ParametricInbreedingCoupling(;
                                      lethal_equivalents_survival::Real=LETHAL_EQUIVALENTS_JUVENILE,
                                      lethal_equivalents_fecundity::Real=0.0,
                                      ne_nc_ratio::Real=0.2,
                                      ne_definition::Union{Nothing,
                                                           AbstractEffectiveSizeDefinition}=nothing,
                                      generation_length::Real=1.0,
                                      initial_inbreeding::Real=0.0,
                                      purging_rate::Real=0.0,
                                      affected_survival_stages::Union{Nothing,
                                                                      AbstractVector{<:Integer}}=nothing)
    Bs = _check_nonneg(lethal_equivalents_survival, :lethal_equivalents_survival;
                       errtype=GeneticsDomainError)
    Bf = _check_nonneg(lethal_equivalents_fecundity, :lethal_equivalents_fecundity;
                       errtype=GeneticsDomainError)
    r_ne = _check_prob(ne_nc_ratio, :ne_nc_ratio; strict_lower=true,
                       errtype=GeneticsDomainError)
    eff_def = ne_definition === nothing ? ProportionalEffectiveSize(r_ne) : ne_definition
    eff_ratio = eff_def isa ProportionalEffectiveSize ? eff_def.rho :
                (eff_def isa TemporalHarmonicEffectiveSize &&
                 eff_def.inner isa ProportionalEffectiveSize ? eff_def.inner.rho : r_ne)
    G = _check_pos(generation_length, :generation_length; errtype=GeneticsDomainError)
    F0 = _check_prob(initial_inbreeding, :initial_inbreeding; strict_upper=true,
                     errtype=GeneticsDomainError)
    purge = _check_nonneg(purging_rate, :purging_rate; errtype=GeneticsDomainError)
    stages = if affected_survival_stages === nothing
        nothing
    else
        st = sort(unique(Int[Int(s) for s in affected_survival_stages]))
        all(>=(1), st) ||
            throw(GeneticsDomainError(:affected_survival_stages, affected_survival_stages,
                                      "stage indices must be >= 1"))
        st
    end
    return ParametricInbreedingCoupling{typeof(eff_def)}(Bs, Bf, eff_ratio, eff_def, G, F0,
                                                         purge, stages)
end

function ParametricInbreedingCoupling(eco::EcoEvoPVAModel;
                                      ne_definition::Union{Nothing,
                                                           AbstractEffectiveSizeDefinition}=nothing)
    return ParametricInbreedingCoupling(;
                                        lethal_equivalents_survival=eco.lethal_equivalents_survival,
                                        lethal_equivalents_fecundity=eco.lethal_equivalents_fecundity,
                                        ne_nc_ratio=eco.ne_nc_ratio, ne_definition,
                                        generation_length=eco.generation_length,
                                        initial_inbreeding=eco.initial_inbreeding,
                                        purging_rate=eco.purging_rate,
                                        affected_survival_stages=copy(eco.affected_survival_stages))
end

"""
    from_diploid_lethal_equivalents(; diploid_survival=LETHAL_EQUIVALENTS_JUVENILE,
                                    diploid_fecundity=0.0,
                                    affected_survival_stages=[1],
                                    kwargs...) -> ParametricInbreedingCoupling

Construct a [`ParametricInbreedingCoupling`](@ref) directly from **diploid** lethal
equivalents ``2B`` (per diploid genome, as reported by O'Grady et al. 2006 and most
empirical inbreeding-depression syntheses):

- Divides `diploid_survival` and `diploid_fecundity` by `2.0` via
  [`haploid_lethal_equivalents`](@ref) to obtain the haploid gamete exponents
  ``B_s = (2B_s)/2`` and ``B_f = (2B_f)/2`` entered into ``\\exp(-B F)``.
- Defaults `affected_survival_stages = [1]` so juvenile lethal equivalents depress juvenile
  (stage 1) survival without compounding onto adult stages in stage-structured PVA models.

All additional keyword arguments (`ne_nc_ratio`, `ne_definition`, `generation_length`,
`initial_inbreeding`, `purging_rate`) are forwarded to [`ParametricInbreedingCoupling`](@ref).
"""
function from_diploid_lethal_equivalents(;
                                         diploid_survival::Real=LETHAL_EQUIVALENTS_JUVENILE,
                                         diploid_fecundity::Real=0.0,
                                         affected_survival_stages::Union{Nothing,
                                                                         AbstractVector{<:Integer}}=[1],
                                         kwargs...)
    ds = _check_nonneg(diploid_survival, :diploid_survival; errtype=GeneticsDomainError)
    df = _check_nonneg(diploid_fecundity, :diploid_fecundity; errtype=GeneticsDomainError)
    return ParametricInbreedingCoupling(;
                                        lethal_equivalents_survival=haploid_lethal_equivalents(ds),
                                        lethal_equivalents_fecundity=haploid_lethal_equivalents(df),
                                        affected_survival_stages, kwargs...)
end

"""
    baseline_coupling(coupling::AbstractGeneticCoupling) -> AbstractGeneticCoupling

Return the corresponding genetic coupling with inbreeding depression disabled, used by
[`simulate_extinction_vortex`](@ref) to construct a paired Common Random Numbers
demographic baseline for computing the vortex acceleration ratio.
"""
baseline_coupling(::AbstractGeneticCoupling) = NoGeneticCoupling()
function baseline_coupling(c::NoGeneticCoupling)
    return c
end
function baseline_coupling(c::ParametricInbreedingCoupling)
    return ParametricInbreedingCoupling(; lethal_equivalents_survival=0.0,
                                        lethal_equivalents_fecundity=0.0,
                                        ne_nc_ratio=c.ne_nc_ratio,
                                        ne_definition=c.ne_definition,
                                        generation_length=c.generation_length,
                                        initial_inbreeding=c.initial_inbreeding,
                                        purging_rate=0.0,
                                        affected_survival_stages=c.affected_survival_stages ===
                                                                 nothing ? nothing :
                                                                 copy(c.affected_survival_stages))
end

"""
    ParametricInbreedingState <: AbstractGeneticState

Mutable per-replicate genetic state for [`ParametricInbreedingCoupling`](@ref) and
[`NoGeneticCoupling`](@ref), tracking current inbreeding `F`, effective population size
`Ne`, effective-size definition `ne_definition`, per-step effective-size history
`ne_history`, and current survival/fecundity lethal equivalents `Bs` and `Bf`.
"""
mutable struct ParametricInbreedingState{D<:AbstractEffectiveSizeDefinition} <:
               AbstractGeneticState
    F::Float64
    Ne::Float64
    Bs::Float64
    Bf::Float64
    ne_nc_ratio::Float64
    ne_definition::D
    ne_history::Vector{Float64}
    inv_G::Float64
    purging_rate::Float64
end

# Evaluate a pluggable AbstractEffectiveSizeDefinition given census size N and fallback ratio.
function _eval_step_ne(def::ProportionalEffectiveSize, nc::Float64, ::Float64)
    est = effective_size(def, nc)
    return max(1.0, est.value)
end

function _eval_step_ne(def::TemporalHarmonicEffectiveSize, nc::Float64, fallback_r::Float64)
    return _eval_step_ne(def.inner, nc, fallback_r)
end

function _eval_step_ne(def::AbstractEffectiveSizeDefinition, nc::Float64,
                       fallback_r::Float64)
    if applicable(effective_size, def, nc)
        est = effective_size(def, nc)
        v = est isa EffectiveSizeEstimate ? est.value : Float64(est)
        if isfinite(v) && v > 0.0
            return max(1.0, v)
        elseif isinf(v) && v > 0.0
            return Inf
        end
    end
    return max(1.0, fallback_r * nc)
end

function init_genetic_state(c::ParametricInbreedingCoupling{D}, n0::Real,
                            ::AbstractRNG) where {D<:AbstractEffectiveSizeDefinition}
    ne0 = _eval_step_ne(c.ne_definition, Float64(n0), c.ne_nc_ratio)
    return ParametricInbreedingState{D}(c.initial_inbreeding, ne0,
                                        c.lethal_equivalents_survival,
                                        c.lethal_equivalents_fecundity, c.ne_nc_ratio,
                                        c.ne_definition, Float64[ne0],
                                        1.0 / c.generation_length, c.purging_rate)
end

function init_genetic_state(c::NoGeneticCoupling, n0::Real, ::AbstractRNG)
    def = ProportionalEffectiveSize(c.ne_nc_ratio)
    ne0 = max(1.0, c.ne_nc_ratio * Float64(n0))
    return ParametricInbreedingState{ProportionalEffectiveSize}(c.initial_inbreeding, ne0,
                                                                0.0, 0.0, c.ne_nc_ratio,
                                                                def, Float64[ne0],
                                                                1.0 / c.generation_length,
                                                                0.0)
end

@inline function genetic_fitness_factor(st::ParametricInbreedingState)
    return st.Bs == 0.0 ? 1.0 : exp(-st.Bs * st.F)
end

function genetic_fitness_factor(c::ParametricInbreedingCoupling, F::Real)
    f = _check_prob(F, :F; errtype=GeneticsDomainError)
    return exp(-c.lethal_equivalents_survival * f)
end

@inline function genetic_fecundity_factor(st::ParametricInbreedingState)
    return st.Bf == 0.0 ? 1.0 : exp(-st.Bf * st.F)
end

function step_genetics!(st::ParametricInbreedingState, census_size::Real, ::AbstractRNG)
    nc = Float64(census_size)
    if nc <= 0.0
        st.Ne = 0.0
        return st
    end
    ne_step = _eval_step_ne(st.ne_definition, nc, st.ne_nc_ratio)
    push!(st.ne_history, ne_step)
    F_prev = st.F
    if isfinite(ne_step)
        st.F = 1.0 - (1.0 - st.F) * (1.0 - 1.0 / (2.0 * ne_step))^st.inv_G
    end
    if st.ne_definition isa InbreedingEffectiveSize
        est = effective_size(st.ne_definition, F_prev, st.F)
        st.Ne = isfinite(est.value) ? est.value : ne_step
    elseif st.ne_definition isa TemporalHarmonicEffectiveSize
        est = effective_size(st.ne_definition, st.ne_history)
        st.Ne = isfinite(est.value) ? est.value : ne_step
    else
        st.Ne = ne_step
    end
    if st.purging_rate > 0.0
        dF = max(0.0, st.F - F_prev)
        p_fac = exp(-st.purging_rate * dF)
        st.Bs *= p_fac
        st.Bf *= p_fac
    end
    return st
end

function apply_gene_flow!(st::ParametricInbreedingState, n_migrants::Real,
                          census_size::Real, ::AbstractRNG; outbreeding_penalty::Real=0.0)
    nm = _check_nonneg(n_migrants, :n_migrants; errtype=GeneticsDomainError)
    nc = _check_nonneg(census_size, :census_size; errtype=GeneticsDomainError)
    δ = _check_prob(outbreeding_penalty, :outbreeding_penalty; strict_upper=true,
                    errtype=GeneticsDomainError)
    (nm == 0.0 || (nc + nm) <= 0.0) && return 1.0
    m_frac = nm / (nc + nm)
    st.F = (1.0 - m_frac)^2 * st.F
    st.Ne = _eval_step_ne(st.ne_definition, nc + nm, st.ne_nc_ratio)
    return 1.0 - 2.0 * m_frac * (1.0 - m_frac) * δ
end

function genetic_summary(st::ParametricInbreedingState)
    return (; F=st.F, Ne=st.Ne, fitness_factor=genetic_fitness_factor(st),
            lethal_equivalents=st.Bs)
end

# ==============================================================================
# 2b. Complementary Sex Determination (CSD) Diploid-Male Load (Zayed & Packer 2005)
# ==============================================================================

"""
    csd_diploid_male_load(k_eff::Real; sex_ratio_female=0.5,
                          penalty_scale=1.0) -> NamedTuple

Compute single-locus Complementary Sex Determination (sl-CSD) diploid-male genetic load for
a haplodiploid population with effective CSD allele number `k_eff >= 1` (or `Inf` for
infinite allele diversity), primary fertilized/female egg proportion `sex_ratio_female ∈ [0, 1]`,
and colony/reproductive severity multiplier `penalty_scale >= 0` (Zayed & Packer 2005):

- `matched_mating_prob = 1 / k_eff`: probability that a fertilized diploid zygote is
  homozygous at the CSD locus (producing a sterile/inviable diploid male).
- `diploid_male_fraction = sex_ratio_female / k_eff`: fraction of total offspring that are
  sterile diploid males.
- `fecundity_factor = clamp(1 - penalty_scale * diploid_male_fraction, 0, 1)`: multiplicative
  colony/reproductive fecundity factor (use `sex_ratio_female = 1.0` for female-only matrix
  models or `penalty_scale = 2.0` when matched-mating colonies suffer complete failure).
- `load = 1 - fecundity_factor`: realized CSD fecundity load in `[0, 1]`.

Returns `(; k_eff, matched_mating_prob, diploid_male_fraction, fecundity_factor, load)`.
"""
function csd_diploid_male_load(k_eff::Real; sex_ratio_female::Real=0.5,
                               penalty_scale::Real=1.0)
    k = Float64(k_eff)
    (!isnan(k) && k >= 1.0) ||
        throw(GeneticsDomainError(:k_eff, k_eff,
                                  "effective CSD allele number k_eff must be >= 1.0 (or Inf)"))
    sf = _check_prob(sex_ratio_female, :sex_ratio_female; errtype=GeneticsDomainError)
    ps = _check_nonneg(penalty_scale, :penalty_scale; errtype=GeneticsDomainError)
    p_match = isinf(k) ? 0.0 : (1.0 / k)
    dm_frac = sf * p_match
    fec_fac = clamp(1.0 - ps * dm_frac, 0.0, 1.0)
    return (; k_eff=k, matched_mating_prob=p_match, diploid_male_fraction=dm_frac,
            fecundity_factor=fec_fac, load=1.0 - fec_fac)
end

"""
    CSDDiploidMaleCoupling(; initial_alleles=10.0, sex_ratio_female=0.5,
                           penalty_scale=1.0, ne_nc_ratio=0.2,
                           ne_definition=ProportionalEffectiveSize(ne_nc_ratio),
                           generation_length=1.0, initial_inbreeding=0.0,
                           donor_alleles=initial_alleles)

Pluggable eco-evolutionary genetic coupling (`<: AbstractGeneticCoupling`) modelling the
Zayed & Packer (2005) **diploid male extinction vortex** in haplodiploid species with
single-locus Complementary Sex Determination (CSD).

Tracks effective CSD allele number ``k_{\\text{eff}} \\ge 1`` under Wright–Fisher drift from
any pluggable `EcologicalInterfaces.AbstractEffectiveSizeDefinition` `ne_definition` (such as
`EffectivePopulationSize.HaplodiploidEffectiveSize()` or `ProportionalEffectiveSize`):

```math
H_t = 1 - \\frac{1}{k_{\\text{eff},t}}, \\qquad
H_{t+1} = H_t \\left(1 - \\frac{1}{2 N_{e,t}}\\right)^{1/G}, \\qquad
k_{\\text{eff},t+1} = \\frac{1}{1 - H_{t+1}}.
```

CSD diploid-male production imposes a multiplicative colony fecundity penalty via
[`genetic_fecundity_factor`](@ref) (computed by [`csd_diploid_male_load`](@ref)) while
leaving baseline survival unaffected (`genetic_fitness_factor == 1.0`). Unrelated donor
gene flow ([`apply_gene_flow!`](@ref)) replenishes ``k_{\\text{eff}}`` by admixing
resident CSD homozygosity ``1 / k_{\\text{eff}}`` with unrelated donor homozygosity
``1 / \\text{donor\\_alleles}``:
``J' = (1 - m)^2 / k_{\\text{eff}} + m^2 / k_{\\text{donor}}``.
"""
struct CSDDiploidMaleCoupling{D<:AbstractEffectiveSizeDefinition} <: AbstractGeneticCoupling
    initial_alleles::Float64
    sex_ratio_female::Float64
    penalty_scale::Float64
    ne_nc_ratio::Float64
    ne_definition::D
    generation_length::Float64
    initial_inbreeding::Float64
    donor_alleles::Float64
end

function CSDDiploidMaleCoupling(; initial_alleles::Real=10.0, sex_ratio_female::Real=0.5,
                                penalty_scale::Real=1.0, ne_nc_ratio::Real=0.2,
                                ne_definition::Union{Nothing,
                                                     AbstractEffectiveSizeDefinition}=nothing,
                                generation_length::Real=1.0, initial_inbreeding::Real=0.0,
                                donor_alleles::Union{Nothing,Real}=nothing)
    k0 = Float64(initial_alleles)
    (isfinite(k0) && k0 >= 1.0) ||
        throw(GeneticsDomainError(:initial_alleles, initial_alleles,
                                  "initial_alleles must be finite and >= 1.0"))
    sf = _check_prob(sex_ratio_female, :sex_ratio_female; errtype=GeneticsDomainError)
    ps = _check_nonneg(penalty_scale, :penalty_scale; errtype=GeneticsDomainError)
    r_ne = _check_prob(ne_nc_ratio, :ne_nc_ratio; strict_lower=true,
                       errtype=GeneticsDomainError)
    eff_def = ne_definition === nothing ? ProportionalEffectiveSize(r_ne) : ne_definition
    eff_ratio = eff_def isa ProportionalEffectiveSize ? eff_def.rho :
                (eff_def isa TemporalHarmonicEffectiveSize &&
                 eff_def.inner isa ProportionalEffectiveSize ? eff_def.inner.rho : r_ne)
    G = _check_pos(generation_length, :generation_length; errtype=GeneticsDomainError)
    F0 = _check_prob(initial_inbreeding, :initial_inbreeding; strict_upper=true,
                     errtype=GeneticsDomainError)
    kd = if donor_alleles === nothing
        k0
    else
        v = Float64(donor_alleles)
        (!isnan(v) && v >= 1.0) ||
            throw(GeneticsDomainError(:donor_alleles, donor_alleles,
                                      "donor_alleles must be >= 1.0 (or Inf)"))
        v
    end
    return CSDDiploidMaleCoupling{typeof(eff_def)}(k0, sf, ps, eff_ratio, eff_def, G, F0,
                                                   kd)
end

function baseline_coupling(c::CSDDiploidMaleCoupling)
    return CSDDiploidMaleCoupling(; initial_alleles=c.initial_alleles,
                                  sex_ratio_female=c.sex_ratio_female, penalty_scale=0.0,
                                  ne_nc_ratio=c.ne_nc_ratio, ne_definition=c.ne_definition,
                                  generation_length=c.generation_length,
                                  initial_inbreeding=c.initial_inbreeding,
                                  donor_alleles=c.donor_alleles)
end

"""
    CSDDiploidMaleState <: AbstractGeneticState

Mutable per-replicate genetic state for [`CSDDiploidMaleCoupling`](@ref), tracking current
effective CSD allele number `k_eff`, pedigree inbreeding `F`, effective population size
`Ne`, pluggable `ne_definition`, per-step effective-size history `ne_history`, and CSD
penalty parameters.
"""
mutable struct CSDDiploidMaleState{D<:AbstractEffectiveSizeDefinition} <:
               AbstractGeneticState
    k_eff::Float64
    F::Float64
    Ne::Float64
    sex_ratio_female::Float64
    penalty_scale::Float64
    ne_nc_ratio::Float64
    ne_definition::D
    ne_history::Vector{Float64}
    inv_G::Float64
    donor_alleles::Float64
end

function init_genetic_state(c::CSDDiploidMaleCoupling{D}, n0::Real,
                            ::AbstractRNG) where {D<:AbstractEffectiveSizeDefinition}
    ne0 = _eval_step_ne(c.ne_definition, Float64(n0), c.ne_nc_ratio)
    return CSDDiploidMaleState{D}(c.initial_alleles, c.initial_inbreeding, ne0,
                                  c.sex_ratio_female, c.penalty_scale, c.ne_nc_ratio,
                                  c.ne_definition, Float64[ne0], 1.0 / c.generation_length,
                                  c.donor_alleles)
end

@inline genetic_fitness_factor(::CSDDiploidMaleState) = 1.0

@inline function genetic_fecundity_factor(st::CSDDiploidMaleState)
    return csd_diploid_male_load(st.k_eff; sex_ratio_female=st.sex_ratio_female,
                                 penalty_scale=st.penalty_scale).fecundity_factor
end

function step_genetics!(st::CSDDiploidMaleState, census_size::Real, ::AbstractRNG)
    nc = Float64(census_size)
    if nc <= 0.0
        st.Ne = 0.0
        return st
    end
    ne_step = _eval_step_ne(st.ne_definition, nc, st.ne_nc_ratio)
    push!(st.ne_history, ne_step)
    F_prev = st.F
    if isfinite(ne_step)
        ret = (1.0 - 1.0 / (2.0 * ne_step))^st.inv_G
        st.F = 1.0 - (1.0 - st.F) * ret
        H_next = (1.0 - 1.0 / st.k_eff) * ret
        st.k_eff = H_next <= 0.0 ? 1.0 : max(1.0, 1.0 / (1.0 - H_next))
    end
    if st.ne_definition isa InbreedingEffectiveSize
        est = effective_size(st.ne_definition, F_prev, st.F)
        st.Ne = isfinite(est.value) ? est.value : ne_step
    elseif st.ne_definition isa TemporalHarmonicEffectiveSize
        est = effective_size(st.ne_definition, st.ne_history)
        st.Ne = isfinite(est.value) ? est.value : ne_step
    else
        st.Ne = ne_step
    end
    return st
end

function apply_gene_flow!(st::CSDDiploidMaleState, n_migrants::Real, census_size::Real,
                          ::AbstractRNG; outbreeding_penalty::Real=0.0)
    nm = _check_nonneg(n_migrants, :n_migrants; errtype=GeneticsDomainError)
    nc = _check_nonneg(census_size, :census_size; errtype=GeneticsDomainError)
    δ = _check_prob(outbreeding_penalty, :outbreeding_penalty; strict_upper=true,
                    errtype=GeneticsDomainError)
    (nm == 0.0 || (nc + nm) <= 0.0) && return 1.0
    m_frac = nm / (nc + nm)
    st.F = (1.0 - m_frac)^2 * st.F
    j_res = 1.0 / st.k_eff
    j_don = isinf(st.donor_alleles) ? 0.0 : (1.0 / st.donor_alleles)
    j_new = clamp((1.0 - m_frac)^2 * j_res + (m_frac * m_frac) * j_don, 1e-15, 1.0)
    st.k_eff = max(1.0, 1.0 / j_new)
    st.Ne = _eval_step_ne(st.ne_definition, nc + nm, st.ne_nc_ratio)
    return 1.0 - 2.0 * m_frac * (1.0 - m_frac) * δ
end

function genetic_summary(st::CSDDiploidMaleState)
    ld = csd_diploid_male_load(st.k_eff; sex_ratio_female=st.sex_ratio_female,
                               penalty_scale=st.penalty_scale)
    return (; F=st.F, Ne=st.Ne, fitness_factor=ld.fecundity_factor,
            fecundity_factor=ld.fecundity_factor, k_eff=st.k_eff,
            matched_mating_prob=ld.matched_mating_prob,
            diploid_male_fraction=ld.diploid_male_fraction)
end

# ==============================================================================
# 3. Extinction Vortex Specification & Simulation
# ==============================================================================

function _resolve_affected_stages(S::Int, affected_survival_stages,
                                  genetics::AbstractGeneticCoupling)
    raw = if affected_survival_stages !== nothing
        affected_survival_stages
    elseif genetics isa ParametricInbreedingCoupling &&
           genetics.affected_survival_stages !== nothing
        genetics.affected_survival_stages
    else
        nothing
    end
    if raw === nothing
        return collect(1:S)
    end
    st = sort(unique(Int[Int(s) for s in raw]))
    all(s -> 1 <= s <= S, st) ||
        throw(GeneticsDomainError(:affected_survival_stages, raw,
                                  "stage indices must lie in 1:$S"))
    return st
end

"""
    ExtinctionVortexSpec(demography::StochasticPVAModel;
                         genetics=ParametricInbreedingCoupling(),
                         n0, horizon=50, n_reps=500,
                         quasi_extinction_threshold=1,
                         affected_survival_stages=nothing,
                         conf=0.95, store_trajectories=false)
    ExtinctionVortexSpec(eco::EcoEvoPVAModel; n0, horizon=50, n_reps=500,
                         quasi_extinction_threshold=1, conf=0.95,
                         store_trajectories=false)

Immutable specification for a coupled eco-evolutionary extinction-vortex simulation
combining demographic stochasticity, environmental stochasticity, catastrophes, density
dependence, Allee effects, and genetic inbreeding depression via any
[`AbstractGeneticCoupling`](@ref).
"""
struct ExtinctionVortexSpec{C<:AbstractGeneticCoupling,N}
    demography::StochasticPVAModel
    genetics::C
    n0::N
    horizon::Int
    n_reps::Int
    quasi_extinction_threshold::Float64
    affected_survival_stages::Vector{Int}
    conf::Float64
    store_trajectories::Bool
end

function ExtinctionVortexSpec(demography::StochasticPVAModel;
                              genetics::Union{Nothing,AbstractGeneticCoupling}=nothing,
                              ne_definition::Union{Nothing,AbstractEffectiveSizeDefinition}=nothing,
                              n0, horizon::Integer=50, n_reps::Integer=500,
                              quasi_extinction_threshold::Real=1,
                              affected_survival_stages::Union{Nothing,
                                                              AbstractVector{<:Integer}}=nothing,
                              conf::Real=0.95, store_trajectories::Bool=false)
    H = Int(horizon)
    H >= 1 || throw(PVADomainError(:horizon, horizon, "horizon must be >= 1"))
    R = Int(n_reps)
    R >= 1 || throw(PVADomainError(:n_reps, n_reps, "n_reps must be >= 1"))
    nx = _check_nonneg(quasi_extinction_threshold, :quasi_extinction_threshold)
    c = _check_conf(conf)
    eff_gen = genetics === nothing ? ParametricInbreedingCoupling(; ne_definition) :
              genetics
    S = size(demography.U, 1)
    # Validate n0 early so invalid stage vectors fail at spec construction
    n0_clean = n0 isa AbstractVector ? collect(Float64, n0) : Float64(n0)
    _normalize_stage_vector(n0_clean, S, demography.stable_dist)
    stages = _resolve_affected_stages(S, affected_survival_stages, eff_gen)
    return ExtinctionVortexSpec{typeof(eff_gen),typeof(n0_clean)}(demography, eff_gen,
                                                                  n0_clean, H, R, nx,
                                                                  stages, c,
                                                                  store_trajectories)
end

function ExtinctionVortexSpec(eco::EcoEvoPVAModel; n0, horizon::Integer=50,
                              n_reps::Integer=500, quasi_extinction_threshold::Real=1,
                              conf::Real=0.95, store_trajectories::Bool=false)
    return ExtinctionVortexSpec(eco.demography; genetics=ParametricInbreedingCoupling(eco),
                                n0, horizon, n_reps, quasi_extinction_threshold,
                                affected_survival_stages=eco.affected_survival_stages, conf,
                                store_trajectories)
end

"""
    ExtinctionVortexResult

Immutable result of [`simulate_extinction_vortex`](@ref) / [`extinction_vortex_pva`](@ref),
comparing a coupled eco-evolutionary extinction-vortex simulation against its paired Common
Random Numbers demographic baseline without inbreeding depression.

# Fields
- `vortex::PVAResult`, `baseline::PVAResult`: full PVA results with and without genetic
  inbreeding depression.
- `times::Vector{Int}`: time steps `0:horizon`.
- `extinction_prob::Vector{Float64}`: cumulative quasi-extinction probability under the
  extinction vortex.
- `final_extinction_prob::Float64`, `baseline_extinction_prob::Float64`: horizon
  quasi-extinction probabilities with and without inbreeding depression.
- `time_to_extinction::Vector{Float64}`: empirical hitting-time distribution across extinct
  replicates of the vortex simulation.
- `mean_time_to_extinction::Float64`, `median_time_to_extinction::Float64`: conditional
  mean and median hitting times among extinct vortex replicates.
- `mean_abundance::Vector{Float64}`: mean census abundance ``\\bar{N}(t)``.
- `mean_inbreeding::Vector{Float64}`: mean inbreeding coefficient ``\\bar{F}(t)`` across
  surviving replicates (carrying forward the last-extant mean inbreeding if all replicates
  go extinct).
- `mean_ne::Vector{Float64}`: mean effective population size ``\\bar{N}_e(t)`` across
  surviving replicates.
- `mean_fitness_factor::Vector{Float64}`: mean genetic survival fitness multiplier across
  surviving replicates.
- `vortex_acceleration_ratio::Float64`: ratio of final extinction probability with vs
  without inbreeding depression (`1.0` if both are zero, `Inf` if baseline is zero and
  vortex is positive).
- `time_acceleration_ratio::Float64`: ratio of baseline to vortex conditional mean time to
  extinction (`> 1` when inbreeding accelerates extinction; `NaN` if either has no
  extinctions).
"""
struct ExtinctionVortexResult
    vortex::PVAResult
    baseline::PVAResult
    times::Vector{Int}
    extinction_prob::Vector{Float64}
    final_extinction_prob::Float64
    baseline_extinction_prob::Float64
    time_to_extinction::Vector{Float64}
    mean_time_to_extinction::Float64
    median_time_to_extinction::Float64
    mean_abundance::Vector{Float64}
    mean_inbreeding::Vector{Float64}
    mean_ne::Vector{Float64}
    mean_fitness_factor::Vector{Float64}
    vortex_acceleration_ratio::Float64
    time_acceleration_ratio::Float64
end

# Shared coupled simulator engine for ExtinctionVortexSpec and GeneticRescueSpec.
# Uses three separated Xoshiro sub-streams per replicate (env, demo, genetics) for exact
# Common Random Numbers across paired comparisons, and zero boxed closure variables.
function _run_coupled_core(m::StochasticPVAModel, genetics::AbstractGeneticCoupling, n0,
                           horizon::Int, n_reps::Int, nx::Float64,
                           affected_stages::Vector{Int}, conf::Float64,
                           q_probs::Vector{Float64}, store_trajectories::Bool,
                           base_seed::UInt64;
                           sched_map::Dict{Int,Float64}=Dict{Int,Float64}(),
                           pulse_size::Float64=0.0, frequency::Int=0, start_time::Int=1,
                           trigger_n::Float64=0.0, trigger_f::Float64=1.0, cooldown::Int=1,
                           max_events::Int=0, migrant_stage::Int=size(m.U, 1),
                           outbreeding_penalty::Float64=0.0,
                           recovery_threshold::Float64=Inf)
    S = size(m.U, 1)
    n0_vec = _normalize_stage_vector(n0, S, m.stable_dist)
    n0_int = _normalize_integer_stages(n0_vec)
    n0_start = m.demographic_stochasticity ? Float64.(n0_int) : copy(n0_vec)

    tot_mat = Matrix{Float64}(undef, n_reps, horizon + 1)
    hit_times = fill(-1, n_reps)
    r_rep_means = Vector{Float64}(undef, n_reps)
    n_valid_r = 0

    F_sum = zeros(Float64, horizon + 1)
    Ne_sum = zeros(Float64, horizon + 1)
    fit_sum = zeros(Float64, horizon + 1)
    gen_cnt = zeros(Int, horizon + 1)

    U_buf = Matrix{Float64}(undef, S, S)
    F_buf = Matrix{Float64}(undef, S, S)
    z_env = Vector{Float64}(undef, 2 * S)
    eps_buf = Vector{Float64}(undef, 2 * S)
    n_curr = Vector{Float64}(undef, S)
    n_next = Vector{Float64}(undef, S)
    n_curr_int = Vector{Int}(undef, S)
    n_next_int = Vector{Int}(undef, S)
    surv_mult = ones(Float64, S)
    affected_mask = falses(S)
    for st in affected_stages
        affected_mask[st] = true
    end

    init_tot = sum(n0_start)
    rescue_enabled = (!isempty(sched_map) || frequency > 0 || trigger_n > 0.0 ||
                      trigger_f < 1.0) && max_events > 0
    total_events = 0
    total_migrants_all = 0.0
    recovered_count = 0
    F0_sum = 0.0

    @inbounds for rep in 1:n_reps
        env_rng = Xoshiro(hash((base_seed, rep, UInt64(0x9e3779b97f4a7c15))))
        demo_rng = Xoshiro(hash((base_seed, rep, UInt64(0xbf58476d1ce4e5b9))))
        gen_rng = Xoshiro(hash((base_seed, rep, UInt64(0x94d049bb133111eb))))

        for k in 1:(2 * S)
            eps_buf[k] = randn(env_rng)
        end
        for i in 1:(2 * S)
            acc = 0.0
            for j in 1:(2 * S)
                acc += m.env_chol[i, j] * eps_buf[j]
            end
            z_env[i] = acc
        end

        copyto!(n_curr, n0_start)
        copyto!(n_curr_int, n0_int)
        gstate = init_genetic_state(genetics, init_tot, gen_rng)
        gs0 = genetic_summary(gstate)
        F_curr = Float64(gs0.F)
        F0_sum += F_curr

        tot_mat[rep, 1] = init_tot
        if init_tot > 0.0
            F_sum[1] += F_curr
            Ne_sum[1] += Float64(gs0.Ne)
            fit_sum[1] += Float64(gs0.fitness_factor)
            gen_cnt[1] += 1
        end
        extinct = init_tot <= nx
        if extinct
            hit_times[rep] = 0
        end
        prev_tot = init_tot
        log_r_sum = 0.0
        log_r_cnt = 0
        events_used = 0
        last_event_t = -cooldown

        for t in 1:horizon
            out_mult = 1.0
            if rescue_enabled && prev_tot > 0.0 && events_used < max_events
                nmig = 0.0
                if haskey(sched_map, t)
                    nmig = sched_map[t]
                elseif frequency > 0 && t >= start_time && (t - start_time) % frequency == 0
                    nmig = pulse_size
                elseif t >= start_time && (t - last_event_t) >= cooldown
                    trig_n = (trigger_n > 0.0) && (prev_tot <= trigger_n)
                    trig_f = (trigger_f < 1.0) && (F_curr >= trigger_f)
                    if trig_n || trig_f
                        nmig = pulse_size
                    end
                end
                if nmig > 0.0
                    out_mult = Float64(apply_gene_flow!(gstate, nmig, prev_tot, gen_rng;
                                                        outbreeding_penalty))
                    if m.demographic_stochasticity
                        n_add = round(Int, nmig)
                        n_curr_int[migrant_stage] += n_add
                        n_curr[migrant_stage] = Float64(n_curr_int[migrant_stage])
                        total_migrants_all += Float64(n_add)
                    else
                        n_curr[migrant_stage] += nmig
                        total_migrants_all += nmig
                    end
                    prev_tot = sum(n_curr)
                    events_used += 1
                    total_events += 1
                    last_event_t = t
                end
            end

            w_surv = clamp(Float64(genetic_fitness_factor(gstate)) * out_mult, 0.0, 1.0)
            w_fec = max(0.0, Float64(genetic_fecundity_factor(gstate)) * out_mult)
            for j in 1:S
                surv_mult[j] = affected_mask[j] ? w_surv : 1.0
            end

            new_tot = _step_mechanistic!(n_next, n_next_int, U_buf, F_buf, z_env, eps_buf,
                                         m, n_curr, n_curr_int, env_rng, demo_rng,
                                         surv_mult, w_fec)
            tot_mat[rep, t + 1] = new_tot
            if prev_tot > 0.0 && new_tot > 0.0
                log_r_sum += log(new_tot / prev_tot)
                log_r_cnt += 1
            end

            if new_tot > 0.0
                step_genetics!(gstate, new_tot, gen_rng)
                gs = genetic_summary(gstate)
                F_curr = Float64(gs.F)
                F_sum[t + 1] += F_curr
                Ne_sum[t + 1] += Float64(gs.Ne)
                fit_sum[t + 1] += Float64(gs.fitness_factor)
                gen_cnt[t + 1] += 1
            end

            if !extinct && new_tot <= nx
                extinct = true
                hit_times[rep] = t
            end
            copyto!(n_curr, n_next)
            copyto!(n_curr_int, n_next_int)
            prev_tot = new_tot
        end
        if log_r_cnt > 0
            n_valid_r += 1
            r_rep_means[n_valid_r] = log_r_sum / log_r_cnt
        end
        if isfinite(recovery_threshold) && tot_mat[rep, horizon + 1] >= recovery_threshold
            recovered_count += 1
        end
    end

    mean_F = Vector{Float64}(undef, horizon + 1)
    mean_Ne = Vector{Float64}(undef, horizon + 1)
    mean_fit = Vector{Float64}(undef, horizon + 1)
    F0_fallback = F0_sum / n_reps
    @inbounds for idx in 1:(horizon + 1)
        cnt = gen_cnt[idx]
        if cnt > 0
            mean_F[idx] = F_sum[idx] / cnt
            mean_Ne[idx] = Ne_sum[idx] / cnt
            mean_fit[idx] = fit_sum[idx] / cnt
        else
            mean_F[idx] = idx > 1 ? mean_F[idx - 1] : F0_fallback
            mean_Ne[idx] = NaN
            mean_fit[idx] = NaN
        end
    end
    pva = _summarize_pva_runs(tot_mat, hit_times, r_rep_means, n_valid_r, n0_start, nx,
                              conf, q_probs, store_trajectories, mean_F)
    tte = Float64[]
    for h in hit_times
        if h >= 0
            push!(tte, Float64(h))
        end
    end
    return (; pva, mean_F, mean_Ne, mean_fit, time_to_extinction=tte,
            mean_events=total_events / n_reps,
            mean_migrants=total_migrants_all / n_reps,
            recovery_prob=recovered_count / n_reps)
end

"""
    simulate_extinction_vortex(spec::ExtinctionVortexSpec;
                               rng::AbstractRNG=Xoshiro(1)) -> ExtinctionVortexResult

Run a paired Common Random Numbers eco-evolutionary extinction-vortex simulation from
`spec`, returning full extinction-probability trajectories, empirical time-to-extinction
distribution, mean abundance ``\\bar{N}(t)``, mean inbreeding ``\\bar{F}(t)``, mean
effective population size ``\\bar{N}_e(t)``, and the vortex acceleration ratio relative to
the paired demographic baseline without inbreeding depression.
"""
function simulate_extinction_vortex(spec::ExtinctionVortexSpec; rng::AbstractRNG=Xoshiro(1))
    q_probs = Float64[0.05, 0.25, 0.5, 0.75, 0.95]
    base_seed = rand(rng, UInt64)
    vortex_run = _run_coupled_core(spec.demography, spec.genetics, spec.n0, spec.horizon,
                                   spec.n_reps, spec.quasi_extinction_threshold,
                                   spec.affected_survival_stages, spec.conf, q_probs,
                                   spec.store_trajectories, base_seed)
    base_gen = baseline_coupling(spec.genetics)
    base_run = _run_coupled_core(spec.demography, base_gen, spec.n0, spec.horizon,
                                 spec.n_reps, spec.quasi_extinction_threshold,
                                 spec.affected_survival_stages, spec.conf, q_probs,
                                 spec.store_trajectories, base_seed)

    p_v = vortex_run.pva.final_extinction_prob
    p_b = base_run.pva.final_extinction_prob
    vortex_ratio = if p_b > 0.0
        p_v / p_b
    elseif p_v > 0.0
        Inf
    else
        1.0
    end
    tte_v = vortex_run.pva.mean_time_to_extinction
    tte_b = base_run.pva.mean_time_to_extinction
    time_ratio = (isfinite(tte_b) && isfinite(tte_v) && tte_v > 0.0) ? (tte_b / tte_v) : NaN

    return ExtinctionVortexResult(vortex_run.pva, base_run.pva, copy(vortex_run.pva.times),
                                  copy(vortex_run.pva.extinction_prob), p_v, p_b,
                                  vortex_run.time_to_extinction, tte_v,
                                  vortex_run.pva.median_time_to_extinction,
                                  copy(vortex_run.pva.mean_abundance), vortex_run.mean_F,
                                  vortex_run.mean_Ne, vortex_run.mean_fit, vortex_ratio,
                                  time_ratio)
end

"""
    extinction_vortex_pva(spec::ExtinctionVortexSpec; rng=Xoshiro(1)) -> ExtinctionVortexResult
    extinction_vortex_pva(demography::StochasticPVAModel; genetics=ParametricInbreedingCoupling(),
                          n0, kwargs...) -> ExtinctionVortexResult
    extinction_vortex_pva(eco::EcoEvoPVAModel; n0, kwargs...) -> ExtinctionVortexResult

Convenience entry point for [`simulate_extinction_vortex`](@ref), constructing an
[`ExtinctionVortexSpec`](@ref) when called directly on a demographic or eco-evolutionary
model.
"""
function extinction_vortex_pva(spec::ExtinctionVortexSpec; rng::AbstractRNG=Xoshiro(1))
    return simulate_extinction_vortex(spec; rng)
end

function extinction_vortex_pva(demography::StochasticPVAModel;
                               genetics::Union{Nothing,AbstractGeneticCoupling}=nothing,
                               ne_definition::Union{Nothing,
                                                    AbstractEffectiveSizeDefinition}=nothing,
                               n0, horizon::Integer=50, n_reps::Integer=500,
                               quasi_extinction_threshold::Real=1,
                               affected_survival_stages::Union{Nothing,
                                                               AbstractVector{<:Integer}}=nothing,
                               conf::Real=0.95, store_trajectories::Bool=false,
                               rng::AbstractRNG=Xoshiro(1))
    spec = ExtinctionVortexSpec(demography; genetics, ne_definition, n0, horizon, n_reps,
                                quasi_extinction_threshold, affected_survival_stages, conf,
                                store_trajectories)
    return simulate_extinction_vortex(spec; rng)
end

function extinction_vortex_pva(eco::EcoEvoPVAModel; n0, horizon::Integer=50,
                               n_reps::Integer=500, quasi_extinction_threshold::Real=1,
                               conf::Real=0.95, store_trajectories::Bool=false,
                               rng::AbstractRNG=Xoshiro(1))
    spec = ExtinctionVortexSpec(eco; n0, horizon, n_reps, quasi_extinction_threshold, conf,
                                store_trajectories)
    return simulate_extinction_vortex(spec; rng)
end

# ==============================================================================
# 4. Genetic Rescue Policy Specification & Evaluation
# ==============================================================================

"""
    GeneticRescueSpec(demography::StochasticPVAModel;
                      genetics=ParametricInbreedingCoupling(),
                      n0, horizon=50, n_reps=500,
                      quasi_extinction_threshold=1,
                      recovery_threshold=nothing,
                      pulse_size=5,
                      migrant_times=Int[],
                      frequency=0,
                      start_time=1,
                      trigger_n=0.0,
                      trigger_f=1.0,
                      cooldown=1,
                      max_events=horizon,
                      migrant_stage=size(demography.U, 1),
                      outbreeding_penalty=0.0,
                      affected_survival_stages=nothing,
                      conf=0.95)

Immutable policy specification for evaluating donor translocation / assisted gene flow
strategies under any [`AbstractGeneticCoupling`](@ref).

Supports explicit scheduled pulses (`migrant_times`), periodic introductions (`frequency`),
abundance-triggered rescue (`trigger_n`: trigger when extant ``N_t \\le`` `trigger_n`),
and inbreeding-triggered rescue (`trigger_f`: trigger when ``F_t \\ge`` `trigger_f`), with
minimum inter-event `cooldown` and budget cap `max_events`.
"""
struct GeneticRescueSpec{C<:AbstractGeneticCoupling,N}
    demography::StochasticPVAModel
    genetics::C
    n0::N
    horizon::Int
    n_reps::Int
    quasi_extinction_threshold::Float64
    recovery_threshold::Float64
    pulse_size::Float64
    migrant_times::Vector{Int}
    frequency::Int
    start_time::Int
    trigger_n::Float64
    trigger_f::Float64
    cooldown::Int
    max_events::Int
    migrant_stage::Int
    outbreeding_penalty::Float64
    affected_survival_stages::Vector{Int}
    conf::Float64
end

function GeneticRescueSpec(demography::StochasticPVAModel;
                           genetics::Union{Nothing,AbstractGeneticCoupling}=nothing,
                           ne_definition::Union{Nothing,
                                                AbstractEffectiveSizeDefinition}=nothing,
                           n0, horizon::Integer=50, n_reps::Integer=500,
                           quasi_extinction_threshold::Real=1,
                           recovery_threshold::Union{Nothing,Real}=nothing,
                           pulse_size::Real=5,
                           migrant_times::AbstractVector{<:Integer}=Int[],
                           frequency::Integer=0, start_time::Integer=1,
                           trigger_n::Real=0.0, trigger_f::Real=1.0, cooldown::Integer=1,
                           max_events::Integer=horizon,
                           migrant_stage::Integer=size(demography.U, 1),
                           outbreeding_penalty::Real=0.0,
                           affected_survival_stages::Union{Nothing,
                                                           AbstractVector{<:Integer}}=nothing,
                           conf::Real=0.95)
    H = Int(horizon)
    H >= 1 || throw(PVADomainError(:horizon, horizon, "horizon must be >= 1"))
    R = Int(n_reps)
    R >= 1 || throw(PVADomainError(:n_reps, n_reps, "n_reps must be >= 1"))
    nx = _check_nonneg(quasi_extinction_threshold, :quasi_extinction_threshold)
    c = _check_conf(conf)
    eff_gen = genetics === nothing ? ParametricInbreedingCoupling(; ne_definition) :
              genetics
    S = size(demography.U, 1)
    n0_clean = n0 isa AbstractVector ? collect(Float64, n0) : Float64(n0)
    n0_vec = _normalize_stage_vector(n0_clean, S, demography.stable_dist)
    rec_thresh = if recovery_threshold === nothing
        isfinite(demography.carrying_capacity) ? 0.5 * demography.carrying_capacity :
        max(nx + 1.0, sum(n0_vec))
    else
        _check_pos(recovery_threshold, :recovery_threshold)
    end
    ps = _check_nonneg(pulse_size, :pulse_size; errtype=GeneticsDomainError)
    mtimes = Int[Int(t) for t in migrant_times]
    all(t -> 1 <= t <= H, mtimes) ||
        throw(PVADomainError(:migrant_times, migrant_times,
                             "all migrant_times must lie in 1:$H"))
    freq = Int(frequency)
    freq >= 0 || throw(PVADomainError(:frequency, frequency, "frequency must be >= 0"))
    st_t = Int(start_time)
    (1 <= st_t <= H) ||
        throw(PVADomainError(:start_time, start_time, "start_time must lie in 1:$H"))
    tn = _check_nonneg(trigger_n, :trigger_n)
    tf = _check_prob(trigger_f, :trigger_f; errtype=GeneticsDomainError)
    cd = Int(cooldown)
    cd >= 1 || throw(PVADomainError(:cooldown, cooldown, "cooldown must be >= 1"))
    me = Int(max_events)
    me >= 0 || throw(PVADomainError(:max_events, max_events, "max_events must be >= 0"))
    ms = Int(migrant_stage)
    (1 <= ms <= S) ||
        throw(PVADomainError(:migrant_stage, migrant_stage,
                             "migrant_stage must lie in 1:$S"))
    δ = _check_prob(outbreeding_penalty, :outbreeding_penalty; strict_upper=true,
                    errtype=GeneticsDomainError)
    stages = _resolve_affected_stages(S, affected_survival_stages, eff_gen)
    return GeneticRescueSpec{typeof(eff_gen),typeof(n0_clean)}(demography, eff_gen,
                                                               n0_clean, H, R, nx,
                                                               rec_thresh, ps, mtimes,
                                                               freq, st_t, tn, tf, cd, me,
                                                               ms, δ, stages, c)
end

function GeneticRescueSpec(eco::EcoEvoPVAModel; n0, kwargs...)
    return GeneticRescueSpec(eco.demography; genetics=ParametricInbreedingCoupling(eco), n0,
                             affected_survival_stages=eco.affected_survival_stages,
                             kwargs...)
end

"""
    GeneticRescuePolicyResult

Immutable paired Common Random Numbers evaluation of a [`GeneticRescueSpec`](@ref) policy
comparing unrescued baseline dynamics against scheduled, periodic, or threshold-triggered
genetic rescue.
"""
struct GeneticRescuePolicyResult
    baseline::PVAResult
    rescued::PVAResult
    times::Vector{Int}
    baseline_extinction_prob::Float64
    rescued_extinction_prob::Float64
    extinction_prob_reduction::Float64
    baseline_recovery_prob::Float64
    rescued_recovery_prob::Float64
    recovery_prob_gain::Float64
    mean_inbreeding_baseline::Vector{Float64}
    mean_inbreeding_rescued::Vector{Float64}
    inbreeding_reduction::Float64
    mean_ne_baseline::Vector{Float64}
    mean_ne_rescued::Vector{Float64}
    mean_rescue_events::Float64
    mean_total_migrants::Float64
    recovery_threshold::Float64
end

"""
    simulate_genetic_rescue(spec::GeneticRescueSpec;
                            rng::AbstractRNG=Xoshiro(1)) -> GeneticRescuePolicyResult

Evaluate the genetic rescue policy defined by `spec` against an unrescued paired Common
Random Numbers baseline, reporting extinction-probability reduction, final inbreeding
reduction ``\\bar{F}_{\\text{base}}(T) - \\bar{F}_{\\text{resc}}(T)``, recovery probability
``P(N(T) \\ge N_{\\text{rec}})``, and mean realised rescue effort.
"""
function simulate_genetic_rescue(spec::GeneticRescueSpec; rng::AbstractRNG=Xoshiro(1))
    q_probs = Float64[0.05, 0.25, 0.5, 0.75, 0.95]
    base_seed = rand(rng, UInt64)
    sched_map = Dict{Int,Float64}()
    for t in spec.migrant_times
        sched_map[t] = get(sched_map, t, 0.0) + spec.pulse_size
    end

    base_run = _run_coupled_core(spec.demography, spec.genetics, spec.n0, spec.horizon,
                                 spec.n_reps, spec.quasi_extinction_threshold,
                                 spec.affected_survival_stages, spec.conf, q_probs, false,
                                 base_seed; recovery_threshold=spec.recovery_threshold)
    resc_run = _run_coupled_core(spec.demography, spec.genetics, spec.n0, spec.horizon,
                                 spec.n_reps, spec.quasi_extinction_threshold,
                                 spec.affected_survival_stages, spec.conf, q_probs, false,
                                 base_seed; sched_map, pulse_size=spec.pulse_size,
                                 frequency=spec.frequency, start_time=spec.start_time,
                                 trigger_n=spec.trigger_n, trigger_f=spec.trigger_f,
                                 cooldown=spec.cooldown, max_events=spec.max_events,
                                 migrant_stage=spec.migrant_stage,
                                 outbreeding_penalty=spec.outbreeding_penalty,
                                 recovery_threshold=spec.recovery_threshold)

    p_base = base_run.pva.final_extinction_prob
    p_resc = resc_run.pva.final_extinction_prob
    f_red = base_run.mean_F[end] - resc_run.mean_F[end]

    return GeneticRescuePolicyResult(base_run.pva, resc_run.pva, copy(base_run.pva.times),
                                     p_base, p_resc, p_base - p_resc,
                                     base_run.recovery_prob, resc_run.recovery_prob,
                                     resc_run.recovery_prob - base_run.recovery_prob,
                                     base_run.mean_F, resc_run.mean_F, f_red,
                                     base_run.mean_Ne, resc_run.mean_Ne,
                                     resc_run.mean_events, resc_run.mean_migrants,
                                     spec.recovery_threshold)
end

"""
    genetic_rescue_pva(spec::GeneticRescueSpec; rng=Xoshiro(1)) -> GeneticRescuePolicyResult
    genetic_rescue_pva(demography::StochasticPVAModel; genetics=ParametricInbreedingCoupling(),
                       n0, kwargs...) -> GeneticRescuePolicyResult
    genetic_rescue_pva(eco::EcoEvoPVAModel; n0, kwargs...) -> GeneticRescuePolicyResult

Convenience entry point for [`simulate_genetic_rescue`](@ref), constructing a
[`GeneticRescueSpec`](@ref) when called directly on a demographic or eco-evolutionary model.
"""
function genetic_rescue_pva(spec::GeneticRescueSpec; rng::AbstractRNG=Xoshiro(1))
    return simulate_genetic_rescue(spec; rng)
end

function genetic_rescue_pva(demography::StochasticPVAModel;
                            genetics::Union{Nothing,AbstractGeneticCoupling}=nothing,
                            ne_definition::Union{Nothing,
                                                 AbstractEffectiveSizeDefinition}=nothing,
                            n0, rng::AbstractRNG=Xoshiro(1), kwargs...)
    spec = GeneticRescueSpec(demography; genetics, ne_definition, n0, kwargs...)
    return simulate_genetic_rescue(spec; rng)
end

function genetic_rescue_pva(eco::EcoEvoPVAModel; n0, rng::AbstractRNG=Xoshiro(1), kwargs...)
    spec = GeneticRescueSpec(eco; n0, kwargs...)
    return simulate_genetic_rescue(spec; rng)
end
