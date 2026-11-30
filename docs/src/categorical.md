# Category-Theoretic Blueprint (`CategoricalPopulationViability.jl`)

Following `ecorecipes` Architecture Decision Record 0009 (ADR 0009),
`PopulationViability.jl` maintains a strictly lean numerical core free of
categorical-algebra framework dependencies and never defines or exports reserved
categorical or ecosystem names (`compose`, `otimes`, `id`, `mcopy`, `delete`, `braid`,
`dom`, `codom`, `regret`, `regrets`, `ConvergenceError`). Its mathematical interfaces are
nevertheless organised around three exact categorical and order-theoretic invariants so
that a future companion package `CategoricalPopulationViability.jl` can lift viability
models functorially without duplicating any numerical code. Every law below is verified
directly in `test/test_algebraic_laws.jl`.

## 1. Diffusion Hitting Times as Ordered Semigroup / Monotone Risk Functors

Consider the parameter poset of geometric Brownian-motion viability scenarios:

```math
\mathcal{P} = \bigl(\mathbb{R}_{\ge 0}, \le\bigr)_t
              \times \bigl(\mathbb{R}_{> 0}, \ge\bigr)_{N_0}
              \times \bigl(\mathbb{R}_{> 0}, \le\bigr)_{N_x}
              \times \bigl(\mathbb{R}, \ge\bigr)_\mu,
```

equipped with the product partial order (increasing horizon ``t``, decreasing initial
abundance ``N_0``, increasing quasi-extinction threshold ``N_x``, decreasing drift
``\mu``). The Dennis, Munholland & Scott (1991) hitting-time cumulative distribution
function ([`quasi_extinction_prob`](@ref), [`quasi_extinction_cdf`](@ref)),

```math
G(t \mid \mu, \sigma^2, d) =
\Phi\!\left(\frac{-d - \mu t}{\sqrt{\sigma^2 t}}\right) +
\exp\!\left(\frac{-2\mu d}{\sigma^2}\right)
\Phi\!\left(\frac{-d + \mu t}{\sqrt{\sigma^2 t}}\right),
\qquad d = \ln(N_0 / N_x),
```

is an **order-preserving functor** ``G : \mathcal{P} \to ([0, 1], \le)`` satisfying:

| Algebraic / categorical law | Mathematical statement | `PopulationViability.jl` check |
|:--|:--|:--|
| Horizon monotonicity | ``t_1 \le t_2 \implies G(t_1) \le G(t_2)`` | Non-decreasing survival-to-absorption CDF |
| Abundance contravariance | ``N_{0,1} \le N_{0,2} \implies G(\cdot \mid N_{0,1}) \ge G(\cdot \mid N_{0,2})`` | Monotone bisection for [`minimum_viable_population`](@ref) |
| Threshold covariance | ``N_{x,1} \le N_{x,2} \implies G(\cdot \mid N_{x,1}) \le G(\cdot \mid N_{x,2})`` | Stricter thresholds yield higher quasi-extinction risk |
| Drift contravariance | ``\mu_1 \le \mu_2 \implies G(\cdot \mid \mu_1) \ge G(\cdot \mid \mu_2)`` | Faster population growth strictly reduces risk |
| Ratio scale invariance | ``G(\cdot \mid k N_0, k N_x) = G(\cdot \mid N_0, N_x)\ \forall k > 0`` | Factors through log-ratio ``d = \ln(N_0 / N_x)`` |
| Exact absorbing limit | ``\lim_{t \to \infty} G(t) = 1`` if ``\mu \le 0``, else ``\exp(-2\mu d / \sigma^2)`` | Verified analytically and at finite large ``t`` |

The hitting-time distribution is simultaneously an **ordered convolution semigroup** in
log-distance ``d``: crossing from ``\ln N_0`` to ``\ln N_2`` via an intermediate threshold
``\ln N_1`` (``d_{02} = d_{01} + d_{12}``) is the convolution of two Inverse-Gaussian first
passage times (strong Markov property of Brownian motion). In a categorical lift,
[`iucn_criterion_e`](@ref) acts as a finite monotone classifier (poset morphism from
extinction-risk curves to the totally ordered Red List lattice ``\mathrm{LC} < \mathrm{VU}
< \mathrm{EN} < \mathrm{CR}``).

## 2. Inbreeding Contraction Monoid and Extinction-Vortex Monotonicity

In Wright–Fisher conservation genetics ([`inbreeding_trajectory`](@ref)), retained
heterozygosity ``H_t = 1 - F_t \in (0, 1]`` evolves under the multiplicative action of
the **contraction monoid** ``((0, 1], \times, 1)``:

```math
H_{t+1} = c(N_{e,t}) \cdot H_t, \qquad c(N_e) = 1 - \frac{1}{2 N_e} \in (0, 1),
```

with exact semigroup composition across concatenated effective-size schedules
``N_e^{(1)} \mathbin{\Vert} N_e^{(2)}``:

```math
\Phi_{N_e^{(2)}} \circ \Phi_{N_e^{(1)}}(F_0) = \Phi_{N_e^{(1)} \mathbin{\Vert} N_e^{(2)}}(F_0).
```

Three monotonicity laws govern the coupled eco-evolutionary vortex
([`EcoEvoPVAModel`](@ref), [`inbreeding_depression_factor`](@ref),
[`genetic_rescue_effect`](@ref)):

1. **Strict inbreeding accumulation**: for any finite ``N_{e,t} > 1/2`` and
   ``F_0 \in [0, 1)``, ``F_t`` is strictly increasing and remains strictly inside
   ``[0, 1)``.
2. **AM–HM bottleneck dominance**: fluctuating effective population size
   [`effective_population_size`](@ref) satisfies ``N_e = H(N_1, \dots, N_T) \le
   \bar{N}``, with equality iff population size is constant.
3. **Lethal-equivalent and genetic-rescue orderings**: higher diploid lethal equivalents
   ``B`` monotonically depresses ``w(F) = \exp(-B F)`` and elevates extinction risk in
   [`EcoEvoPVAModel`](@ref), whereas unrelated migrant introduction (``m > 0``, zero
   outbreeding penalty) applies the strict contraction ``F \mapsto (1 - m)^2 F < F`` and
   strictly increases fitness.

## 3. Eradication Stopping as a Bayesian Filtering Coalgebra in **FinStoch**

In invasive-species eradication surveillance ([`rout_stopping_rule`](@ref),
[`regan_stopping_rule`](@ref)), the hidden presence state
``Z_t \in \{\text{absent}, \text{extant}\}`` and binary detection observation
``Y_t \in \{0, 1\}`` form a finite Hidden Markov Model — a **coalgebra**
``\alpha : \Delta(2) \to \Delta(2)`` in the Markov category **FinStoch** obtained by
composing:

1. **Natural persistence transition kernel** ``T_s : 2 \to 2`` with
   ``P(Z_t = 1 \mid Z_{t-1} = 1) = s`` and absorbing absence
   ``P(Z_t = 0 \mid Z_{t-1} = 0) = 1``.
2. **Imperfect-detection observation channel** ``E_{p_d} : 2 \to 2`` with
   ``P(Y_t = 0 \mid Z_t = 1) = 1 - p_d`` and ``P(Y_t = 0 \mid Z_t = 0) = 1``.

Conditioning on a non-detection ``Y_t = 0`` via Bayesian inversion yields the exact
fractional-linear (Möbius) belief-update endomorphism:

```math
\mathcal{B}_{s, p_d}(b) = \frac{s (1 - p_d) b}{1 - s p_d b},
```

which satisfies exact **coalgebraic (Chapman–Kolmogorov) iteration**:
``\mathcal{B}^{n_2}(\mathcal{B}^{n_1}(b_0)) = \mathcal{B}^{n_1 + n_2}(b_0)``, strictly
monotone convergence ``1 - \mathcal{B}^n(b_0) \uparrow 1`` as ``n \to \infty`` (whenever
``s < 1`` or ``p_d > 0`` with ``b_0 < 1``), and collapses at ``s = 1`` to the exact
multiplicative odds-ratio update ``O_n = (1 - p_d)^n O_0``.

In Regan et al. (2006) ([`regan_stopping_rule`](@ref)), composing this filtering
coalgebra with discounted linear survey and escape-damage costs yields a strictly unimodal
expected-cost functional ``J(n)`` whose exact global minimum ``n^*`` occurs at the first
crossing ``b_n \le b^*``. Through `PopulationViabilityResilienceCoreExt`, Monte Carlo and
diffusion extinction-risk approximations emit certified total-variation
`ResilienceCore.CoarseningBound`s (Dvoretzky–Kiefer–Wolfowitz, Hoeffding, Clopper–Pearson,
and diffusion-surrogate bounds) that compose sub-additively via `compose_bounds` for
downstream decision-loss certification in `DecisionAnalysis.jl` and
`CategoricalDecisionAnalysis.jl`.
