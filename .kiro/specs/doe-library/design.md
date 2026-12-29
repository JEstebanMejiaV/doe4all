# Design Document

## Overview

This design extends the existing doe4all package into a complete design of experiments (DOE) library. The implementation language is Python 3.10 or later. Runtime dependencies are numpy, pandas and scipy. matplotlib is an optional extra.

Key decisions:

- **DataFrame in, DataFrame out.** Every design generator returns a pandas DataFrame and every analysis function returns a DataFrame or a small frozen dataclass. This keeps the API consistent with the code already in `design.py`, `analysis.py` and `observational.py`.
- **Own linear algebra core.** Model fitting, ANOVA and diagnostics share one least-squares core (`_linmodel.py`) built on numpy. This avoids a statsmodels dependency (Requirement 14.2) and gives one place to test numerical behavior.
- **Formula mini-language.** Models are specified with a small formula parser (`_formula.py`) supporting main effects, interactions (`A:B`, `A*B`), and quadratic terms (`I(A**2)`). A full patsy dependency is not used.
- **Seeds everywhere.** Every function that uses randomness takes `seed: int | None` and builds its generator with `numpy.random.default_rng(seed)`. No global random state is touched.
- **Errors at the boundary.** Public functions validate arguments first and raise `ValueError`, `TypeError` or `KeyError` with a message naming the argument.
- **Plots are lazy.** `doe4all.plots` imports matplotlib inside a helper that raises an `ImportError` naming the `plots` extra.

## Architecture

```mermaid
flowchart TD
    subgraph Public API
        D[design]
        A[analysis]
        P[power]
        O[observational]
        PL[plots]
    end
    subgraph Internals
        F[_formula]
        L[_linmodel]
        V[_validate]
        T[_tables: PB generators, Taguchi arrays, BIBD catalog]
    end
    D --> V
    D --> T
    D --> L
    A --> F
    A --> L
    A --> V
    P --> V
    O --> L
    O --> V
    PL --> A
    PL --> O
```

Package layout:

```text
doe4all/
  __init__.py        re-exports every public function
  design.py          design generators, randomize, evaluate, code/decode
  analysis.py        ANOVA, effects, post-hoc, model fit, diagnostics, RSM
  power.py           power and sample size
  observational.py   propensity, matching, IPW, AIPW, DiD
  plots.py           optional matplotlib plots
  _formula.py        formula parser and model matrix builder
  _linmodel.py       OLS core
  _validate.py       argument checking helpers
  _tables.py         constant tables
```

## Components and Interfaces

All signatures omit `from __future__ import annotations` for brevity.

### design

| Function | Signature | Requirements |
| --- | --- | --- |
| `full_factorial` | `(levels: Mapping[str, Sequence], replicates: int = 1) -> DataFrame` | 1.1, 1.2, 1.6, 1.8 |
| `fractional_factorial` | `(generators: str) -> DataFrame` | 1.3, 1.7 |
| `resolution` | `(generators: str) -> int` | 1.4 |
| `alias_structure` | `(generators: str, max_order: int = 2) -> dict[str, list[str]]` | 1.5 |
| `plackett_burman` | `(k: int) -> DataFrame` | 2.1, 2.2, 2.5 |
| `taguchi` | `(name: str) -> DataFrame` | 2.3 |
| `definitive_screening` | `(k: int) -> DataFrame` | 2.4, 2.5 |
| `randomized_block` | `(treatments, n_blocks, seed=None) -> DataFrame` | 3.1 |
| `latin_square` | `(treatments, seed=None) -> DataFrame` | 3.2, 3.7 |
| `graeco_latin` | `(a, b, seed=None) -> DataFrame` | 3.3, 3.7 |
| `bibd` | `(treatments, block_size, seed=None) -> DataFrame` | 3.4, 3.7 |
| `confound_blocks` | `(design: DataFrame, confound: str) -> DataFrame` | 3.5 |
| `split_plot` | `(whole: Mapping, sub: Mapping, replicates=1, seed=None) -> DataFrame` | 3.6 |
| `central_composite` | `(k, alpha="rotatable", center=1, face=False) -> DataFrame` | 4.1 to 4.3, 4.8 |
| `box_behnken` | `(k, center=3) -> DataFrame` | 4.4, 4.8 |
| `simplex_lattice` | `(q: int, degree: int) -> DataFrame` | 4.5 |
| `simplex_centroid` | `(q: int) -> DataFrame` | 4.6 |
| `latin_hypercube` | `(n: int, k: int, seed=None) -> DataFrame` | 4.7 |
| `d_optimal` | `(candidates: DataFrame, formula: str, n_runs: int, seed=None, n_starts=10) -> DOptimalResult` | 5.1 to 5.4 |
| `randomize` | `(design, seed=None, replicates=1) -> DataFrame` | 6.1 to 6.3, 6.7 |
| `evaluate_design` | `(design: DataFrame, formula: str | None = None) -> DesignReport` | 6.4 |
| `decode` / `encode` | `(design, ranges: Mapping[str, tuple[float, float]]) -> DataFrame` | 6.5, 6.6 |

Implementation notes:

- `resolution` finds the defining relation by multiplying generator words modulo squares (symmetric difference of letter sets) and returns the shortest word length. `alias_structure` multiplies each effect by every defining word.
- `plackett_burman` uses the cyclic generator rows for N = 12, 20, 24, 36 and the Hadamard (Sylvester doubling) construction for N = 4, 8, 16, 32. Supported k is up to 11 per Requirement 2.1 by choosing the smallest N >= k+1 with N a multiple of 4 from that list.
- `definitive_screening` builds the conference-matrix-based fold-over design for even k. For odd k it adds a dummy column and drops it.
- `graeco_latin` uses the finite-field MOLS construction for prime power orders and raises `ValueError` for n = 2 and n = 6.
- `bibd` looks up a catalog of parameter sets in `_tables.py` and raises `ValueError` if the request is not in it.
- `confound_blocks` splits runs by the sign of the confounded effect contrast.
- `split_plot` assigns whole-plot identifiers, randomizes whole plots, then randomizes subplot runs within each whole plot. Whole-plot factors are constant within a `whole_plot` id.
- `latin_hypercube` permutes the n strata per factor and jitters inside each stratum.
- `d_optimal` runs a Fedorov exchange algorithm from `n_starts` random starts and keeps the best determinant.

### analysis

| Function | Signature | Requirements |
| --- | --- | --- |
| `anova` | `(data, response, factors, block=None, max_order=2, whole_plot=None) -> DataFrame` | 7.1 to 7.8 |
| `anova_oneway` | `(data, response, factor) -> DataFrame` | 7.1 (kept for compatibility) |
| `factorial_effects` | `(design, y, max_order=2) -> DataFrame` | 8.1, 8.5, 8.6 |
| `lenth` | `(effects: Series, alpha=0.05) -> LenthResult` | 8.2 |
| `tukey` | `(data, response, factor, alpha=0.05) -> DataFrame` | 8.3 |
| `dunnett` | `(data, response, factor, control, alpha=0.05) -> DataFrame` | 8.4 |
| `fit` | `(data, response, formula) -> FitResult` | 9.1, 9.6 |
| `diagnostics` | `(fit: FitResult) -> DataFrame` | 9.2 |
| `check_assumptions` | `(fit: FitResult, groups=None) -> DataFrame` | 9.3 |
| `curvature_test` | `(data, response, factors) -> DataFrame` | 9.4 |
| `lack_of_fit` | `(fit: FitResult) -> DataFrame` | 9.5 |
| `rsm_fit` | `(data, response, factors) -> RSMResult` | 10.1 to 10.3 |
| `steepest_path` | `(fit: FitResult, steps: int, step_size: float, ascent=True) -> DataFrame` | 10.4 |
| `desirability` | `(fits: Mapping[str, FitResult], targets: Mapping[str, Target], bounds) -> DataFrame` | 10.5 |

Implementation notes:

- `anova` uses sequential (Type I) sums of squares from the OLS core. For balanced data this equals Type III. Terms are added in order of interaction degree.
- With `whole_plot` supplied, the whole-plot error is the mean square of the whole-plot id nested in whole-plot factor combinations. Whole-plot terms are tested against that mean square and subplot terms against the residual.
- `tukey` and `dunnett` delegate to `scipy.stats.tukey_hsd` and `scipy.stats.dunnett` and reshape results into DataFrames with confidence intervals.
- `lenth` computes PSE = 1.5 * median(|c| for |c| < 2.5 * s0) with s0 = 1.5 * median(|c|), and a margin of error from a t quantile with d = m/3 degrees of freedom.
- `rsm_fit` fits intercept, linear, two-way interaction and squared terms. The stationary point solves `x_s = -0.5 * B^{-1} b`. Classification uses the eigenvalues of the symmetric matrix B.
- `desirability` implements Derringer-Suich one-sided and two-sided desirability functions and maximizes the geometric mean with `scipy.optimize.minimize` using bounds and multiple starts.

### power

| Function | Signature | Requirements |
| --- | --- | --- |
| `power_ttest` | `(effect_size, n, alpha=0.05, alternative="two-sided") -> float` | 11.2, 11.6 |
| `sample_size_ttest` | `(effect_size, alpha=0.05, power=0.8, alternative="two-sided") -> int` | 11.1, 11.5, 11.6 |
| `power_anova` | `(effect_size, k, n, alpha=0.05) -> float` | 11.2, 11.6 |
| `sample_size_anova` | `(effect_size, k, alpha=0.05, power=0.8) -> int` | 11.3, 11.5, 11.6 |
| `power_factorial` | `(design, effect, sigma, alpha=0.05) -> float` | 11.4, 11.6 |

Power uses the noncentral t and noncentral F distributions from scipy. Sample size searches integers upward from a normal approximation start.

### observational

| Function | Signature | Requirements |
| --- | --- | --- |
| `propensity_scores` | `(X, treated, l2=1e-6) -> ndarray` | 12.1, 12.10 |
| `standardized_mean_difference` | `(x, treated) -> float` | 12.2 |
| `balance_table` | `(X, treated, weights=None) -> DataFrame` | 12.2 |
| `match_nearest` | `(ps, treated, caliper=None) -> DataFrame` | 12.3, 12.4, 12.10 |
| `ate_ipw` | `(y, treated, ps, clip=0.01) -> float` | 12.5 |
| `ate_aipw` | `(y, X, treated, ps=None) -> float` | 12.6 |
| `bootstrap_ci` | `(estimator, *arrays, n_boot=1000, level=0.95, seed=None) -> tuple[float, float]` | 12.7 |
| `ate_stratified` | `(y, treated, ps, n_strata=5) -> float` | 12.8 |
| `diff_in_diff` | `(data, outcome, treated, post) -> float` | 12.9 |

`ate_aipw` fits a linear outcome model per arm with the OLS core and combines it with the propensity model. `bootstrap_ci` resamples unit indices with a seeded generator and returns percentile bounds.

### plots

`normal_plot`, `half_normal_plot`, `main_effects_plot`, `interaction_plot`, `residual_plots`, `contour_plot` and `balance_plot`. Each takes an optional `ax` and returns the matplotlib Axes or Figure. Requirements 13.1 to 13.6.

### Package-level

`doe4all/__init__.py` re-exports every public function and lists them in `__all__` (Requirement 14.1). `pyproject.toml` declares `matplotlib` under `[tool.poetry.extras] plots`.

## Data Models

```python
@dataclass(frozen=True)
class DesignReport:
    n_runs: int
    max_abs_correlation: float
    d_efficiency: float | None

@dataclass(frozen=True)
class DOptimalResult:
    design: pd.DataFrame
    d_efficiency: float
    log_det: float

@dataclass(frozen=True)
class FitResult:
    formula: str
    coefficients: pd.DataFrame      # estimate, std_error, t, p_value
    r_squared: float
    adj_r_squared: float
    residuals: np.ndarray
    fitted: np.ndarray
    model_matrix: pd.DataFrame
    df_resid: int
    sigma2: float
    data: pd.DataFrame

@dataclass(frozen=True)
class LenthResult:
    pse: float
    margin_of_error: float
    simultaneous_margin: float
    active: list[str]

@dataclass(frozen=True)
class RSMResult:
    fit: FitResult
    stationary_point: pd.Series
    predicted_response: float
    nature: Literal["maximum", "minimum", "saddle"]
    eigenvalues: np.ndarray

@dataclass(frozen=True)
class Target:
    kind: Literal["max", "min", "target"]
    low: float
    high: float
    target: float | None = None
    weight: float = 1.0
```

Designs in Coded_Units use columns of floats with -1, 0 and +1. Design DataFrames from blocked generators add `block`, `row`, `col` or `whole_plot` columns as documented per function.

## Error Handling

| Condition | Exception | Requirement |
| --- | --- | --- |
| Generator word uses unknown letter | `ValueError` naming the word | 1.7 |
| Factor with zero levels | `ValueError` naming the factor | 1.8 |
| Screening k above supported maximum | `ValueError` with maximum | 2.5 |
| Non-existent Latin, Graeco-Latin or BIBD | `ValueError` | 3.7 |
| k below minimum for CCD, Box-Behnken | `ValueError` with minimum | 4.8 |
| Run count below parameter count | `ValueError` | 5.4 |
| `replicates < 1` | `ValueError` | 6.7 |
| Factor with fewer than two levels | `ValueError` naming the factor | 7.6 |
| No residual degrees of freedom | `ValueError` | 7.7 |
| Missing column | `KeyError` naming the column | 7.8 |
| Design not coded -1/+1 | `ValueError` | 8.5 |
| Response and design length differ | `ValueError` | 8.6 |
| Rank-deficient model matrix | `ValueError` listing aliased terms | 9.6 |
| alpha or power outside (0, 1) | `ValueError` | 11.6 |
| Treatment missing a group | `ValueError` | 12.10 |
| matplotlib missing | `ImportError` naming the `plots` extra | 13.6 |
| Wrong argument type or value | `TypeError` or `ValueError` naming the argument | 14.7 |

Rank deficiency is detected with the QR pivot in `_linmodel.py`; the dropped pivot columns are the aliased terms.

## Testing Strategy

- **Property-based tests** use [Hypothesis](https://hypothesis.readthedocs.io) with `@settings(max_examples=100)` at minimum. Each property from the next section maps to exactly one test, tagged with a comment `# Feature: doe-library, Property N: <title>`.
- **Example tests** (pytest) cover finite catalogs (Taguchi arrays, BIBD parameter sets), textbook worked examples (split-plot ANOVA, Lenth, curvature), and thin wrappers around scipy.
- **Edge-case tests** use `pytest.mark.parametrize` for each error row in the Error Handling table.
- **Plot tests** select the Agg backend and assert that each function returns an Axes or Figure. A test that hides the matplotlib module via `monkeypatch` checks the `ImportError`.
- **Smoke tests** introspect the package: every name in `__all__` is importable, has a docstring and has type annotations, and has a test referencing it.
- **Reference models.** scipy (`f_oneway`, `tukey_hsd`, `dunnett`, `shapiro`, `levene`) and `numpy.linalg.lstsq` serve as oracles.
- Configuration, dependency lists and README content are checked by review, not by automated tests.

## Correctness Properties

A property is a statement that holds for all valid inputs. Each is validated by one Hypothesis test.

### Property 1: Full factorial completeness

*For any* mapping of factors to non-empty level lists and any replicates count n >= 1, the generated Design contains each combination of levels exactly n times, so its row count equals n times the product of the level counts.

**Validates: Requirements 1.1, 1.2, 1.6**

### Property 2: Fractional factorial generator relation

*For any* valid generator string, every entry is -1 or +1 and each word column equals the elementwise product of the base factor columns named in that word.

**Validates: Requirements 1.3**

### Property 3: Resolution and aliasing consistency

*For any* valid generator string, the reported resolution equals the length of the shortest word in the defining relation computed independently from the design matrix, and for every pair of effects listed as aliased in the Alias_Structure the two effect columns are equal or negatives of each other.

**Validates: Requirements 1.4, 1.5**

### Property 4: Orthogonal screening designs

*For any* supported k, the Plackett-Burman design has a run count that is a multiple of 4 and greater than k with pairwise orthogonal, balanced columns, and the definitive screening design has 2k+1 runs consisting of fold-over pairs and one center run.

**Validates: Requirements 2.1, 2.2, 2.4**

### Property 5: Blocked and square structure

*For any* treatments and block count, a randomized block design contains every treatment exactly once per block. *For any* order n for which they exist, a Latin square has each treatment once per row and column, and a Graeco-Latin square is a pair of Latin squares in which each treatment pair occurs exactly once.

**Validates: Requirements 3.1, 3.2, 3.3**

### Property 6: Confounding and split-plot structure

*For any* two-level factorial and confounded effect, the effect contrast is constant within each block and differs between the two blocks. *For any* split-plot request, whole-plot factors are constant within each whole-plot identifier.

**Validates: Requirements 3.5, 3.6**

### Property 7: Response surface geometry

*For any* k within range and any center count, a central composite design has 2^k + 2k + center rows with axial distance (2^k)^(1/4) in rotatable mode and 1 in face-centered mode, and a Box-Behnken design has 2k(k-1) + center rows with entries in {-1, 0, +1}.

**Validates: Requirements 4.1, 4.2, 4.3, 4.4**

### Property 8: Mixture designs sum to one

*For any* component count q and lattice degree m, every row of a simplex-lattice design has non-negative entries summing to 1 and the design has C(q+m-1, m) rows. *For any* q, a simplex-centroid design has 2^q - 1 rows each summing to 1.

**Validates: Requirements 4.5, 4.6**

### Property 9: Latin hypercube stratification

*For any* n and k, each factor column of a Latin hypercube design has exactly one value in each of the n equal-width strata of [0, 1).

**Validates: Requirements 4.7**

### Property 10: D-optimal selection

*For any* candidate set, model and feasible run count, the D-optimal design contains the requested number of rows all drawn from the candidate set, its reported D-efficiency equals the value recomputed from its model matrix, and its determinant is at least that of a randomly chosen subset of the same size.

**Validates: Requirements 5.1, 5.2**

### Property 11: Seed determinism

*For any* function that accepts a seed and any valid inputs, calling it twice with the same inputs and seed returns identical results.

**Validates: Requirements 5.3, 6.3, 12.7, 14.4**

### Property 12: Randomization is a permutation

*For any* Design and replicates count n, the randomized output has a run column equal to 1 through N and its rows form a permutation of the Design repeated n times.

**Validates: Requirements 6.1, 6.2**

### Property 13: Design evaluation metrics

*For any* coded Design, the reported run count equals its number of rows and the reported maximum absolute correlation equals the value computed with numpy from its columns, with 0 for any orthogonal design.

**Validates: Requirements 6.4**

### Property 14: Coding round trip

*For any* coded Design and any ranges with low less than high, `encode(decode(design, ranges), ranges)` equals the original Design within floating-point tolerance.

**Validates: Requirements 6.5, 6.6**

### Property 15: ANOVA decomposition and reference equivalence

*For any* balanced data set, the ANOVA_Table sums of squares and degrees of freedom over all sources, including residual, equal the total sum of squares and N - 1, and the one-way F statistic and p-value equal those of `scipy.stats.f_oneway`.

**Validates: Requirements 7.1, 7.2, 7.4**

### Property 16: Effect recovery

*For any* two-level full factorial in Coded_Units and any coefficients of a linear model with interactions, `factorial_effects` applied to the noiseless response returns twice each coefficient.

**Validates: Requirements 8.1**

### Property 17: Lenth scale equivariance

*For any* effects vector and any constant c > 0, scaling the effects by c scales the pseudo standard error and margin of error by c and leaves the set of active effects unchanged.

**Validates: Requirements 8.2**

### Property 18: Post-hoc equivalence with scipy

*For any* one-way data set with at least two levels and replicates, the Tukey and Dunnett adjusted p-values equal those returned by `scipy.stats.tukey_hsd` and `scipy.stats.dunnett`.

**Validates: Requirements 8.3, 8.4**

### Property 19: Least-squares equivalence

*For any* full-rank Design and Response, the coefficients from `fit` equal `numpy.linalg.lstsq`, R-squared lies in [0, 1], and data generated from an exact second-order model are recovered exactly by `rsm_fit`.

**Validates: Requirements 9.1, 10.1**

### Property 20: Diagnostic identities

*For any* fitted model with an intercept, the residuals sum to zero, the residuals are orthogonal to every model matrix column, and the leverages sum to the number of parameters.

**Validates: Requirements 9.2**

### Property 21: Lack-of-fit decomposition

*For any* data with replicated runs, the lack-of-fit sum of squares plus the pure-error sum of squares equals the residual sum of squares.

**Validates: Requirements 9.5**

### Property 22: Stationary point and path

*For any* exact second-order model with a non-singular quadratic matrix, the stationary point has zero gradient and its nature matches the signs of the eigenvalues. Points on the steepest ascent path have fitted response non-decreasing in step number.

**Validates: Requirements 10.2, 10.3, 10.4**

### Property 23: Desirability optimum

*For any* fitted responses, targets and bounds, the returned settings lie within the bounds and have overall desirability at least that of every point on a coarse grid over the bounds, up to a small tolerance.

**Validates: Requirements 10.5**

### Property 24: Power and sample size consistency

*For any* valid effect size, alpha and power target, the returned sample size is an integer n such that power at n is at least the target and power at n - 1 is below it. *For any* fixed inputs, power is non-decreasing in n and in effect size.

**Validates: Requirements 11.1, 11.2, 11.3, 11.4, 11.5**

### Property 25: Propensity score bounds

*For any* covariates and treatment indicator containing both groups, the Propensity_Scores have one value per unit, all strictly between 0 and 1.

**Validates: Requirements 12.1**

### Property 26: SMD antisymmetry

*For any* covariate and treatment indicator, swapping the treated and control labels negates the SMD, and the balance table has one row per covariate.

**Validates: Requirements 12.2**

### Property 27: Matching equals brute force

*For any* Propensity_Scores and treatment indicator, each matched control index is a control with minimum absolute score distance to its treated unit, and with a caliper the result is the subset of the uncapped result with distance at most the caliper.

**Validates: Requirements 12.3, 12.4**

### Property 28: Estimator identities

*For any* data, the IPW estimate with constant Propensity_Scores and the one-stratum estimate both equal the difference in group means, and the difference-in-differences estimate is unchanged by adding a constant to any group or period.

**Validates: Requirements 12.5, 12.8, 12.9**

### Property 29: Bootstrap interval ordering

*For any* sample and level in (0, 1), the bootstrap interval has lower bound at most upper bound and a wider level gives an interval that contains the narrower one for the same seed.

**Validates: Requirements 12.7**
