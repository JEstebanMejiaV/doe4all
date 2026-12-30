# doe4all

Python package for the design and analysis of experiments and observational studies.

## Install

```bash
pip install doe4all            # numpy, pandas, scipy
pip install "doe4all[plots]"   # adds matplotlib for doe4all.plots
```

Python 3.10 or later.

## Everyday experiments

For a small everyday question, use the beginner-friendly functions in `doe4all.personal`.
They accept ordinary lists and dictionaries and return a short answer in plain English:

```python
from doe4all.personal import compare_options

print(compare_options({
    "coffee": [7, 8, 6, 7],
    "tea": [5, 6, 5, 6],
}))
```

Use `compare_before_after` for two measurements of the same subjects and
`compare_settings` for two-choice settings. See the [everyday experiments guide](https://jestebanmejiav.github.io/doe4all/guides/everyday-experiments/) for the complete beginner workflow. The full `doe4all` API remains available for larger or more technical studies.

## Modules

| Module | What it does |
| --- | --- |
| `doe4all.design` | Factorial, fractional factorial (resolution, aliasing), Plackett-Burman, Taguchi arrays, definitive screening, randomized block, Latin and Graeco-Latin squares, BIBD, confounded blocks, split-plot, central composite, Box-Behnken, simplex designs, Latin hypercube, D-optimal, randomize, evaluate, encode and decode |
| `doe4all.analysis` | ANOVA (one-way, multi-factor, blocks, split-plot; Type I, II and III sums of squares), effect sizes, factorial effects, Lenth, Tukey, Dunnett, linear models with confidence and prediction intervals, diagnostics, assumption checks, curvature and lack-of-fit tests, response surface analysis, steepest ascent, desirability |
| `doe4all.posthoc` | p-value adjustment (Bonferroni, Holm, Hochberg, Benjamini-Hochberg, Benjamini-Yekutieli), pairwise t tests, Scheffe, Games-Howell |
| `doe4all.nonparametric` | Kruskal-Wallis, Friedman, Welch ANOVA, permutation ANOVA |
| `doe4all.transform` | Box-Cox and Yeo-Johnson transformations with confidence intervals for lambda, and their inverses |
| `doe4all.mixed` | Linear mixed models with random intercepts (REML) for split-plots, repeated measures and random blocks |
| `doe4all.power` | Power and sample size for t tests, one-way ANOVA and two-level factorials |
| `doe4all.observational` | Propensity scores, balance tables, nearest-neighbour matching, IPW, AIPW, stratification, difference-in-differences, bootstrap intervals |
| `doe4all.glm` | Generalized linear models (binomial, Poisson, gamma) by IRLS, with predictions, residuals and deviance tests |
| `doe4all.ancova` | ANCOVA, adjusted means and test of homogeneity of slopes |
| `doe4all.selection` | AIC, BIC and hierarchical forward, backward and stepwise selection of factorial terms |
| `doe4all.optimal` | D, A, I and G optimal designs with a vectorized exchange, prediction variance, fraction of design space curves and design criteria |
| `doe4all.augment` | Fold-over, center and axial points, and optimal augmentation of an existing design |
| `doe4all.robust` | Taguchi signal-to-noise ratios, crossed arrays and robust design analysis |
| `doe4all.mixture` | Scheffe mixture models, optimization on the simplex and pseudo-components |
| `doe4all.msa` | Gauge R&R and process capability (Cp, Cpk, Pp, Ppk, Cpm) |
| `doe4all.simulation` | Power by simulation for any design, model and test |
| `doe4all.plots` | Normal and half-normal effect plots, main effect and interaction plots, residual plots, contour plots, balance plots (needs matplotlib) |

Every public function is also available at the top level (`import doe4all as d`). Functions that use randomness take a `seed` argument and give identical results for the same seed.

## Examples

### Design

```python
import doe4all as d

# 2^(4-1) design with D = ABC, resolution IV
print(d.resolution("a b c d=abc"))
print(d.alias_structure("a b c d=abc"))
design = d.fractional_factorial("a b c d=abc")

# Randomized run sheet in natural units
runs = d.randomize(design, seed=1, replicates=2)
natural = d.decode(runs, {"a": (50, 70), "b": (1, 3), "c": (10, 20), "d": (0, 5)})

# Response surface and space-filling designs
ccd = d.central_composite(3, center=4)
lhs = d.latin_hypercube(20, 4, seed=0)
```

### Analysis

```python
design = d.full_factorial({"A": [-1, 1], "B": [-1, 1], "C": [-1, 1]})
effects = d.factorial_effects(design, y)       # y: responses in run order
print(d.lenth(effects["effect"]).active)       # active effects

table = d.anova(data, "yield", ["temp", "catalyst"], max_order=2)
print(d.tukey(data, "yield", "catalyst"))

table = d.anova(data, "yield", ["temp", "catalyst"], typ=3)   # unbalanced data: use Type II or III
print(d.effect_sizes(table))                                   # eta^2, partial eta^2, omega^2

fit = d.fit(data, "yield", "temp + catalyst")
print(d.conf_int(fit))
print(d.predict_interval(fit, new_runs, level=0.95, kind="prediction"))

# Non-normal or unequal-variance responses
lam = d.box_cox(data["yield"])          # lam.lmbda, lam.ci, lam.values
print(d.welch_anova(data, "yield", "catalyst"))
print(d.kruskal(data, "yield", "catalyst"))
print(d.permutation_anova(data, "yield", "catalyst", seed=1))

# Many comparisons
print(d.games_howell(data, "yield", "catalyst"))
print(d.adjust_pvalues([0.01, 0.04, 0.03, 0.005], "holm"))

# Random effects (split-plot, repeated measures)
res = d.mixed_model(data, "yield", "temp + catalyst", random=["batch"])
print(res.fixed_effects, res.variance_components)

rsm = d.rsm_fit(ccd_data, "y", ["x1", "x2"])
print(rsm.stationary_point, rsm.nature)
```

### More analysis

```python
# Counts, binary outcomes and positive skewed times
fit = d.glm(data, "defects", "temp + line", family="poisson", offset="log_hours")
print(fit.coefficients, fit.aic)
print(d.compare_glm(reduced, fit))

# Covariate adjustment
print(d.ancova(data, "yield", ["catalyst"], ["feed_rate"]))
print(d.homogeneity_of_slopes(data, "yield", "catalyst", "feed_rate"))
print(d.adjusted_means(data, "yield", "catalyst", "feed_rate"))

# Choose terms in a factorial, respecting hierarchy
sel = d.select_model(runs, "y", ["A", "B", "C", "D"], direction="both", criterion="bic")
print(sel.formula)
plots.pareto_plot(d.factorial_effects(design, y)["effect"])

# Robust design with an outer noise array
inner, outer = d.taguchi("L8"), d.full_factorial({"N1": [-1, 1], "N2": [-1, 1]})
res = d.taguchi_analysis(inner, responses, kind="nominal")   # responses: 8 x 4
print(res.importance, res.best_levels)

# Mixtures
m = d.mixture_fit(blend, "strength", ["x1", "x2", "x3"], model="quadratic")
print(d.mixture_optimum(m, maximize=True, lower={"x1": 0.1}))

# Measurement systems and capability
print(d.gauge_rr(study, "reading", "part", "operator").components)
print(d.capability(x, lsl=9.0, usl=11.0))
```

### More design

```python
# Optimal designs by any criterion, then evaluate them
cand = d.full_factorial({"a": [-1, 0, 1], "b": [-1, 0, 1], "c": [-1, 0, 1]})
res = d.optimal_design(cand, "a + b + c + a:b", 10, criterion="I", seed=1)
fds = d.fds_curve(res.design, "a + b + c + a:b", seed=1)
plots.fds_plot(fds)

# Resolve aliasing, then grow a factorial into a response surface design
folded = d.foldover(d.fractional_factorial("a b c d=ab e=ac f=bc g=abc"))
ccd = d.add_axial_points(d.full_factorial({"x1": [-1, 1], "x2": [-1, 1]}), center=3)
more = d.augment_d_optimal(existing, cand, "a + b + c + a:b", n_add=4)

# Power by simulation
design = d.full_factorial({"A": [-1, 1], "B": [-1, 1]}, replicates=4)
print(d.power_design(design, "A + B + A:B", {"Intercept": 0, "A": 0, "B": 0, "A:B": 1.0}, "A:B", n_sim=2000, seed=1))
```
### Power

```python
n = d.sample_size_ttest(effect_size=0.5, alpha=0.05, power=0.8)   # per group
p = d.power_anova(effect_size=0.25, k=4, n=20)
```

### Observational studies

```python
ps = d.propensity_scores(X, treated)
print(d.balance_table(X, treated))
ate = d.ate_aipw(y, X, treated, ps)
lo, hi = d.bootstrap_ci(lambda y, t, p: d.ate_ipw(y, t, p), y, treated, ps, seed=0)
```

### Plots

```python
from doe4all import plots

plots.half_normal_plot(effects)
plots.contour_plot(rsm.fit, "x1", "x2")
```

## Notes and limits

- `definitive_screening` supports the even `k` for which a Paley conference matrix exists (4, 6, 8, 12, 14, 18, 20, 24, 30, 32, 38).
- `graeco_latin` supports orders 3, 4, 5, 7 and larger primes. Orders 2 and 6 do not exist.
- `anova` defaults to sequential (Type I) sums of squares. For unbalanced data pass `typ=2` or `typ=3`. Types 2 and 3 do not support `whole_plot`; use `mixed_model` instead.
- `mixed_model` handles independent random intercepts, uses a dense covariance matrix (up to a few thousand rows) and reports normal-approximation p-values for fixed effects.

## Case studies

Eleven worked, realistic Jupyter notebooks in `docs/notebooks/` (process optimization, robust
design, field trials, formulation, gauge R&R and capability, A/B testing, observational
studies, counts and times, a multicenter trial, staged experimentation, and everyday
strength training experiments with `doe4all.personal`). Each one has
background, the code, the stored output of every step and the plots, so you can read it
on GitHub without running anything. They are rebuilt with `python tools/notebooks/build.py`.

## Printing results

Result objects print as readable tables, and `summary()` formats any table:

```python
fit = d.fit(data, "y", "A + B")
print(fit.summary())          # same text as print(fit)
print(d.summary(d.anova(data, "y", ["A", "B"])))
```

## Documentation

The documentation site (guides with runnable examples and the API reference) is
built with MkDocs: `pip install ".[docs]"` then `mkdocs serve`. Every Python
example in `docs/` is executed by the test suite.

## Development

```bash
poetry install
pytest                       # fast loop (25 Hypothesis examples per property)
pytest -n auto               # in parallel
pytest --runslow             # also the slow tests
HYPOTHESIS_PROFILE=ci RUN_SLOW=1 pytest -n auto   # what CI runs
black doe4all tests && isort --profile black doe4all tests && mypy
```

CI (GitHub Actions) runs black, isort, mypy, the full test suite on Python
3.10 to 3.13 (plus Windows and macOS) and builds the docs with `--strict`.