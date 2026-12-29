# doe4all

Python package for the design and analysis of experiments and observational studies.

## Install

```bash
pip install .            # numpy, pandas, scipy
pip install ".[plots]"   # adds matplotlib for doe4all.plots
```

Python 3.10 or later.

## Modules

| Module | What it does |
| --- | --- |
| `doe4all.design` | Factorial, fractional factorial (resolution, aliasing), Plackett-Burman, Taguchi arrays, definitive screening, randomized block, Latin and Graeco-Latin squares, BIBD, confounded blocks, split-plot, central composite, Box-Behnken, simplex designs, Latin hypercube, D-optimal, randomize, evaluate, encode and decode |
| `doe4all.analysis` | ANOVA (one-way, multi-factor, blocks, split-plot), factorial effects, Lenth, Tukey, Dunnett, linear models, diagnostics, assumption checks, curvature and lack-of-fit tests, response surface analysis, steepest ascent, desirability |
| `doe4all.power` | Power and sample size for t tests, one-way ANOVA and two-level factorials |
| `doe4all.observational` | Propensity scores, balance tables, nearest-neighbour matching, IPW, AIPW, stratification, difference-in-differences, bootstrap intervals |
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

rsm = d.rsm_fit(ccd_data, "y", ["x1", "x2"])
print(rsm.stationary_point, rsm.nature)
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
- `anova` uses sequential sums of squares, which equal the usual ones for balanced data.

## Development

```bash
poetry install
pytest
```
