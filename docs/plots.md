# Plots

Plots need matplotlib (`pip install "doe4all[plots]"`). Each function returns the
matplotlib `Axes` (or `Figure` for multi-panel plots), so you can customize or save it.
Plotting is separate from the statistical calculations: a model and its tables can be
used without installing matplotlib.

```python
import matplotlib
matplotlib.use("Agg")  # no window needed
import numpy as np
import pandas as pd
import doe4all as doe
from doe4all import plots

rng = np.random.default_rng(0)
design = doe.full_factorial({"A": [-1, 1], "B": [-1, 1], "C": [-1, 1], "D": [-1, 1]})
y = 20 + 6 * design["A"] + 3 * design["B"] + rng.normal(scale=0.4, size=len(design))
effects = doe.factorial_effects(design, y)["effect"]
ax = plots.half_normal_plot(effects)
ax.figure.savefig("half_normal.png")
margin = doe.lenth(effects).margin_of_error
plots.pareto_plot(effects, margin=margin)
plots.normal_plot(effects)
```

## Model and response-surface plots

```python
ccd = doe.central_composite(2, center=4)
ccd["y"] = 10 + ccd["x1"] - 2 * ccd["x2"] - ccd["x1"] ** 2 + rng.normal(scale=0.1, size=len(ccd))
fit = doe.fit(ccd, "y", "x1 + x2 + I(x1**2)")
plots.residual_plots(fit)
plots.contour_plot(
    fit,
    "x1",
    "x2",
    units={"x1": "coded units", "x2": "coded units", "y": "MPa"},
    fixed={},
    region={"x1": (-1.68, 1.68), "x2": (-1.68, 1.68)},
)
plots.response_surface_plot(fit, "x1", "x2", units={"y": "MPa"})
```

The contour and surface functions keep the units, fixed values and displayed region in
the axis labels or title. A saved static figure therefore preserves the context of an
interactive report view.

## Confounding and influence

```python
aliases = doe.alias_structure("a b c d=abc", max_order=2)
plots.confounding_map(aliases)
diag = doe.diagnostics(fit)
diag.insert(0, "fitted", fit.fitted)
plots.influence_plot(diag)
plots.residual_diagnostics_plot(diag, order=range(len(fit.data)))
```

`confounding_map` accepts the dictionary returned by `alias_structure` or a DataFrame
with `term` and `aliases` columns. `influence_plot` shows leverage, standardized
residual size and Cook's distance. The complete residual view includes fitted values,
a normal plot, execution order, block means, lag and influence.

## Design and observational plots

```python
cand = doe.full_factorial({"a": [-1.0, 0.0, 1.0], "b": [-1.0, 0.0, 1.0]})
curves = {
    crit: doe.fds_curve(doe.optimal_design(cand, "a + b + a:b", 6, crit, seed=1).design, "a + b + a:b", seed=1)
    for crit in ("D", "I")
}
plots.fds_plot(curves)
data = pd.DataFrame(
    {"g": np.repeat(["lo", "hi"], 10), "h": np.tile(["u", "v"], 10), "y": rng.normal(size=20)}
)
plots.interaction_plot(data, "y", "g", "h")
plots.main_effects_plot(data, "y", ["g", "h"])
X = pd.DataFrame(rng.normal(size=(80, 2)), columns=["age", "severity"])
treated = (rng.random(80) < 0.5).astype(int)
table = doe.balance_table(X, treated)
plots.balance_plot(table, table)
```
