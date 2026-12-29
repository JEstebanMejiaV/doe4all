# Case 4: Formulating a cream with a mixture design

**The problem.** A cosmetic cream has three ingredients: oil, emulsifier and
water. Their proportions must add up to 100 %, so changing one changes the
others. The product must have a viscosity of about 4000 cP and be as stable as
possible (a 0 to 10 panel score). Ordinary factorial designs do not apply, because
the factors are not independent.

**The plan.**

1. Fix the allowed range of each ingredient.
2. Run a mixture design inside that region.
3. Fit a Scheffé model for each response.
4. Find the compositions that meet the viscosity window and rank them by
   stability.

```python
import numpy as np
import pandas as pd
import doe4all as d

rng = np.random.default_rng(5)
components = ["oil", "emulsifier", "water"]
lower = {"oil": 0.20, "emulsifier": 0.02, "water": 0.65}       # minimum share of each
print("share left to distribute:", round(1 - sum(lower.values()), 2))
```

Lower bounds shrink the feasible region to a smaller triangle. *Pseudo-components*
re-scale that triangle to a standard one, so you can use the usual simplex designs
and convert the points back to real proportions.

## Design

```python
pseudo = pd.concat(
    [
        d.simplex_lattice(3, 2),                       # 3 vertices + 3 edge midpoints
        d.simplex_centroid(3).tail(1),                 # the center blend
        d.simplex_centroid(3).tail(1),                 # ... repeated, to estimate error
        pd.DataFrame(                                  # interior check blends
            [[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]],
            columns=["x1", "x2", "x3"],
        ),
    ],
    ignore_index=True,
)
pseudo.columns = components
blends = d.from_pseudo(pseudo, lower)                   # real proportions
print(blends.round(3))
print(blends.sum(axis=1).round(6).unique())             # every blend adds to 1
```

Prepare these blends in a random order (use `d.randomize`). The measurements
below come from a stand-in for the lab with a known smooth behavior.

```python
def lab(df):
    """Viscosity (cP) and stability score for blends given as real proportions."""
    o, e, w = (df[c].to_numpy() for c in components)
    viscosity = (
        3000 * o + 30000 * e + 700 * w
        + 20000 * o * e + 2000 * o * w - 5000 * e * w
    )
    stability = 5.0 * o + 6.5 * e + 9.0 * w + 4.0 * o * e - 6.0 * e * w
    n = len(df)
    return viscosity + rng.normal(0, 60, n), stability + rng.normal(0, 0.15, n)

blends["viscosity"], blends["stability"] = lab(blends)
print(blends.round(2))
```

## Fit one model per response

```python
visc = d.mixture_fit(blends, "viscosity", components, model="quadratic")
stab = d.mixture_fit(blends, "stability", components, model="quadratic")
print(visc.summary())
```

Read the coefficients as the response of each pure ingredient (the single-term
coefficients) plus blending effects (the product terms). Do not judge them one by
one: in mixtures the columns are strongly related, so single coefficients have large
standard errors even when the model as a whole is excellent (look at the overall
`F` test and the predictions instead). A positive
`oil:emulsifier` coefficient means those two ingredients thicken the cream more
together than their separate contributions suggest. Check whether the
quadratic terms are worth keeping against a simple linear (additive) model:

```python
visc_linear = d.mixture_fit(blends, "viscosity", components, model="linear")
print("adjusted R2, linear   :", round(visc_linear.adj_r_squared, 3))
print("adjusted R2, quadratic:", round(visc.adj_r_squared, 3))
```

## Find the best blend

Search the whole feasible region on a fine grid, keep the blends predicted to be
inside the viscosity window and rank them by stability.

```python
grid_pseudo = d.simplex_lattice(3, 40)                  # 861 candidate blends
grid_pseudo.columns = components
grid = d.from_pseudo(grid_pseudo, lower)
grid["viscosity"] = d.predict_mixture(visc, grid)
grid["stability"] = d.predict_mixture(stab, grid)

ok = grid[grid["viscosity"].between(3500, 4500)]
best = ok.sort_values("stability", ascending=False).head(5)
print(len(ok), "feasible blends of", len(grid))
print(best.round(3))
```

If only one response mattered, the optimizer finds the optimum directly, honoring
bounds:

```python
upper = {"oil": 0.33, "emulsifier": 0.10, "water": 0.78}
print(d.mixture_optimum(stab, maximize=True, lower=lower, upper=upper).round(3))
```

Finally, confirm: prepare the top candidate, measure it and compare with the
prediction. Use the `viscosity` prediction from the model together with a few
replicates, as in [Case 1](01-process-optimization.md).
