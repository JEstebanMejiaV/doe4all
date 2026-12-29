# Case 1: Optimizing a chemical process

**The problem.** A batch reaction makes an intermediate. Yield is 78 % and the
customer wants more, but the impurity level must stay low. Five factors might
matter: temperature, time, catalyst loading, stirring speed and pH. Each batch
takes half a day, so you cannot try everything.

**The plan.** The standard route, in three stages:

1. **Screen** the five factors with a half-fraction (16 runs) plus center points.
2. **Model** the three factors that matter with a response surface design.
3. **Optimize** both responses at once and **confirm** with new batches.

In real life the numbers come from your plant. Here a function called `lab`
stands in for it, with a known process and measurement noise, so the page runs
and you can see that the analysis finds what is really there.

```python
import numpy as np
import pandas as pd
import doe4all as d
from doe4all import plots
from doe4all.analysis import rsm_formula

rng = np.random.default_rng(2024)

# Low and high level of each factor in natural units
ranges = {
    "temp": (60, 90),         # deg C
    "time": (30, 90),         # minutes
    "catalyst": (0.5, 1.5),   # % w/w
    "stirring": (200, 600),   # rpm
    "ph": (5.0, 7.0),
}
factors = list(ranges)


def lab(coded, noise=0.8):
    """Stand-in for the plant. Takes coded settings, returns (yield %, impurity %)."""
    t, m, c, s, p = (np.asarray(coded[k], float) for k in factors)
    yield_ = (
        78 + 5 * t + 2 * m + 3.5 * c + 0.6 * s + 0.2 * p
        + 1.5 * t * m - 4 * t**2 - 1.5 * m**2 - 3 * c**2
    )
    impurity = 2.0 + 0.6 * t + 0.5 * m + 0.3 * t * m + 0.05 * s
    n = len(t)
    return yield_ + rng.normal(0, noise, n), impurity + rng.normal(0, 0.08, n)
```

## Stage 1: screening

A 2⁵⁻¹ design has 16 runs. Its resolution tells you what it can separate.

```python
generators = "a b c d e=abcd"
print("resolution:", d.resolution(generators))      # 5: main effects and 2-factor
                                                    # interactions are not confounded
screen = d.fractional_factorial(generators)
screen.columns = factors                            # a..e -> temp..ph
screen = d.add_center_points(screen, 3)             # center points detect curvature
runs = d.randomize(screen, seed=11)                 # randomized run order

print(d.decode(runs, ranges).head(6))               # the sheet the operators receive
```

Run the batches in that order (here: ask `lab`), then analyze.

```python
runs["yield_pct"], runs["impurity"] = lab(runs)

factorial_rows = runs[(runs[factors].abs() == 1).all(axis=1)]
effects = d.factorial_effects(factorial_rows[factors], factorial_rows["yield_pct"])
print(effects.head(8))

lenth = d.lenth(effects["effect"])
print(lenth.summary())          # which effects are bigger than noise
plots.pareto_plot(effects["effect"], margin=lenth.margin_of_error)

print(d.curvature_test(runs, "yield_pct", factors))
```

Read the result like this:

- Temperature, catalyst and time have large effects, and so does the
  temperature-by-time interaction. Stirring has a small but real positive
  effect, so run it at the high level. pH is indistinguishable from noise: fix it
  at a convenient value.
- The curvature test is significant. The center points sit well away from the
  average of the corners, so a straight-line model is not enough near the best
  region. That is the signal to move to a response surface design.

## Stage 2: response surface on the three active factors

A central composite design adds axial points so that the squared terms can be
estimated. Stirring and pH are held fixed.

```python
active = ["temp", "time", "catalyst"]
ccd = d.central_composite(3, center=5)
ccd.columns = active
ccd = d.randomize(ccd, seed=12)

fixed = ccd.assign(stirring=1.0, ph=0.0)            # stirring high, pH at center
ccd["yield_pct"], ccd["impurity"] = lab(fixed)

surface = d.rsm_fit(ccd, "yield_pct", active)
print(surface.summary())
print(d.lack_of_fit(surface.fit))                   # is the quadratic model enough?
print(d.diagnostics(surface.fit).abs().max())       # any wild residual or leverage?
```

`surface.nature` tells whether the stationary point is a maximum, a minimum or a
saddle, and the eigenvalues show how sharply yield falls away from it. A contour
plot shows the same thing for a person:

```python
plots.contour_plot(surface.fit, "temp", "time")
```

## Stage 3: optimize two responses together

The best yield is not the best answer if impurity is out of specification. A
desirability function combines both: yield should be as high as possible (75 to
90 %), and impurity as low as possible (2 to 4 %).

```python
fit_yield = d.fit(ccd, "yield_pct", rsm_formula(active))
fit_impurity = d.fit(ccd, "impurity", "temp + time + temp:time")

targets = {
    "yield_pct": d.Target("max", low=75, high=90),
    "impurity": d.Target("min", low=2.0, high=4.0),
}
region = {name: (-1.68, 1.68) for name in active}   # stay inside the design region

best = d.desirability({"yield_pct": fit_yield, "impurity": fit_impurity}, targets, region)
print(best.T)

settings = d.decode(best[active], {k: ranges[k] for k in active})
print(settings.round(2))                             # in natural units
```

## Confirm before you change the process

A prediction is only a claim until you test it. Use a *prediction* interval
(for individual batches), not the narrower confidence interval for the mean.

```python
optimum = best[active]
interval = d.predict_interval(fit_yield, optimum, level=0.95, kind="prediction")
print(interval)

confirm = pd.concat([optimum] * 3, ignore_index=True).assign(stirring=1.0, ph=0.0)
observed, _ = lab(confirm)
print("confirmation batches:", observed.round(1))
print("inside the interval:", bool(((observed > interval["lower"][0])
                                    & (observed < interval["upper"][0])).all()))
```

If the confirmation batches fall inside the interval, adopt the new settings. If
not, the model is missing something: look at the residuals, add runs near the
optimum (see [Case 10](10-sequential-experimentation.md)) and refit.
