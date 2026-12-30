# Analyzing experiments

## ANOVA, effect sizes and effects

The examples use a balanced two-factor experiment with a block column.

```python
import numpy as np
import pandas as pd
import doe4all as d

rng = np.random.default_rng(3)
data = d.full_factorial({"temp": ["low", "high"], "catalyst": ["a", "b", "c"]}, replicates=4)
shift = {"low": 0.0, "high": 2.0}
data["yield_"] = (
    50
    + data["temp"].map(shift)
    + data["catalyst"].map({"a": 0.0, "b": 1.0, "c": 3.0})
    + rng.normal(size=len(data))
)

table = d.anova(data, "yield_", ["temp", "catalyst"])
print(d.summary(table))
print(d.effect_sizes(table))
```

With unbalanced data the order of terms matters for the default Type I sums of
squares. Use Type II or III:

```python
unbalanced = data.iloc[:-5]
print(d.anova(unbalanced, "yield_", ["temp", "catalyst"], typ=3))
```

Two-level designs give effects directly. For an unreplicated design, Lenth's
method tells which effects are active.

```python
design = d.full_factorial({"A": [-1, 1], "B": [-1, 1], "C": [-1, 1], "D": [-1, 1]})
y = 20 + 6 * design["A"] + 3 * design["B"] + 2 * design["A"] * design["B"]
y = y + rng.normal(scale=0.4, size=len(design))
effects = d.factorial_effects(design, y)
print(effects.head())
print(d.lenth(effects["effect"]).summary())
```

## Models, intervals and diagnostics

```python
fit = d.fit(data.assign(t=data["temp"].map({"low": -1, "high": 1})), "yield_", "t")
print(fit.summary())
print(d.conf_int(fit, level=0.9))
new = pd.DataFrame({"t": [-1, 1]})
print(d.predict_interval(fit, new, kind="prediction"))
print(d.diagnostics(fit).head())
print(d.check_assumptions(fit, groups=data["catalyst"]))
```

## Comparing levels

```python
print(d.tukey(data, "yield_", "catalyst"))
print(d.games_howell(data, "yield_", "catalyst"))          # unequal variances
print(d.pairwise_tests(data, "yield_", "catalyst", method="holm"))
print(d.adjust_pvalues([0.01, 0.04, 0.03, 0.005], method="holm"))
```

## When the usual assumptions fail

```python
skewed = pd.DataFrame({"g": np.repeat(["a", "b", "c"], 20)})
skewed["y"] = np.exp(rng.normal(size=60) + skewed["g"].map({"a": 0.0, "b": 0.3, "c": 0.8}))

lam = d.box_cox(skewed["y"])
print(lam.summary())
print(d.welch_anova(skewed, "y", "g"))
print(d.kruskal(skewed, "y", "g"))
print(d.permutation_anova(skewed, "y", "g", n_perm=999, seed=1))
```

### Counts, proportions and positive responses

```python
counts = pd.DataFrame({"x": rng.normal(size=100)})
counts["defects"] = rng.poisson(np.exp(0.5 + 0.4 * counts["x"])).astype(float)
model = d.glm(counts, "defects", "x", family="poisson")
print(model.summary())
print(d.predict_glm(model, pd.DataFrame({"x": [-1.0, 0.0, 1.0]})))
```

### Covariates and random effects

```python
ancova_data = pd.DataFrame({"g": np.repeat(["a", "b", "c"], 15), "x": rng.normal(size=45)})
ancova_data["y"] = 2 * ancova_data["x"] + ancova_data["g"].map({"a": 0, "b": 1, "c": 2}) + rng.normal(size=45)
print(d.ancova(ancova_data, "y", ["g"], ["x"]))
print(d.homogeneity_of_slopes(ancova_data, "y", "g", "x"))
print(d.adjusted_means(ancova_data, "y", "g", "x"))

batches = pd.DataFrame({"batch": np.repeat(range(8), 6), "x": rng.normal(size=48)})
batches["y"] = batches["x"] + np.repeat(rng.normal(scale=2.0, size=8), 6) + rng.normal(size=48)
print(d.mixed_model(batches, "y", "x", ["batch"]).summary())
```

## Choosing terms in a factorial

```python
chosen = d.select_model(
    design.assign(y=y), "y", ["A", "B", "C", "D"], direction="both", criterion="bic"
)
print(chosen.summary())
```

## Response surfaces

```python
ccd = d.central_composite(2, center=5)
ccd["y"] = (
    80 + 4 * ccd["x1"] + 2 * ccd["x2"] - 3 * ccd["x1"] ** 2 - 2 * ccd["x2"] ** 2
    + rng.normal(scale=0.2, size=len(ccd))
)
surface = d.rsm_fit(ccd, "y", ["x1", "x2"])
print(surface.summary())

first_order = d.fit(d.full_factorial({"x1": [-1.0, 1.0], "x2": [-1.0, 1.0]}).assign(y=[1, 3, 4, 7.0]), "y", "x1 + x2")
print(d.steepest_path(first_order, steps=4, step_size=0.5))
```
