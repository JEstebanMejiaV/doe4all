# Analyzing experiments

## ANOVA, effect sizes and effects

The examples use a balanced two-factor experiment with four runs per combination.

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

### When a test is unavailable

If both mean squares are zero, the F ratio is undefined. ANOVA, the curvature
test and the lack-of-fit test warn about the absence of variation and return
`NaN` for F and the p-value. A positive contrast mean square divided by zero
still gives infinite F and a zero p-value.

In a split plot, use a distinct identifier for every independently assigned
whole plot. The `error_term` column shows which row supplies each denominator.
For example, each oven setting below is applied to just one plot. The two
readings per dose provide no replication for the oven comparison.

```python
oven = pd.DataFrame({
    "plot": [1] * 4 + [2] * 4,
    "setting": ["low"] * 4 + ["high"] * 4,
    "dose": [0, 0, 1, 1] * 2,
    "y": [9, 11, 11, 13, 19, 21, 21, 23],
})
split = d.anova(oven, "y", ["setting", "dose"], whole_plot="plot")
assert split.loc["Whole-plot error", "df"] == 0
assert split.loc["setting", ["F", "p_value"]].isna().all()
print(d.effect_sizes(split))
```

Eta squared describes the share of total variation. Partial eta squared
uses the sum of squares of the corresponding error stratum, and omega
squared uses its mean square. Both are missing for `setting` because its
error has zero degrees of freedom. Recompute split-plot tables saved before
0.2.1 to include the error labels.

### Two-level effects

For balanced orthogonal contrasts, each effect is twice the signed sum of
responses divided by the number of runs. Otherwise `factorial_effects` fits
all requested terms jointly with an intercept and doubles each coefficient.
For one factor this gives the high mean minus the low mean, even with unequal
group sizes. If the model remains rank deficient after grouping identical
or opposite contrasts, add runs or choose a smaller `max_order` justified by
the experiment.

For an unreplicated design, Lenth's method screens independent effects on
a common scale, assuming most are inactive. An unbalanced fit can give
correlated estimates with different precision. Check these assumptions
before using the screen.

```python
design = d.full_factorial({"A": [-1, 1], "B": [-1, 1], "C": [-1, 1], "D": [-1, 1]})
y = 20 + 6 * design["A"] + 3 * design["B"] + 2 * design["A"] * design["B"]
y = y + rng.normal(scale=0.4, size=len(design))
effects = d.factorial_effects(design, y)
print(effects.head())
print(d.lenth(effects["effect"]).summary())
```

In the fraction below, `a:b` and `c:d` give identical signs on every run.
The estimate of 6 belongs to one combined contrast. A label with a minus
sign denotes opposite columns. The remaining contrasts here are zero, so
Lenth's pseudo standard error is zero. In that case `lenth` warns, leaves
both margins undefined and flags no effects.

```python
fraction = d.fractional_factorial("a b c d=abc")
response = 3 * fraction["a"] * fraction["b"]
signals = d.factorial_effects(fraction, response)
assert signals.loc["a:b = c:d", "effect"] == 6
extra = fraction.assign(d=-fraction["d"])
combined = pd.concat([fraction, extra], ignore_index=True)
print(d.factorial_effects(combined, 3 * combined["a"] * combined["b"]))
```

The eight extra runs reverse only `d`, breaking the alias. Reversing all
four factors would reproduce the original fraction. In practice, measure
the additional responses and check for a change between experimental stages.

## Models, intervals and diagnostics

Models fitted with `fit` and `glm` keep the observed levels of each categorical
factor in string-sorted order. The first level is the reference. Subsets of
those levels use the same columns for main effects and interactions.

```python
groups = pd.DataFrame({"group": ["A", "A", "B", "B"], "y": [1, 3, 8, 10]})
model = d.fit(groups, "y", "group")
only_b = pd.DataFrame({"group": ["B"]})
assert np.isclose(d.predict(model, only_b)[0], 9)
print(d.predict_interval(model, only_b, kind="confidence"))
```

Unknown or missing levels raise `ValueError`. The same rule applies to
prediction variance, evaluation regions and candidates for design augmentation.
For results saved before 0.2.1, linear models can recover the coding from
their stored data. Refit categorical GLMs on the original data before predicting.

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
