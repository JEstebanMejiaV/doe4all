# Case 3: Field trials with blocks and split plots

**The problem.** An agronomy team compares four wheat varieties, then studies
irrigation and fertilizer together. Fields are not uniform and irrigation can only
be applied to whole plots, so a plain randomization would be wrong in both
experiments.

```python
import numpy as np
import pandas as pd
import doe4all as d

rng = np.random.default_rng(3)
```

## 1. How many plots do I need?

Say the four varieties differ in yield by a standard deviation of about 0.45 t/ha
and plots in the same block differ by about 0.5 t/ha. Cohen's *f* is the ratio.

```python
true_yield = {"Alba": 6.0, "Brio": 6.4, "Cima": 7.1, "Duna": 6.2}   # t/ha
f = np.std(list(true_yield.values())) / 0.5
n = d.sample_size_anova(effect_size=f, k=4, alpha=0.05, power=0.80)
print(f"effect size f = {f:.2f}  ->  {n} plots per variety for 80% power")
```

## 2. Randomized complete block design

Soil fertility changes across the field. Group the plots into blocks of four
similar plots and plant each variety once per block, in random order.

```python
layout = d.randomized_block(list(true_yield), n_blocks=6, seed=3)
print(layout.head(8))

block_effect = rng.normal(0, 0.8, 6)                          # fertility differences
layout["variety"] = layout["treatment"]
layout["yield_t_ha"] = (
    layout["variety"].map(true_yield)
    + block_effect[layout["block"] - 1]
    + rng.normal(0, 0.5, len(layout))
)
```

```python
table = d.anova(layout, "yield_t_ha", ["variety"], block="block")
print(d.summary(table))
print(d.effect_sizes(table))
```

The block term takes the field-fertility variation out of the error, so the
variety test is far more sensitive than it would be without blocking. Compare it:

```python
print(d.anova(layout, "yield_t_ha", ["variety"]).loc["variety", ["F", "p_value"]])
```

To compare varieties pair by pair while adjusting for blocks, fit the model and
look at the contrasts against a reference variety:

```python
layout["block"] = layout["block"].astype(str)                 # make it categorical
model = d.fit(layout, "yield_t_ha", "variety + block")
contrasts = model.coefficients.loc[model.coefficients.index.str.startswith("variety")]
contrasts = contrasts.assign(p_holm=d.adjust_pvalues(contrasts["p_value"], "holm"))
print(contrasts[["estimate", "std_error", "p_value", "p_holm"]])
print(d.conf_int(model).loc[contrasts.index])
```

Estimates are differences from Alba, in t/ha. `p_holm` corrects for doing
several comparisons at once. Cima is about 0.9 t/ha above Alba, and after the
correction its p-value is borderline (about 0.055): with six blocks the trial was
planned to detect differences of this size, so a seventh block would settle it.

## 3. Two blocking directions: the Latin square

If fertility changes along the rows of the field *and* moisture along the
columns, a Latin square blocks both with only 16 plots.

```python
square = d.latin_square(list(true_yield), seed=5)
row_effect, col_effect = rng.normal(0, 0.6, 4), rng.normal(0, 0.4, 4)
square["yield_t_ha"] = (
    square["treatment"].map(true_yield)
    + row_effect[square["row"] - 1] + col_effect[square["col"] - 1]
    + rng.normal(0, 0.3, len(square))
)
print(d.anova(square, "yield_t_ha", ["row", "col", "treatment"], max_order=1))
```

## 4. Split plot: irrigation (hard to change) × fertilizer (easy)

Irrigation is applied to whole plots (a sprinkler cannot be set per square
meter). Each whole plot is then split into two subplots with different
fertilizer. The two kinds of factors have different error terms.

```python
design = d.split_plot(
    whole={"irrigation": ["rainfed", "drip", "sprinkler"]},
    sub={"fertilizer": ["standard", "enriched"]},
    replicates=4,
    seed=8,
)
print(design.head(6))

irrigation_effect = {"rainfed": 0.0, "drip": 1.2, "sprinkler": 0.8}
whole_plot_error = rng.normal(0, 0.7, design["whole_plot"].nunique())
design["yield_t_ha"] = (
    5.5
    + design["irrigation"].map(irrigation_effect)
    + design["fertilizer"].map({"standard": 0.0, "enriched": 0.6})
    + 0.3 * (design["irrigation"] == "drip") * (design["fertilizer"] == "enriched")
    + whole_plot_error[design["whole_plot"] - 1]
    + rng.normal(0, 0.3, len(design))
)
```

The classical analysis tests irrigation against the whole-plot error and
fertilizer against the subplot error:

```python
print(d.anova(design, "yield_t_ha", ["irrigation", "fertilizer"], whole_plot="whole_plot"))
```

A mixed model gives the same conclusions and also estimates how much variation
comes from whole plots. Coefficients are differences from the first level of each
factor in alphabetical order (drip, enriched), so `rainfed` is negative:

```python
mixed = d.mixed_model(design, "yield_t_ha", "irrigation * fertilizer", random=["whole_plot"])
print(mixed.summary())
```

A plain ANOVA that ignored the whole plots would test irrigation against the
much smaller subplot error (mean square 0.13 instead of 1.38 here), making its F
statistic about ten times too large. Whenever a factor is applied to a group of
units, tell the analysis.
