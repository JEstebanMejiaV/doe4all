# Power and sample size

## Closed-form calculations

```python
import numpy as np
import doe4all as d

n = d.sample_size_ttest(effect_size=0.5, alpha=0.05, power=0.8)   # per group
print(n, d.power_ttest(0.5, n))

k_groups = d.sample_size_anova(effect_size=0.25, k=4, power=0.8)
print(k_groups, d.power_anova(0.25, k=4, n=k_groups))

design = d.full_factorial({"A": [-1, 1], "B": [-1, 1], "C": [-1, 1]}, replicates=2)
print(d.power_factorial(design, effect=2.0, sigma=1.0))
```

## Power by simulation

For any design and model, `power_design` simulates data from assumed coefficients
and counts how often the term of interest is detected.

```python
two_level = d.full_factorial({"A": [-1, 1], "B": [-1, 1]}, replicates=4)
coefficients = {"Intercept": 0.0, "A": 0.0, "B": 0.0, "A:B": 1.0}
result = d.power_design(
    two_level, "A + B + A:B", coefficients, test="A:B", sigma=1.0, n_sim=1000, seed=1
)
print(result.summary())
```

Counts and binary outcomes use a likelihood-ratio test:

```python
groups = d.full_factorial({"x": [-1.0, 1.0]}, replicates=30)
poisson = d.power_design(
    groups, "x", {"Intercept": 0.0, "x": 0.5}, test="x", family="poisson", n_sim=200, seed=1
)
print(poisson.power)
```

For anything else, supply your own simulate-and-test function. It receives a
random generator and returns a p-value.

```python
from scipy import stats

def one_study(rng):
    control = rng.normal(0.0, 1.0, 25)
    treated = rng.normal(0.6, 1.0, 25)
    return stats.mannwhitneyu(control, treated).pvalue

print(d.simulate_power(one_study, n_sim=500, seed=1).power)
```
