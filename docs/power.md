# Power and sample size

## Closed-form calculations

```python
import numpy as np
import doe4all as doe

n = doe.sample_size_ttest(effect_size=0.5, alpha=0.05, power=0.8)   # per group
print(n, doe.power_ttest(0.5, n))

k_groups = doe.sample_size_anova(effect_size=0.25, k=4, power=0.8)
print(k_groups, doe.power_anova(0.25, k=4, n=k_groups))

design = doe.full_factorial({"A": [-1, 1], "B": [-1, 1], "C": [-1, 1]}, replicates=2)
print(doe.power_factorial(design, effect=2.0, sigma=1.0))
```

## Power by simulation

`power_design` simulates data from assumed coefficients and counts how often
the term of interest is detected. The model matrix must have full column rank
and leave residual degrees of freedom. For example, if two columns are identical,
the design cannot estimate their separate effects. Change the design or model
before estimating power.

```python
two_level = doe.full_factorial({"A": [-1, 1], "B": [-1, 1]}, replicates=4)
coefficients = {"Intercept": 0.0, "A": 0.0, "B": 0.0, "A:B": 1.0}
result = doe.power_design(
    two_level, "A + B + A:B", coefficients, test="A:B", sigma=1.0, n_sim=1000, seed=1
)
print(result.summary())
```

Counts and binary outcomes use a likelihood-ratio test:

```python
groups = doe.full_factorial({"x": [-1.0, 1.0]}, replicates=30)
poisson = doe.power_design(
    groups, "x", {"Intercept": 0.0, "x": 0.5}, test="x", family="poisson", n_sim=200, seed=1
)
print(poisson.power)
```

Each comparison requires convergence of both the full and reduced models.
Check `result.n_valid` and `result.n_failed` in the summary. A failed comparison
counts as a non-rejection, so power and its 95% Wilson interval use all
`result.n_sim` attempts. If 30 tests reject, 60 do not and 10 fail, the reported
rate is 30/100. Investigate any warning before using the estimate to plan a study.
If every comparison fails, the function raises an error.

For other tests, supply a function that receives a random generator and returns
a finite p-value between 0 and 1 inclusive. Invalid p-values stop the simulation.

```python
from scipy import stats

def one_study(rng):
    control = rng.normal(0.0, 1.0, 25)
    treated = rng.normal(0.6, 1.0, 25)
    return stats.mannwhitneyu(control, treated).pvalue

print(doe.simulate_power(one_study, n_sim=500, seed=1).power)
```
