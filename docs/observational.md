# Observational studies

When treatment was not randomized, adjust for the covariates that drive both
treatment and outcome. The data below are simulated so the true effect (2.0) is
known.

```python
import numpy as np
import pandas as pd
import doe4all as d

rng = np.random.default_rng(42)
n = 3000
X = pd.DataFrame({"age": rng.normal(size=n), "severity": rng.normal(size=n)})
logit = 1.2 * X["age"] + 0.8 * X["severity"]
treated = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
y = 2.0 * treated + 2.0 * X["age"] + 1.0 * X["severity"] + rng.normal(size=n)

naive = y[treated == 1].mean() - y[treated == 0].mean()
print("naive difference:", round(naive, 2))
```

## Propensity scores and balance

```python
ps = d.propensity_scores(X, treated)
print(d.balance_table(X, treated))

weights = np.where(treated == 1, 1 / ps, 1 / (1 - ps))
print(d.balance_table(X, treated, weights))      # weighted: SMD close to 0
```

## Estimating the effect

```python
print("IPW:         ", round(d.ate_ipw(y, treated, ps), 2))
print("AIPW:        ", round(d.ate_aipw(y, X, treated, ps), 2))
print("Stratified:  ", round(d.ate_stratified(y, treated, ps, n_strata=10), 2))

pairs = d.match_nearest(ps, treated, caliper=0.02)
print(len(pairs), "matched pairs")
```

## Uncertainty

```python
low, high = d.bootstrap_ci(
    lambda yy, tt, pp: d.ate_ipw(yy, tt, pp), y.to_numpy(), treated, ps, n_boot=200, seed=1
)
print(round(low, 2), round(high, 2))
```

## Difference-in-differences

```python
panel = pd.DataFrame(
    {"treated": np.repeat([0, 1], 200), "post": np.tile(np.repeat([0, 1], 100), 2)}
)
panel["outcome"] = (
    5 + 1.0 * panel["treated"] + 0.5 * panel["post"]
    + 2.0 * panel["treated"] * panel["post"] + rng.normal(size=400)
)
print(round(d.diff_in_diff(panel, "outcome", "treated", "post"), 2))
```
