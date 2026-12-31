# Observational studies

When treatment was not randomized, adjust for the covariates that drive both
treatment and outcome. The data below are simulated so the true effect (2.0) is
known.

```python
import numpy as np
import pandas as pd
import doe4all as doe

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

Supply complete finite data in the same row order, with both 0 and 1 in the
treatment indicator. The propensity model fits logistic regression with an
L2 penalty on slopes. A failed or non-finite fit raises `ValueError`.

```python
ps = doe.propensity_scores(X, treated)
print(doe.balance_table(X, treated))

bounded = np.clip(ps, 0.01, 0.99)  # same limits as ate_ipw
weights = np.where(treated == 1, 1 / bounded, 1 / (1 - bounded))
print(doe.balance_table(X, treated, weights))
```

The standardized mean difference (SMD) divides the treated minus control
mean by the square root of the average within-group variance. The ordinary
variance uses the sample denominator. The weighted variance divides by the
sum of weights within the group. Weights must be finite and nonnegative,
with at least two positive weights in each group.

**Changed in 0.2.1.** Equal constants have SMD zero. If controls all have
value 0 and treated units all have value 1, the pooled standard deviation
is zero and the groups are completely separated. The SMD is undefined
(`NaN`), a warning identifies separation, and `balance_plot` labels the
affected rows. Check `table.attrs["separated"]` before summarizing balance.
Many aggregations silently skip `NaN`.

## Estimating the effect

Interpreting an adjusted difference as a causal effect requires a well-defined
treatment, sufficient overlap and adjustment for all common causes of
treatment and outcome. Check overlap in the covariates as well as in the
propensity scores. Good observed balance alone cannot verify these assumptions.

```python
print("IPW:         ", round(doe.ate_ipw(y, treated, ps), 2))
print("AIPW:        ", round(doe.ate_aipw(y, X, treated, ps), 2))
print("Stratified:  ", round(doe.ate_stratified(y, treated, ps, n_strata=10), 2))

pairs = doe.match_nearest(ps, treated, caliper=0.02)
print(len(pairs), "of", treated.sum(), "treated units matched")
print(pairs["control_idx"].nunique(), "distinct controls")
```

**Changed in 0.2.1.** All methods validate propensity scores before use.
IPW and AIPW require scores strictly between 0 and 1 and reject disjoint
observed score ranges. They bound scores to `[clip, 1 - clip]` for weighting,
with `0 <= clip < 0.5`. Bounding keeps every row and may introduce bias.

Stratification averages within-stratum differences, weighted by the number
of observations in each retained stratum. Only strata with both groups
contribute. Matching pairs each treated unit to the nearest control with
replacement. A comparison using these pairs describes the matched treated
units, and the same control can appear repeatedly. Both methods warn when
they exclude units and stop if no mixed stratum or eligible pair remains.

## Uncertainty

Resample independent units. To include uncertainty from fitting the
propensity model, pass covariates and fit the model inside the estimator.
Passing a vector of scores instead would keep those scores fixed.

```python
def refit_ipw(y, X, t):
    return doe.ate_ipw(y, t, doe.propensity_scores(X, t))

low, high = doe.bootstrap_ci(
    refit_ipw, y, X, treated, n_boot=200, seed=1
)
print(round(low, 2), round(high, 2))
```

The percentile interval uses finite estimates only. Since 0.2.1, a warning
reports failed draws and the number used. Fewer than two successful draws
raise `ValueError`. Investigate failures before interpreting the interval,
especially when a group disappears on resampling. The 200 draws above are
for illustration.

## Difference-in-differences

```python
panel = pd.DataFrame(
    {"treated": np.repeat([0, 1], 200), "post": np.tile(np.repeat([0, 1], 100), 2)}
)
panel["outcome"] = (
    5 + 1.0 * panel["treated"] + 0.5 * panel["post"]
    + 2.0 * panel["treated"] * panel["post"] + rng.normal(size=400)
)
print(round(doe.diff_in_diff(panel, "outcome", "treated", "post"), 2))
```
