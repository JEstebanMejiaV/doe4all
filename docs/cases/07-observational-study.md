# Case 7: Estimating an effect without randomizing

**The problem.** A hospital started a nurse follow-up program for discharged
patients and wants to know whether it lowers 30-day readmissions. Nobody
randomized: nurses enrolled the patients they worried about most, so the program
patients are *sicker*. A naive comparison can even make the program look harmful.

**The plan.**

1. Compare naively, to see the bias.
2. Model who gets the program (the propensity score) and check balance and overlap.
3. Estimate the effect in several ways and compare them.
4. Quantify the uncertainty.
5. Use a second design, difference-in-differences, for a policy change that
   affects some units and not others.

The data are simulated with a **true effect of −5 percentage points**, hidden
from the analysis, so you can see how close each method gets.

```python
import numpy as np
import pandas as pd
import doe4all as d
from doe4all import plots

rng = np.random.default_rng(2023)
n = 3000

patients = pd.DataFrame(
    {
        "age": rng.normal(0, 1, n),               # standardized
        "comorbidities": rng.normal(0, 1, n),
        "prior_admissions": rng.normal(0, 1, n),
        "severity": rng.normal(0, 1, n),
    }
)
# Sicker patients are more likely to be enrolled
enroll_logit = -0.3 + 0.9 * patients["severity"] + 0.6 * patients["comorbidities"] \
    + 0.4 * patients["prior_admissions"]
program = (rng.random(n) < 1 / (1 + np.exp(-enroll_logit))).astype(int)

# Readmission risk rises with the same factors; the program lowers it by 5 points
risk = 1 / (1 + np.exp(-(-1.3 + 0.7 * patients["severity"] + 0.5 * patients["comorbidities"]
                         + 0.3 * patients["prior_admissions"] + 0.1 * patients["age"])))
readmitted = (rng.random(n) < np.clip(risk - 0.05 * program, 0.01, 0.99)).astype(float)
```

## 1. The naive comparison

```python
naive = readmitted[program == 1].mean() - readmitted[program == 0].mean()
print(f"enrolled: {program.mean():.0%} of patients")
print(f"naive difference in readmission: {naive:+.3f}")
```

The program group has a *higher* readmission rate, not because the program hurts
but because it enrolled sicker patients. This is confounding.

## 2. Propensity score, balance and overlap

```python
ps = d.propensity_scores(patients, program)
print(d.balance_table(patients, program).round(3))
```

The standardized mean difference (`smd`) of each covariate should be well below
0.1 after adjustment. Before it, severity and comorbidities are far apart. Weight
the patients by the inverse of their probability of the group they are in and look
again:

```python
weights = np.where(program == 1, 1 / ps, 1 / (1 - ps))
print(d.balance_table(patients, program, weights).round(3))
```

Check **overlap**: you can only compare patients who could have gone either way.

```python
print(pd.Series(ps).groupby(program).describe()[["min", "50%", "max"]].round(3))
```

If the two groups barely overlap, no method can fix it; restrict the question
to the region where they do.

## 3. Estimate the effect

```python
print("naive          :", round(naive, 3))
print("IPW            :", round(d.ate_ipw(readmitted, program, ps), 3))
print("stratified     :", round(d.ate_stratified(readmitted, program, ps, n_strata=10), 3))
print("AIPW (doubly)  :", round(d.ate_aipw(readmitted, patients, program, ps), 3))
```

`ate_ipw` weights by the propensity score, `ate_stratified` compares within
slices of similar propensity, and `ate_aipw` combines the propensity model with an
outcome model and stays consistent if either one is right. All three should land
near −0.05 while the naive estimate is far off.

Matching pairs each enrolled patient with the most similar control:

```python
pairs = d.match_nearest(ps, program, caliper=0.02)
print(len(pairs), "of", int(program.sum()), "enrolled patients matched")
treated_y = readmitted[pairs["treated_idx"]]
control_y = readmitted[pairs["control_idx"]]
print("matched estimate:", round(treated_y.mean() - control_y.mean(), 3))
```

## 4. Uncertainty

A single estimate says little. Resample the patients to get an interval.

```python
low, high = d.bootstrap_ci(
    lambda y, x, t: d.ate_aipw(y, x, t),
    readmitted, patients, program,
    n_boot=100, level=0.95, seed=1,
)
print(f"AIPW 95% interval: {low:+.3f} to {high:+.3f}")
```

If the interval excludes zero and lies near the clinically relevant value, the
evidence supports the program. Keep in mind what the method cannot do: it only
adjusts for the covariates you measured. A hidden driver of enrollment (say, a
nurse's intuition about home support) would bias every estimate above the same
way.

## 5. A second design: difference-in-differences

The hospital also cut prices for a wellness product in 20 of 40 stores. Sales rose
in those stores, but sales were rising everywhere. Compare the *change* in treated
stores with the change in the others, which removes any shared trend.

```python
stores = pd.DataFrame(
    [(s, s < 20, post) for s in range(40) for post in (0, 1) for _ in range(8)],
    columns=["store", "treated", "post"],
)
store_level = rng.normal(100, 8, 40)
stores["sales"] = (
    store_level[stores["store"]]
    + 4.0 * stores["post"]                       # everyone's sales rose by 4
    + 3.0 * stores["treated"]                    # treated stores are bigger
    + 6.0 * stores["treated"] * stores["post"]   # the true effect of the price cut
    + rng.normal(0, 5, len(stores))
)
stores = stores.astype({"treated": int})

print("DiD estimate:", round(d.diff_in_diff(stores, "sales", "treated", "post"), 2))
```

Check the key assumption, that the groups were on parallel paths before the
change, with a weekly pre-period trend, and get an interval from the change in
sales of each store (stores, not rows, are the independent units):

```python
pre = pd.DataFrame(
    [(s, s < 20, w) for s in range(40) for w in range(8)], columns=["store", "treated", "week"]
)
pre["sales"] = (
    store_level[pre["store"]] + 3.0 * pre["treated"] + 0.5 * pre["week"] + rng.normal(0, 5, len(pre))
)
pre = pre.astype({"treated": int})
trend = d.fit(pre, "sales", "week + treated + week:treated")
print(trend.coefficients.loc["week:treated", ["estimate", "p_value"]])    # should be about 0

changes = (
    stores.pivot_table(index=["store", "treated"], columns="post", values="sales")
    .assign(change=lambda t: t[1] - t[0])
    .reset_index()
)
did = d.fit(changes, "change", "treated")          # change in treated minus change in the rest
print(did.coefficients.loc["treated"])
print(d.conf_int(did).loc["treated"])
```

A week-by-treatment coefficient close to zero (large p-value) supports parallel
trends. The coefficient on `treated` in the store-level regression equals the
DiD estimate, now with an interval that respects the store as the unit.
