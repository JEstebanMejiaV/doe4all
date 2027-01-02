# Observational studies

## Who is comparable?

Start with the question and a common time zero. Specify who is eligible,
how treatment starts, the alternative, the measurement window and what
counts as a lost outcome. The [target-trial protocol of Hernán and Robins](https://pmc.ncbi.nlm.nih.gov/articles/PMC4832051/)
motivates this order. Supply an already eligible cohort with one unique
index per person. The protocol records the date and eligibility rule. It
cannot verify event dates or select eligible people from free text.

| Role | Example for voluntary adoption | How to use it |
| --- | --- | --- |
| Confounder | Prior experience influences adoption and later output | Include in baseline adjustment |
| Mediator | Adoption changes practice time, which changes output | Leave out when estimating the total effect |
| Collider | Adoption and high workload both cause help requests | Conditioning on requests can induce an association between adoption and workload |

Determine these roles from the causal question and timing. Being measured
before treatment alone does not make a variable safe to adjust for. Mark
post-treatment variables explicitly. A protocol that also lists one as
a baseline covariate raises an error. Encode categories into numeric columns
before fitting.

```python
from dataclasses import replace
import doe4all as doe

trial = doe.TargetTrial(
    eligibility="Active users at launch", baseline="2026-01-01",
    treatment="adopted", intervention="Start now", alternative="Wait four weeks",
    assignment="Voluntary adoption on launch day", covariates=("experience",),
    post_treatment=("week_2",), follow_up="week 4", outcome="output",
    losses="No measurement at a scheduled visit", contrast="ATE",
)
users = doe.simulate_adoption(seed=807)
study = doe.observational_report(users, trial, seed=42, threshold=3.5, n_folds=5)
print(study.overlap)
print(study.diagnostics)
print(study.balance)
study.plot("IPW")
study.to_markdown("adoption-report.md")
```

The initial screen checks the intersection of raw score ranges and
complete separation on individual covariates. ATE needs both arms over
all eligible people. ATT needs comparable controls for treated people.
Use `support_caliper` to screen for gaps inside the range. This empirical
rule can flag sparse tails in finite samples even when population positivity
holds. It cannot establish joint support. Examine the covariates too.

If support fails, the report stops before estimating. Calling the function
again with `restrict_to_overlap=True` asks about a selected population.
Inspect `units.selected` and `units.in_overlap` against the original index.
If no comparison remains, collect data under both alternatives.

```python
separated = doe.simulate_adoption(scenario="no_support", seed=807)
blocked = doe.observational_report(separated, trial)
assert blocked.effects.empty and blocked.status == "no support"
print(blocked.notes)
```

The balance denominator stays fixed at the original pooled within-arm SD.
The plotted weights and scores come from `study.units`. Each method has
its own columns, including the out-of-fold scores for AIPW and control use
counts for matching. Effective sample size (ESS) is the squared sum of
weights divided by their sum of squares. It describes concentration.
Review the maximum, 99th percentile, count above 10 and any undefined SMD.

## Which effect?

Half the population has high experience. Adoption probabilities of 0.8
and 0.2 make experienced users 80% of adopters. Gains of six and two units
therefore imply **ATE = 4** and **ATT = 5.2**. Keep the two questions separate.

```python
adopters = doe.observational_report(users, replace(trial, contrast="ATT"),
                                    calipers=(0.01, 0.05, 0.1))
print(study.effects)
print(adopters.effects)
print(adopters.matching)
print(adopters.pairs.head())
```

Normalized IPW subtracts separately weighted means. ATE weights are
`1/p` for treated and `1/(1-p)` for controls. ATT uses 1 and `p/(1-p)`.
For known probabilities the influence contribution is the difference of
the arm-specific weighted residuals divided by the corresponding sample
mean of the arm weight (zero outside that arm). For fitted probabilities,
the logistic score contribution is added after multiplying by the inverse
penalized information matrix and the derivative of the normalized contrast.
This assumes a correctly specified propensity model. The logistic fit uses
a small ridge penalty and numerical probability bounds of 1e-10 and 1 − 1e-10.
Supply `ps` only for externally known probabilities. To bootstrap, omit
`ps` and set `n_boot` to refit the propensity on every resampled cohort.

Cross-fitted AIPW estimates the ATE. Each held-out unit receives logistic
propensity and two arm-specific linear outcome predictions trained on
other folds. The unnormalized [DoubleML IRM ATE score](https://docs.doubleml.org/stable/guide/scores.html)
adds the inverse-weighted residual contrast to the predicted outcome
difference. Its average gives the estimate and subtracting that estimate
gives the influence function. Normal intervals use the Euclidean norm of
the influence contributions divided by sample size. They assume independent
units, adequate overlap, finite variance and sufficiently accurate nuisance
fits, including a product of prediction errors vanishing faster than
the inverse square root of sample size. Clustered or repeated rows require
a different sampling model.

The optional `python -m tools.compare_doubleml` check uses DoubleML 0.11.5
with identical folds and externally supplied predictions. The example above
gave 3.9335300601 and SE 0.1053558124 in both libraries. The largest absolute
unit score discrepancy was below 4 × 10⁻¹⁵. This checks score aggregation
and inference, independently of differences in learning algorithms.

Matching uses absolute propensity distance, one neighbor with replacement,
and the earliest original control row for ties. It identifies retained
treated and control IDs in `pairs` and reports excluded people, distances,
calipers and control reuse. Changes refer to unrestricted nearest matching.
When treated people are excluded the result is an ATT for that subset.
No automatic matching interval is supplied because of the
[ordinary bootstrap limitation for fixed-neighbor matching](https://www.nber.org/papers/t0325).

## How fragile is the conclusion?

```python
hidden_users = doe.simulate_adoption(scenario="hidden", seed=807)
fragile = doe.observational_report(
    hidden_users, trial, threshold=5, weight_caps=(2, 5), trim=(.05, .25),
    hidden=[(.734375, .265625, 4), (.9, .1, 9)],
)
print(fragile.sensitivity)
incomplete = doe.simulate_adoption(scenario="missing", seed=807)
losses = doe.observational_report(incomplete, trial, visits={"week 2": "week_2"},
    threshold=3.5, missing_deltas=[(-6, 0), (0, 6), (-25, 0)])
print(losses.losses)
print(losses.missing.query("decision_changed"))
```

Weight caps keep people and may change the estimating equation. Symmetric
score trimming excludes people and changes the target. Each hidden-factor
scenario subtracts the adjusted prevalence difference times the additive
outcome impact, assuming the same impact in both groups. The first scenario
removes 1.875 units. The second tests reversal. Decisions compare a point
estimate with a user-defined threshold and assume higher outcomes are better.

The [example report with missing outcomes](notebooks/adoption-report.md)
shows the full output of `losses.to_markdown()` for this scenario.
Loss counts refer to each scheduled measurement in the original cohort.
The reference missing-outcome model predicts missing values using observed
outcomes and baseline covariates within each arm. This assumes the conditional
mean among missing users equals that among observed users. Each pair shifts
only predictions for missing treated and control users, in that order, in
outcome units. Six fewer units for missing adopters or six more for missing
controls reverse the decision at 3.5 in this example. Single imputation
does not propagate missing-data uncertainty, so these are point scenarios.
If an entire arm lacks outcomes, the report stops.

## Case 07 validation

The [full results](notebooks/observational-validation.csv) include Monte Carlo errors,
attempts and stops. Each scenario uses 10,000 cohorts of 1,000 independent
users, with high experience drawn at probability 0.5, seed 807 and two
folds. Run `python -m tools.validate_observational --workers 4 --output docs/notebooks/observational-validation.csv`
from the repository. ESS values are averages over cohorts.

| Scenario | Method and target | Bias | 95% coverage | Treated ESS | Control ESS |
| --- | --- | ---: | ---: | ---: | ---: |
| Overlap | IPW ATE | −0.0020 | 94.71% | 319.7 | 319.6 |
| Overlap | IPW ATT | −0.0014 | 94.90% | 500.0 | 153.9 |
| Overlap | AIPW ATE | −0.0019 | 94.67% | 315.9 | 315.8 |
| Overlap | Matched ATT | +0.0035 | — | 500.0 | 1.47 |
| Hidden motivation | IPW ATE | +1.8747 | 0% | 319.9 | 319.5 |
| Hidden motivation | IPW ATT | +1.8740 | 0% | 500.1 | 153.9 |
| Hidden motivation | AIPW ATE | +1.8751 | 0% | 316.1 | 315.7 |
| Hidden motivation | Matched ATT | +1.8775 | — | 500.1 | 1.47 |
| Independent loss | IPW ATE | −0.0002 | 94.82% | 255.6 | 255.6 |
| Independent loss | IPW ATT | −0.0001 | 95.00% | 400.0 | 123.1 |
| Independent loss | AIPW ATE | −0.000001 | 94.92% | 251.8 | 251.9 |
| Independent loss | Matched ATT | +0.0083 | — | 400.0 | 1.47 |
| No support | All methods stopped | — | — | — | — |

In the independent-loss experiment 20% of endpoints are missing completely
at random. The coverage study uses complete cases under this known mechanism.
The report's imputation sensitivity analysis addresses a different question.
With deterministic adoption only experienced users adopt, so the generating
ATT becomes six. Every attempt stops. Bias, coverage and ESS are undefined.
Matching had only two distinct controls in the other scenarios due to ties.
A small average bias can coexist with highly variable estimates.

## Individual estimators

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
print(doe.balance_table(X, treated, weights, fixed_denominator=True))
```

The standardized mean difference (SMD) divides the treated minus control
mean by the square root of the average within-group variance. The ordinary
variance uses the sample denominator. With `fixed_denominator=True` the
original denominator applies before and after weighting. By default the
weighted variance divides by the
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

## Assumptions to revisit

Causal interpretation of an adjusted difference depends on assumptions that balance
cannot verify. They are stated in
[observational and causal claims](limitations.md#observational-and-causal-claims). For
the identifying assumptions and further examples see
[Hernán and Robins, Causal Inference: What If](https://miguelhernan.org/whatifbook).
