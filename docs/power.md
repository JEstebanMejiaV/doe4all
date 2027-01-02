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

## Compare a budget before running the study

Assume a continuous response with independent Gaussian errors. One part is
one assignment unit. A gain of 1 in the response matters, and the expected
standard deviation of a part result is 1. Use a two-sided test at 5%.

```python
rates = doe.PlanCosts(preparation=100, per_run=25)
value = doe.UnitBenefit(margin_per_unit=2, volume=100, horizon=3)
comparison = doe.compare_plans(
    [8, 12, 16], minimum_effect=1, sigma=1, assignment_unit="part",
    costs=rates, budget=400, benefit=value, alpha=0.05, target_power=0.8,
    noise_multiplier=1.5, loss_rate=0.1, batch_sd=1, n_sim=10000, seed=42,
)
print(comparison.summary())
print(comparison.assumptions)
assert comparison.feasible["runs"].tolist() == [8, 12]
assert comparison.required_runs == 2 * doe.sample_size_ttest(1) == 34
assert comparison.additional_budget == 550
```

The analytical results in `comparison.plans` use the minimum improvement
and the expected noise before losses. Set `n_sim=0` to calculate only these
results. Each candidate uses equal assignment to treatment and control.

| Total runs | Cost | Fits 400 | SE of difference | Power |
| ---: | ---: | :--- | ---: | ---: |
| 8 | 300 | Yes | 0.707 | 22.32% |
| 12 | 400 | Yes | 0.577 | 34.74% |
| 16 | 500 | No | 0.500 | 46.12% |

The 12-run plan has six parts per group. Its standard error is
`sqrt(1/6 + 1/6)`. At this precision the test misses about two thirds of
improvements of size 1. To reach 80% power under these assumptions, add 22
parts to the largest affordable plan. Preparation and 34 runs cost
`100 + 34 × 25 = 950`. This estimate assumes no losses. Check the simulated
scenarios again before committing the larger budget.

```python
validation = doe.compare_plans(
    [comparison.required_runs], minimum_effect=1, sigma=1, assignment_unit="part",
    costs=rates, budget=comparison.required_cost, n_sim=10000, seed=123,
)
print(validation.simulations[["scenario", "rejection_rate", "mc_low", "mc_high"]])
```

With this independent seed the 34-run test reached 80.80% simulated power
(95% Wilson interval 80.02% to 81.56%), close to 80.70% analytically.
Losing 10% of parts independently reduced simulated power to 76.58%.
If losses are likely, compare larger plans under that scenario before
choosing one.

### Economics and sensitivity

Use one currency and the same period for volume and horizon. The margin
is the incremental profit per sold unit if the specified improvement is real.
At 100 units per period for three periods, rolling out that improvement earns
`2 × 100 × 3 = 600` before the experiment. The 12-run plan leaves 200 net
and breaks even at `400 / 2 = 200` units. With no improvement the incremental
margin is zero, the net is −400 and there is no finite break-even volume.
Round fractional break-even volumes up when selling whole units.

`net_benefit` assumes rollout. `expected_net_benefit` multiplies the gross
benefit by the probability of a significant **positive** result and deducts
the entire study cost. It can be negative even when rollout would pay for the
study. The analytical table uses the upper tail of the noncentral t. The
scenario table uses the observed `positive_rate`. These figures assume no
discounting and no other rollout costs.

```python
checks = comparison.simulations.query("runs == 12").set_index("scenario")
print(checks[["rejection_rate", "mean_se", "n_failed", "mc_se",
              "net_benefit", "expected_net_benefit", "break_even_units"]])
assert checks.loc["minimum_benefit", "net_benefit"] == 200
assert checks.loc["minimum_benefit", "break_even_units"] == 200
```

Only affordable plans are simulated. The null rejection rate estimates
false positives. The other rows estimate power at the minimum improvement,
first under the planning assumptions and then changing one input at a time.
The defaults multiply the independent SD by 1.5, lose 10% of assignment
units independently or add a Gaussian batch shift with SD equal to
`sigma`. With blocks the shift is shared across a block. Without blocks
each assignment unit is its own batch.

The 95% Wilson limits `mc_low` and `mc_high` describe Monte Carlo uncertainty.
The rate and its Monte Carlo standard error use all `n_sim` attempts.
An unestimable contrast, zero standard error or missing residual degrees of
freedom counts as a failure and a non-rejection. If every attempt fails,
rates are undefined. Mean fitted SE, bias and confidence interval coverage
use only the `n_valid` fits.

### Assignment and closeout

Here each tray receives one treatment and holds two parts. Randomize two
trays per treatment within each batch of four trays. Charge all planned
runs even if a tray is lost. The total includes preparation, per-run costs,
an allowance for a configuration change between every two consecutive
assignment units, readings, a fixed confirmation reserve and equipment hours.
The change allowance covers the most expensive randomized sequence.

```python
costs = doe.PlanCosts(
    preparation=100, per_run=25, per_change=2, per_reading=3,
    confirmation=20, hours_per_run=0.5, per_hour=10,
)
trays = doe.compare_plans(
    [16, 24], minimum_effect=1, sigma=1, assignment_unit="tray",
    runs_per_unit=2, unit_sd=0.5, block_size=4, readings_per_run=2,
    costs=costs, budget=1100, n_sim=1000, seed=18,
)
print(trays.plans[["runs", "units", "equipment_hours", "total_cost", "standard_error"]])
```

The variance of a tray mean is `unit_sd² + sigma² / runs_per_unit`.
The simulator draws this mean directly using a shared tray effect and
independent Gaussian noise. Each run result already averages its readings.
At closeout, average the runs on each retained tray. Fit
`doe.fit(tray_means, "response", "treated + batch")` with a 0/1 treatment
indicator and categorical batch labels. Read the two-sided p-value for
`treated`. The simulator fits this same model by centering within retained
blocks. Without blocks the test is the pooled two-sample t test.

### Repeat a reading, make a part or improve the gauge

```python
import pandas as pd

rng = np.random.default_rng(9)
measurements = pd.DataFrame(
    [(p, op, p + 0.2 * op + rng.normal()) for p in range(6)
     for op in range(3) for _ in range(2)],
    columns=["part", "operator", "reading"],
)
rr = doe.gauge_rr(measurements, "reading", "part", "operator")
options = doe.compare_measurement_options(
    rr, runs=8, minimum_effect=1, costs=costs, budget=500,
    instrument_cost=60, instrument_sd_factor=0.5,
)
print(options[["option", "source_addressed", "extra_cost", "power_gain", "within_budget"]])
```

Use representative parts and independent operator effects across parts.
Readings on one part share its operator effect. With two readings the
repeatability variance halves. Halving the instrument SD quarters that
variance. Both leave part variation and reproducibility unchanged. Making a
ninth part gives groups of four and five, while two extra parts preserve
balance. More independent parts reduce all three contributions to the
variance of the contrast. The table treats the gauge estimates as fixed.
Use the selected row's `sigma` and `readings_per_run` for a balanced plan,
including any instrument purchase in preparation.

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

## Adaptive power simulation

Use the same analysis callback and alpha as at closeout. Under effect zero the rejection rate estimates type I error. Positive effects estimate power. Repeat a selected design with a fresh seed for independent validation. Stopping uses an exact binomial interval with a Bonferroni correction for all scheduled looks. Worker threads require a thread-safe callback that uses only its supplied generator. Validation failures count against operational power. Inspect the cause histogram before relying on the result.

```python
import doe4all as doe

from functools import partial
study = partial(doe.simulate_trial, runs=24, effect=1, unit_sd=.4,
    distribution="t", readings=2, loss_rates=(.05, .1))
print(doe.simulate_studies(study, seed=15, workers=2, batch_size=50,
    half_width=.1, max_sim=200))
```

::: doe4all.adaptive

## Predictive assurance

Use independent planning distributions estimated from external information. Assurance counts significant improvements in the desired direction. Mean two-sided power includes significant effects in either direction. The share of parameter draws attaining the target answers a third question. The Wilson limits describe Monte Carlo error, while the 5th, 50th and 95th power percentiles summarize uncertainty in the inputs.

```python
import doe4all as doe

result = doe.assurance(runs=24, effect_distribution=("normal", 1, .2),
    sigma_distribution=("uniform", .8, 1.5), target_power=.8,
    n_sim=10000, seed=42)
print(result)
```

::: doe4all.assurance

## Budget optimization

The search uses the largest affordable even run count for each reading count. The cheapest target sizes the study without the spending or production cap. Check both before scheduling. The SD limit and reduction refer to the combined SD of each part result.

```python
import doe4all as doe

answer = doe.optimize_budget(budget=400, minimum_effect=1, sigma=1,
    costs=doe.PlanCosts(preparation=100, per_run=25))
assert answer.best_affordable.runs == 12
assert answer.additional_budget == 550
print(answer.options)
```

::: doe4all.budget

## Power for designed experiments

Use a realized full or fractional factorial, an optimal schedule or a response surface matrix. Encode interaction and polynomial columns exactly as at closeout. Aliased terms and saturated fits stop the calculation. A coefficient for a coded ±1 main effect is half the high-minus-low difference. For split plots supply whole-plot IDs and random SDs. GLS assumes known variance ratios and does not estimate them by REML. For independent binomial or Poisson data specify the family and a simulation count.

```python
import doe4all as doe

print(doe.anova_power([10, 11, 12], n=8, n_sim=500, seed=3))
design = doe.full_factorial({"A": [-1,1], "B": [-1,1]}, replicates=3)
print(doe.design_power(design, "A * B",
    {"Intercept": 0, "A": 1, "B": 0, "A:B": .5}, "A:B", n_sim=500, seed=8))
```

::: doe4all.design_power

## Measurement system optimization

Every part is independently assigned. Compare a common panel across all parts with independent panels for each part. The required SD reduction is a fraction of the current repeatability SD. Missing values indicate an unattainable target with that configuration. A negative price ceiling means the upgraded option is already more expensive before buying the instrument. An undefined ceiling means the comparison lacks a qualifying alternative. Recommendations minimize cost among feasible target-achieving choices.

```python
import doe4all as doe

import pandas as pd
data = pd.DataFrame([(p, o, p + o + e) for p in range(5) for o in range(2)
    for e in (-1, 1)], columns=["part", "op", "y"])
gauge = doe.gauge_rr(data, "y", "part", "op")
grid = doe.optimize_measurement(gauge, runs=[12, 24], readings=[1, 2, 3],
    operators=[1, 2], minimum_effect=3, budget=500, instrument_cost=60,
    costs=doe.PlanCosts(per_run=10, per_reading=2))
print(grid[grid.recommended])
```

::: doe4all.measurement

## Investment risk and information value

Each row combines the null with one improvement scenario. The prior is the probability of a real benefit before observing the study. Costs other than margin are paid up front. ROI divides expected NPV by expected investment including delay and implementation. Payback measures when expected discounted cash recovers costs, with infinity for no recovery within the horizon. EVSI compares optimal decisions with and without a binary signal. EVPI is the perfect-information ceiling. Avoid counting lost margin a second time in error penalties.

```python
import doe4all as doe

plans = doe.compare_plans([8,12], minimum_effect=1, sigma=1, assignment_unit="part",
    budget=400, costs=doe.PlanCosts(100,25), benefit=doe.UnitBenefit(2,100,3), seed=9)
print(doe.investment_analysis(plans, prior_benefit=.6, discount_rate=.05,
    implementation_cost=100, opportunity_cost=20))
```

::: doe4all.returns

## Joint power sensitivity

The grid crosses all inputs. Compare the worst, equally weighted mean and best non-null powers at each size. Inspect failed cells before using averages. The driver ranking is descriptive and depends on the chosen ranges. Filter to one row per cell before drawing a heat map.

```python
import doe4all as doe

from doe4all import plots
grid = doe.power_sensitivity(runs=[12, 24], effects=[1, 2], sigma=[1, 1.5],
    loss_rates=[0, .1], batch_sd=[0, .5], seed=42)
print(doe.sensitivity_drivers(grid))
plots.power_heatmap(grid.query("runs == 12 and loss_rate == 0 and batch_sd == 0"))
```

::: doe4all.sensitivity
