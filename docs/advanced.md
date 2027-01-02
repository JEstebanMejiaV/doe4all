# Advanced methods

## Audience and scope

This guide is for a statistician, experiment designer, methodologist or technical
reviewer who needs to state exactly what a result estimates and which assumptions make
that statement defensible. It assumes that the team can identify the units that receive
assignments, the units that are measured, the population of interest and the factor
region that will support the decision.

The package remains alpha software. See
[release status and supported scope](limitations.md#release-status-and-supported-scope)
before treating a method as a long-lived interface, and
[sequential, Bayesian and adaptive methods](limitations.md#sequential-bayesian-and-adaptive-methods)
for the exploratory status of unsupported or uncalibrated methods.

## Inputs

Before choosing a method, record:

- the target population and the **estimand**, such as a mean response difference,
  conditional factor contrast, average treatment effect (ATE), average treatment effect
  among the treated (ATT), or a prediction for one new unit;
- the experimental, assignment, analysis and measurement units, including stable IDs;
- the response, its units, direction and practical decision threshold;
- treatment or factor levels, covariates, blocks, clusters, time zero and follow-up;
- the supported factor region or covariate overlap region;
- the model terms selected before seeing the response, plus exploratory terms;
- the missing-data rule, uncertainty method and random seed; and
- any budget, run, cluster or candidate-set limits.

A row is not automatically an independent observation. The experimental unit could be a
part, the assignment unit a tray, the analysis unit a tray mean, and the measurement unit
a reading from a gauge. Repeated readings on one part need a model that represents the
part-level error; adding rows does not create independent replication.

The public API validates many structural conditions at its boundary, but metadata cannot
repair an undocumented protocol. Pass the assignment mapping to `randomized_by` when
using `analyze_experiment`, and pass explicit unit and time columns to panel methods.
Keep execution order in a named column such as `run`; row order is not evidence of
randomization.

## Outputs and estimands

A useful result names the estimand, the population or units to which it applies, the
response units, the model and the uncertainty interval. For example:

| Question | Estimand | Useful API | Interpretation limit |
| --- | --- | --- | --- |
| What is the conditional effect of a factor? | Mean response contrast at stated levels, for the declared analysis unit | `analyze_experiment`, `contrast_table` | Depends on the assignment and error-term structure |
| What does a model predict for a new unit? | Expected mean or new-unit response at a supported setting | `predict`, `predict_interval` | A prediction interval includes unit-to-unit variation; it does not prove a causal effect |
| What is the population effect under voluntary treatment? | ATE or ATT for the defined eligible population | `observational_report`, `ate_ipw`, `ate_aipw` | Requires causal assumptions, overlap and a credible missing-data analysis |
| Which candidate design is informative for a model? | A design criterion over the supplied candidate set | `optimal_design`, `design_criteria` | It is not an optimized process setting or proof of a best outcome |

The contrast sign must be explicit. In `analyze_experiment`, a simple-effect
`estimate` is `level1 - level2`. A positive value therefore means that the first listed
level has the larger response, in the response's recorded units. A practical threshold
answers whether a change matters; it does not replace an interval or a randomization
argument.

## 1. Define units and fit a model

This small example keeps the experimental, assignment and analysis units visible. Each
part receives one setting, and each part contributes one strength measurement. The
`randomized_by` mapping documents the intended assignment unit; it does not infer that
the assignment was random after the fact.

```python
import numpy as np
import pandas as pd
import doe4all as doe

rng = np.random.default_rng(21)
data = doe.full_factorial(
    {"temperature": [150, 180], "pressure": [10, 20]}, replicates=3
)
data["part"] = np.arange(1, len(data) + 1)
data["strength"] = (
    50
    + 0.08 * (data["temperature"] - 150)
    + 0.7 * (data["pressure"] - 10)
    - 0.02 * (data["temperature"] - 150) * (data["pressure"] - 10)
    + rng.normal(0, 0.4, len(data))
)
data = data.sample(frac=1, random_state=8).reset_index(drop=True)

analysis = doe.analyze_experiment(
    data,
    response="strength",
    factors=["temperature", "pressure"],
    randomized_by={"temperature": "part", "pressure": "part"},
    practical_difference=2.0,
)
assert set(("estimate", "lower", "upper")) <= set(analysis.comparisons.columns)
assert data["part"].is_unique
print(analysis.comparisons[["factor", "estimate", "lower", "upper"]].head())
```

A factorial interaction changes the meaning of a main effect. Read the conditional
contrasts at each pressure instead of reporting a marginal temperature average when the
temperature effect changes with pressure. If a factor was assigned to a tray or whole
plot, provide that identifier and use the corresponding error term or mixed model.

## 2. Choose models by response and dependence

Use the simplest model that represents the design and response without discarding the
planned estimand:

| Data structure | Model or calculation | Main checks |
| --- | --- | --- |
| Continuous response with independent errors | `fit`, `anova`, `analyze_experiment` | Residual pattern, variance, rank, factor support and unit-level independence |
| Counts, proportions or positive continuous response | `glm` | Family, link, convergence, finite predictions and adequate information |
| Repeated measurements, blocks or split plots | `mixed_model` or an appropriate blocked analysis | Randomization unit, covariance structure and cluster count |
| Curvature in a supported factor region | `rsm_fit`, `predict_interval` | Center points, residual lack of fit, boundary support and confirmation |
| Unequal variances or non-normal response | `welch_anova`, `kruskal`, permutation methods or a justified transformation | What null or contrast the alternative method actually tests |

A model formula is a representation of the recorded design, not a causal guarantee. A
full-rank matrix can still describe a biased or confounded assignment. Conversely, a
small residual does not establish that the factor was randomized or that the model will
extrapolate outside the observed region.

```python
fit = doe.fit(data, "strength", "temperature * pressure")
interval = doe.conf_int(fit, level=0.95)
new_setting = pd.DataFrame({"temperature": [160], "pressure": [15]})
mean_interval = doe.predict_interval(fit, new_setting, kind="confidence")
prediction_interval = doe.predict_interval(fit, new_setting, kind="prediction")

assert {"lower", "upper"} <= set(interval.columns)
assert mean_interval.shape == prediction_interval.shape
assert np.all(prediction_interval["upper"] >= prediction_interval["lower"])
print(interval)
```

`mean_interval` describes uncertainty for the fitted mean at a supported setting.
`prediction_interval` also includes the variation of a new unit. Neither interval
includes unrecorded process changes, measurement bias, missing-data uncertainty or a
failed causal assumption. Unknown categorical levels and unsupported evaluation regions
must be corrected or narrowed; do not silently extrapolate.

## 3. Quantify uncertainty at the independent unit

Use the sampling unit that makes the observations independent. For clustered data,
resample or validate whole clusters, not individual rows. `cross_validate_by_unit` is a
predictive check that keeps a unit out of both the training and validation data. A
bootstrap interval should refit nuisance models when their estimation is part of the
uncertainty target.

```python
held_out = doe.cross_validate_by_unit(
    data, "strength", "temperature + pressure", unit="part"
)
assert set(("unit", "squared_error")) <= set(held_out.columns)

plans = doe.compare_plans(
    [8, 12],
    minimum_effect=1.0,
    sigma=1.0,
    assignment_unit="part",
    costs=doe.PlanCosts(preparation=100, per_run=25),
    budget=400,
    n_sim=250,
    seed=31,
)
assert plans.simulations["n_sim"].eq(250).all()
print(plans.simulations[["scenario", "rejection_rate", "mc_low", "mc_high"]])
```

Simulation power is conditional on the supplied effect, noise, assignment, loss and
model assumptions. `mc_low` and `mc_high` describe Monte Carlo uncertainty in the
simulated rate, not uncertainty about the real effect. Failed fits and unestimable
contrasts remain visible in the result. Increase `n_sim` only after choosing a credible
scenario; it cannot fix a wrong unit or estimand.

## 4. Causal interpretation requires an identification brief

Write an identification brief before interpreting a causal estimate: the intervention,
target population, estimand, timing, comparison group and the evidence that would make
the conclusion doubtful. The conditions for randomized, observational and
difference-in-differences claims (consistency, exchangeability, positivity, interference,
timing and missing outcomes) are stated in
[observational and causal claims](limitations.md#observational-and-causal-claims).
`observational_report` distinguishes ATE from ATT, reports overlap and balance, and stops
when the requested target lacks support.

```python
users = doe.simulate_adoption(seed=807)
trial = doe.TargetTrial(
    eligibility="Active users at launch",
    baseline="2026-01-01",
    treatment="adopted",
    intervention="Start now",
    alternative="Wait four weeks",
    assignment="Voluntary adoption on launch day",
    covariates=("experience",),
    post_treatment=("week_2",),
    follow_up="week 4",
    outcome="output",
    losses="No measurement at a scheduled visit",
    contrast="ATE",
)
study = doe.observational_report(users, trial, seed=42, threshold=3.5, n_folds=5)
assert study.status not in {"no support", "invalid"}
assert {"selected", "in_overlap"} <= set(study.units.columns)
print(study.effects)
print(study.overlap)
```

Treat `study.effects` as an estimate for the protocol's target population only when the
protocol, covariate timing, overlap, outcome losses and sensitivity results support that
interpretation. A hidden confounder can produce a precise but wrong estimate.

## 5. Keep optimization inside its support and objective

Optimization APIs solve the objective that was supplied. They do not discover a causal
optimum, validate a process limit or replace an independent confirmation.

- `optimal_design` selects runs from the supplied candidate table for a specified model
  and criterion such as D, A, I or G. Its answer is conditional on candidate support,
  coding, replication, run feasibility and the model terms.
- `design_criteria` and `fds_curve` describe information or prediction variance over a
  supplied region. They do not estimate response quality outside that region.
- `rsm_fit` and `steepest_path` are model-based tools for a response surface. Confirm a
  proposed setting on new units, especially near a boundary or after model selection.
- `optimize_budget` finds an affordable planning option under stated effect, noise,
  allocation and cost assumptions. It does not optimize the manufacturing process.
- Mixture and desirability optimizers are conditional on their fitted model and bounds;
  they do not prove that the returned blend is globally best.

```python
candidates = doe.full_factorial(
    {"temperature": [150.0, 165.0, 180.0], "pressure": [10.0, 15.0, 20.0]}
)
selected = doe.optimal_design(
    candidates,
    "temperature + pressure + temperature:pressure",
    n_runs=6,
    criterion="D",
    seed=7,
)
criteria = doe.design_criteria(
    selected.design,
    "temperature + pressure + temperature:pressure",
    seed=7,
)
assert len(selected.design) == 6
assert {"d_efficiency", "a_value", "i_value", "g_max"} <= set(criteria.index)
print(selected.summary())
```

The candidate set is the support of this optimization example. Reject a candidate that
violates physical limits, costs, safety or the assignment unit even if its criterion is
better. If the chosen design has no residual degrees of freedom, it cannot estimate
noise or provide the planned uncertainty; add replication or simplify the model.

Optimization and simulation can be expensive. Candidate-set size, model columns,
bootstrap or simulation count, and repeated fits determine runtime and memory. Expose
these as parameters, use a small deterministic run while developing, and report the
actual limits and seed. Do not claim a performance improvement without a representative
measurement.

## Staggered-adoption difference-in-differences

`doe4all.causal` provides the first fixed-panel delivery for advanced causal
inference. It is intended for permanent interventions that different units adopt at
different periods. The API reports group-time effects and keeps periods without a
valid comparison group unestimated. The public symbols are documented in the
[causal API](api/causal.md).

### Validate the panel

The panel must have one row per unit and period. Treatment must be permanent. You can
supply a time-varying treatment column or an `adoption` column with the first adoption
period.

```python
import doe4all as doe
import pandas as pd

rows = []
for store, first_adoption in [(1, 2), (2, None), (3, 3)]:
    for month in range(4):
        rows.append(
            {
                "store": store,
                "month": month,
                "first_adoption": first_adoption,
                "treated": first_adoption is not None and month >= first_adoption,
                "region": f"region-{store}",
                "sales": 100 + store + month,
            }
        )
data = pd.DataFrame(rows)

panel_audit = doe.validate_panel(
    data,
    unit="store",
    time="month",
    outcome="sales",
    treatment="treated",
    adoption="first_adoption",
)
print(panel_audit.summary())
print(panel_audit.missing_periods)
```

The audit reports duplicate rows, missing periods, treatment reversals and possible
anticipation windows. A missing period is not silently filled. A reversible treatment
is outside this first delivery.

### Estimate cohort and event-time effects

```python
result = doe.staggered_did(
    data,
    unit="store",
    time="month",
    outcome="sales",
    treatment="treated",
    cluster="region",
    comparison="not_yet_treated",
    anticipation_periods=1,
    min_clusters=5,
)

print(result.att_gt)
print(result.event_study)
print(result.cohort_effects)
print(result.warnings)
```

For each adoption cohort and period, the result shows the ATT, confidence interval,
treated and control unit counts, cluster counts, comparison composition and a reason
when the effect is unavailable. `comparison="never_treated"` restricts controls to
units that never adopt. `comparison="not_yet_treated"` allows never-treated and units
that have not adopted at that period. Standard errors are clustered at the declared
assignment level. The result warns when there are few clusters.

Effects are aggregated by time since adoption with cohort weights. A nonsignificant
pre-period result does not prove parallel trends; it only reports what this diagnostic
could detect.

```python
import matplotlib.pyplot as plt

doe.plot_event_study(result)
plt.show()
```

### Placebo periods and comparison sensitivity

```python
placebos = doe.placebo_test(
    data,
    placebo_periods=[0, 1],
    unit="store",
    time="month",
    outcome="sales",
    treatment="treated",
)
print(placebos)

never_treated = doe.staggered_did(
    data,
    unit="store",
    time="month",
    outcome="sales",
    treatment="treated",
    comparison="never_treated",
)
```

Placebo dates and alternative comparison groups are sensitivity analyses. They do not
turn a weak design into a randomized experiment. Record which population and control
rule each estimate uses.

### First-delivery limits

This module is a first delivery, and extensions such as DAGs, instrumental variables or
synthetic control are not enabled. The full scope is in
[observational and causal claims](limitations.md#observational-and-causal-claims).

## Limitations and failure semantics

Results apply to the observed units and supported region, and data-quality blockers stop
an estimate instead of producing a favorable-looking one. The full statements are on
[Limitations and assumptions](limitations.md), including
[how results signal limits](limitations.md#how-results-signal-limits).

## Next step

For a traceable study, return to the [Professional workflow](professional.md) and archive
the study brief, unit definitions, assignment record, supported region, model formula,
uncertainty method, audit findings and independent confirmation together. For the public
contracts, use the [analysis API](api/analysis.md), [models API](api/models.md),
[observational API](api/observational.md), [causal API](api/causal.md) and [optimal-design
API](api/optimal.md). For sequential or Bayesian work, read the [sequential
guide](sequential.md) and the [sequential API](api/sequential.md), and treat uncalibrated
or unsupported uses as exploratory, not as a stable conclusion.
