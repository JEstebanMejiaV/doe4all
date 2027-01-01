# Sequential and Bayesian experimentation

`doe4all.sequential` adds planned precision adjustment, scheduled monitoring and
Bayesian conversion decisions without changing the fixed-horizon default. Each
option is selected explicitly in a [`SequentialProtocol`](api/sequential.md), and
the selected result keeps its assignment unit, estimand, decision rule and data-quality
state visible.

!!! warning "Declare the decision before looking at results"
    A sequential result is confirmatory only for the declared assignment, metric,
    contrast family, review schedule and decision rule. Unplanned segments, extra
    interim looks and unsupported combinations are exploratory. They must not inherit
    the confirmatory error claim.

## Choose one analysis option

Start with a protocol. The control, allocation, assignment unit, analysis unit,
primary metric and decision margins are recorded before estimation. Omitting
`option` selects the existing fixed-horizon analysis.

```python
import doe4all as doe
from doe4all.ab import MetricSpec

primary = MetricSpec(
    "conversion",
    kind="conversion",
    response="converted",
    direction="higher",
    window_days=7,
    minimum_benefit=0.02,
)
protocol = doe.SequentialProtocol(
    variants=("control", "new"),
    control="control",
    allocation={"control": 0.5, "new": 0.5},
    assignment_unit="unit_id",
    analysis_unit="unit_id",
    primary_metric=primary,
    option="bayesian",
    practical_threshold=0.02,
    priors={"control": (1.0, 1.0), "new": (1.0, 1.0)},
    losses={"false_positive": 2.0, "false_negative": 3.0},
)

assert protocol.option == "bayesian"
print(protocol.to_dict()["assignment_unit"])
```

A protocol with no explicit non-default option has `option == "fixed"`. A protocol
with a different analysis option does not replace the fixed-horizon calculation. When
the input data are sufficient, a `SequentialReport` stores that calculation separately
as `fixed_horizon_reference`.

## Use assignment units for every estimate

The row that receives the variant determines the uncertainty. Repeated event rows are
reduced to one assignment-unit record before precision or ratio calculations. A
pre-treatment history value must be recorded before assignment or exposure; it is not
a post-treatment outcome or a convenient imputation target.

```python
import pandas as pd

precision_data = pd.DataFrame(
    {
        "unit_id": [f"c{i}" for i in range(4)] + [f"n{i}" for i in range(4)],
        "variant": ["control"] * 4 + ["new"] * 4,
        "history": [1.0, 2.0, 3.0, 4.0, 1.5, 2.5, 3.5, 4.5],
        "outcome": [10.0, 11.0, 12.0, 13.0, 12.0, 14.0, 16.0, 18.0],
    }
)
precision_result = doe.precision_adjust(
    precision_data,
    response="outcome",
    treatment="variant",
    history="history",
    unit="unit_id",
)
print(
    precision_result.effects[
        [
            "raw_effect",
            "adjusted_effect",
            "raw_variance",
            "adjusted_variance",
            "observed_variance_ratio",
        ]
    ].round(3)
)
```

`raw_effect` and `adjusted_effect` use the same original assignment. The result also
reports the history/outcome correlation, both intervals, missing counts by variant and
whether the observed variance changed. A ratio below one is an observed result, not a
promise that adjustment will improve precision. Use `aggregate_ratio_metric` or
`analyze_ratio_metric` for numerator/denominator metrics; zero denominators follow the
protocol's declared missing-data rule.

## Plan scheduled monitoring

Monitoring is a planned group-sequential analysis, not a license to inspect results
after every day. The default schedule is 50%, 75% and 100% information. The plan
records the maximum sample size, cumulative Lan--DeMets spending and O'Brien--Fleming-type
boundaries before any look is reviewed.

```python
monitoring_protocol = doe.SequentialProtocol(
    variants=("control", "new"),
    control="control",
    allocation={"control": 0.5, "new": 0.5},
    assignment_unit="unit_id",
    analysis_unit="unit_id",
    option="monitoring",
    primary_metric=MetricSpec(
        "conversion", kind="conversion", response="converted", minimum_benefit=0.02
    ),
)
monitoring_plan = doe.plan_monitoring(
    monitoring_protocol,
    maximum_sample_size=20,
)
print(
    pd.DataFrame(
        {
            "information_fraction": monitoring_plan.review_schedule,
            "sample_size": monitoring_plan.sample_sizes,
            "alpha_spending": monitoring_plan.alpha_spending,
            "boundary": monitoring_plan.boundaries,
        }
    ).round(4)
)

monitoring_data = pd.DataFrame(
    {
        "unit_id": [f"u{i}" for i in range(20)],
        "variant": ["control", "new"] * 10,
        "converted": [0, 0, 0, 1, 0, 0, 1, 1, 0, 0] * 2,
    }
)
first_look = doe.update_monitoring(
    monitoring_plan,
    monitoring_data,
    information_fraction=0.50,
)
print(first_look.decision, first_look.inference["stopping_compatible"])
```

Only a fraction in the plan can support a confirmatory look. An unscheduled fraction
must be rejected or explicitly labeled exploratory. Save `first_look.state` and pass it
back as `state=` when resuming. The state retains accepted looks, cumulative
information, alpha spending, boundary history and stopping time.

The boundary calculation is independently auditable:

```python
planned = doe.obrien_fleming_boundaries((0.50, 0.75, 1.00), alpha=0.05)
reference = doe.independent_boundary_reference(
    (0.50, 0.75, 1.00), alpha=0.05
)
assert all(abs(left - right) < 1e-12 for left, right in zip(planned, reference))
```

## Make a Bayesian decision with a practical threshold

For a conversion metric, provide one binary outcome per assignment unit, a beta prior
for every variant, the practical benefit threshold and losses for being wrong. The
posterior probability answers a practical question such as
`P(new rate - control rate > 0.02)`, while expected loss chooses the option with the
smaller posterior cost.

```python
bayesian_data = pd.DataFrame(
    {
        "unit_id": [f"c{i}" for i in range(20)] + [f"n{i}" for i in range(20)],
        "variant": ["control"] * 20 + ["new"] * 20,
        "converted": [int(i < 8) for i in range(20)]
        + [int(i < 11) for i in range(20)],
    }
)
bayesian_result = doe.bayesian_decision(
    bayesian_data,
    response="converted",
    variant="variant",
    control="control",
    priors={"control": (1.0, 1.0), "new": (1.0, 1.0)},
    threshold=0.02,
    losses={"false_positive": 2.0, "false_negative": 3.0},
    unit="unit_id",
    prior_sensitivity=[{"control": (2.0, 2.0), "new": (2.0, 2.0)}],
    threshold_sensitivity=[0.01, 0.05],
)

print(bayesian_result.counts_by_variant)
print(bayesian_result.posterior_probability)
print(bayesian_result.expected_loss)
print(bayesian_result.decision)
print(bayesian_result.sensitivity[["threshold", "decision"]])
```

Changing priors, thresholds or losses creates sensitivity rows while leaving
`observed_successes` and `observed_trials` unchanged. Posterior intervals and
probabilities remain finite for rates near zero or one. A Bayesian stopping rule must
carry a simulation calibration; otherwise the result is exploratory and its stopping
error is not controlled.

```python
exploratory_bayesian = doe.bayesian_decision(
    bayesian_data,
    response="converted",
    variant="variant",
    control="control",
    priors={"control": (1.0, 1.0), "new": (1.0, 1.0)},
    threshold=0.02,
    stopping_rule="posterior_probability",
)
assert exploratory_bayesian.exploratory
assert not exploratory_bayesian.error_controlled
```

## Apply primary and guardrail rules

A statistical estimate is not the adoption rule. `combine_sequential_outputs` applies
the declared primary metric, guardrail evidence, data-quality blockers and scope. Its
classification is one of `adopt`, `reject`, `inconclusive` or `review-data`. See the
[decision-rule examples](examples/decision-rules.md) for all four states and for the
precedence of data-quality review and guardrail harm.

```python
decision = doe.combine_sequential_outputs(
    protocol,
    bayesian=bayesian_result,
    exploratory_metrics=pd.DataFrame(
        [{"metric": "country=CA", "estimate": 0.10, "scope": "exploratory"}]
    ),
)
assert decision["analysis_option"] == "bayesian"
assert decision["exploratory_metrics"].iloc[0]["exploratory"]
print(decision["classification"], decision["follow_up"])
```

An exploratory segment is retained for investigation but cannot change the
confirmatory classification. A serious assignment, exposure, loss or metric-window
problem takes precedence and returns `review-data`.

## Produce a shareable report

`SequentialReport` consumes calculated objects; it does not rerun an estimator. It
keeps the protocol, data quality, estimates, stopping state, posterior and loss tables,
decision, limitations and next action together. The same report renders as Markdown or
self-contained HTML.

```python
report = doe.SequentialReport(
    protocol=protocol,
    data=bayesian_data,
    selected_result=bayesian_result,
    decision=decision,
    limitations=(
        "The conversion outcome is observed once per assignment unit.",
        "The decision is limited to the prespecified conversion window.",
    ),
    next_action=decision["follow_up"],
    title="Conversion experiment",
)
markdown = report.to_markdown()
html = report.to_html()
assert "## Protocol and estimand" in markdown
assert "Posterior probabilities" in markdown
assert "<section" in html
```

The report is the artifact to share with reviewers. It identifies the exact option that
produced the confirmatory result and preserves a fixed-horizon reference when one was
available. After adoption, record a replication, temporal reversal or long-term
holdout and the primary and guardrail windows to monitor.

## Scope and extension gates

Precision adjustment, monitoring and Bayesian decision-making are independent options.
Do not silently combine multiple variants, unplanned segments and interim reviews. The
current implementation records unsupported extension status as exploratory rather than
enabling estimators for DAGs, instrumental variables, regression discontinuity,
synthetic control, Double Machine Learning or heterogeneous effects. Use the
[fixed-horizon A/B guide](ab.md) when no extension is explicitly selected.
