# Sequential decision-rule examples

This page shows how a primary result, guardrail evidence and data quality combine into
a decision. The examples use a precision result, but the same rule applies when the
selected result comes from fixed-horizon, monitoring or Bayesian analysis.

The protocol declares the adoption margin and the guardrail harm margin first:

```python
import pandas as pd

import doe4all as doe
from doe4all.ab import GuardrailMetric, MetricSpec
from doe4all.sequential import combine_sequential_outputs, precision_adjust

protocol = doe.SequentialProtocol(
    variants=("control", "new"),
    control="control",
    allocation={"control": 0.5, "new": 0.5},
    assignment_unit="unit_id",
    analysis_unit="unit_id",
    option="precision",
    primary_metric=MetricSpec(
        "primary",
        kind="mean",
        response="outcome",
        minimum_benefit=0.5,
    ),
    guardrails=(
        GuardrailMetric(
            "refund",
            kind="mean",
            response="refund",
            harm_margin=0.5,
        ),
    ),
)


def experiment_data(*, equal_primary=False, guardrail_harm=False):
    control_outcome = [0.0] * 6
    new_outcome = [0.0, 2.0] * 3 if equal_primary else [2.0] * 6
    if equal_primary:
        control_outcome = [0.0, 2.0] * 3
    return pd.DataFrame(
        {
            "unit_id": [f"c{i}" for i in range(6)] + [f"n{i}" for i in range(6)],
            "variant": ["control"] * 6 + ["new"] * 6,
            "history": [1.0] * 12,
            "outcome": control_outcome + new_outcome,
            "refund": [0.0] * 6
            + ([2.0] * 6 if guardrail_harm else [0.0] * 6),
        }
    )


def calculate_outputs(data):
    primary = precision_adjust(
        data,
        response="outcome",
        treatment="variant",
        history="history",
        unit="unit_id",
    )
    guardrail = precision_adjust(
        data,
        response="refund",
        treatment="variant",
        history="history",
        unit="unit_id",
    )
    return primary, guardrail
```

## Adopt only when benefit and guardrails pass

The primary effect clears its practical margin and the refund guardrail stays within
its harm margin. A fixed-horizon result can be supplied as a separately labeled
reference; it does not replace the selected precision result.

```python
adopt_data = experiment_data()
adopt_primary, adopt_refund = calculate_outputs(adopt_data)
adopt_decision = combine_sequential_outputs(
    protocol,
    precision=adopt_primary,
    fixed_horizon={"estimate": 1.9},
    guardrails={"refund": adopt_refund},
)
assert adopt_decision["classification"] == "adopt"
assert adopt_decision["analysis_option"] == "precision"
assert adopt_decision["fixed_horizon_reference"] == {"estimate": 1.9}
print(adopt_decision["classification"])
print(adopt_decision["follow_up"])
```

The follow-up is part of the decision. It should be a replication, temporal reversal or
long-term holdout with the declared primary and guardrail windows.

## Reject when a guardrail shows harm

A primary benefit does not override a prespecified guardrail. Here the refund increase
exceeds the harm margin, so the result is rejected and the reason names the metric.

```python
harm_data = experiment_data(guardrail_harm=True)
harm_primary, harm_refund = calculate_outputs(harm_data)
harm_decision = combine_sequential_outputs(
    protocol,
    precision=harm_primary,
    guardrails={"refund": harm_refund},
)
assert harm_decision["classification"] == "reject"
assert "refund" in harm_decision["rationale"]
print(harm_decision["classification"], harm_decision["rationale"])
```

## Keep unresolved evidence inconclusive

When the primary interval includes the practical threshold, do not call equal or
uncertain evidence equivalent. The correct result is `inconclusive`.

```python
uncertain_primary, uncertain_refund = calculate_outputs(
    experiment_data(equal_primary=True)
)
uncertain_decision = combine_sequential_outputs(
    protocol,
    precision=uncertain_primary,
    guardrails={"refund": uncertain_refund},
)
assert uncertain_decision["classification"] == "inconclusive"
print(uncertain_decision["classification"])
```

## Review data before deciding

Assignment conflicts, exposure failures, differential loss or invalid windows are data
problems, not statistical evidence. A blocker returns `review-data` even if a caller
supplies an explicit adoption decision.

```python
quality_blocker = {
    "issues": [
        {
            "code": "assignment_conflict",
            "severity": "blocker",
            "message": "Assignment conflict requires review.",
        }
    ]
}
blocked_decision = combine_sequential_outputs(
    protocol,
    precision=adopt_primary,
    data_quality=quality_blocker,
    decision={"classification": "adopt"},
)
assert blocked_decision["classification"] == "review-data"
print(blocked_decision["classification"])
```

## Keep unplanned segments exploratory

An unplanned segment can be useful for diagnosis, but it cannot change the primary
classification or the confirmatory error family. Keep it in a separate table and label
it explicitly.

```python
exploratory = combine_sequential_outputs(
    protocol,
    precision=adopt_primary,
    guardrails={"refund": adopt_refund},
    exploratory_metrics=pd.DataFrame(
        [{"metric": "country=CA", "estimate": -1.0, "scope": "exploratory"}]
    ),
)
assert exploratory["classification"] == adopt_decision["classification"]
assert exploratory["exploratory_metrics"].iloc[0]["exploratory"]
print(exploratory["classification"])
```

Use a `SequentialReport` to preserve these decisions, limitations and next actions in a
shareable artifact. The report also keeps the fixed-horizon reference separate from the
selected option.
