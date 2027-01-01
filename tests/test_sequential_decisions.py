import pandas as pd

from doe4all.ab import GuardrailMetric, MetricSpec
from doe4all.sequential import (
    SequentialProtocol,
    SequentialReport,
    combine_sequential_outputs,
    precision_adjust,
)


def _protocol(*, guardrails=(), minimum_benefit=0.5):
    return SequentialProtocol(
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
            minimum_benefit=minimum_benefit,
        ),
        guardrails=guardrails,
    )


def _data(*, harm=False, equal_primary=False):
    control_outcome = [0.0] * 6
    new_outcome = ([0.0, 2.0] * 3) if equal_primary else [2.0] * 6
    if equal_primary:
        control_outcome = [0.0, 2.0] * 3
    return pd.DataFrame(
        {
            "unit_id": [f"c{i}" for i in range(6)] + [f"n{i}" for i in range(6)],
            "variant": ["control"] * 6 + ["new"] * 6,
            "history": [1.0] * 12,
            "outcome": control_outcome + new_outcome,
            "refund": [0.0] * 6 + ([2.0] * 6 if harm else [0.0] * 6),
        }
    )


def _results(data, protocol):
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


def test_combine_outputs_adopts_primary_and_keeps_fixed_reference_separate():
    protocol = _protocol(
        guardrails=(
            GuardrailMetric(
                "refund",
                kind="mean",
                response="refund",
                harm_margin=0.5,
            ),
        )
    )
    data = _data()
    primary, guardrail = _results(data, protocol)

    combined = combine_sequential_outputs(
        protocol,
        fixed_horizon={"estimate": 1.9},
        precision=primary,
        guardrails={"refund": guardrail},
    )

    assert combined["classification"] == "adopt"
    assert combined["analysis_option"] == "precision"
    assert combined["fixed_horizon_reference"] == {"estimate": 1.9}
    assert "replication" in combined["follow_up"]
    assert combined["guardrails"][0]["status"] == "pass"

    report = SequentialReport(
        protocol,
        data=data,
        selected_result=primary,
        guardrails={"refund": guardrail},
    )
    assert not report.fixed_horizon_reference_table.empty
    assert report.decision_table.iloc[0]["classification"] == "adopt"
    assert report.decision_table.iloc[0]["analysis_option"] == "precision"
    assert "metric windows" in report.resolved_next_action


def test_guardrail_harm_rejects_and_identifies_the_guardrail():
    protocol = _protocol(
        guardrails=(
            GuardrailMetric(
                "refund",
                kind="mean",
                response="refund",
                harm_margin=0.5,
            ),
        )
    )
    data = _data(harm=True)
    primary, guardrail = _results(data, protocol)

    combined = combine_sequential_outputs(
        protocol,
        precision=primary,
        guardrails={"refund": guardrail},
    )

    assert combined["classification"] == "reject"
    assert "refund" in combined["rationale"]
    assert combined["guardrails"][0]["status"] == "harm"


def test_primary_interval_including_threshold_is_inconclusive():
    protocol = _protocol(minimum_benefit=0.5)
    data = _data(equal_primary=True)
    primary, _ = _results(data, protocol)

    combined = combine_sequential_outputs(protocol, precision=primary)

    assert combined["classification"] == "inconclusive"


def test_quality_blocker_precedes_explicit_decision_and_exploration_cannot_change_it():
    protocol = _protocol()
    data = _data()
    primary, _ = _results(data, protocol)
    quality = {
        "issues": [
            {
                "code": "assignment_conflict",
                "severity": "blocker",
                "message": "Assignment conflict requires review.",
            }
        ]
    }

    blocked = combine_sequential_outputs(
        protocol,
        precision=primary,
        data_quality=quality,
        decision={"classification": "adopt"},
    )
    exploratory = combine_sequential_outputs(
        protocol,
        precision=primary,
        data_quality=None,
        exploratory_metrics=pd.DataFrame(
            [{"metric": "country=CA", "estimate": -100.0, "scope": "exploratory"}]
        ),
    )
    baseline = combine_sequential_outputs(protocol, precision=primary)

    assert blocked["classification"] == "review-data"
    assert "Assignment conflict" in blocked["blockers"][0]
    assert exploratory["classification"] == baseline["classification"]
    assert exploratory["exploratory_metrics"].iloc[0]["exploratory"]
    assert exploratory["confirmatory"] == baseline["confirmatory"]
