"""Example, edge-case, and integration regressions for sequential workflows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from doe4all import diff_in_diff, staggered_did
from doe4all.ab import GuardrailMetric, MetricSpec
from doe4all.sequential import (
    PostTreatmentCovariateError,
    RatioMetricSpec,
    SequentialProtocol,
    SequentialReport,
    analyze_ratio_metric,
    analyze_stage,
    bayesian_decision,
    combine_sequential_outputs,
    confirm_candidate,
    open_stage_history,
    plan_monitoring,
    precision_adjust,
    record_stage_run,
    update_monitoring,
)


def _protocol_arguments() -> dict[str, object]:
    return {
        "variants": ("control", "new"),
        "control": "control",
        "allocation": {"control": 0.5, "new": 0.5},
        "assignment_unit": "unit_id",
        "analysis_unit": "unit_id",
        "primary_metric": MetricSpec("conversion", response="converted"),
    }


@pytest.mark.parametrize(
    ("missing", "message"),
    [
        ("control", "control"),
        ("allocation", "allocation"),
        ("assignment_unit", "assignment_unit"),
        ("analysis_unit", "analysis_unit"),
        ("primary_metric", "primary_metric"),
    ],
)
def test_protocol_rejects_each_missing_confirmatory_field(missing, message):
    """Missing protocol declarations are rejected before analysis can run."""
    arguments = _protocol_arguments()
    arguments.pop(missing)

    with pytest.raises((TypeError, ValueError), match=message):
        SequentialProtocol(**arguments)


def test_post_treatment_history_is_rejected_with_the_affected_metric():
    data = pd.DataFrame(
        {
            "unit_id": ["c1", "c2", "n1", "n2"],
            "variant": ["control", "control", "new", "new"],
            "history": [1.0, 2.0, 3.0, 4.0],
            "outcome": [0.0, 1.0, 2.0, 3.0],
            "assigned_at": pd.to_datetime(["2026-01-01"] * 4),
            "history_at": pd.to_datetime(["2026-01-02"] * 4),
        }
    )

    with pytest.raises(PostTreatmentCovariateError, match="history.*outcome"):
        precision_adjust(
            data,
            response="outcome",
            treatment="variant",
            history="history",
            unit="unit_id",
            history_time_columns={"history": "history_at"},
            assignment_time_column="assigned_at",
            metric_name="outcome",
        )


def test_ratio_zero_denominators_follow_the_declared_missing_rule():
    data = pd.DataFrame(
        {
            "unit_id": ["c0", "c1", "n0", "n1"],
            "variant": ["control", "control", "new", "new"],
            "revenue": [4.0, 2.0, 6.0, 3.0],
            "sessions": [0.0, 2.0, 3.0, 0.0],
        }
    )

    excluded = analyze_ratio_metric(
        data,
        RatioMetricSpec(
            "revenue_per_session", "revenue", "sessions", missing="exclude"
        ),
        control="control",
        treatment="new",
    )
    retained = analyze_ratio_metric(
        data,
        RatioMetricSpec(
            "revenue_per_session", "revenue", "sessions", missing="failure"
        ),
        control="control",
        treatment="new",
    )

    assert excluded.zero_denominator_units == 2
    assert (excluded.n_control, excluded.n_treatment) == (1, 1)
    assert retained.aggregation.metadata["zero_denominator_rule"] == "count_as_failure"
    assert (retained.n_control, retained.n_treatment) == (2, 2)
    assert retained.zero_denominator_by_variant == {"control": 1, "new": 1}
    assert any("zero ratio denominator" in warning for warning in retained.warnings)


def test_default_monitoring_schedule_rejects_an_unscheduled_confirmatory_look():
    arguments = _protocol_arguments()
    arguments.update(
        option="monitoring",
        primary_metric=MetricSpec(
            "conversion", kind="conversion", response="converted"
        ),
    )
    protocol = SequentialProtocol(**arguments)
    plan = plan_monitoring(protocol, maximum_sample_size=20)

    assert plan.review_schedule == (0.5, 0.75, 1.0)
    with pytest.raises(
        ValueError,
        match="outside the confirmatory review schedule|not in the review_schedule",
    ):
        update_monitoring(plan, pd.DataFrame(), information_fraction=0.6)


def _conversion_data(
    control_successes: int, treatment_successes: int, trials: int
) -> pd.DataFrame:
    rows = []
    for variant, successes in (
        ("control", control_successes),
        ("new", treatment_successes),
    ):
        rows.extend(
            {
                "unit_id": f"{variant}-{index}",
                "variant": variant,
                "converted": int(index < successes),
            }
            for index in range(trials)
        )
    return pd.DataFrame(rows)


def test_extreme_conversion_rates_return_finite_bayesian_outputs():
    result = bayesian_decision(
        _conversion_data(0, 20, 20),
        response="converted",
        variant="variant",
        control="control",
        priors={"control": (0.5, 0.5), "new": (0.5, 0.5)},
        threshold=0.05,
        losses={"false_positive": 2.0, "false_negative": 3.0},
        unit="unit_id",
    )

    assert result.decision == "new"
    assert all(np.isfinite(value) for value in result.posterior_probability.values())
    assert all(
        np.isfinite(value)
        for interval in result.credible_intervals.values()
        for value in interval
    )
    assert all(np.isfinite(value) for value in result.expected_losses.values())


def test_guardrail_harm_blocks_adoption_and_is_rendered_in_the_report():
    data = pd.DataFrame(
        {
            "unit_id": [f"c{i}" for i in range(6)] + [f"n{i}" for i in range(6)],
            "variant": ["control"] * 6 + ["new"] * 6,
            "history": [1.0] * 12,
            "outcome": [0.0] * 6 + [2.0] * 6,
            "refund": [0.0] * 6 + [2.0] * 6,
        }
    )
    protocol = SequentialProtocol(
        variants=("control", "new"),
        control="control",
        allocation={"control": 0.5, "new": 0.5},
        assignment_unit="unit_id",
        analysis_unit="unit_id",
        option="precision",
        primary_metric=MetricSpec(
            "primary", kind="mean", response="outcome", minimum_benefit=0.5
        ),
        guardrails=(
            GuardrailMetric("refund", kind="mean", response="refund", harm_margin=0.5),
        ),
    )
    primary = precision_adjust(
        data, response="outcome", treatment="variant", history="history", unit="unit_id"
    )
    guardrail = precision_adjust(
        data, response="refund", treatment="variant", history="history", unit="unit_id"
    )

    decision = combine_sequential_outputs(
        protocol, precision=primary, guardrails={"refund": guardrail}
    )
    report = SequentialReport(
        protocol,
        data=data,
        selected_result=primary,
        guardrails={"refund": guardrail},
        decision=decision,
    )

    assert decision["classification"] == "reject"
    assert decision["guardrails"][0]["status"] == "harm"
    markdown = report.to_markdown()
    assert "## Data quality" in markdown
    assert "## Decision" in markdown
    assert "refund" in markdown


def test_two_by_two_did_reduces_to_the_group_period_contrast():
    data = pd.DataFrame(
        {
            "unit": ["t0", "t0", "t1", "t1", "c0", "c0", "c1", "c1"],
            "period": [0, 1] * 4,
            "treated": [0, 1, 0, 1, 0, 0, 0, 0],
            "group": [1, 1, 1, 1, 0, 0, 0, 0],
            "y": [1.0, 5.0, 2.0, 6.0, 10.0, 11.0, 20.0, 21.0],
        }
    )

    expected = diff_in_diff(data, "y", "group", "period")
    result = staggered_did(
        data,
        unit="unit",
        time="period",
        outcome="y",
        treatment="treated",
        cluster="unit",
        min_clusters=1,
    )

    assert expected == pytest.approx(3.0)
    assert result.att_gt.loc[0, "estimate"] == pytest.approx(expected)
    assert result.event_study.loc[
        result.event_study["event_time"] == 0, "estimate"
    ].iloc[0] == pytest.approx(expected)


def test_few_assignment_clusters_are_reported_as_a_review_warning():
    data = pd.DataFrame(
        {
            "unit": [
                "treated",
                "treated",
                "control-a",
                "control-a",
                "control-b",
                "control-b",
            ],
            "period": [0, 1] * 3,
            "treated": [0, 1, 0, 0, 0, 0],
            "y": [0.0, 3.0, 0.0, 1.0, 0.0, 1.0],
        }
    )

    result = staggered_did(
        data,
        unit="unit",
        time="period",
        outcome="y",
        treatment="treated",
        cluster="unit",
        min_clusters=2,
    )

    assert any("few assignment clusters" in warning for warning in result.warnings)
    estimate = result.att_gt.loc[result.att_gt["event_time"] == 0].iloc[0]
    assert estimate["n_treated_clusters"] == 1
    assert estimate["n_control_clusters"] == 2


def _seventeen_run_history():
    history = open_stage_history()
    executed_conditions = [
        (-1.0, -1.0),
        (-1.0, 1.0),
        (1.0, -1.0),
        (1.0, 1.0),
        (-1.0, 0.0),
        (1.0, 0.0),
        (0.0, -1.0),
        (0.0, 1.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
    ]
    reserved_conditions = [
        (2.0, 0.0),
        (2.0, 0.0),
        (0.0, 0.0),
        (0.0, 1.0),
        (1.0, 0.0),
        (-1.0, 0.0),
    ]
    for index, (x, y) in enumerate(executed_conditions + reserved_conditions):
        status = "executed" if index < len(executed_conditions) else "pending"
        response = 10.0 - (x - 2.0) ** 2 - 2.0 * y**2 if status == "executed" else None
        history = record_stage_run(
            history,
            {
                "run_id": f"stage-{index:02d}",
                "stage": "exploration",
                "date": "2026-01-01",
                "block": "batch-1",
                "conditions": {"x": x, "y": y},
                "response": {"yield": response} if response is not None else None,
                "status": status,
                "cost": 1.0,
            },
        )
    return history


def test_seventeen_run_stage_preserves_retained_runs_and_confirmation_extrapolation():
    history = _seventeen_run_history()
    original = history.to_frame(all_revisions=True).copy(deep=True)

    assert len(history.runs) == 17
    assert history.status_counts["executed"] == 11
    assert history.status_counts["pending"] == 6
    corner_responses = {
        tuple(run.conditions.values()): run.response["yield"]
        for run in history.current_runs[:4]
    }
    assert corner_responses == {
        (-1.0, -1.0): -1.0,
        (-1.0, 1.0): -1.0,
        (1.0, -1.0): 7.0,
        (1.0, 1.0): 7.0,
    }

    surface = analyze_stage(
        history,
        response="yield",
        factors=("x", "y"),
        admissible_region={"x": (-1.0, 1.0), "y": (-1.0, 1.0)},
    )
    assert len(surface.data) == 11
    assert len(surface.desirability_intervals) == 1
    assert not surface.stationary_in_region
    assert surface.extrapolation
    assert any(
        "outside the admissible region" in warning for warning in surface.warnings
    )

    candidate = pd.DataFrame(
        {
            "run_id": ["candidate-1", "candidate-2"],
            "x": [2.0, 2.0],
            "y": [0.0, 0.0],
            "yield": [10.0, 10.0],
        }
    )
    reference = pd.DataFrame(
        {
            "run_id": ["reference-1", "reference-2"],
            "x": [0.0, 0.0],
            "y": [0.0, 0.0],
            "yield": [6.0, 6.0],
        }
    )
    confirmation = confirm_candidate(
        history,
        candidate,
        reference,
        response="yield",
        factors=("x", "y"),
        surface=surface,
        engineering_tolerance=0.1,
    )

    assert confirmation.status == "review"
    assert confirmation.extrapolation
    assert "extrapolation" in confirmation.review_categories
    pd.testing.assert_frame_equal(history.to_frame(all_revisions=True), original)
    pd.testing.assert_frame_equal(confirmation.original_responses, original)
