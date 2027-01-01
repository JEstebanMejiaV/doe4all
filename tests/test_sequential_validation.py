import pandas as pd
import pytest

from doe4all.sequential import (
    PostTreatmentCovariateError,
    RatioMetricSpec,
    aggregate_ratio_metric,
    validate_assignment_panel,
)


def test_panel_reports_missing_history_and_outcomes_by_assignment_unit():
    data = pd.DataFrame(
        {
            "unit_id": ["a1", "a1", "a2", "b1", "b2"],
            "variant": ["control", "control", "control", "new", "new"],
            "history": [10.0, 10.0, None, 3.0, 4.0],
            "outcome": [1.0, 1.0, None, 1.0, 0.0],
        }
    )

    result = validate_assignment_panel(
        data,
        history="history",
        outcome="outcome",
        missing="exclude",
    )

    assert len(result.unit_panel) == 4
    assert result.missing_history_count == 1
    assert result.missing_outcome_count == 1
    counts = result.by_variant.set_index("variant")
    assert counts.loc["control", "missing_history_units"] == 1
    assert counts.loc["control", "missing_outcome_units"] == 1
    assert counts.loc["new", "missing_history_units"] == 0
    assert result.missing_rule == "exclude"
    assert result.status == "review_data"
    # Validation reports missingness and does not mutate or impute the source table.
    assert pd.isna(data.loc[2, "history"])
    assert pd.isna(data.loc[2, "outcome"])


def test_panel_rejects_post_treatment_history_and_identifies_metric():
    data = pd.DataFrame(
        {
            "unit_id": [1, 2],
            "variant": ["control", "new"],
            "after_exposure": [1.0, 2.0],
            "assigned_at": pd.to_datetime(["2024-01-01", "2024-01-01"]),
            "exposed_at": pd.to_datetime(["2024-01-02", "2024-01-02"]),
            "history_at": pd.to_datetime(["2024-01-03", "2024-01-03"]),
        }
    )

    with pytest.raises(PostTreatmentCovariateError, match="after_exposure.*revenue"):
        validate_assignment_panel(
            data,
            history="after_exposure",
            outcome="revenue",
            post_treatment_covariates="after_exposure",
            metric_name="revenue",
        )

    with pytest.raises(PostTreatmentCovariateError, match="after_exposure.*revenue"):
        validate_assignment_panel(
            data,
            history="after_exposure",
            outcome="revenue",
            history_time_columns={"after_exposure": "history_at"},
            metric_name="revenue",
        )


def test_ratio_aggregation_is_assignment_unit_based_and_reports_zero_denominators():
    event_rows = pd.DataFrame(
        {
            "unit_id": ["a1", "a1", "a2", "b1"],
            "variant": ["control", "control", "control", "new"],
            "revenue": [2.0, 3.0, 1.0, 4.0],
            "sessions": [1.0, 2.0, 0.0, 2.0],
        }
    )
    unit_rows = pd.DataFrame(
        {
            "unit_id": ["a1", "a2", "b1"],
            "variant": ["control", "control", "new"],
            "revenue": [5.0, 1.0, 4.0],
            "sessions": [3.0, 0.0, 2.0],
        }
    )
    metric = RatioMetricSpec("revenue_per_session", "revenue", "sessions")

    event_result = aggregate_ratio_metric(event_rows, metric)
    unit_result = aggregate_ratio_metric(unit_rows, metric)

    event_included = event_result.unit_data.loc[event_result.unit_data.included]
    unit_included = unit_result.unit_data.loc[unit_result.unit_data.included]
    pd.testing.assert_frame_equal(
        event_included.reset_index(drop=True), unit_included.reset_index(drop=True)
    )
    assert event_result.metadata["aggregation_rule"] == (
        "sum numerator and denominator by assignment unit"
    )
    assert event_result.metadata["uncertainty_unit"] == "unit_id"
    assert event_result.metadata["zero_denominator_units"] == 1
    assert event_result.metadata["zero_denominator_by_variant"] == {
        "control": 1,
        "new": 0,
    }
    assert event_result.metadata["contributing_units_by_variant"] == {
        "control": 1,
        "new": 1,
    }
    totals = event_result.by_variant.set_index("variant")
    assert totals.loc["control", "ratio"] == pytest.approx(5 / 3)
    assert totals.loc["new", "ratio"] == pytest.approx(2.0)


def test_ratio_zero_denominator_failure_rule_retains_unit_and_panel_metadata():
    data = pd.DataFrame(
        {
            "unit_id": [1, 2, 3],
            "variant": ["control", "control", "new"],
            "revenue": [2.0, 0.0, 4.0],
            "sessions": [1.0, 0.0, 2.0],
        }
    )
    result = validate_assignment_panel(
        data,
        ratio_metric={
            "name": "revenue_per_session",
            "numerator": "revenue",
            "denominator": "sessions",
        },
        missing="failure",
    )

    assert result.ratio_metadata["zero_denominator_rule"] == "count_as_failure"
    assert result.ratio_metadata["zero_denominator_units"] == 1
    assert result.ratio_metadata["contributing_units_by_variant"]["control"] == 2
    assert result.to_dict()["ratio_aggregation"]["by_variant"]


def test_conflicting_assignments_are_rejected_before_missingness_is_reported():
    data = pd.DataFrame(
        {
            "unit_id": [1, 1],
            "variant": ["control", "new"],
            "outcome": [0, 1],
        }
    )

    with pytest.raises(ValueError, match="assigned to more than one variant"):
        validate_assignment_panel(data, outcome="outcome")
