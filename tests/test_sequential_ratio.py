import pandas as pd
import pytest

from doe4all.sequential import (
    RatioMetricResult,
    RatioMetricSpec,
    analyze_ratio_metric,
)


@pytest.fixture
def ratio_metric():
    return RatioMetricSpec(
        "revenue_per_session",
        numerator="revenue",
        denominator="sessions",
        missing="exclude",
    )


def _event_rows():
    return pd.DataFrame(
        {
            "unit_id": [
                "c1",
                "c1",
                "c2",
                "c3",
                "n1",
                "n1",
                "n2",
                "n3",
            ],
            "variant": [
                "control",
                "control",
                "control",
                "control",
                "new",
                "new",
                "new",
                "new",
            ],
            "revenue": [2.0, 3.0, 4.0, 0.0, 3.0, 1.0, 6.0, 0.0],
            "sessions": [1.0, 2.0, 1.0, 2.0, 1.0, 1.0, 2.0, 3.0],
        }
    )


def test_ratio_analysis_reports_absolute_contrast_totals_and_unit_uncertainty(
    ratio_metric,
):
    result = analyze_ratio_metric(
        _event_rows(), ratio_metric, control="control", treatment="new"
    )

    assert isinstance(result, RatioMetricResult)
    row = result.contrasts.iloc[0]
    assert row["estimate"] == pytest.approx(10 / 7 - 9 / 6)
    assert row["numerator_treatment"] == pytest.approx(10.0)
    assert row["denominator_treatment"] == pytest.approx(7.0)
    assert row["numerator_control"] == pytest.approx(9.0)
    assert row["denominator_control"] == pytest.approx(6.0)
    assert row["n_treatment"] == 3
    assert row["n_control"] == 3
    assert row["uncertainty_unit"] == "unit_id"
    assert row["std_error"] > 0
    assert row["lower"] < row["estimate"] < row["upper"]
    assert result.numerator_totals == {"control": 9.0, "new": 10.0}
    assert result.denominator_totals == {"control": 6.0, "new": 7.0}
    assert result.confidence_interval == pytest.approx((row["lower"], row["upper"]))


def test_event_and_equivalent_unit_tables_have_same_ratio_estimate_and_uncertainty(
    ratio_metric,
):
    events = _event_rows()
    units = events.groupby(["unit_id", "variant"], as_index=False, observed=True)[
        ["revenue", "sessions"]
    ].sum()

    event_result = analyze_ratio_metric(
        events, ratio_metric, control="control", treatment="new"
    )
    unit_result = analyze_ratio_metric(
        units, ratio_metric, control="control", treatment="new"
    )

    event_row = event_result.contrasts.iloc[0]
    unit_row = unit_result.contrasts.iloc[0]
    assert event_row["estimate"] == pytest.approx(unit_row["estimate"])
    assert event_row["std_error"] == pytest.approx(unit_row["std_error"])
    assert event_row["lower"] == pytest.approx(unit_row["lower"])
    assert event_row["upper"] == pytest.approx(unit_row["upper"])
    assert event_row["n_treatment"] == unit_row["n_treatment"] == 3
    assert event_row["n_control"] == unit_row["n_control"] == 3


def test_zero_denominator_rule_changes_inclusion_and_reports_affected_units():
    data = pd.DataFrame(
        {
            "unit_id": ["c1", "c0", "n1", "n0"],
            "variant": ["control", "control", "new", "new"],
            "revenue": [4.0, 0.0, 6.0, 3.0],
            "sessions": [2.0, 0.0, 3.0, 0.0],
        }
    )
    exclude_metric = RatioMetricSpec(
        "revenue_per_session", "revenue", "sessions", missing="exclude"
    )
    failure_metric = RatioMetricSpec(
        "revenue_per_session", "revenue", "sessions", missing="failure"
    )

    excluded = analyze_ratio_metric(
        data, exclude_metric, control="control", treatment="new"
    )
    retained = analyze_ratio_metric(
        data, failure_metric, control="control", treatment="new"
    )

    excluded_row = excluded.contrasts.iloc[0]
    retained_row = retained.contrasts.iloc[0]
    assert excluded.zero_denominator_units == 2
    assert excluded.zero_denominator_by_variant == {"control": 1, "new": 1}
    assert (excluded_row["n_control"], excluded_row["n_treatment"]) == (1, 1)
    assert (retained_row["n_control"], retained_row["n_treatment"]) == (2, 2)
    assert retained_row["zero_denominator_control"] == 1
    assert retained_row["zero_denominator_treatment"] == 1
    assert retained.aggregation.metadata["zero_denominator_rule"] == "count_as_failure"
    assert any("zero ratio denominator" in warning for warning in retained.warnings)
    assert retained.to_dict()["contrasts"][0]["n_control"] == 2
