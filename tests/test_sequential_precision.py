import numpy as np
import pandas as pd
import pytest

from doe4all.sequential import PostTreatmentCovariateError, precision_adjust


def test_precision_adjust_returns_raw_and_cuped_assignment_unit_effects():
    history = np.tile(np.arange(1.0, 7.0), 2)
    noise = np.tile(np.array([0.0, 1.0, -1.0, 0.0, 1.0, -1.0]), 2)
    data = pd.DataFrame(
        {
            "unit_id": [f"c{i}" for i in range(6)] + [f"n{i}" for i in range(6)],
            "variant": ["control"] * 6 + ["new"] * 6,
            "history": history,
            "outcome": 2 * history + noise + np.repeat([0.0, 3.0], 6),
            "metadata": list(range(12)),
        }
    )

    result = precision_adjust(
        data,
        response="outcome",
        treatment="variant",
        history="history",
        unit="unit_id",
    )

    assert result.raw_effect == pytest.approx(3.0)
    assert result.adjusted_effect == pytest.approx(3.0)
    assert result.correlation == pytest.approx(0.885, abs=0.01)
    assert result.raw_variance > result.adjusted_variance
    assert result.observed_variance_ratio == pytest.approx(
        result.adjusted_variance / result.raw_variance
    )
    assert result.raw_interval[0] < result.raw_effect < result.raw_interval[1]
    assert (
        result.adjusted_interval[0]
        < result.adjusted_effect
        < result.adjusted_interval[1]
    )
    assert result.n_treatment == 6
    assert result.n_control == 6
    assert result.effects.iloc[0]["n_adjusted_treatment"] == 6
    assert result.effects.iloc[0]["n_adjusted_control"] == 6


def test_precision_adjust_aggregates_repeated_rows_and_reports_missing_by_variant():
    data = pd.DataFrame(
        {
            "unit_id": ["c1", "c1", "c2", "n1", "n2"],
            "variant": ["control", "control", "control", "new", "new"],
            "history": [1.0, 1.0, np.nan, 2.0, 3.0],
            "outcome": [2.0, 4.0, 5.0, 6.0, np.nan],
        }
    )

    result = precision_adjust(
        data,
        response="outcome",
        treatment="variant",
        history="history",
        unit="unit_id",
    )

    counts = result.missing_counts.set_index("variant")
    assert len(result.unit_data) == 4
    assert counts.loc["control", "missing_history_units"] == 1
    assert counts.loc["new", "missing_outcome_units"] == 1
    assert counts.loc["new", "adjusted_analysis_units"] == 1
    assert result.status == "review_data"
    assert any("variance ratio" in warning.lower() for warning in result.warnings)
    assert (
        result.unit_data.loc[result.unit_data.unit_id == "c1", "outcome"].iloc[0] == 3.0
    )


def test_precision_adjust_rejects_post_treatment_history():
    data = pd.DataFrame(
        {
            "unit_id": [1, 2, 3, 4],
            "variant": ["control", "control", "new", "new"],
            "history": [1.0, 2.0, 3.0, 4.0],
            "outcome": [0.0, 1.0, 1.0, 2.0],
        }
    )

    with pytest.raises(PostTreatmentCovariateError, match="history.*revenue"):
        precision_adjust(
            data,
            response="outcome",
            treatment="variant",
            history="history",
            unit="unit_id",
            post_treatment_covariates=("history",),
            metric_name="revenue",
        )


def test_precision_adjust_reports_no_automatic_reduction_for_irrelevant_history():
    data = pd.DataFrame(
        {
            "unit_id": range(8),
            "variant": ["control"] * 4 + ["new"] * 4,
            "history": [10.0, 20.0, 30.0, 40.0] * 2,
            "outcome": [1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0],
        }
    )

    result = precision_adjust(data, "outcome", "variant", "history", "unit_id")

    assert np.isfinite(result.observed_variance_ratio)
    assert isinstance(result.variance_reduction_observed, (bool, np.bool_))
    if not result.variance_reduction_observed:
        assert any("no variance reduction" in warning for warning in result.warnings)
