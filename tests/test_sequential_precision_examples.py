"""Deterministic precision examples for the 0.11 reference cases."""

import numpy as np
import pandas as pd
import pytest

from doe4all.sequential import PostTreatmentCovariateError, precision_adjust


def _precision_example(kind: str) -> pd.DataFrame:
    history = np.tile(np.array([-3.0, -1.0, 1.0, 3.0]), 3)
    residual = np.tile(np.array([0.0, 1.0, -1.0, 0.0]), 3)

    if kind == "informative":
        control_outcome = 0.75 * history + residual
        treatment_outcome = control_outcome + 2.0
    elif kind == "irrelevant":
        # The history and outcome patterns are orthogonal, so adjustment has no
        # observed precision benefit in this reference case.
        outcome = np.tile(np.array([0.0, 1.0, 1.0, 0.0]), 3)
        control_outcome = outcome
        treatment_outcome = outcome + 2.0
    elif kind == "missing":
        control_outcome = 0.75 * history + residual
        treatment_outcome = control_outcome + 2.0
    else:
        raise ValueError(f"unknown precision example {kind!r}")

    data = pd.DataFrame(
        {
            "unit_id": [f"c{i}" for i in range(12)] + [f"n{i}" for i in range(12)],
            "variant": ["control"] * 12 + ["new"] * 12,
            "history": np.concatenate([history, history]),
            "outcome": np.concatenate([control_outcome, treatment_outcome]),
        }
    )
    if kind == "missing":
        # Remove the same pre-treatment measurement from each arm.  The rows stay
        # in the assignment table and must be counted, not imputed.
        data.loc[[0, 12], "history"] = np.nan
    return data


def _interval_contains(interval: tuple[float, float], value: float) -> bool:
    return bool(interval[0] <= value <= interval[1])


@pytest.mark.parametrize("kind", ["informative", "irrelevant", "missing"])
def test_precision_reference_examples_report_effects_coverage_and_variance(kind):
    """Reference cases expose both effects, interval coverage, and variance change."""
    result = precision_adjust(
        _precision_example(kind),
        response="outcome",
        treatment="variant",
        history="history",
        unit="unit_id",
        missing="exclude",
    )

    assert result.raw_effect == pytest.approx(2.0)
    assert result.adjusted_effect == pytest.approx(2.0)
    assert _interval_contains(result.raw_interval, 2.0)
    assert _interval_contains(result.adjusted_interval, 2.0)
    assert np.isfinite(result.raw_variance)
    assert np.isfinite(result.adjusted_variance)
    assert result.observed_variance_ratio == pytest.approx(
        result.adjusted_variance / result.raw_variance
    )

    if kind == "informative":
        assert result.correlation == pytest.approx(0.77, abs=0.01)
        assert result.variance_reduction_observed
        assert result.observed_variance_ratio < 1.0
    elif kind == "irrelevant":
        assert result.correlation == pytest.approx(0.0, abs=1e-12)
        assert result.observed_variance_ratio == pytest.approx(1.0)
        assert not result.variance_reduction_observed
        assert any("no variance reduction" in warning for warning in result.warnings)
    else:
        counts = result.missing_counts.set_index("variant")
        assert result.status == "review_data"
        assert result.missing == "exclude"
        assert counts.loc["control", "missing_history_units"] == 1
        assert counts.loc["new", "missing_history_units"] == 1
        assert counts.loc["control", "adjusted_analysis_units"] == 11
        assert counts.loc["new", "adjusted_analysis_units"] == 11
        assert result.unit_data["history"].isna().sum() == 2


def test_precision_reference_example_rejects_history_recorded_after_assignment():
    data = pd.DataFrame(
        {
            "unit_id": ["c1", "c2", "n1", "n2"],
            "variant": ["control", "control", "new", "new"],
            "history": [1.0, 2.0, 3.0, 4.0],
            "outcome": [0.0, 1.0, 2.0, 3.0],
            "assigned_at": pd.to_datetime(["2024-01-01"] * 4),
            "history_at": pd.to_datetime(["2024-01-02"] * 4),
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
