import numpy as np
import pandas as pd
import pytest

import doe4all as doe


def _data():
    rng = np.random.default_rng(2)
    data = pd.DataFrame({"unit": np.repeat(np.arange(12), 2)})
    data["group"] = np.tile(["a", "b"], 12)
    data["x"] = rng.normal(size=len(data))
    data["y"] = (
        2
        + 1.5 * (data["group"] == "b")
        + 0.5 * data["x"]
        + rng.normal(scale=0.2, size=len(data))
    )
    return data


def test_press_returns_leave_one_out_residuals():
    data = _data()
    fitted = doe.fit(data, "y", "group + x")
    result = doe.press(fitted)

    assert len(result) == len(data)
    assert {"press_residual", "squared_press_residual"} <= set(result.columns)
    assert np.isfinite(result["press_residual"]).all()


def test_cross_validate_by_unit_preserves_independent_units():
    result = doe.cross_validate_by_unit(_data(), "y", "group + x", "unit")

    assert len(result) == 24
    assert result["unit"].nunique() == 12
    assert np.isfinite(result["squared_error"]).all()
    with pytest.raises(ValueError):
        doe.cross_validate_by_unit(_data().assign(unit=1), "y", "group + x", "unit")


def test_custom_contrasts_return_adjusted_intervals():
    data = pd.DataFrame(
        {
            "group": np.repeat(["control", "new_a", "new_b"], 5),
            "y": [1, 2, 1, 2, 1, 4, 5, 4, 5, 4, 6, 7, 6, 7, 6],
        }
    )
    result = doe.contrast_table(
        data,
        "y",
        "group",
        {
            "new average vs control": {"control": -1, "new_a": 0.5, "new_b": 0.5},
            "new_a vs new_b": {"new_a": 1, "new_b": -1},
        },
    )

    assert len(result) == 2
    assert result.loc[0, "estimate"] == pytest.approx(4)
    assert (
        (result["lower"] <= result["estimate"])
        & (result["estimate"] <= result["upper"])
    ).all()


def test_analysis_can_include_random_effect_variance_components():
    result = doe.analyze_experiment(
        _data(), "y", ["group"], randomized_by={"group": "unit"}, random_effects="unit"
    )

    assert result.mixed is not None
    assert "Residual" in result.mixed.variance_components.index
