import numpy as np
import pandas as pd
import pytest

import doe4all as doe


def _strength_data():
    rows = []
    unit = 0
    for pressure, means in [(10, (50, 58)), (20, (62, 54))]:
        for temperature, mean in zip((150, 180), means):
            for offset in (-1, 0, 1):
                unit += 1
                rows.append((unit, temperature, pressure, mean + offset))
    return pd.DataFrame(rows, columns=["part", "temperature", "pressure", "strength"])


def test_analyze_experiment_reports_interaction_simple_effects_and_units():
    result = doe.analyze_experiment(
        _strength_data(),
        "strength",
        ["temperature", "pressure"],
        randomized_by={"temperature": "part", "pressure": "part"},
        practical_difference=5,
    )

    assert isinstance(result, doe.AnalysisResult)
    assert result.anova.loc["temperature:pressure", "F"] == pytest.approx(192)
    assert {"eta_sq", "partial_eta_sq", "omega_sq"} <= set(result.effects.columns)
    temperature = result.comparisons.query("factor == 'temperature'")
    assert set(temperature["by_pressure"]) == {10, 20}
    assert temperature["estimate"].tolist() == pytest.approx([-8, 8])
    assert temperature["lower"].tolist() == pytest.approx([-10.2466, 5.7534], abs=1e-4)
    assert temperature["upper"].tolist() == pytest.approx([-5.7534, 10.2466], abs=1e-4)
    assert temperature["practically_relevant"].all()
    assert result.randomization["constant_within_unit"].all()
    assert result.warnings == ()
    assert "Comparisons" in result.summary()


def test_simple_effects_one_factor_has_simultaneous_interval():
    data = pd.DataFrame(
        {"group": ["control"] * 4 + ["new"] * 4, "y": [10, 11, 9, 10, 14, 15, 13, 14]}
    )
    result = doe.simple_effects(data, "y", "group", practical_difference=2)

    assert len(result) == 1
    assert result.loc[0, "estimate"] == pytest.approx(-4)
    assert result.loc[0, "p_adjusted"] == pytest.approx(result.loc[0, "p_value"])
    assert result.loc[0, "practically_relevant"]
    assert result.loc[0, "interval_method"] == "bonferroni"


def test_analysis_reports_factor_varying_inside_randomization_unit():
    data = pd.DataFrame(
        {
            "unit": [1, 1, 2, 2, 3, 3],
            "group": ["a", "b", "a", "b", "a", "b"],
            "y": [1, 2, 1, 2, 1, 2],
        }
    )
    result = doe.analyze_experiment(
        data, "y", ["group"], randomized_by={"group": "unit"}
    )

    assert result.randomization.loc[0, "units_with_multiple_levels"] == 3
    assert not result.randomization.loc[0, "constant_within_unit"]
    assert "varies within declared randomization unit" in result.warnings[0]


def test_inference_validates_plans_and_units():
    data = _strength_data()
    with pytest.raises(KeyError):
        doe.analyze_experiment(
            data, "strength", ["temperature"], randomized_by={"temperature": "missing"}
        )
    with pytest.raises(ValueError):
        doe.simple_effects(data, "strength", "temperature", practical_difference=0)
    with pytest.raises(ValueError):
        doe.simple_effects(data, "strength", "temperature", by=["temperature"])
    with pytest.raises(KeyError):
        doe.analyze_experiment(
            data,
            "strength",
            ["temperature"],
            practical_difference={"pressure": 1},
        )
