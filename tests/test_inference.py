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
    assert not result.assumptions.empty
    assert not result.diagnostics.empty
    assert result.lack_of_fit is not None
    assert result.estimability["missing_cells"] == []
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
    with pytest.warns(RuntimeWarning):
        result = doe.analyze_experiment(
            data, "y", ["group"], randomized_by={"group": "unit"}
        )

    assert result.randomization.loc[0, "units_with_multiple_levels"] == 3
    assert not result.randomization.loc[0, "constant_within_unit"]
    assert any(
        "varies within declared randomization unit" in warning
        for warning in result.warnings
    )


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


def test_planned_contrasts_use_one_global_family_and_classify_effects():
    result = doe.analyze_experiment(
        _strength_data(),
        "strength",
        ["temperature", "pressure"],
        randomized_by={"temperature": "part", "pressure": "part"},
        practical_difference=5,
        planned_contrasts=[
            {
                "factor": "temperature",
                "level1": 150,
                "level2": 180,
                "by": {"pressure": 10},
            },
            {
                "factor": "pressure",
                "level1": 10,
                "level2": 20,
                "by": {"temperature": 150},
            },
        ],
        family="all_planned_comparisons",
        adjustment="holm",
    )

    assert len(result.comparisons) == 2
    assert result.comparisons["planned"].all()
    assert result.comparisons["contrast_label"].notna().all()
    assert set(result.comparisons["interpretation"]) == {"clear_practical_effect"}


def test_factor_types_and_covariates_are_used_in_comparisons():
    data = _strength_data().assign(initial=lambda x: x["strength"] - 2)
    result = doe.analyze_experiment(
        data,
        "strength",
        ["temperature", "pressure"],
        factor_types={"temperature": "continuous", "pressure": "continuous"},
        covariates=["initial"],
        randomized_by={"temperature": "part", "pressure": "part"},
    )

    assert "initial" in result.anova.index
    assert result.comparisons["estimate"].notna().all()
    assert not result.trends.empty
    assert not result.adjusted_means.empty


def test_missing_cells_are_reported_without_hiding_the_design_problem():
    data = _strength_data()
    data = data[~((data["temperature"] == 180) & (data["pressure"] == 20))]
    result = doe.analyze_experiment(data, "strength", ["temperature", "pressure"])

    assert (180, 20) in result.estimability["missing_cells"]
    assert any("missing cells" in warning for warning in result.warnings)
    assert any("comparisons unavailable" in warning for warning in result.warnings)
