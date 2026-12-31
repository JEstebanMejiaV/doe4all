"""Prediction and design points must use the original factor contrasts."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import doe4all as doe


@pytest.fixture
def groups():
    return pd.DataFrame({"g": list("AABB"), "y": [1, 3, 8, 10]})


def test_group_prediction_does_not_depend_on_other_rows(groups):
    model = doe.fit(groups, "y", "g")
    both = pd.DataFrame({"g": ["B", "A"]})
    assert doe.predict(model, both) == pytest.approx([9, 2])
    assert doe.predict(model, both.iloc[:1]) == pytest.approx([9])


def test_saved_results_without_factor_metadata(groups):
    point = pd.DataFrame({"g": ["B"]})
    model = replace(doe.fit(groups, "y", "g"), model_spec=None)
    assert doe.predict(model, point) == pytest.approx([9])
    # A pre-0.2.1 GLM does not include the original data.
    old_glm = replace(doe.glm(groups, "y", "g", family="poisson"), model_spec=None)
    with pytest.raises(ValueError, match="refit"):
        doe.predict_glm(old_glm, point)


def test_distinct_levels_cannot_overwrite_the_same_column(groups):
    data = groups.assign(g=["0", 1, "1", "0"])
    with pytest.raises(ValueError, match="ambiguous model column"):
        doe.fit(data, "y", "g")


@pytest.mark.parametrize("kind", ["confidence", "prediction"])
def test_intervals_use_the_fitted_group_mean_and_variance(groups, kind):
    data = pd.concat([groups, groups.iloc[:2]], ignore_index=True)
    model = doe.fit(data, "y", "g")
    row = doe.predict_interval(model, pd.DataFrame({"g": ["B"]}), kind=kind).iloc[0]
    # Within-group SS = 6, df = 4, two observations in B.
    half = stats.t.ppf(0.975, 4) * np.sqrt(1.5 * (0.5 + (kind == "prediction")))
    assert row.to_numpy() == pytest.approx([9, 9 - half, 9 + half])


def test_interactions_keep_numeric_categories_and_reference_levels():
    data = doe.full_factorial({"g": [1, 2, 3], "site": ["a", "b"], "x": [-1, 1]})
    data["y"] = 2 + data["g"] * (data["site"] == "b") * data["x"]
    data["g"] = data["g"].astype("category")
    model = doe.fit(data, "y", "g * site * x")
    # A single row may be inferred as numeric even though g was categorical.
    points = pd.DataFrame({"site": ["b", "b"], "x": [2, 1], "g": [3, 2]})
    assert doe.predict(model, points) == pytest.approx([8, 4])
    assert doe.predict(model, points.iloc[:1]) == pytest.approx([8])


def test_glm_single_group_on_response_and_link_scales(groups):
    model = doe.glm(groups, "y", "g", family="poisson")
    point = pd.DataFrame({"g": ["B"]})
    assert doe.predict_glm(model, point) == pytest.approx([9])
    assert doe.predict_glm(model, point, kind="link") == pytest.approx([np.log(9)])


def test_prediction_variance_uses_observed_group_sizes():
    design = pd.DataFrame({"g": list("AAABCC")})
    region = pd.DataFrame({"g": list("BC")})
    # For a group-mean model the scaled variance is n / group_size.
    assert doe.prediction_variance(design, "g", region) == pytest.approx([6, 3])
    assert doe.design_criteria(design, "g", region)["i_value"] == pytest.approx(4.5)
    assert doe.fds_curve(design, "g", region)["spv"].to_numpy() == pytest.approx([3, 6])


def test_augmentation_uses_the_existing_design_reference():
    design = pd.DataFrame({"g": list("AAABCC")})
    candidates = pd.DataFrame({"g": list("BC")})
    # D-optimality maximizes the product of the three group counts.
    out = doe.augment_d_optimal(design, candidates, "g", n_add=1)
    assert out["g"].tolist() == list("AAABCCB")


@pytest.mark.parametrize("value", ["C", None])
def test_unseen_or_missing_levels_cannot_be_treated_as_reference(groups, value):
    point = pd.DataFrame({"g": [value]})
    model = doe.fit(groups, "y", "g")
    glm = doe.glm(groups, "y", "g", family="poisson")
    for call in [
        lambda: doe.predict(model, point),
        lambda: doe.predict_interval(model, point),
        lambda: doe.predict_glm(glm, point),
        lambda: doe.prediction_variance(groups, "g", point),
        lambda: doe.augment_d_optimal(groups[["g"]], point, "g", n_add=1),
    ]:
        with pytest.raises(ValueError, match="level.*'g'"):
            call()
