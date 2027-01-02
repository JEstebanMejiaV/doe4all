"""Regression cases for invalid tests and failed fits in power simulations."""

import importlib
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import doe4all as doe


@pytest.mark.parametrize("p", [-0.1, 1.1, np.nan, np.inf, -np.inf])
def test_invalid_p_value_stops_the_simulation(p):
    with pytest.raises(ValueError, match="p-value"):
        doe.simulate_power(lambda rng: p, n_sim=3)


def test_p_value_endpoints_and_alpha_are_inclusive():
    values = iter([0, 0.05, 1])
    result = doe.simulate_power(lambda rng: next(values), n_sim=3)
    assert result.power == 2 / 3
    assert result.n_valid == result.n_sim == 3
    assert result.n_failed == 0


@pytest.mark.parametrize("family", ["gaussian", "binomial", "poisson"])
def test_alias_is_not_zero_power(family):
    design = pd.DataFrame({"a": [-1, 1] * 6, "b": [-1, 1] * 6})
    coefs = {"Intercept": 0.0, "a": 0.5, "b": 0.0}
    with pytest.raises(ValueError, match="not estimable"):
        doe.power_design(design, "a + b", coefs, "a", family=family, n_sim=2)


@pytest.mark.parametrize("family", ["gaussian", "binomial", "poisson"])
def test_preflight_rejects_empty_test_or_saturated_model(family):
    design = pd.DataFrame({"a": [-1, 1]})
    coefs = {"Intercept": 0.0, "a": 0.1}
    with pytest.raises(ValueError, match="test"):
        doe.power_design(design, "a", coefs, [], family=family, n_sim=1)
    with pytest.raises(ValueError, match="degrees of freedom"):
        doe.power_design(design, "a", coefs, "a", family=family, n_sim=1)


@pytest.mark.parametrize("bad_fit", ["a", "1"])
def test_glm_failures_are_reported_and_never_reject(monkeypatch, bad_fit):
    module = importlib.import_module("doe4all.glm")
    original = module.glm
    failed = False

    def fit(data, response, formula, **kwargs):
        nonlocal failed
        result = original(data, response, formula, **kwargs)
        if formula == bad_fit and not failed:
            failed = True
            warnings.warn(
                "GLM did not converge; results may be unreliable",
                RuntimeWarning,
                stacklevel=1,
            )
            return replace(result, converged=False)
        return result

    def compare(reduced, full):
        assert reduced.converged and full.converged
        return pd.DataFrame({"p_value": [0.001]}, index=["full"])

    monkeypatch.setattr(module, "glm", fit)
    monkeypatch.setattr(module, "compare_glm", compare)
    design = pd.DataFrame({"a": [-1, 1] * 30})
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.warns(UserWarning, match="1 of 3"):
            result = doe.power_design(
                design, "a", {"Intercept": 0, "a": 0.3}, "a", "poisson", n_sim=3, seed=5
            )
    assert result.n_failed == 1 and result.n_valid == 2 and result.n_sim == 3
    assert result.power == 2 / 3
    assert result.ci == pytest.approx(
        stats.binomtest(2, 3).proportion_ci(method="wilson")
    )
    assert "Failed" in result.summary()


def test_unexpected_glm_runtime_warning_remains_visible(monkeypatch):
    module = importlib.import_module("doe4all.glm")
    original = module.glm

    def fit(data, response, formula, **kwargs):
        warnings.warn("unexpected numerical condition", RuntimeWarning, stacklevel=1)
        return original(data, response, formula, **kwargs)

    monkeypatch.setattr(module, "glm", fit)
    design = pd.DataFrame({"a": [-1, 1] * 30})
    with pytest.warns(RuntimeWarning, match="unexpected numerical condition"):
        result = doe.power_design(
            design, "a", {"Intercept": 0, "a": 0.3}, "a", "poisson", n_sim=1, seed=5
        )
    assert result.n_failed == 0 and result.n_valid == 1


@pytest.mark.parametrize("p", [np.nan, -1.0, 2.0])
def test_no_valid_glm_comparison_cannot_report_power(monkeypatch, p):
    module = importlib.import_module("doe4all.glm")
    monkeypatch.setattr(
        module,
        "compare_glm",
        lambda *args: pd.DataFrame({"p_value": [p]}, index=["full"]),
    )
    design = pd.DataFrame({"a": [-1, 1] * 30})
    with pytest.raises(ValueError, match="2.*failed"):
        doe.power_design(
            design, "a", {"Intercept": 0, "a": 0.3}, "a", "binomial", n_sim=2, seed=5
        )
