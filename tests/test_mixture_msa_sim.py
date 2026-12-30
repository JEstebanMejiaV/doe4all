import itertools

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

import doe4all as d

# ------------------------------------------------------------------- mixtures

coef = st.floats(-20, 20, allow_nan=False)


def _design3():
    base = pd.concat(
        [
            d.simplex_lattice(3, 2),
            d.simplex_centroid(3).tail(1),
            d.simplex_centroid(3).tail(1),
        ],
        ignore_index=True,
    )
    return base


def _dirichlet(n, q, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.dirichlet(np.ones(q), size=n), columns=[f"x{i + 1}" for i in range(q)]
    )


@given(st.lists(coef, min_size=6, max_size=6))
def test_quadratic_scheffe_recovers_coefficients(beta):
    des = _design3()
    x1, x2, x3 = des["x1"], des["x2"], des["x3"]
    y = (
        beta[0] * x1 + beta[1] * x2 + beta[2] * x3
        + beta[3] * x1 * x2 + beta[4] * x1 * x3 + beta[5] * x2 * x3
    )  # fmt: skip
    res = d.mixture_fit(des.assign(y=y), "y", ["x1", "x2", "x3"], "quadratic")
    assert np.allclose(res.coefficients["estimate"], beta, atol=1e-6)
    assert res.r_squared == pytest.approx(1.0)
    assert list(res.coefficients.index) == ["x1", "x2", "x3", "x1:x2", "x1:x3", "x2:x3"]
    assert res.df_resid == len(des) - 6


@settings(max_examples=20)
@given(st.sampled_from(["special_cubic", "cubic"]), st.integers(0, 10_000))
def test_cubic_models_recover_exact_data(model, seed):
    des = _dirichlet(40, 3, seed)
    names, funcs = d.mixture._terms(["x1", "x2", "x3"], model)
    beta = np.random.default_rng(seed).normal(size=len(names)) * 5
    X = np.column_stack([f(des.to_numpy()) for f in funcs])
    res = d.mixture_fit(des.assign(y=X @ beta), "y", ["x1", "x2", "x3"], model)
    assert np.allclose(res.coefficients["estimate"], beta, atol=1e-5)
    assert len(names) == (10 if model == "cubic" else 7)


@given(st.lists(coef, min_size=6, max_size=6), st.floats(0.1, 0.9))
def test_prediction_at_vertices_and_blends(beta, w):
    des = _design3()
    y = (
        beta[0] * des["x1"] + beta[1] * des["x2"] + beta[2] * des["x3"]
        + beta[3] * des["x1"] * des["x2"] + beta[4] * des["x1"] * des["x3"]
        + beta[5] * des["x2"] * des["x3"]
    )  # fmt: skip
    fit = d.mixture_fit(des.assign(y=y), "y", ["x1", "x2", "x3"])
    pts = pd.DataFrame(
        {"x1": [1.0, 0.0, w], "x2": [0.0, 1.0, 1 - w], "x3": [0.0, 0.0, 0.0]}
    )
    p = d.predict_mixture(fit, pts)
    assert p[0] == pytest.approx(beta[0], abs=1e-6)
    assert p[1] == pytest.approx(beta[1], abs=1e-6)
    assert p[2] == pytest.approx(
        w * beta[0] + (1 - w) * beta[1] + w * (1 - w) * beta[3], abs=1e-6
    )


@settings(max_examples=20)
@given(st.integers(0, 10_000))
def test_linear_optimum_is_a_vertex_and_anova_adds_up(seed):
    des = _dirichlet(25, 3, seed)
    rng = np.random.default_rng(seed)
    b = rng.normal(size=3) * 4
    y = des.to_numpy() @ b + rng.normal(scale=0.1, size=25)
    fit = d.mixture_fit(des.assign(y=y), "y", ["x1", "x2", "x3"], "linear")
    est = fit.coefficients["estimate"].to_numpy()
    best = d.mixture_optimum(fit, maximize=True).iloc[0]
    worst = d.mixture_optimum(fit, maximize=False).iloc[0]
    assert best["predicted"] == pytest.approx(est.max(), abs=1e-6)
    assert worst["predicted"] == pytest.approx(est.min(), abs=1e-6)
    assert best[["x1", "x2", "x3"]].sum() == pytest.approx(1.0)
    tab = fit.anova
    assert tab.loc["Model", "sum_sq"] + tab.loc["Residual", "sum_sq"] == pytest.approx(
        tab.loc["Total", "sum_sq"]
    )
    X = des.to_numpy()
    cov = fit.sigma2 * np.linalg.inv(X.T @ X)
    assert np.allclose(fit.coefficients["std_error"], np.sqrt(np.diag(cov)))


def test_optimum_with_bounds_and_pseudo_components():
    des = _dirichlet(30, 3, 4)
    y = des.to_numpy() @ np.array([1.0, 5.0, 3.0])
    fit = d.mixture_fit(des.assign(y=y), "y", ["x1", "x2", "x3"], "linear")
    res = d.mixture_optimum(fit, upper={"x2": 0.6}, lower={"x1": 0.1}).iloc[0]
    assert res["x2"] == pytest.approx(0.6, abs=1e-6)
    assert res["x1"] == pytest.approx(0.1, abs=1e-6) and res["x3"] == pytest.approx(
        0.3, abs=1e-6
    )
    with pytest.raises(ValueError, match="infeasible"):
        d.mixture_optimum(fit, lower={"x1": 0.7, "x2": 0.5})
    low = {"x1": 0.1, "x2": 0.2}
    pseudo = d.to_pseudo(des, low)
    assert np.allclose(pseudo.sum(axis=1), 1.0)
    assert np.allclose(pseudo["x1"], (des["x1"] - 0.1) / 0.7)
    back = d.from_pseudo(pseudo, low)
    assert np.allclose(back, des)
    unit = pd.DataFrame(np.eye(3), columns=des.columns)
    actual = d.from_pseudo(unit, low)
    assert np.allclose(actual.sum(axis=1), 1.0)
    assert actual.iloc[0]["x1"] == pytest.approx(0.1 + 0.7)
    with pytest.raises(ValueError):
        d.to_pseudo(des, {"x1": 0.6, "x2": 0.5})


def test_mixture_errors():
    des = _design3().assign(y=1.0)
    with pytest.raises(ValueError, match="sum to 1"):
        d.mixture_fit(des.assign(x1=des["x1"] + 0.1), "y", ["x1", "x2", "x3"])
    with pytest.raises(ValueError, match="non-negative"):
        d.mixture_fit(
            des.assign(x1=des["x1"] - 0.5, x2=des["x2"] + 0.5), "y", ["x1", "x2", "x3"]
        )
    with pytest.raises(ValueError):
        d.mixture_fit(des, "y", ["x1", "x2", "x3"], "quartic")
    two = d.simplex_lattice(2, 2).assign(y=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        d.mixture_fit(two, "y", ["x1", "x2"], "special_cubic")
    with pytest.raises(ValueError):
        d.mixture_fit(des, "y", ["x1"])
    with pytest.raises(KeyError):
        d.mixture_fit(des, "zzz", ["x1", "x2", "x3"])
    fit = d.mixture_fit(des, "y", ["x1", "x2", "x3"], "linear")
    with pytest.raises(ValueError):
        d.predict_mixture(fit, pd.DataFrame({"x1": [0.5], "x2": [0.2], "x3": [0.1]}))
