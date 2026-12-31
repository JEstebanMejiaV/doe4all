import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import optimize, special, stats

import doe4all as doe


def _data(family, seed, n=120):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    eta = 0.3 + 0.8 * x1 - 0.5 * x2
    if family == "binomial":
        y = (rng.random(n) < special.expit(eta)).astype(float)
    elif family == "poisson":
        y = rng.poisson(np.exp(eta)).astype(float)
    else:
        mu = np.exp(0.5 * eta + 1.0)
        y = rng.gamma(shape=4.0, scale=mu / 4.0)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def _nll(family, link):
    def f(beta, X, y):
        eta = X @ beta
        if family == "binomial":
            return float(np.sum(np.logaddexp(0, eta) - y * eta))
        if family == "poisson":
            return float(np.sum(np.exp(eta) - y * eta))
        mu = np.exp(eta)  # gamma with log link, shape fixed (dispersion cancels)
        return float(np.sum(np.log(mu) + y / mu))

    return f


# Feature: medium-priority, GLM matches direct maximum likelihood
@settings(max_examples=20)
@given(st.sampled_from(["binomial", "poisson"]), st.integers(0, 10_000))
def test_canonical_glm_matches_direct_mle(family, seed):
    df = _data(family, seed)
    res = doe.glm(df, "y", "x1 + x2", family=family)
    X = res.model_matrix.to_numpy()
    ref = optimize.minimize(
        _nll(family, None),
        np.zeros(3),
        args=(X, df["y"].to_numpy()),
        method="BFGS",
        options={"gtol": 1e-10},
    )
    assert np.allclose(res.coefficients["estimate"], ref.x, atol=1e-4)
    # score equations of a canonical link: X'(y - mu) = 0
    assert np.allclose(X.T @ (df["y"].to_numpy() - res.fitted), 0, atol=1e-6)
    assert res.converged


@settings(max_examples=15)
@given(st.integers(0, 10_000))
def test_gamma_log_link_matches_direct_mle(seed):
    df = _data("gamma", seed)
    res = doe.glm(df, "y", "x1 + x2", family="gamma", link="log")
    X = res.model_matrix.to_numpy()
    ref = optimize.minimize(
        _nll("gamma", None),
        np.zeros(3),
        args=(X, df["y"].to_numpy()),
        method="BFGS",
        options={"gtol": 1e-10},
    )
    assert np.allclose(res.coefficients["estimate"], ref.x, atol=1e-4)


@settings(max_examples=15)
@given(st.integers(0, 10_000))
def test_gamma_canonical_inverse_link_score(seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, 80)
    mu = 1.0 / (0.5 + 1.0 * x)
    df = pd.DataFrame({"x": x, "y": rng.gamma(shape=10.0, scale=mu / 10.0)})
    res = doe.glm(df, "y", "x", family="gamma")
    X = res.model_matrix.to_numpy()
    assert np.allclose(X.T @ (df["y"].to_numpy() - res.fitted), 0, atol=1e-6)
    assert res.dispersion > 0
    assert res.coefficients["estimate"]["x"] == pytest.approx(1.0, abs=0.6)


@given(st.sampled_from(["binomial", "poisson", "gamma"]), st.integers(0, 10_000))
@settings(max_examples=20)
def test_deviance_identities(family, seed):
    df = _data(family, seed)
    link = (
        "log" if family == "gamma" else None
    )  # the data are generated with a log link
    res = doe.glm(df, "y", "x1 + x2", family=family, link=link)
    dr = doe.glm_residuals(res, "deviance")
    assert np.sum(dr**2) == pytest.approx(res.deviance)
    assert res.deviance <= res.null_deviance + 1e-8
    pr = doe.glm_residuals(res, "pearson")
    assert np.all(np.isfinite(pr))
    assert np.allclose(doe.glm_residuals(res, "response"), df["y"] - res.fitted)
    assert res.df_resid == len(df) - 3
    assert res.aic == pytest.approx(
        -2 * res.log_likelihood + 2 * (3 + (family == "gamma"))
    )
    assert res.bic > res.aic - 1e-9 or len(df) < 8


def test_intercept_only_poisson_is_the_mean():
    y = np.array([0, 1, 2, 3, 5, 4, 2, 1], float)
    res = doe.glm(pd.DataFrame({"y": y}), "y", "1", family="poisson")
    assert res.fitted == pytest.approx(np.full(len(y), y.mean()))
    assert res.coefficients.loc["Intercept", "estimate"] == pytest.approx(
        np.log(y.mean())
    )
    assert res.deviance == pytest.approx(res.null_deviance)


def test_poisson_offset_recovers_rate():
    rng = np.random.default_rng(0)
    expo = rng.uniform(1, 10, 400)
    x = rng.normal(size=400)
    y = rng.poisson(expo * np.exp(0.2 + 0.5 * x)).astype(float)
    df = pd.DataFrame({"y": y, "x": x, "log_t": np.log(expo)})
    res = doe.glm(df, "y", "x", family="poisson", offset="log_t")
    assert res.coefficients.loc["x", "estimate"] == pytest.approx(0.5, abs=0.07)
    assert res.coefficients.loc["Intercept", "estimate"] == pytest.approx(0.2, abs=0.07)


def test_binomial_proportions_with_weights_equal_expanded_bernoulli():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    k = np.array([1, 3, 6, 9])
    m = np.array([10, 10, 10, 10])
    grouped = doe.glm(pd.DataFrame({"p": k / m, "x": x}), "p", "x", weights=m)
    rows = [(xi, 1.0) for xi, ki in zip(x, k) for _ in range(ki)]
    rows += [(xi, 0.0) for xi, ki, mi in zip(x, k, m) for _ in range(mi - ki)]
    expanded = doe.glm(pd.DataFrame(rows, columns=["x", "y"]), "y", "x")
    assert np.allclose(
        grouped.coefficients["estimate"], expanded.coefficients["estimate"], atol=1e-6
    )
    assert np.allclose(
        grouped.coefficients["std_error"], expanded.coefficients["std_error"], atol=1e-6
    )


@pytest.mark.parametrize("link", ["logit", "probit", "cloglog"])
def test_binomial_links_predict(link):
    df = _data("binomial", 3)
    res = doe.glm(df, "y", "x1", link=link)
    new = pd.DataFrame({"x1": [-1.0, 0.0, 1.0]})
    p = doe.predict_glm(res, new)
    assert ((p > 0) & (p < 1)).all() and (np.diff(p) > 0).all()
    eta = doe.predict_glm(res, new, kind="link")
    assert not np.allclose(eta, p)


def test_logistic_standard_errors_match_information_matrix():
    df = _data("binomial", 1)
    res = doe.glm(df, "y", "x1 + x2")
    X = res.model_matrix.to_numpy()
    p = res.fitted
    info = X.T @ (X * (p * (1 - p))[:, None])
    assert np.allclose(
        res.coefficients["std_error"], np.sqrt(np.diag(np.linalg.inv(info))), rtol=1e-6
    )
    z = res.coefficients["z"]
    assert np.allclose(res.coefficients["p_value"], 2 * stats.norm.sf(np.abs(z)))


def test_compare_glm_likelihood_ratio():
    df = _data("poisson", 5, n=300)
    full = doe.glm(df, "y", "x1 + x2", family="poisson")
    red = doe.glm(df, "y", "x1", family="poisson")
    tab = doe.compare_glm(red, full)
    assert tab.loc["full", "df"] == 1
    assert tab.loc["full", "chi2"] == pytest.approx(red.deviance - full.deviance)
    assert tab.loc["full", "p_value"] < 0.05  # x2 truly matters
    g_full = doe.glm(_data("gamma", 5), "y", "x1 + x2", family="gamma")
    g_red = doe.glm(_data("gamma", 5), "y", "x1", family="gamma")
    assert "F" in doe.compare_glm(g_red, g_full).columns
    with pytest.raises(ValueError):
        doe.compare_glm(full, red)
    with pytest.raises(ValueError):
        doe.compare_glm(red, g_full)


def test_categorical_predictors():
    rng = np.random.default_rng(2)
    g = np.repeat(["a", "b", "c"], 60)
    rate = {"a": 1.0, "b": 2.0, "c": 4.0}
    y = rng.poisson([rate[k] for k in g]).astype(float)
    res = doe.glm(pd.DataFrame({"g": g, "y": y}), "y", "g", family="poisson")
    assert res.coefficients.loc["g[c]", "estimate"] == pytest.approx(
        np.log(4.0), abs=0.25
    )


def test_glm_errors():
    df = _data("poisson", 0)
    with pytest.raises(ValueError):
        doe.glm(df, "y", "x1", family="nope")
    with pytest.raises(ValueError, match="link"):
        doe.glm(df, "y", "x1", family="poisson", link="logit")
    with pytest.raises(ValueError):
        doe.glm(df.assign(y=-1.0), "y", "x1", family="poisson")
    with pytest.raises(ValueError):
        doe.glm(df.assign(y=2.0), "y", "x1", family="binomial")
    with pytest.raises(ValueError):
        doe.glm(df.assign(y=0.0), "y", "x1", family="gamma")
    with pytest.raises(ValueError, match="aliased"):
        doe.glm(df.assign(x3=df["x1"] * 2), "y", "x1 + x3", family="poisson")
    with pytest.raises(KeyError):
        doe.glm(df, "zzz", "x1", family="poisson")
    with pytest.raises(ValueError):
        doe.predict_glm(doe.glm(df, "y", "x1", family="poisson"), df, kind="bad")


def test_inverse_link_error_suggests_log():
    df = _data("gamma", 200)  # log-link data: the inverse link has no valid fit
    with pytest.raises(ValueError, match="link='log'"):
        doe.glm(df, "y", "x1 + x2", family="gamma")


def test_compare_glm_uses_f_test_when_dispersion_is_estimated():
    df = _data("poisson", 5, n=300)
    full = doe.glm(df, "y", "x1 + x2", family="poisson", estimate_dispersion=True)
    red = doe.glm(df, "y", "x1", family="poisson", estimate_dispersion=True)
    tab = doe.compare_glm(red, full)
    assert "F" in tab.columns and "chi2" not in tab.columns
    assert tab.loc["full", "F"] == pytest.approx(
        (red.deviance - full.deviance) / full.dispersion
    )
    fixed = doe.glm(df, "y", "x1 + x2", family="poisson")
    assert full.dispersion_estimated and not fixed.dispersion_estimated
