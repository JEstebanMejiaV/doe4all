import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

import doe4all as d


@st.composite
def obs_arrays(draw, min_n=6, max_n=40, k=2):
    n = draw(st.integers(min_n, max_n))
    seed = draw(st.integers(0, 10_000))
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, k)), columns=[f"x{i}" for i in range(k)])
    t = np.zeros(n, dtype=int)
    t[: n // 2] = 1
    rng.shuffle(t)
    y = rng.normal(size=n) + t
    return X, t, y


# Feature: doe-library, Property 25: Propensity score bounds
@given(obs_arrays())
def test_propensity_bounds(arrs):
    X, t, _ = arrs
    ps = d.propensity_scores(X, t)
    assert len(ps) == len(X)
    assert ((ps > 0) & (ps < 1)).all()


# Feature: doe-library, Property 26: SMD antisymmetry
@given(obs_arrays())
def test_smd_antisymmetry(arrs):
    X, t, _ = arrs
    for c in X.columns:
        a = d.standardized_mean_difference(X[c], t)
        b = d.standardized_mean_difference(X[c], 1 - t)
        assert a == pytest.approx(-b)
    tab = d.balance_table(X, t)
    assert list(tab.index) == list(X.columns)
    assert list(tab.columns) == ["mean_treated", "mean_control", "smd"]


# Feature: doe-library, Property 27: Matching equals brute force
@given(
    st.lists(st.floats(0, 1), min_size=4, max_size=40),
    st.integers(0, 10_000),
    st.floats(0.0, 0.5),
)
def test_matching_brute_force(ps, seed, caliper):
    n = len(ps)
    rng = np.random.default_rng(seed)
    t = rng.permutation(np.arange(n) % 2)
    ps = np.array(ps)
    m = d.match_nearest(ps, t)
    controls = np.flatnonzero(t == 0)
    assert len(m) == int((t == 1).sum())
    for _, row in m.iterrows():
        dist = np.abs(ps[controls] - ps[int(row["treated_idx"])])
        assert t[int(row["control_idx"])] == 0
        assert row["distance"] == pytest.approx(dist.min())
    mc = d.match_nearest(ps, t, caliper=caliper)
    assert (mc["distance"] <= caliper).all()
    assert len(mc) == int((m["distance"] <= caliper).sum())


# Feature: doe-library, Property 28: Estimator identities
@given(obs_arrays())
def test_estimator_identities(arrs):
    X, t, y = arrs
    diff = y[t == 1].mean() - y[t == 0].mean()
    const = np.full(len(y), 0.5)
    assert d.ate_ipw(y, t, const) == pytest.approx(diff)
    assert d.ate_stratified(y, t, const, n_strata=1) == pytest.approx(diff)


@given(st.integers(0, 10_000), st.floats(-10, 10), st.floats(-10, 10))
def test_did_invariance(seed, g_shift, p_shift):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {"treated": np.repeat([0, 1], 20), "post": np.tile(np.repeat([0, 1], 10), 2)}
    )
    df["y"] = rng.normal(size=40)
    base = d.diff_in_diff(df, "y", "treated", "post")
    shifted = df.assign(y=df["y"] + g_shift * df["treated"] + p_shift * df["post"])
    assert d.diff_in_diff(shifted, "y", "treated", "post") == pytest.approx(
        base, abs=1e-8
    )


def test_did_exact_effect():
    df = pd.DataFrame(
        {"treated": [0, 0, 1, 1], "post": [0, 1, 0, 1], "y": [1.0, 2, 3, 7]}
    )
    assert d.diff_in_diff(df, "y", "treated", "post") == pytest.approx(3.0)
    with pytest.raises(ValueError):
        d.diff_in_diff(df.iloc[:3], "y", "treated", "post")


# Feature: doe-library, Property 29: Bootstrap interval ordering
@given(
    st.lists(st.floats(-100, 100), min_size=5, max_size=30),
    st.floats(0.5, 0.8),
    st.integers(0, 1000),
)
def test_bootstrap_interval(vals, level, seed):
    y = np.array(vals)
    lo, hi = d.bootstrap_ci(np.mean, y, n_boot=200, level=level, seed=seed)
    assert lo <= hi
    lo2, hi2 = d.bootstrap_ci(np.mean, y, n_boot=200, level=0.95, seed=seed)
    assert lo2 <= lo + 1e-9 and hi2 >= hi - 1e-9
    assert (lo, hi) == d.bootstrap_ci(np.mean, y, n_boot=200, level=level, seed=seed)


def _simulate(n=6000, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    t = (rng.random(n) < 1 / (1 + np.exp(-1.5 * x))).astype(int)
    y = 2.0 * t + 2.0 * x + rng.normal(size=n)
    return pd.DataFrame({"x": x}), t, y


def test_estimators_recover_truth():
    X, t, y = _simulate()
    naive = y[t == 1].mean() - y[t == 0].mean()
    ps = d.propensity_scores(X, t)
    assert abs(d.ate_ipw(y, t, ps) - 2.0) < abs(naive - 2.0)
    assert d.ate_aipw(y, X, t, ps) == pytest.approx(2.0, abs=0.15)
    assert d.ate_stratified(y, t, ps, n_strata=10) == pytest.approx(2.0, abs=0.35)


def test_matching_improves_balance():
    X, t, _ = _simulate()
    ps = d.propensity_scores(X, t)
    m = d.match_nearest(ps, t)
    before = abs(d.standardized_mean_difference(X["x"], t))
    xs = np.concatenate(
        [X["x"].to_numpy()[m["treated_idx"]], X["x"].to_numpy()[m["control_idx"]]]
    )
    ts = np.r_[np.ones(len(m)), np.zeros(len(m))]
    assert abs(d.standardized_mean_difference(xs, ts)) < before


def test_weighted_balance_improves():
    X, t, _ = _simulate()
    ps = d.propensity_scores(X, t)
    w = np.where(t == 1, 1 / ps, 1 / (1 - ps))
    assert abs(d.balance_table(X, t, w).loc["x", "smd"]) < abs(
        d.balance_table(X, t).loc["x", "smd"]
    )


@pytest.mark.parametrize("bad", [[1, 1, 1, 1], [0, 0, 0, 0], [0, 1, 2, 1]])
def test_treatment_must_be_binary_with_both_groups(bad):
    X = pd.DataFrame({"x": [0.1, 0.2, 0.3, 0.4]})
    with pytest.raises(ValueError):
        d.propensity_scores(X, bad)
    with pytest.raises(ValueError):
        d.match_nearest([0.1, 0.2, 0.3, 0.4], bad)
    with pytest.raises(ValueError):
        d.ate_ipw([1, 2, 3, 4], bad, [0.5] * 4)
