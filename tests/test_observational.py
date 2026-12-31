from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

import doe4all as doe
from doe4all import observational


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
    ps = doe.propensity_scores(X, t)
    assert len(ps) == len(X)
    assert ((ps > 0) & (ps < 1)).all()


# Feature: doe-library, Property 26: SMD antisymmetry
@given(obs_arrays())
def test_smd_antisymmetry(arrs):
    X, t, _ = arrs
    for c in X.columns:
        a = doe.standardized_mean_difference(X[c], t)
        b = doe.standardized_mean_difference(X[c], 1 - t)
        assert a == pytest.approx(-b)
    tab = doe.balance_table(X, t)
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
    m = doe.match_nearest(ps, t)
    controls = np.flatnonzero(t == 0)
    assert len(m) == int((t == 1).sum())
    for _, row in m.iterrows():
        dist = np.abs(ps[controls] - ps[int(row["treated_idx"])])
        assert t[int(row["control_idx"])] == 0
        assert row["distance"] == pytest.approx(dist.min())
    kept = int((m["distance"] <= caliper).sum())
    if not kept:
        with pytest.raises(ValueError, match="no.*caliper"):
            doe.match_nearest(ps, t, caliper=caliper)
        return
    if kept < len(m):
        with pytest.warns(UserWarning, match="caliper"):
            mc = doe.match_nearest(ps, t, caliper=caliper)
    else:
        mc = doe.match_nearest(ps, t, caliper=caliper)
    assert (mc["distance"] <= caliper).all()
    assert len(mc) == kept


# Feature: doe-library, Property 28: Estimator identities
@given(obs_arrays())
def test_estimator_identities(arrs):
    X, t, y = arrs
    diff = y[t == 1].mean() - y[t == 0].mean()
    const = np.full(len(y), 0.5)
    assert doe.ate_ipw(y, t, const) == pytest.approx(diff)
    assert doe.ate_stratified(y, t, const, n_strata=1) == pytest.approx(diff)


@given(st.integers(0, 10_000), st.floats(-10, 10), st.floats(-10, 10))
def test_did_invariance(seed, g_shift, p_shift):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {"treated": np.repeat([0, 1], 20), "post": np.tile(np.repeat([0, 1], 10), 2)}
    )
    df["y"] = rng.normal(size=40)
    base = doe.diff_in_diff(df, "y", "treated", "post")
    shifted = df.assign(y=df["y"] + g_shift * df["treated"] + p_shift * df["post"])
    assert doe.diff_in_diff(shifted, "y", "treated", "post") == pytest.approx(
        base, abs=1e-8
    )


def test_did_exact_effect():
    df = pd.DataFrame(
        {"treated": [0, 0, 1, 1], "post": [0, 1, 0, 1], "y": [1.0, 2, 3, 7]}
    )
    assert doe.diff_in_diff(df, "y", "treated", "post") == pytest.approx(3.0)
    with pytest.raises(ValueError):
        doe.diff_in_diff(df.iloc[:3], "y", "treated", "post")


# Feature: doe-library, Property 29: Bootstrap interval ordering
@given(
    st.lists(st.floats(-100, 100), min_size=5, max_size=30),
    st.floats(0.5, 0.8),
    st.integers(0, 1000),
)
def test_bootstrap_interval(vals, level, seed):
    y = np.array(vals)
    lo, hi = doe.bootstrap_ci(np.mean, y, n_boot=200, level=level, seed=seed)
    assert lo <= hi
    lo2, hi2 = doe.bootstrap_ci(np.mean, y, n_boot=200, level=0.95, seed=seed)
    assert lo2 <= lo + 1e-9 and hi2 >= hi - 1e-9
    assert (lo, hi) == doe.bootstrap_ci(np.mean, y, n_boot=200, level=level, seed=seed)


def _simulate(n=6000, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    t = (rng.random(n) < 1 / (1 + np.exp(-1.5 * x))).astype(int)
    y = 2.0 * t + 2.0 * x + rng.normal(size=n)
    return pd.DataFrame({"x": x}), t, y


def test_estimators_recover_truth():
    X, t, y = _simulate()
    naive = y[t == 1].mean() - y[t == 0].mean()
    ps = doe.propensity_scores(X, t)
    assert abs(doe.ate_ipw(y, t, ps) - 2.0) < abs(naive - 2.0)
    assert doe.ate_aipw(y, X, t, ps) == pytest.approx(2.0, abs=0.15)
    assert doe.ate_stratified(y, t, ps, n_strata=10) == pytest.approx(2.0, abs=0.35)


def test_matching_improves_balance():
    X, t, _ = _simulate()
    ps = doe.propensity_scores(X, t)
    m = doe.match_nearest(ps, t)
    before = abs(doe.standardized_mean_difference(X["x"], t))
    xs = np.concatenate(
        [X["x"].to_numpy()[m["treated_idx"]], X["x"].to_numpy()[m["control_idx"]]]
    )
    ts = np.r_[np.ones(len(m)), np.zeros(len(m))]
    assert abs(doe.standardized_mean_difference(xs, ts)) < before


def test_weighted_balance_improves():
    X, t, _ = _simulate()
    ps = doe.propensity_scores(X, t)
    w = np.where(t == 1, 1 / ps, 1 / (1 - ps))
    assert abs(doe.balance_table(X, t, w).loc["x", "smd"]) < abs(
        doe.balance_table(X, t).loc["x", "smd"]
    )


@pytest.mark.parametrize("bad", [[1, 1, 1, 1], [0, 0, 0, 0], [0, 1, 2, 1]])
def test_treatment_must_be_binary_with_both_groups(bad):
    X = pd.DataFrame({"x": [0.1, 0.2, 0.3, 0.4]})
    with pytest.raises(ValueError):
        doe.propensity_scores(X, bad)
    with pytest.raises(ValueError):
        doe.match_nearest([0.1, 0.2, 0.3, 0.4], bad)
    with pytest.raises(ValueError):
        doe.ate_ipw([1, 2, 3, 4], bad, [0.5] * 4)
    with pytest.raises(ValueError):
        doe.standardized_mean_difference([1, 2, 3, 4], bad)


@pytest.mark.parametrize("weights", [None, [1, 3, 2, 1, 4, 2]])
def test_balance_distinguishes_equal_constants_from_separation(weights):
    t = [0, 0, 0, 1, 1, 1]
    X = pd.DataFrame({"same": [0.1] * 6, "arm": t})
    assert doe.standardized_mean_difference(X["same"], t, weights) == 0
    with pytest.warns(UserWarning, match="separation"):
        assert np.isnan(doe.standardized_mean_difference(t, t, weights))
    with pytest.warns(UserWarning, match="arm"):
        table = doe.balance_table(X, t, weights)
    assert table.loc["same", "smd"] == 0
    assert np.isnan(table.loc["arm", "smd"])
    assert table.attrs["separated"] == ["arm"]


@pytest.mark.parametrize(
    "weights",
    [[1], [1, 1, -1, 1], [1, 1, np.inf, 1], [1, 1, np.nan, 1], [0, 0, 1, 1]],
)
def test_invalid_balance_weights(weights):
    x, t = [1, 2, 3, 4], [0, 0, 1, 1]
    with pytest.raises(ValueError, match="weights"):
        doe.standardized_mean_difference(x, t, weights)
    with pytest.raises(ValueError, match="weights"):
        doe.balance_table(pd.DataFrame({"x": x}), t, weights)


@pytest.mark.parametrize("bad", [[0.5], [0.2, np.nan], [0.2, np.inf], [[0.2], [0.6]]])
def test_invalid_observation_vectors(bad):
    t, ps = [0, 1], [0.5, 0.5]
    with pytest.raises(ValueError, match="y"):
        doe.ate_ipw(bad, t, ps)
    with pytest.raises(ValueError, match="y"):
        doe.ate_stratified(bad, t, ps)
    with pytest.raises(ValueError, match="x"):
        doe.standardized_mean_difference(bad, t)


@pytest.mark.parametrize("bad", [[0.5], [-0.01, 0.5], [0.5, 1.01], [0.5, np.nan]])
def test_invalid_propensities_before_clipping(bad):
    t, y = [0, 1], [2, 5]
    with pytest.raises(ValueError, match="ps"):
        doe.ate_ipw(y, t, bad)
    with pytest.raises(ValueError, match="ps"):
        doe.ate_aipw(y, pd.DataFrame({"x": y}), t, bad)
    with pytest.raises(ValueError, match="ps"):
        doe.ate_stratified(y, t, bad)
    with pytest.raises(ValueError, match="ps"):
        doe.match_nearest(bad, t)


def test_no_common_support_cannot_be_fixed_by_clipping():
    t, y, ps = [0, 0, 1, 1], [1, 2, 3, 4], [0.001, 0.002, 0.998, 0.999]
    with pytest.raises(ValueError, match="overlap"):
        doe.ate_ipw(y, t, ps)
    with pytest.raises(ValueError, match="overlap"):
        doe.ate_aipw(y, pd.DataFrame({"x": y}), t, ps)


@pytest.mark.parametrize("clip", [-0.01, 0.5, 1.0, np.nan])
def test_invalid_clipping_limits(clip):
    with pytest.raises(ValueError, match="clip"):
        doe.ate_ipw([1, 2], [0, 1], [0.5, 0.5], clip=clip)


@pytest.mark.parametrize("x", [[1.0], [1.0, np.nan], [np.inf, 1.0]])
def test_invalid_covariates(x):
    X, t = pd.DataFrame({"x": x}), [0, 1]
    with pytest.raises(ValueError, match="X"):
        doe.propensity_scores(X, t)
    with pytest.raises(ValueError, match="X"):
        doe.ate_aipw([1, 2], X, t, [0.5, 0.5])
    with pytest.raises(ValueError, match="X"):
        doe.balance_table(X, t)


def test_failed_propensity_fit(monkeypatch):
    result = SimpleNamespace(success=False, message="precision loss", x=np.zeros(2))
    monkeypatch.setattr(observational.optimize, "minimize", lambda *a, **k: result)
    with pytest.raises(ValueError, match="converge.*precision loss"):
        doe.propensity_scores(pd.DataFrame({"x": [1, 2]}), [0, 1])
    result.success = True
    result.x[0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        doe.propensity_scores(pd.DataFrame({"x": [1, 2]}), [0, 1])


def test_stratification_reports_excluded_units_and_renormalizes():
    y, ps = [1, 2, 4, 8], [0.1, 0.2, 0.5, 0.6]
    with pytest.warns(UserWarning, match="1.*strat.*2 of 4"):
        effect = doe.ate_stratified(y, [0, 0, 1, 0], ps, n_strata=2)
    assert effect == -4.0
    with pytest.raises(ValueError, match="no stratum"):
        doe.ate_stratified(y, [0, 0, 1, 1], ps, n_strata=2)


def test_caliper_reports_which_treated_are_matched():
    with pytest.warns(UserWarning, match="1 of 2"):
        m = doe.match_nearest([0.2, 0.21, 0.9], [0, 1, 1], caliper=0.02)
    assert m["treated_idx"].tolist() == [1]
    with pytest.raises(ValueError, match="caliper"):
        doe.match_nearest([0.2, 0.21], [0, 1], caliper=np.nan)


def test_bootstrap_reports_failed_and_nonfinite_replicates():
    results = iter([None, np.nan, 1, 3])

    def estimate(_):
        value = next(results)
        if value is None:
            raise ValueError("no control")
        return value

    with pytest.warns(UserWarning, match="2 of 4.*failed"):
        interval = doe.bootstrap_ci(estimate, [1, 2], n_boot=4, level=0.5)
    assert interval == pytest.approx((1.5, 2.5))
    for estimates in ([1.0, np.inf], [np.nan, np.nan]):
        vals = iter(estimates)
        with pytest.raises(ValueError, match="at least 2"):
            doe.bootstrap_ci(lambda _: next(vals), [1, 2], n_boot=2)


@pytest.mark.parametrize("bad", [[], [1], [1, 2, 3], [np.nan, 1], [np.inf, 0]])
def test_bootstrap_validates_before_resampling(bad):
    with pytest.raises(ValueError):
        doe.bootstrap_ci(lambda *args: pytest.fail("estimator called"), [1, 2], bad)


def test_did_rejects_incomplete_data_before_aggregation():
    df = pd.DataFrame({"t": [0, 0, 1, 1], "p": [0, 1, 0, 1], "y": [1, 2, 3, 4]})
    with pytest.raises(ValueError, match="y"):
        doe.diff_in_diff(df.assign(y=[1, 2, 3, np.nan]), "y", "t", "p")
    with pytest.raises(ValueError, match="t"):
        doe.diff_in_diff(df.assign(t=[0, 0, 1, 1.5]), "y", "t", "p")
