import itertools

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

import doe4all as d

lambdas = st.one_of(st.just(0.0), st.floats(-2, 2).filter(lambda x: abs(x) >= 1e-3))

# ---------------------------------------------------------------- Type II/III


def _unbalanced(seed, cells=(2, 2), lo=2, hi=5):
    rng = np.random.default_rng(seed)
    rows = []
    for a, b in itertools.product(range(cells[0]), range(cells[1])):
        for _ in range(int(rng.integers(lo, hi + 1))):
            rows.append((a, b, 1.0 * a + 0.5 * b + rng.normal()))
    return pd.DataFrame(rows, columns=["A", "B", "y"])


def _rss(cols, y):
    X = np.column_stack(cols)
    r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return float(r @ r)


@given(st.integers(0, 10_000))
def test_types_agree_when_balanced(seed):
    df = _unbalanced(seed, lo=3, hi=3)
    t1, t2, t3 = (d.anova(df, "y", ["A", "B"], typ=k) for k in (1, 2, 3))
    for term in ("A", "B", "A:B"):
        assert t2.loc[term, "sum_sq"] == pytest.approx(t1.loc[term, "sum_sq"])
        assert t3.loc[term, "sum_sq"] == pytest.approx(t1.loc[term, "sum_sq"])


@given(st.integers(0, 10_000))
def test_type2_equals_type3_without_interactions(seed):
    df = _unbalanced(seed, cells=(3, 2))
    t2 = d.anova(df, "y", ["A", "B"], max_order=1, typ=2)
    t3 = d.anova(df, "y", ["A", "B"], max_order=1, typ=3)
    assert np.allclose(t2["sum_sq"], t3["sum_sq"])
    assert np.allclose(t2["df"], t3["df"])


@given(st.integers(0, 10_000))
def test_types_match_independent_computation(seed):
    df = _unbalanced(seed)
    y = df["y"].to_numpy()
    one = np.ones(len(df))
    a = np.where(df["A"] == 0, 1.0, -1.0)
    b = np.where(df["B"] == 0, 1.0, -1.0)
    full = _rss([one, a, b, a * b], y)
    t3 = d.anova(df, "y", ["A", "B"], typ=3)
    assert t3.loc["A", "sum_sq"] == pytest.approx(_rss([one, b, a * b], y) - full)
    assert t3.loc["A:B", "sum_sq"] == pytest.approx(_rss([one, a, b], y) - full)
    t2 = d.anova(df, "y", ["A", "B"], typ=2)
    assert t2.loc["A", "sum_sq"] == pytest.approx(
        _rss([one, b], y) - _rss([one, a, b], y)
    )
    assert t2.loc["B", "sum_sq"] == pytest.approx(
        _rss([one, a], y) - _rss([one, a, b], y)
    )
    assert t2.loc["A:B", "sum_sq"] == pytest.approx(t3.loc["A:B", "sum_sq"])
    assert t2.loc["Residual", "sum_sq"] == pytest.approx(full)


def test_type_one_depends_on_order_but_type_three_does_not():
    df = _unbalanced(3)
    ab = d.anova(df, "y", ["A", "B"], typ=1)
    ba = d.anova(df, "y", ["B", "A"], typ=1)
    assert ab.loc["A", "sum_sq"] != pytest.approx(ba.loc["A", "sum_sq"])
    t3a = d.anova(df, "y", ["A", "B"], typ=3)
    t3b = d.anova(df, "y", ["B", "A"], typ=3)
    assert t3a.loc["A", "sum_sq"] == pytest.approx(t3b.loc["A", "sum_sq"])


def test_typ_validation_and_block():
    df = _unbalanced(1)
    with pytest.raises(ValueError, match="typ"):
        d.anova(df, "y", ["A", "B"], typ=4)
    with pytest.raises(ValueError, match="whole_plot"):
        d.anova(df.assign(wp=1), "y", ["A"], whole_plot="wp", typ=2)
    df["blk"] = np.arange(len(df)) % 3
    tab = d.anova(df, "y", ["A"], block="blk", max_order=1, typ=3)
    assert list(tab.index) == ["A", "Residual", "Total"]


# ------------------------------------------------- effect sizes and intervals


@given(st.integers(2, 4), st.integers(3, 6), st.integers(0, 10_000))
def test_effect_sizes_one_way(k, n, seed):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"g": np.repeat(range(k), n), "y": rng.normal(size=k * n)})
    tab = d.anova(df, "y", ["g"])
    es = d.effect_sizes(tab)
    assert es.loc["g", "eta_sq"] == pytest.approx(
        tab.loc["g", "sum_sq"] / tab.loc["Total", "sum_sq"]
    )
    assert es.loc["g", "partial_eta_sq"] == pytest.approx(es.loc["g", "eta_sq"])
    assert 0 <= es.loc["g", "omega_sq"] <= es.loc["g", "eta_sq"] + 1e-12
    assert list(es.columns) == ["eta_sq", "partial_eta_sq", "omega_sq"]


def test_effect_sizes_two_factor_partitions_variance():
    df = pd.concat([_unbalanced(5, lo=3, hi=3)] * 1, ignore_index=True)
    tab = d.anova(df, "y", ["A", "B"])
    es = d.effect_sizes(tab)
    resid_share = tab.loc["Residual", "sum_sq"] / tab.loc["Total", "sum_sq"]
    assert es["eta_sq"].sum() + resid_share == pytest.approx(1.0)
    assert "Residual" not in es.index and "Total" not in es.index


def test_effect_sizes_errors():
    with pytest.raises(KeyError):
        d.effect_sizes(pd.DataFrame({"sum_sq": [1.0]}))
    with pytest.raises(KeyError, match="Residual"):
        d.effect_sizes(pd.DataFrame({"sum_sq": [1.0], "df": [1], "mean_sq": [1.0]}))


@given(st.integers(6, 40), st.integers(0, 10_000), st.floats(0.8, 0.99))
def test_conf_int_matches_scipy_linregress(n, seed, level):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    df = pd.DataFrame({"x": x, "y": 2 + 3 * x + rng.normal(size=n)})
    ci = d.conf_int(d.fit(df, "y", "x"), level)
    r = stats.linregress(df["x"], df["y"])
    t = stats.t.ppf(1 - (1 - level) / 2, n - 2)
    assert ci.loc["x", "lower"] == pytest.approx(r.slope - t * r.stderr)
    assert ci.loc["x", "upper"] == pytest.approx(r.slope + t * r.stderr)
    assert ci.loc["Intercept", "lower"] == pytest.approx(
        r.intercept - t * r.intercept_stderr
    )


@given(st.integers(6, 40), st.integers(0, 10_000), st.floats(-2, 2))
def test_predict_interval_closed_form(n, seed, x0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    df = pd.DataFrame({"x": x, "y": 1 + 2 * x + rng.normal(size=n)})
    f = d.fit(df, "y", "x")
    new = pd.DataFrame({"x": [x0]})
    pi = d.predict_interval(f, new, 0.9)
    ci = d.predict_interval(f, new, 0.9, kind="confidence")
    s2 = f.sigma2
    sxx = ((x - x.mean()) ** 2).sum()
    t = stats.t.ppf(0.95, n - 2)
    se_mean = np.sqrt(s2 * (1 / n + (x0 - x.mean()) ** 2 / sxx))
    se_pred = np.sqrt(s2 + se_mean**2)
    assert ci["upper"][0] - ci["fit"][0] == pytest.approx(t * se_mean)
    assert pi["upper"][0] - pi["fit"][0] == pytest.approx(t * se_pred)
    assert pi["lower"][0] <= ci["lower"][0] and ci["upper"][0] <= pi["upper"][0]
    assert pi["fit"][0] == pytest.approx(d.predict(f, new)[0])


def test_interval_errors():
    df = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    f = d.fit(df, "y", "x")
    with pytest.raises(ValueError):
        d.conf_int(f)
    df3 = pd.DataFrame({"x": [0.0, 1.0, 2.0, 4.0], "y": [0.0, 1.0, 1.5, 3.0]})
    with pytest.raises(ValueError):
        d.predict_interval(d.fit(df3, "y", "x"), df3, kind="bad")
    with pytest.raises(ValueError):
        d.conf_int(d.fit(df3, "y", "x"), level=1.5)
