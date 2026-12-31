import numpy as np
import pandas as pd
import pytest

import doe4all as doe


def test_version():
    assert doe.__version__ == "0.2.1"


def test_full_factorial():
    df = doe.full_factorial({"a": [1, 2], "b": ["x", "y", "z"]})
    assert df.shape == (6, 2)
    assert not df.duplicated().any()


def test_fractional_factorial_defining_relation():
    df = doe.fractional_factorial("a b c abc")
    assert df.shape == (8, 4)
    assert (df["a"] * df["b"] * df["c"] * df["abc"] == 1).all()


def test_fractional_factorial_invalid():
    with pytest.raises(ValueError):
        doe.fractional_factorial("a b abz")


def test_randomize_reproducible():
    base = doe.full_factorial({"a": [-1, 1], "b": [-1, 1]})
    r1 = doe.randomize(base, seed=1, replicates=2)
    r2 = doe.randomize(base, seed=1, replicates=2)
    assert len(r1) == 8
    pd.testing.assert_frame_equal(r1, r2)


def test_randomized_block_each_treatment_once():
    df = doe.randomized_block(["A", "B", "C"], 4, seed=0)
    assert (df.groupby("block")["treatment"].nunique() == 3).all()


def test_latin_square_property():
    df = doe.latin_square(list("ABCD"), seed=3)
    for key in ("row", "col"):
        assert (df.groupby(key)["treatment"].nunique() == 4).all()


def test_central_composite_and_bbd_sizes():
    assert len(doe.central_composite(3, center=6)) == 8 + 6 + 6
    assert doe.central_composite(3).max().max() == pytest.approx(8**0.25)
    assert len(doe.box_behnken(3, center=3)) == 12 + 3


def test_anova_matches_scipy():
    from scipy import stats

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"y": rng.normal(size=30), "g": np.repeat(list("abc"), 10)})
    tab = doe.anova_oneway(df, "y", "g")
    f, p = stats.f_oneway(*[x["y"] for _, x in df.groupby("g")])
    assert tab.loc["g", "F"] == pytest.approx(f)
    assert tab.loc["g", "p_value"] == pytest.approx(p)


def test_factorial_effects_known():
    design = doe.full_factorial({"A": [-1, 1], "B": [-1, 1]})
    y = 10 + 3 * design["A"] + 1 * design["B"] + 0.5 * design["A"] * design["B"]
    eff = doe.factorial_effects(design, y)["effect"]
    assert eff["A"] == pytest.approx(6)
    assert eff["B"] == pytest.approx(2)
    assert eff["A:B"] == pytest.approx(1)


@pytest.fixture
def obs_data():
    rng = np.random.default_rng(42)
    n = 4000
    x = rng.normal(size=n)
    t = rng.random(n) < 1 / (1 + np.exp(-1.5 * x))
    y = 2.0 * t + 2.0 * x + rng.normal(size=n)
    return pd.DataFrame({"x": x}), t, y


def test_ipw_reduces_bias(obs_data):
    X, t, y = obs_data
    naive = y[t].mean() - y[~t].mean()
    ps = doe.propensity_scores(X, t)
    ate = doe.ate_ipw(y, t, ps)
    assert abs(ate - 2.0) < abs(naive - 2.0)
    assert ate == pytest.approx(2.0, abs=0.3)


def test_matching_improves_balance(obs_data):
    X, t, _ = obs_data
    ps = doe.propensity_scores(X, t)
    m = doe.match_nearest(ps, t)
    before = abs(doe.standardized_mean_difference(X["x"], t))
    xs = np.concatenate(
        [X["x"].to_numpy()[m["treated_idx"]], X["x"].to_numpy()[m["control_idx"]]]
    )
    ts = np.r_[np.ones(len(m)), np.zeros(len(m))]
    assert abs(doe.standardized_mean_difference(xs, ts)) < before


def test_balance_table_columns(obs_data):
    X, t, _ = obs_data
    assert list(doe.balance_table(X, t).columns) == [
        "mean_treated",
        "mean_control",
        "smd",
    ]


def test_propensity_requires_both_groups():
    with pytest.raises(ValueError):
        doe.propensity_scores(pd.DataFrame({"x": [1.0, 2.0]}), [1, 1])
