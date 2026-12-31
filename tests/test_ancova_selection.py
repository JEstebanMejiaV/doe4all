import itertools

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

import doe4all as doe

# ---------------------------------------------------------------- ANCOVA


def _ancova_data(seed, k=3, n=8, slopes=None):
    rng = np.random.default_rng(seed)
    rows = []
    slopes = slopes or [1.5] * k
    for g in range(k):
        x = rng.normal(loc=g * 0.5, size=n)
        y = 2.0 * g + slopes[g] * x + rng.normal(scale=0.5, size=n)
        rows += [(f"g{g}", xi, yi) for xi, yi in zip(x, y)]
    return pd.DataFrame(rows, columns=["g", "x", "y"])


def _rss(X, y):
    r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return float(r @ r)


def _dummies(df):
    return pd.get_dummies(df["g"], drop_first=True).to_numpy(float)


@settings(max_examples=40)
@given(st.integers(0, 10_000), st.integers(2, 4))
def test_ancova_matches_nested_model_f_tests(seed, k):
    df = _ancova_data(seed, k=k)
    y = df["y"].to_numpy()
    one, x, G = np.ones(len(df)), df["x"].to_numpy(), _dummies(df)
    full = np.column_stack([one, x, G])
    rss_full = _rss(full, y)
    df_res = len(df) - full.shape[1]
    tab = doe.ancova(df, "y", ["g"], ["x"])
    f_g = ((_rss(np.column_stack([one, x]), y) - rss_full) / (k - 1)) / (
        rss_full / df_res
    )
    f_x = ((_rss(np.column_stack([one, G]), y) - rss_full) / 1) / (rss_full / df_res)
    assert tab.loc["g", "F"] == pytest.approx(f_g)
    assert tab.loc["x", "F"] == pytest.approx(f_x)
    assert tab.loc["g", "p_value"] == pytest.approx(stats.f.sf(f_g, k - 1, df_res))
    assert tab.loc["Residual", "df"] == df_res
    t2 = doe.ancova(df, "y", ["g"], ["x"], typ=2)
    assert t2.loc["g", "sum_sq"] == pytest.approx(tab.loc["g", "sum_sq"])


@settings(max_examples=40)
@given(st.integers(0, 10_000))
def test_adjusted_means_closed_form(seed):
    df = _ancova_data(seed)
    res = doe.adjusted_means(df, "y", "g", "x")
    X = np.column_stack([np.ones(len(df)), df["x"], _dummies(df)])
    slope = np.linalg.lstsq(X, df["y"].to_numpy(), rcond=None)[0][1]
    grand_x = df["x"].mean()
    for _, row in res.iterrows():
        sub = df[df["g"] == row["g"]]
        expect = sub["y"].mean() - slope * (sub["x"].mean() - grand_x)
        assert row["adjusted_mean"] == pytest.approx(expect)
    assert (res["std_error"] > 0).all() and list(res["n"]) == [8, 8, 8]


def test_homogeneity_of_slopes():
    df = _ancova_data(1)
    y = df["y"].to_numpy()
    one, x, G = np.ones(len(df)), df["x"].to_numpy(), _dummies(df)
    base = np.column_stack([one, x, G])
    inter = np.column_stack([base, G * x[:, None]])
    num = (_rss(base, y) - _rss(inter, y)) / G.shape[1]
    f = num / (_rss(inter, y) / (len(df) - inter.shape[1]))
    out = doe.homogeneity_of_slopes(df, "y", "g", "x")
    assert list(out.index) == ["g:x"]
    assert out.loc["g:x", "F"] == pytest.approx(f)
    assert out.loc["g:x", "df"] == G.shape[1]
    different = _ancova_data(1, n=30, slopes=[0.0, 2.0, 4.0])
    assert (
        doe.homogeneity_of_slopes(different, "y", "g", ["x"]).loc["g:x", "p_value"]
        < 1e-6
    )
    same = _ancova_data(1, n=30, slopes=[1.5, 1.5, 1.5])
    assert doe.homogeneity_of_slopes(same, "y", "g", ["x"]).loc["g:x", "p_value"] > 0.01


def test_ancova_errors():
    df = _ancova_data(0)
    with pytest.raises(ValueError):
        doe.ancova(df, "y", ["g"], [])
    with pytest.raises(ValueError):
        doe.ancova(df, "y", ["g"], ["x"], typ=1)
    with pytest.raises(ValueError, match="numeric"):
        doe.ancova(df.assign(x="a"), "y", ["g"], ["x"])
    with pytest.raises(KeyError):
        doe.ancova(df, "y", ["g"], ["zzz"])
    with pytest.raises(ValueError):
        doe.ancova(df.assign(g="a"), "y", ["g"], ["x"])


# --------------------------------------------------------------- selection


def _factorial_data(seed, noise=0.3, reps=2, k=4):
    rng = np.random.default_rng(seed)
    base = doe.full_factorial({n: [-1, 1] for n in "ABCD"[:k]}, replicates=reps)
    y = 5 + 3 * base["A"] + 2 * base["B"] + 1.5 * base["A"] * base["B"]
    base["y"] = y + rng.normal(scale=noise, size=len(base))
    return base


def test_information_criteria_match_manual():
    df = _factorial_data(0)
    f = doe.fit(df, "y", "A + B")
    n, k = len(df), 3
    rss = float(f.residuals @ f.residuals)
    ll = -0.5 * n * (np.log(2 * np.pi) + np.log(rss / n) + 1)
    assert doe.loglik(f) == pytest.approx(ll)
    assert doe.aic(f) == pytest.approx(-2 * ll + 2 * (k + 1))
    assert doe.bic(f) == pytest.approx(-2 * ll + (k + 1) * np.log(n))
    assert doe.aic(doe.fit(df, "y", "A + B + A:B")) < doe.aic(
        f
    )  # true interaction improves AIC


@pytest.mark.parametrize("criterion", ["aic", "bic", "pvalue"])
@pytest.mark.parametrize("direction", ["backward", "forward", "both"])
def test_selection_finds_true_model(criterion, direction):
    df = _factorial_data(3)
    res = doe.select_model(
        df, "y", list("ABCD"), direction=direction, criterion=criterion
    )
    assert {"A", "B", "A:B"} <= set(res.terms)
    assert set(res.terms) <= {
        "A",
        "B",
        "C",
        "D",
        "A:B",
        "A:C",
        "A:D",
        "B:C",
        "B:D",
        "C:D",
    }
    assert res.formula == " + ".join(res.terms)
    assert res.path.iloc[0]["action"] == "start"
    assert res.fit.formula == res.formula
    assert list(res.path.columns) == ["step", "action", "term", "value", "n_terms"]


@settings(max_examples=25)
@given(
    st.integers(0, 10_000),
    st.sampled_from(["backward", "forward", "both"]),
    st.sampled_from(["aic", "bic", "pvalue"]),
    st.floats(0.5, 5.0),
)
def test_selection_respects_hierarchy(seed, direction, criterion, noise):
    df = _factorial_data(seed, noise=noise, reps=2, k=3)
    res = doe.select_model(
        df, "y", list("ABC"), direction=direction, criterion=criterion
    )
    terms = set(res.terms)
    for t in terms:
        parts = t.split(":")
        if len(parts) > 1:
            assert all(p in terms for p in parts), (t, terms)


@settings(max_examples=20)
@given(st.integers(0, 10_000), st.sampled_from(["aic", "bic"]))
def test_selection_improves_criterion(seed, criterion):
    df = _factorial_data(seed, noise=1.0, k=3)
    full = doe.fit(df, "y", "A + B + C + A:B + A:C + B:C")
    crit = doe.aic if criterion == "aic" else doe.bic
    back = doe.select_model(df, "y", list("ABC"), criterion=criterion)
    assert crit(back.fit) <= crit(full) + 1e-8
    null = doe.fit(df, "y", "1")
    fwd = doe.select_model(
        df, "y", list("ABC"), direction="forward", criterion=criterion
    )
    assert crit(fwd.fit) <= crit(null) + 1e-8
    assert (np.diff(fwd.path["value"].dropna()) < 0).all()


def test_without_hierarchy_interaction_can_enter_alone():
    rng = np.random.default_rng(0)
    df = doe.full_factorial({"A": [-1, 1], "B": [-1, 1]}, replicates=8)
    df["y"] = 4 * df["A"] * df["B"] + rng.normal(scale=0.2, size=len(df))
    free = doe.select_model(df, "y", ["A", "B"], direction="forward", hierarchy=False)
    assert free.path.iloc[1]["term"] == "A:B"
    strict = doe.select_model(df, "y", ["A", "B"], direction="forward")
    assert "A:B" not in strict.path["term"].iloc[:2].tolist()
    if "A:B" in strict.terms:
        assert {"A", "B"} <= set(strict.terms)


def test_start_terms_and_errors():
    df = _factorial_data(1, k=3)
    res = doe.select_model(df, "y", list("ABC"), direction="forward", start=["A"])
    assert "A" in res.terms
    with pytest.raises(ValueError):
        doe.select_model(df, "y", list("ABC"), start=["Z"])
    with pytest.raises(ValueError):
        doe.select_model(df, "y", list("ABC"), direction="sideways")
    with pytest.raises(ValueError):
        doe.select_model(df, "y", list("ABC"), criterion="r2")
    with pytest.raises(ValueError, match="numeric"):
        doe.select_model(df.assign(A="x"), "y", list("ABC"))
    sat = doe.full_factorial({"A": [-1, 1], "B": [-1, 1]})
    sat["y"] = [1.0, 2.0, 3.0, 5.0]
    with pytest.raises(ValueError, match="degrees of freedom"):
        doe.select_model(sat, "y", ["A", "B"], criterion="pvalue")


def _foldover_data(seed=0):
    base = doe.fractional_factorial("a b c d=ab e=ac f=bc g=abc")
    both = doe.foldover(base)
    both["day"] = both["block"].map({1: -1.0, 2: 1.0})
    rng = np.random.default_rng(seed)
    both["y"] = (
        5 + 3 * both["a"] - 2 * both["b"] + 1.5 * both["a"] * both["b"]
        + rng.normal(scale=0.5, size=len(both))
    )  # fmt: skip
    return both.drop(columns="block")


def test_selection_does_not_saturate_a_foldover_design():
    both = _foldover_data()
    names = list("abcdefg") + ["day"]
    for criterion in ("aic", "bic"):
        res = doe.select_model(
            both, "y", names, direction="forward", criterion=criterion
        )
        assert res.fit.df_resid >= 3
        assert {"a", "b"} <= set(res.terms)
    tight = doe.select_model(
        both, "y", names, direction="forward", criterion="bic", min_resid_df=1
    )
    assert tight.fit.df_resid >= 1


def test_selection_rejects_rank_deficient_start_and_bad_floor():
    both = _foldover_data()
    names = list("abcdefg") + ["day"]
    with pytest.raises(ValueError, match="rank deficient"):
        doe.select_model(
            both, "y", names, max_order=2
        )  # backward from 36 aliased terms
    with pytest.raises(ValueError):
        doe.select_model(both, "y", names, direction="forward", min_resid_df=0)
