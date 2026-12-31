import itertools

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

import doe4all as doe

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
    t1, t2, t3 = (doe.anova(df, "y", ["A", "B"], typ=k) for k in (1, 2, 3))
    for term in ("A", "B", "A:B"):
        assert t2.loc[term, "sum_sq"] == pytest.approx(t1.loc[term, "sum_sq"])
        assert t3.loc[term, "sum_sq"] == pytest.approx(t1.loc[term, "sum_sq"])


@given(st.integers(0, 10_000))
def test_type2_equals_type3_without_interactions(seed):
    df = _unbalanced(seed, cells=(3, 2))
    t2 = doe.anova(df, "y", ["A", "B"], max_order=1, typ=2)
    t3 = doe.anova(df, "y", ["A", "B"], max_order=1, typ=3)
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
    t3 = doe.anova(df, "y", ["A", "B"], typ=3)
    assert t3.loc["A", "sum_sq"] == pytest.approx(_rss([one, b, a * b], y) - full)
    assert t3.loc["A:B", "sum_sq"] == pytest.approx(_rss([one, a, b], y) - full)
    t2 = doe.anova(df, "y", ["A", "B"], typ=2)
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
    ab = doe.anova(df, "y", ["A", "B"], typ=1)
    ba = doe.anova(df, "y", ["B", "A"], typ=1)
    assert ab.loc["A", "sum_sq"] != pytest.approx(ba.loc["A", "sum_sq"])
    t3a = doe.anova(df, "y", ["A", "B"], typ=3)
    t3b = doe.anova(df, "y", ["B", "A"], typ=3)
    assert t3a.loc["A", "sum_sq"] == pytest.approx(t3b.loc["A", "sum_sq"])


def test_typ_validation_and_block():
    df = _unbalanced(1)
    with pytest.raises(ValueError, match="typ"):
        doe.anova(df, "y", ["A", "B"], typ=4)
    with pytest.raises(ValueError, match="whole_plot"):
        doe.anova(df.assign(wp=1), "y", ["A"], whole_plot="wp", typ=2)
    df["blk"] = np.arange(len(df)) % 3
    tab = doe.anova(df, "y", ["A"], block="blk", max_order=1, typ=3)
    assert list(tab.index) == ["A", "Residual", "Total"]


# ------------------------------------------------- effect sizes and intervals


@given(st.integers(2, 4), st.integers(3, 6), st.integers(0, 10_000))
def test_effect_sizes_one_way(k, n, seed):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"g": np.repeat(range(k), n), "y": rng.normal(size=k * n)})
    tab = doe.anova(df, "y", ["g"])
    es = doe.effect_sizes(tab)
    assert es.loc["g", "eta_sq"] == pytest.approx(
        tab.loc["g", "sum_sq"] / tab.loc["Total", "sum_sq"]
    )
    assert es.loc["g", "partial_eta_sq"] == pytest.approx(es.loc["g", "eta_sq"])
    assert 0 <= es.loc["g", "omega_sq"] <= es.loc["g", "eta_sq"] + 1e-12
    assert list(es.columns) == ["eta_sq", "partial_eta_sq", "omega_sq"]


def test_effect_sizes_two_factor_partitions_variance():
    df = pd.concat([_unbalanced(5, lo=3, hi=3)] * 1, ignore_index=True)
    tab = doe.anova(df, "y", ["A", "B"])
    es = doe.effect_sizes(tab)
    resid_share = tab.loc["Residual", "sum_sq"] / tab.loc["Total", "sum_sq"]
    assert es["eta_sq"].sum() + resid_share == pytest.approx(1.0)
    assert "Residual" not in es.index and "Total" not in es.index


def test_effect_sizes_errors():
    with pytest.raises(KeyError):
        doe.effect_sizes(pd.DataFrame({"sum_sq": [1.0]}))
    with pytest.raises(KeyError, match="Residual"):
        doe.effect_sizes(pd.DataFrame({"sum_sq": [1.0], "df": [1], "mean_sq": [1.0]}))


@given(st.integers(6, 40), st.integers(0, 10_000), st.floats(0.8, 0.99))
def test_conf_int_matches_scipy_linregress(n, seed, level):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    df = pd.DataFrame({"x": x, "y": 2 + 3 * x + rng.normal(size=n)})
    ci = doe.conf_int(doe.fit(df, "y", "x"), level)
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
    f = doe.fit(df, "y", "x")
    new = pd.DataFrame({"x": [x0]})
    pi = doe.predict_interval(f, new, 0.9)
    ci = doe.predict_interval(f, new, 0.9, kind="confidence")
    s2 = f.sigma2
    sxx = ((x - x.mean()) ** 2).sum()
    t = stats.t.ppf(0.95, n - 2)
    se_mean = np.sqrt(s2 * (1 / n + (x0 - x.mean()) ** 2 / sxx))
    se_pred = np.sqrt(s2 + se_mean**2)
    assert ci["upper"][0] - ci["fit"][0] == pytest.approx(t * se_mean)
    assert pi["upper"][0] - pi["fit"][0] == pytest.approx(t * se_pred)
    assert pi["lower"][0] <= ci["lower"][0] and ci["upper"][0] <= pi["upper"][0]
    assert pi["fit"][0] == pytest.approx(doe.predict(f, new)[0])


def test_interval_errors():
    df = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    f = doe.fit(df, "y", "x")
    with pytest.raises(ValueError):
        doe.conf_int(f)
    df3 = pd.DataFrame({"x": [0.0, 1.0, 2.0, 4.0], "y": [0.0, 1.0, 1.5, 3.0]})
    with pytest.raises(ValueError):
        doe.predict_interval(doe.fit(df3, "y", "x"), df3, kind="bad")
    with pytest.raises(ValueError):
        doe.conf_int(doe.fit(df3, "y", "x"), level=1.5)


# ------------------------------------------------------------- transformations


@given(
    st.lists(st.floats(0.01, 1000), min_size=5, max_size=40),
    lambdas,
)
def test_box_cox_round_trip(vals, lam):
    y = np.array(vals)
    res = doe.box_cox(y, lmbda=lam)
    assert res.lmbda == lam and res.ci is None
    assert np.allclose(doe.inverse_box_cox(res.values, lam), y, rtol=1e-6)


def test_box_cox_estimates_log_for_lognormal():
    y = np.exp(np.random.default_rng(0).normal(size=400))
    res = doe.box_cox(y)
    lo, hi = res.ci
    assert lo <= res.lmbda <= hi
    assert lo < 0 < hi
    assert abs(res.lmbda) < 0.2


@given(
    st.lists(st.floats(-10, 10), min_size=5, max_size=40),
    st.one_of(
        st.just(0.0), st.just(2.0), st.floats(-1.5, 3).filter(lambda x: abs(x) >= 1e-3)
    ),
)
def test_yeo_johnson_round_trip(vals, lam):
    y = np.array(vals)
    res = doe.yeo_johnson(y, lmbda=lam)
    assert np.allclose(doe.inverse_yeo_johnson(res.values, lam), y, atol=1e-6)


def test_yeo_johnson_estimate_and_interval():
    rng = np.random.default_rng(1)
    y = np.exp(rng.normal(size=300)) - 1.0  # skewed, with negative values
    res = doe.yeo_johnson(y)
    lo, hi = res.ci
    assert lo <= res.lmbda <= hi
    assert res.values.shape == y.shape


def test_transform_errors():
    with pytest.raises(ValueError):
        doe.box_cox([1.0, 2.0, -1.0, 4.0])
    with pytest.raises(ValueError):
        doe.box_cox([1.0, 2.0])
    with pytest.raises(ValueError):
        doe.yeo_johnson([1.0, np.nan, 3.0, 4.0])
    assert isinstance(doe.box_cox([1.0, 2.0, 3.0, 4.0]), doe.TransformResult)


# ----------------------------------------------------------- multiple testing

p_lists = st.lists(st.floats(0, 1), min_size=1, max_size=30)


@given(p_lists)
def test_adjusted_p_basic_properties(ps):
    p = np.array(ps)
    for m in doe.posthoc.METHODS:
        adj = doe.adjust_pvalues(p, m)
        assert (adj >= p - 1e-12).all() and (adj <= 1).all()
        order = np.argsort(p, kind="stable")
        assert (np.diff(adj[order]) >= -1e-12).all()


@given(p_lists)
def test_adjustment_method_ordering(ps):
    p = np.array(ps)
    a = {m: doe.adjust_pvalues(p, m) for m in ("bh", "hochberg", "holm", "bonferroni")}
    assert (a["bh"] <= a["hochberg"] + 1e-12).all()
    assert (a["hochberg"] <= a["holm"] + 1e-12).all()
    assert (a["holm"] <= a["bonferroni"] + 1e-12).all()


@given(st.lists(st.floats(0, 1), min_size=2, max_size=30))
def test_fdr_matches_scipy(ps):
    p = np.array(ps)
    assert np.allclose(
        doe.adjust_pvalues(p, "bh"), stats.false_discovery_control(p, method="bh")
    )
    assert np.allclose(
        doe.adjust_pvalues(p, "by"), stats.false_discovery_control(p, method="by")
    )


def test_holm_known_example():
    got = doe.adjust_pvalues([0.01, 0.04, 0.03, 0.005], "holm")
    assert np.allclose(got, [0.03, 0.06, 0.06, 0.02])


@pytest.mark.parametrize(
    "bad,method", [([0.1, 1.5], "holm"), ([np.nan], "holm"), ([0.1], "nope")]
)
def test_adjust_errors(bad, method):
    with pytest.raises(ValueError):
        doe.adjust_pvalues(bad, method)


def _two_groups(seed, n1=8, n2=11, sd2=3.0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "g": ["a"] * n1 + ["b"] * n2,
            "y": np.r_[rng.normal(0, 1, n1), rng.normal(0.5, sd2, n2)],
        }
    )


@settings(max_examples=30)
@given(st.integers(0, 10_000))
def test_two_group_posthoc_reduce_to_t_tests(seed):
    df = _two_groups(seed)
    a, b = (g["y"].to_numpy() for _, g in df.groupby("g"))
    welch = stats.ttest_ind(a, b, equal_var=False)
    pooled = stats.ttest_ind(a, b, equal_var=True)
    assert doe.games_howell(df, "y", "g")["p_value"][0] == pytest.approx(welch.pvalue)
    assert doe.scheffe(df, "y", "g")["p_value"][0] == pytest.approx(pooled.pvalue)
    pw = doe.pairwise_tests(df, "y", "g")
    assert pw["p_value"][0] == pytest.approx(welch.pvalue)
    assert pw["p_adjusted"][0] == pytest.approx(welch.pvalue)
    assert doe.pairwise_tests(df, "y", "g", equal_var=True)["p_value"][
        0
    ] == pytest.approx(pooled.pvalue)


@pytest.mark.slow
@settings(max_examples=12)
@given(st.integers(3, 5), st.integers(3, 8), st.integers(0, 10_000))
def test_scheffe_more_conservative_than_tukey(k, n, seed):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "g": np.repeat(range(k), n),
            "y": rng.normal(size=k * n) + np.repeat(range(k), n) * 0.3,
        }
    )
    sch, tk = doe.scheffe(df, "y", "g"), doe.tukey(df, "y", "g")
    assert (sch["p_value"].to_numpy() >= tk["p_value"].to_numpy() - 1e-9).all()
    for tab in (sch, doe.games_howell(df, "y", "g")):
        assert ((tab["lower"] <= tab["diff"]) & (tab["diff"] <= tab["upper"])).all()
        assert ((tab["p_value"] >= 0) & (tab["p_value"] <= 1)).all()


def test_posthoc_errors():
    df = pd.DataFrame({"g": ["a", "b", "b"], "y": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError):
        doe.games_howell(df, "y", "g")
    with pytest.raises(KeyError):
        doe.scheffe(df, "y", "zzz")
    with pytest.raises(ValueError):
        doe.pairwise_tests(df.assign(g="a"), "y", "g")


# ------------------------------------------------------------- nonparametric


@given(st.integers(2, 4), st.integers(3, 8), st.integers(0, 10_000))
def test_kruskal_matches_scipy(k, n, seed):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"g": np.repeat(range(k), n), "y": rng.normal(size=k * n)})
    ref = stats.kruskal(*[g["y"] for _, g in df.groupby("g")])
    out = doe.kruskal(df, "y", "g")
    assert out["statistic"].iloc[0] == pytest.approx(ref.statistic)
    assert out["p_value"].iloc[0] == pytest.approx(ref.pvalue)
    assert out["df"].iloc[0] == k - 1


def test_friedman_matches_scipy():
    rng = np.random.default_rng(0)
    rows = [(b, t, rng.normal() + 0.5 * t) for b in range(8) for t in range(3)]
    df = pd.DataFrame(rows, columns=["block", "trt", "y"])
    wide = df.pivot(index="block", columns="trt", values="y")
    ref = stats.friedmanchisquare(*[wide[c] for c in wide.columns])
    out = doe.friedman(df, "y", "trt", "block")
    assert out["statistic"].iloc[0] == pytest.approx(ref.statistic)
    assert out["p_value"].iloc[0] == pytest.approx(ref.pvalue)
    with pytest.raises(ValueError):
        doe.friedman(df.iloc[:-1], "y", "trt", "block")
    with pytest.raises(ValueError):
        doe.friedman(df[df["trt"] < 2], "y", "trt", "block")


@given(st.integers(0, 10_000))
def test_welch_anova_two_groups_equals_welch_t(seed):
    df = _two_groups(seed)
    a, b = (g["y"].to_numpy() for _, g in df.groupby("g"))
    ref = stats.ttest_ind(a, b, equal_var=False)
    out = doe.welch_anova(df, "y", "g").iloc[0]
    assert out["F"] == pytest.approx(ref.statistic**2)
    assert out["df2"] == pytest.approx(ref.df)
    assert out["p_value"] == pytest.approx(ref.pvalue)


def test_welch_anova_known_value():
    # Three groups with clearly unequal variances; reference from the Welch formulas.
    df = pd.DataFrame(
        {
            "g": ["a"] * 4 + ["b"] * 5 + ["c"] * 6,
            "y": [10, 12, 11, 13, 20, 25, 15, 30, 22, 5, 6, 5.5, 7, 4.5, 6.5],
        }
    )
    out = doe.welch_anova(df, "y", "g").iloc[0]
    assert out["df1"] == 2
    assert out["p_value"] < 0.01
    with pytest.raises(ValueError):
        doe.welch_anova(df.assign(y=1.0), "y", "g")


@settings(max_examples=25)
@given(st.integers(0, 1000))
def test_permutation_anova_properties(seed):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"g": np.repeat(range(3), 5), "y": rng.normal(size=15)})
    a = doe.permutation_anova(df, "y", "g", n_perm=199, seed=seed)
    b = doe.permutation_anova(df, "y", "g", n_perm=199, seed=seed)
    pd.testing.assert_frame_equal(a, b)
    assert 1 / 200 <= a["p_value"].iloc[0] <= 1.0
    f, _ = stats.f_oneway(*[g["y"] for _, g in df.groupby("g")])
    assert a["F"].iloc[0] == pytest.approx(f)


def test_permutation_anova_agrees_with_f_test_and_detects_effect():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"g": np.repeat(range(3), 20), "y": rng.normal(size=60)})
    exact = stats.f_oneway(*[g["y"] for _, g in df.groupby("g")]).pvalue
    perm = doe.permutation_anova(df, "y", "g", n_perm=4999, seed=1)["p_value"].iloc[0]
    assert abs(perm - exact) < 0.05
    shifted = df.assign(y=df["y"] + df["g"] * 5.0)
    assert (
        doe.permutation_anova(shifted, "y", "g", n_perm=999, seed=1)["p_value"].iloc[0]
        < 0.01
    )
    with pytest.raises(ValueError):
        doe.permutation_anova(df.assign(g=1), "y", "g")
    with pytest.raises(ValueError):
        doe.permutation_anova(df, "y", "g", n_perm=0)


# -------------------------------------------------------------- mixed models


@settings(max_examples=30)
@given(st.integers(3, 8), st.integers(2, 5), st.integers(0, 10_000))
def test_mixed_one_way_matches_anova_estimators(groups, reps, seed):
    rng = np.random.default_rng(seed)
    u = rng.normal(scale=2.0, size=groups)
    df = pd.DataFrame(
        {
            "g": np.repeat(range(groups), reps),
            "y": 10 + np.repeat(u, reps) + rng.normal(size=groups * reps),
        }
    )
    tab = doe.anova(df, "y", ["g"])
    msa, mse = tab.loc["g", "mean_sq"], tab.loc["Residual", "mean_sq"]
    res = doe.mixed_model(df, "y", "1", ["g"])
    assert res.fixed_effects.loc["Intercept", "estimate"] == pytest.approx(
        df["y"].mean()
    )
    assert res.n_obs == groups * reps and res.n_groups == {"g": groups}
    if msa > mse * 1.001:
        assert res.variance_components["Residual"] == pytest.approx(mse, rel=1e-3)
        assert res.variance_components["g"] == pytest.approx(
            (msa - mse) / reps, rel=1e-2, abs=1e-3 * mse
        )
    elif msa < mse * 0.999:
        sst = ((df["y"] - df["y"].mean()) ** 2).sum()
        assert res.variance_components["g"] == pytest.approx(0.0, abs=1e-6)
        assert res.variance_components["Residual"] == pytest.approx(
            sst / (len(df) - 1), rel=1e-3
        )


def test_mixed_recovers_slope_and_variances():
    rng = np.random.default_rng(7)
    g, m = 40, 10
    x = rng.normal(size=g * m)
    u = np.repeat(rng.normal(scale=2.0, size=g), m)
    df = pd.DataFrame(
        {
            "g": np.repeat(range(g), m),
            "x": x,
            "y": 1 + 2 * x + u + rng.normal(size=g * m),
        }
    )
    res = doe.mixed_model(df, "y", "x", ["g"])
    assert res.fixed_effects.loc["x", "estimate"] == pytest.approx(2.0, abs=0.15)
    assert res.variance_components["g"] == pytest.approx(4.0, rel=0.5)
    assert res.variance_components["Residual"] == pytest.approx(1.0, rel=0.25)
    assert (res.fixed_effects["p_value"] <= 1).all()


def test_mixed_split_plot_and_two_random_factors():
    rng = np.random.default_rng(2)
    rows = []
    for wp in range(12):
        w = wp % 2
        shift = rng.normal(scale=1.5)
        for s in (0, 1):
            rows.append((wp, w, s, shift + 2.0 * w + 1.0 * s + rng.normal(scale=0.5)))
    df = pd.DataFrame(rows, columns=["wp", "W", "S", "y"])
    res = doe.mixed_model(df, "y", "W + S", ["wp"])
    assert res.fixed_effects.loc["S", "estimate"] == pytest.approx(1.0, abs=0.5)
    assert list(res.variance_components.index) == ["wp", "Residual"]
    df["batch"] = df["wp"] % 3
    res2 = doe.mixed_model(df, "y", "W + S", ["wp", "batch"])
    assert list(res2.variance_components.index) == ["wp", "batch", "Residual"]
    assert (res2.variance_components >= 0).all()


def test_mixed_errors():
    df = pd.DataFrame(
        {"g": [1, 1, 2, 2, 3, 3], "x": [1.0, 2, 3, 4, 5, 6], "y": [1.0, 2, 2, 4, 5, 7]}
    )
    with pytest.raises(ValueError):
        doe.mixed_model(df, "y", "x", [])
    with pytest.raises(KeyError):
        doe.mixed_model(df, "y", "x", ["zzz"])
    with pytest.raises(ValueError):
        doe.mixed_model(df.assign(g=1), "y", "x", ["g"])
    with pytest.raises(ValueError, match="aliased"):
        doe.mixed_model(df.assign(x2=df["x"] * 2), "y", "x + x2", ["g"])
    assert isinstance(doe.mixed_model(df, "y", "x", "g"), doe.MixedResult)
