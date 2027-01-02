import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from scipy import stats

import doe4all as doe

finite = st.floats(-50, 50, allow_nan=False, allow_infinity=False)


def _balanced(na, nb, reps, seed):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        list(itertools.product(range(na), range(nb), range(reps))),
        columns=["A", "B", "r"],
    )
    df["y"] = rng.normal(size=len(df)) + df["A"] * 0.7
    return df


# Feature: doe-library, Property 15: ANOVA decomposition and reference equivalence
@given(st.integers(2, 4), st.integers(2, 4), st.integers(2, 4), st.integers(0, 10_000))
def test_anova_decomposition(na, nb, reps, seed):
    df = _balanced(na, nb, reps, seed)
    tab = doe.anova(df, "y", ["A", "B"])
    parts = tab.drop(index="Total")
    assert parts["sum_sq"].sum() == pytest.approx(tab.loc["Total", "sum_sq"])
    assert parts["df"].sum() == len(df) - 1
    # balanced closed-form sum of squares for factor A
    gm = df["y"].mean()
    ss_a = nb * reps * ((df.groupby("A")["y"].mean() - gm) ** 2).sum()
    assert tab.loc["A", "sum_sq"] == pytest.approx(ss_a)
    # one-way equals scipy
    one = doe.anova(df, "y", ["A"])
    f, p = stats.f_oneway(*[g["y"] for _, g in df.groupby("A")])
    assert one.loc["A", "F"] == pytest.approx(f)
    assert one.loc["A", "p_value"] == pytest.approx(p)
    old = doe.anova_oneway(df, "y", "A")
    assert old.loc["A", "F"] == pytest.approx(f)


def test_anova_block_and_total():
    df = _balanced(3, 1, 4, 0).rename(columns={"r": "blk"})
    tab = doe.anova(df, "y", ["A"], block="blk")
    assert list(tab.index) == ["blk", "A", "Residual", "Total"]
    assert tab["sum_sq"].iloc[:-1].sum() == pytest.approx(tab.loc["Total", "sum_sq"])


def test_anova_split_plot_error_terms():
    rng = np.random.default_rng(1)
    rows = []
    for wp in range(8):
        w = wp % 2
        shift = rng.normal(scale=2.0)
        for s in (0, 1):
            rows.append((wp, w, s, shift + 1.5 * w + 1.0 * s + rng.normal(scale=0.3)))
    df = pd.DataFrame(rows, columns=["wp", "W", "S", "y"])
    tab = doe.anova(df, "y", ["W", "S"], whole_plot="wp")
    assert "Whole-plot error" in tab.index
    wp_err = tab.loc["Whole-plot error"]
    assert wp_err["df"] == 6
    assert tab.loc["W", "F"] == pytest.approx(
        tab.loc["W", "mean_sq"] / wp_err["mean_sq"]
    )
    assert tab.loc["S", "F"] == pytest.approx(
        tab.loc["S", "mean_sq"] / tab.loc["Residual", "mean_sq"]
    )
    sizes = doe.effect_sizes(tab.sort_index())
    for term, error in (
        ("W", "Whole-plot error"),
        ("S", "Residual"),
        ("W:S", "Residual"),
    ):
        assert tab.loc[term, "error_term"] == error
        ss, ms_error = tab.loc[term, "sum_sq"], tab.loc[error, "mean_sq"]
        assert sizes.loc[term, "partial_eta_sq"] == pytest.approx(
            ss / (ss + tab.loc[error, "sum_sq"])
        )
        assert sizes.loc[term, "omega_sq"] == pytest.approx(
            max(0, (ss - ms_error) / (tab.loc["Total", "sum_sq"] + ms_error))
        )


def test_subplot_readings_cannot_replicate_the_whole_plot():
    df = pd.DataFrame(
        {
            "plot": [1] * 4 + [2] * 4,
            "oven": ["low"] * 4 + ["high"] * 4,
            "dose": [0, 0, 1, 1] * 2,
            "y": [9, 11, 11, 13, 19, 21, 21, 23],
        }
    )
    table = doe.anova(df, "y", ["dose", "oven"], whole_plot="plot")
    assert table.loc["Whole-plot error", "df"] == 0
    assert np.isnan(table.loc["Whole-plot error", "mean_sq"])
    assert table.loc["oven", ["F", "p_value"]].isna().all()
    assert table.loc["dose", "F"] == pytest.approx(4.0)
    sizes = doe.effect_sizes(table)
    assert sizes.loc["oven", "eta_sq"] == pytest.approx(200 / 216)
    assert sizes.loc["oven", ["partial_eta_sq", "omega_sq"]].isna().all()
    assert sizes.loc["dose", "partial_eta_sq"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="error_term"):
        doe.effect_sizes(table.drop(columns="error_term"))


@pytest.mark.parametrize("value", [7, 0.1])
def test_constant_responses_do_not_produce_significance(value):
    df = pd.DataFrame({"x": [-1, -1, 1, 1, 0, 0, 0], "y": value})
    tests = [
        (lambda: doe.anova_oneway(df.iloc[:4], "y", "x"), "x"),
        (lambda: doe.anova(df, "y", ["x"]), "x"),
        (lambda: doe.anova(df, "y", ["x"], typ=3), "x"),
        (lambda: doe.curvature_test(df, "y", ["x"]), "Curvature"),
        (lambda: doe.lack_of_fit(doe.fit(df, "y", "x")), "Lack of fit"),
    ]
    for run, term in tests:
        with pytest.warns(UserWarning, match="no variation"):
            table = run()
        assert table.loc[term, "sum_sq"] == 0
        assert table.loc[term, ["F", "p_value"]].isna().all()


def test_zero_error_distinguishes_exact_fit_from_real_differences():
    data = pd.DataFrame({"x": [-1, -1, 0, 0, 1, 1], "y": [1, 1, 2, 2, 3, 3]})
    with pytest.warns(UserWarning, match="no variation"):
        exact = doe.lack_of_fit(doe.fit(data, "y", "x"))
    assert np.isnan(exact.loc["Lack of fit", "p_value"])
    data.loc[data["x"] == 0, "y"] = 5
    for table in (
        doe.anova_oneway(data, "y", "x"),
        doe.curvature_test(data, "y", ["x"]),
        doe.lack_of_fit(doe.fit(data, "y", "x")),
    ):
        assert table.iloc[0]["F"] == np.inf
        assert table.iloc[0]["p_value"] == 0


def test_anova_errors():
    df = _balanced(2, 2, 2, 0)
    with pytest.raises(KeyError, match="zzz"):
        doe.anova(df, "y", ["zzz"])
    with pytest.raises(ValueError, match="'C'"):
        doe.anova(df.assign(C=1), "y", ["A", "C"])
    unrep = _balanced(2, 2, 1, 0)
    with pytest.raises(ValueError, match="residual"):
        doe.anova(unrep, "y", ["A", "B"], max_order=2)
    with pytest.raises(KeyError):
        doe.anova_oneway(df, "y", "nope")


# Feature: doe-library, Property 16: Effect recovery
@given(st.integers(2, 4), st.data())
def test_effect_recovery(k, data):
    names = list("ABCD"[:k])
    design = doe.full_factorial({n: [-1, 1] for n in names})
    y = np.full(len(design), data.draw(finite))
    coefs = {}
    for r in (1, 2):
        for combo in itertools.combinations(names, r):
            c = data.draw(finite)
            coefs[":".join(combo)] = c
            y = y + c * np.prod([design[n] for n in combo], axis=0)
    eff = doe.factorial_effects(design, y)["effect"]
    for term, c in coefs.items():
        assert eff[term] == pytest.approx(2 * c, abs=1e-8)


def test_effects_errors():
    design = doe.full_factorial({"A": [-1, 1], "B": [-1, 1]})
    with pytest.raises(ValueError):
        doe.factorial_effects(design, [1, 2, 3])
    with pytest.raises(ValueError):
        doe.factorial_effects(design.replace(1, 2), [1, 2, 3, 4])
    with pytest.raises(ValueError, match="finite"):
        doe.factorial_effects(design, [1, 2, np.nan, 4])


def test_unbalanced_factorial_effects_use_estimable_contrasts():
    design = pd.DataFrame({"A": [-1, -1, 1]})
    assert doe.factorial_effects(design, [9, 9, 9]).loc["A", "effect"] == 0
    assert doe.factorial_effects(design, [2, 4, 9]).loc["A", "effect"] == pytest.approx(
        6
    )
    # Equal cell weighting. A changes the mean by 4 at low B and 8 at high B.
    two = pd.DataFrame({"A": [-1, -1, -1, 1, 1], "B": [-1, -1, 1, -1, 1]})
    effects = doe.factorial_effects(two, [1, 3, 10, 6, 18])
    assert effects.loc["A", "effect"] == pytest.approx(6)
    assert effects.loc["A:B", "effect"] == pytest.approx(2)
    with pytest.raises(ValueError, match="not estimable"):
        doe.factorial_effects(two.iloc[:-1], [1, 3, 10, 6])
    with pytest.raises(ValueError, match="intercept"):
        doe.factorial_effects(design.iloc[:2], [9, 9])


def test_balance_alone_is_insufficient_for_signed_sums():
    # Both factors have three observations at each level but A and B covary.
    design = pd.DataFrame({"A": [-1, -1, -1, 1, 1, 1], "B": [-1, -1, 1, -1, 1, 1]})
    estimates = doe.factorial_effects(design, 9 + 2 * design["B"], max_order=1)
    assert estimates.loc["A", "effect"] == pytest.approx(0)
    assert estimates.loc["B", "effect"] == pytest.approx(4)


@pytest.mark.parametrize("sign", [1, -1])
def test_aliases_are_one_signal_and_zero_pse_cannot_select_effects(sign):
    design = doe.fractional_factorial("a b c d=abc")
    design["d"] *= sign
    y = 3 * design["a"] * design["b"]
    effects = doe.factorial_effects(design, y)["effect"]
    label = "a:b = c:d" if sign == 1 else "a:b = -c:d"
    assert len(effects) == 7
    assert effects[label] == 6
    assert (effects.drop(label) == 0).all()
    with pytest.warns(UserWarning, match="zero"):
        result = doe.lenth(effects)
    assert result.pse == 0
    assert np.isnan(result.margin_of_error)
    assert np.isnan(result.simultaneous_margin)
    assert result.active == []
    assert "unavailable" in result.summary()

    augmented = pd.concat([design, design.assign(d=-design["d"])])
    separated = doe.factorial_effects(augmented, 3 * augmented["a"] * augmented["b"])
    assert separated.loc["a:b", "effect"] == 6
    assert separated.loc["c:d", "effect"] == 0


# Feature: doe-library, Property 17: Lenth scale equivariance
_NONZERO_EFFECT = st.one_of(
    st.floats(-20, -1e-6, allow_nan=False, allow_infinity=False),
    st.floats(1e-6, 20, allow_nan=False, allow_infinity=False),
)


@given(
    st.lists(_NONZERO_EFFECT, min_size=7, max_size=15),
    st.floats(0.1, 10),
)
def test_lenth_scale_equivariance(vals, c):
    e = pd.Series(vals, index=[f"e{i}" for i in range(len(vals))])
    a, b = doe.lenth(e), doe.lenth(e * c)
    assert b.pse == pytest.approx(a.pse * c, rel=1e-9, abs=1e-9)
    assert b.margin_of_error == pytest.approx(
        a.margin_of_error * c, rel=1e-9, abs=1e-9, nan_ok=True
    )
    assert b.simultaneous_margin == pytest.approx(
        a.simultaneous_margin * c, rel=1e-9, abs=1e-9, nan_ok=True
    )
    assert a.active == b.active or abs(e).sub(a.margin_of_error).abs().min() < 1e-6


def test_lenth_detects_large_effects():
    eff = pd.Series(
        [
            10.0,
            0.5,
            -0.4,
            0.3,
            -0.2,
            0.1,
            0.35,
            -0.25,
            0.15,
            0.05,
            -0.3,
            0.2,
            0.45,
            -0.1,
            0.0,
        ]
    )
    res = doe.lenth(eff)
    assert res.active == [eff.index[0]]
    with pytest.raises(ValueError):
        doe.lenth(pd.Series([1.0, 2.0]))
    with pytest.raises(ValueError, match="finite"):
        doe.lenth(pd.Series([1.0, 2.0, np.inf]))


# Feature: doe-library, Property 18: Post-hoc equivalence with scipy
@pytest.mark.slow
@given(st.integers(2, 5), st.integers(2, 6), st.integers(0, 10_000))
def test_posthoc_matches_scipy(k, n, seed):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"g": np.repeat(range(k), n), "y": rng.normal(size=k * n)})
    arrays = [g["y"].to_numpy() for _, g in df.groupby("g")]
    tk = doe.tukey(df, "y", "g")
    ref = stats.tukey_hsd(*arrays)
    for _, row in tk.iterrows():
        assert row["p_value"] == pytest.approx(
            ref.pvalue[int(row["group1"]), int(row["group2"])]
        )
    assert len(tk) == k * (k - 1) // 2
    if k >= 3:
        dn = doe.dunnett(df, "y", "g", control=0)
        ref = stats.dunnett(
            *arrays[1:], control=arrays[0], rng=np.random.default_rng(0)
        )
        assert np.allclose(dn["p_value"], ref.pvalue)
        assert (dn["lower"] <= dn["diff"]).all() and (dn["diff"] <= dn["upper"]).all()


def test_dunnett_bad_control():
    df = pd.DataFrame({"g": [0, 0, 1, 1, 2, 2], "y": [1.0, 2, 3, 4, 5, 7]})
    with pytest.raises(ValueError):
        doe.dunnett(df, "y", "g", control=9)


# Feature: doe-library, Property 19: Least-squares equivalence
@given(st.integers(8, 30), st.integers(1, 3), st.integers(0, 10_000))
def test_fit_matches_lstsq(n, k, seed):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, k)), columns=[f"x{i}" for i in range(k)])
    df["y"] = rng.normal(size=n)
    f = doe.fit(df, "y", " + ".join(df.columns[:k]))
    X = np.column_stack([np.ones(n), df.iloc[:, :k].to_numpy()])
    ref, *_ = np.linalg.lstsq(X, df["y"].to_numpy(), rcond=None)
    assert np.allclose(f.coefficients["estimate"], ref)
    assert 0 <= f.r_squared <= 1
    assert f.adj_r_squared <= f.r_squared + 1e-12


@st.composite
def quad_params(draw):
    b0 = draw(finite)
    b = [draw(st.floats(-5, 5)) for _ in range(2)]
    a = [draw(st.floats(-5, 5)) for _ in range(2)]
    c = draw(st.floats(-5, 5))
    return b0, np.array(b), np.array(a), c


def _quad_data(params):
    b0, b, a, c = params
    design = doe.central_composite(2, center=3)
    x1, x2 = design["x1"], design["x2"]
    design["y"] = b0 + b[0] * x1 + b[1] * x2 + a[0] * x1**2 + a[1] * x2**2 + c * x1 * x2
    return design


@given(quad_params())
def test_rsm_recovers_exact_model(params):
    b0, b, a, c = params
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always", RuntimeWarning)
        fr = doe.fit(_quad_data(params), "y", doe.analysis.rsm_formula(["x1", "x2"]))
    assert all(issubclass(notice.category, RuntimeWarning) for notice in notices)
    est = fr.coefficients["estimate"]
    assert est["Intercept"] == pytest.approx(b0, abs=1e-7)
    assert est["x1"] == pytest.approx(b[0], abs=1e-7)
    assert est["I(x2**2)"] == pytest.approx(a[1], abs=1e-7)
    assert est["x1:x2"] == pytest.approx(c, abs=1e-7)


# Feature: doe-library, Property 20: Diagnostic identities
@given(st.integers(8, 30), st.integers(1, 3), st.integers(0, 10_000))
def test_diagnostic_identities(n, k, seed):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, k)), columns=[f"x{i}" for i in range(k)])
    df["y"] = rng.normal(size=n)
    f = doe.fit(df, "y", " + ".join(df.columns[:k]))
    assert f.residuals.sum() == pytest.approx(0, abs=1e-8)
    assert np.allclose(f.model_matrix.to_numpy().T @ f.residuals, 0, atol=1e-8)
    assert f.leverage.sum() == pytest.approx(k + 1)
    diag = doe.diagnostics(f)
    assert list(diag.columns) == [
        "residual",
        "standardized_residual",
        "leverage",
        "cooks_distance",
    ]
    assert (diag["cooks_distance"] >= 0).all()


def test_check_assumptions_matches_scipy():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"g": np.repeat(["a", "b", "c"], 10), "y": rng.normal(size=30)})
    f = doe.fit(df, "y", "g")
    out = doe.check_assumptions(f, groups=df["g"])
    assert out.loc["shapiro_wilk", "p_value"] == pytest.approx(
        stats.shapiro(f.residuals).pvalue
    )
    ref = stats.levene(*[f.residuals[(df["g"] == k).to_numpy()] for k in "abc"])
    assert out.loc["levene", "p_value"] == pytest.approx(ref.pvalue)


def test_curvature_example():
    design = doe.full_factorial({"x1": [-1, 1], "x2": [-1, 1]})
    centers = pd.DataFrame({"x1": [0.0] * 4, "x2": [0.0] * 4})
    data = pd.concat([design, centers], ignore_index=True).astype(float)
    data["y"] = [10, 12, 11, 13, 14.9, 15.1, 15.0, 15.0]
    out = doe.curvature_test(data, "y", ["x1", "x2"])
    assert out.loc["Curvature", "p_value"] < 0.001
    with pytest.raises(ValueError):
        doe.curvature_test(data.iloc[:5], "y", ["x1", "x2"])


# Feature: doe-library, Property 21: Lack-of-fit decomposition
@given(st.integers(2, 4), st.integers(0, 10_000))
def test_lack_of_fit_decomposition(reps, seed):
    rng = np.random.default_rng(seed)
    design = pd.concat(
        [doe.full_factorial({"A": [-1.0, 1.0], "B": [-1.0, 1.0]})] * reps,
        ignore_index=True,
    )
    design["y"] = rng.normal(size=len(design))
    f = doe.fit(design, "y", "A + B")
    lof = doe.lack_of_fit(f)
    assert lof.loc["Lack of fit", "sum_sq"] + lof.loc[
        "Pure error", "sum_sq"
    ] == pytest.approx(lof.loc["Residual", "sum_sq"])
    assert lof["df"].iloc[0] + lof["df"].iloc[1] == lof["df"].iloc[2]


def test_lack_of_fit_needs_replicates():
    df = pd.DataFrame({"A": [1.0, 2, 3, 4, 5], "y": [1.0, 2, 2, 5, 4]})
    with pytest.raises(ValueError):
        doe.lack_of_fit(doe.fit(df, "y", "A"))


def test_rank_deficient_lists_aliased_terms():
    df = pd.DataFrame({"A": [1.0, 2, 3, 4, 5], "y": [1.0, 2, 2, 5, 4]})
    df["B"] = 2 * df["A"]
    with pytest.raises(ValueError, match="aliased"):
        doe.fit(df, "y", "A + B")


# Feature: doe-library, Property 22: Stationary point and path
@given(quad_params())
def test_stationary_point(params):
    b0, b, a, c = params
    B = np.array([[a[0], c / 2], [c / 2, a[1]]])
    assume(abs(np.linalg.det(B)) > 0.5)
    assume(np.abs(np.linalg.eigvalsh(B)).min() > 0.3)
    res = doe.rsm_fit(_quad_data(params), "y", ["x1", "x2"])
    xs = res.stationary_point.to_numpy()
    assert np.allclose(b + 2 * B @ xs, 0, atol=1e-6)
    eig = np.linalg.eigvalsh(B)
    expected = (
        "maximum" if (eig < 0).all() else "minimum" if (eig > 0).all() else "saddle"
    )
    assert res.nature == expected


@given(
    st.lists(st.floats(0.5, 5), min_size=2, max_size=2),
    st.booleans(),
    st.integers(0, 100),
)
def test_steepest_path_monotone(slopes, ascent, seed):
    rng = np.random.default_rng(seed)
    df = doe.full_factorial({"x1": [-1.0, 1.0], "x2": [-1.0, 1.0]})
    sign = [1, -1]
    df["y"] = 5 + sign[0] * slopes[0] * df["x1"] + sign[1] * slopes[1] * df["x2"]
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always", RuntimeWarning)
        f = doe.fit(df, "y", "x1 + x2")
    assert all(issubclass(notice.category, RuntimeWarning) for notice in notices)
    path = doe.steepest_path(f, steps=5, step_size=0.5, ascent=ascent)
    diffs = np.diff(path["predicted"])
    assert (diffs >= -1e-9).all() if ascent else (diffs <= 1e-9).all()


# Feature: doe-library, Property 23: Desirability optimum
@pytest.mark.slow
@given(st.floats(1, 5), st.floats(1, 5), st.floats(0.3, 3))
def test_desirability_optimum(s1, s2, w):
    df = doe.full_factorial({"x1": [-1.0, 1.0], "x2": [-1.0, 1.0]}, replicates=2)
    df["y1"] = 10 + s1 * df["x1"] - 0.5 * df["x2"]
    df["y2"] = 20 - s2 * df["x1"] + 2 * df["x2"]
    f1, f2 = doe.fit(df, "y1", "x1 + x2"), doe.fit(df, "y2", "x1 + x2")
    targets = {
        "y1": doe.Target("max", 5, 15),
        "y2": doe.Target("min", 10, 30, weight=w),
    }
    bounds = {"x1": (-1, 1), "x2": (-1, 1)}
    res = doe.desirability({"y1": f1, "y2": f2}, targets, bounds).iloc[0]
    assert -1 <= res["x1"] <= 1 and -1 <= res["x2"] <= 1
    best = 0.0
    for x1, x2 in itertools.product(np.linspace(-1, 1, 11), repeat=2):
        g = pd.DataFrame({"x1": [x1], "x2": [x2]})
        d1 = d_ind(doe.predict(f1, g)[0], targets["y1"])
        d2 = d_ind(doe.predict(f2, g)[0], targets["y2"])
        best = max(best, (d1 * d2) ** 0.5)
    assert res["desirability"] >= best - 1e-6


def d_ind(y, t):
    from doe4all.analysis import _individual_desirability

    return float(_individual_desirability(np.array([y]), t)[0])


def test_desirability_target_validation():
    df = doe.full_factorial({"x": [-1.0, 1.0]}, replicates=2)
    df["y"] = 1.0 + df["x"]
    f = doe.fit(df, "y", "x")
    with pytest.raises(ValueError):
        doe.desirability({"y": f}, {"y": doe.Target("target", 0, 2)}, {"x": (-1, 1)})
    with pytest.raises(ValueError):
        doe.desirability({"y": f}, {"z": doe.Target("max", 0, 2)}, {"x": (-1, 1)})
