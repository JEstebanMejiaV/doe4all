import itertools

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

import doe4all as doe

# ------------------------------------------------------------------- mixtures

coef = st.floats(-20, 20, allow_nan=False)


def _design3():
    base = pd.concat(
        [
            doe.simplex_lattice(3, 2),
            doe.simplex_centroid(3).tail(1),
            doe.simplex_centroid(3).tail(1),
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
    res = doe.mixture_fit(des.assign(y=y), "y", ["x1", "x2", "x3"], "quadratic")
    assert np.allclose(res.coefficients["estimate"], beta, atol=1e-6)
    assert res.r_squared == pytest.approx(1.0)
    assert list(res.coefficients.index) == ["x1", "x2", "x3", "x1:x2", "x1:x3", "x2:x3"]
    assert res.df_resid == len(des) - 6


@settings(max_examples=20)
@given(st.sampled_from(["special_cubic", "cubic"]), st.integers(0, 10_000))
def test_cubic_models_recover_exact_data(model, seed):
    des = _dirichlet(40, 3, seed)
    names, funcs = doe.mixture._terms(["x1", "x2", "x3"], model)
    beta = np.random.default_rng(seed).normal(size=len(names)) * 5
    X = np.column_stack([f(des.to_numpy()) for f in funcs])
    res = doe.mixture_fit(des.assign(y=X @ beta), "y", ["x1", "x2", "x3"], model)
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
    fit = doe.mixture_fit(des.assign(y=y), "y", ["x1", "x2", "x3"])
    pts = pd.DataFrame(
        {"x1": [1.0, 0.0, w], "x2": [0.0, 1.0, 1 - w], "x3": [0.0, 0.0, 0.0]}
    )
    p = doe.predict_mixture(fit, pts)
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
    fit = doe.mixture_fit(des.assign(y=y), "y", ["x1", "x2", "x3"], "linear")
    est = fit.coefficients["estimate"].to_numpy()
    best = doe.mixture_optimum(fit, maximize=True).iloc[0]
    worst = doe.mixture_optimum(fit, maximize=False).iloc[0]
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
    fit = doe.mixture_fit(des.assign(y=y), "y", ["x1", "x2", "x3"], "linear")
    res = doe.mixture_optimum(fit, upper={"x2": 0.6}, lower={"x1": 0.1}).iloc[0]
    assert res["x2"] == pytest.approx(0.6, abs=1e-6)
    assert res["x1"] == pytest.approx(0.1, abs=1e-6) and res["x3"] == pytest.approx(
        0.3, abs=1e-6
    )
    with pytest.raises(ValueError, match="infeasible"):
        doe.mixture_optimum(fit, lower={"x1": 0.7, "x2": 0.5})
    low = {"x1": 0.1, "x2": 0.2}
    pseudo = doe.to_pseudo(des, low)
    assert np.allclose(pseudo.sum(axis=1), 1.0)
    assert np.allclose(pseudo["x1"], (des["x1"] - 0.1) / 0.7)
    back = doe.from_pseudo(pseudo, low)
    assert np.allclose(back, des)
    unit = pd.DataFrame(np.eye(3), columns=des.columns)
    actual = doe.from_pseudo(unit, low)
    assert np.allclose(actual.sum(axis=1), 1.0)
    assert actual.iloc[0]["x1"] == pytest.approx(0.1 + 0.7)
    with pytest.raises(ValueError):
        doe.to_pseudo(des, {"x1": 0.6, "x2": 0.5})


def test_mixture_errors():
    des = _design3().assign(y=1.0)
    with pytest.raises(ValueError, match="sum to 1"):
        doe.mixture_fit(des.assign(x1=des["x1"] + 0.1), "y", ["x1", "x2", "x3"])
    with pytest.raises(ValueError, match="non-negative"):
        doe.mixture_fit(
            des.assign(x1=des["x1"] - 0.5, x2=des["x2"] + 0.5), "y", ["x1", "x2", "x3"]
        )
    with pytest.raises(ValueError):
        doe.mixture_fit(des, "y", ["x1", "x2", "x3"], "quartic")
    two = doe.simplex_lattice(2, 2).assign(y=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        doe.mixture_fit(two, "y", ["x1", "x2"], "special_cubic")
    with pytest.raises(ValueError):
        doe.mixture_fit(des, "y", ["x1"])
    with pytest.raises(KeyError):
        doe.mixture_fit(des, "zzz", ["x1", "x2", "x3"])
    fit = doe.mixture_fit(des, "y", ["x1", "x2", "x3"], "linear")
    with pytest.raises(ValueError):
        doe.predict_mixture(fit, pd.DataFrame({"x1": [0.5], "x2": [0.2], "x3": [0.1]}))


# ---------------------------------------------------------------- gauge R&R


def _grr(seed, parts=10, ops=3, reps=3, s_part=5.0, s_op=1.0, s_int=0.5, s_e=0.5):
    rng = np.random.default_rng(seed)
    pe, oe = rng.normal(0, s_part, parts), rng.normal(0, s_op, ops)
    ie = rng.normal(0, s_int, (parts, ops))
    rows = [
        (p, o, 50 + pe[p] + oe[o] + ie[p, o] + rng.normal(0, s_e))
        for p in range(parts)
        for o in range(ops)
        for _ in range(reps)
    ]
    return pd.DataFrame(rows, columns=["part", "op", "y"])


@settings(max_examples=25)
@given(st.integers(0, 10_000), st.integers(2, 4), st.integers(2, 3))
def test_gauge_rr_matches_anova_and_identities(seed, ops, reps):
    df = _grr(seed, parts=8, ops=ops, reps=reps)
    res = doe.gauge_rr(df, "y", "part", "op")
    ref = doe.anova(df, "y", ["part", "op"])
    for src, row in (("part", "part"), ("op", "op"), ("part*op", "part:op")):
        assert res.anova.loc[src, "mean_sq"] == pytest.approx(ref.loc[row, "mean_sq"])
        assert res.anova.loc[src, "sum_sq"] == pytest.approx(ref.loc[row, "sum_sq"])
    assert res.anova.loc["Repeatability", "mean_sq"] == pytest.approx(
        ref.loc["Residual", "mean_sq"]
    )
    c = res.components
    assert (c["variance"] >= 0).all()
    assert c.loc["Total Gauge R&R", "variance"] == pytest.approx(
        c.loc["Repeatability", "variance"] + c.loc["Reproducibility", "variance"]
    )
    assert c.loc["Total Variation", "variance"] == pytest.approx(
        c.loc["Total Gauge R&R", "variance"] + c.loc["Part-to-Part", "variance"]
    )
    assert c.loc["Total Gauge R&R", "pct_contribution"] + c.loc[
        "Part-to-Part", "pct_contribution"
    ] == pytest.approx(100)
    assert c.loc["Total Variation", "pct_study_var"] == pytest.approx(100)
    assert res.ndc == pytest.approx(
        1.41 * c.loc["Part-to-Part", "std_dev"] / c.loc["Total Gauge R&R", "std_dev"]
    )
    assert c.loc["Total Variation", "study_var"] == pytest.approx(
        6 * c.loc["Total Variation", "std_dev"]
    )


def test_gauge_rr_recovers_known_components():
    df = _grr(1, parts=30, ops=6, reps=4, s_part=5.0, s_op=1.5, s_int=0.0, s_e=0.8)
    res = doe.gauge_rr(df, "y", "part", "op")
    c = res.components["variance"]
    assert res.interaction_pooled
    assert c["Repeatability"] == pytest.approx(0.64, rel=0.25)
    assert c["Part-to-Part"] == pytest.approx(25.0, rel=0.4)
    assert c["op"] == pytest.approx(2.25, rel=0.9)
    good = doe.gauge_rr(
        _grr(2, s_part=10, s_op=0.1, s_int=0.05, s_e=0.1), "y", "part", "op"
    )
    assert (
        good.ndc > 10 and good.components.loc["Total Gauge R&R", "pct_study_var"] < 10
    )


def test_gauge_rr_interaction_not_pooled_when_significant():
    df = _grr(3, parts=12, ops=3, reps=4, s_int=4.0, s_e=0.3)
    res = doe.gauge_rr(df, "y", "part", "op")
    assert not res.interaction_pooled
    assert res.components.loc["op*part", "variance"] > 1.0
    forced = doe.gauge_rr(df, "y", "part", "op", alpha_interaction=0.999999)
    assert not forced.interaction_pooled


def test_gauge_rr_errors():
    df = _grr(0)
    with pytest.raises(ValueError, match="balanced"):
        doe.gauge_rr(df.iloc[:-1], "y", "part", "op")
    with pytest.raises(ValueError, match="2 replicates"):
        doe.gauge_rr(df.groupby(["part", "op"]).head(1), "y", "part", "op")
    with pytest.raises(ValueError, match="2 operators"):
        doe.gauge_rr(df[df["op"] == 0], "y", "part", "op")
    with pytest.raises(KeyError):
        doe.gauge_rr(df, "y", "zzz", "op")
    with pytest.raises(ValueError):
        doe.gauge_rr(df.assign(y=1.0), "y", "part", "op")


# ----------------------------------------------------------------- capability


def test_capability_formulas():
    rng = np.random.default_rng(0)
    x = rng.normal(10.0, 0.5, 500)
    res = doe.capability(x, lsl=8.0, usl=12.0)
    s_w = np.mean(np.abs(np.diff(x))) / 1.128
    s_o = x.std(ddof=1)
    assert res.sigma_within == pytest.approx(
        s_w
    ) and res.sigma_overall == pytest.approx(s_o)
    assert res.cp == pytest.approx(4.0 / (6 * s_w))
    assert res.pp == pytest.approx(4.0 / (6 * s_o))
    assert res.cpk == pytest.approx(min(12 - x.mean(), x.mean() - 8) / (3 * s_w))
    assert res.ppk == pytest.approx(min(12 - x.mean(), x.mean() - 8) / (3 * s_o))
    assert res.cpm == pytest.approx(
        4.0 / (6 * np.sqrt(s_o**2 + (x.mean() - 10.0) ** 2))
    )
    expect = (
        stats.norm.cdf((8 - x.mean()) / s_o) + stats.norm.sf((12 - x.mean()) / s_o)
    ) * 1e6
    assert res.ppm_expected == pytest.approx(expect)
    assert res.n == 500 and res.cp > 1.0


@given(st.integers(0, 1000), st.floats(0.0, 1.0))
def test_capability_shift_properties(seed, shift):
    x = np.random.default_rng(seed).normal(10.0, 0.5, 100)
    base = doe.capability(x, 7.0, 13.0)
    moved = doe.capability(x + shift, 7.0, 13.0)
    assert moved.cp == pytest.approx(base.cp) and moved.pp == pytest.approx(base.pp)
    assert moved.cpk <= moved.cp + 1e-12 and moved.ppk <= moved.pp + 1e-12
    shifted_limits = doe.capability(x + shift, 7.0 + shift, 13.0 + shift)
    assert shifted_limits.cpk == pytest.approx(base.cpk)
    assert shifted_limits.ppm_expected == pytest.approx(base.ppm_expected)


def test_capability_one_sided_subgroups_and_errors():
    rng = np.random.default_rng(1)
    x = rng.normal(5, 1, 60)
    up = doe.capability(x, usl=9.0)
    assert np.isnan(up.cp) and up.cpk == pytest.approx(
        (9 - x.mean()) / (3 * up.sigma_within)
    )
    lo = doe.capability(x, lsl=1.0)
    assert lo.ppk == pytest.approx((x.mean() - 1) / (3 * x.std(ddof=1)))
    sub = doe.capability(x, 1.0, 9.0, subgroup_size=5)
    groups = x.reshape(12, 5)
    assert sub.sigma_within == pytest.approx(np.sqrt(groups.var(axis=1, ddof=1).mean()))
    assert doe.capability(x, 1.0, 9.0, target=5.0).cpm > 0
    with pytest.raises(ValueError):
        doe.capability(x)
    with pytest.raises(ValueError):
        doe.capability(x, lsl=9.0, usl=1.0)
    with pytest.raises(ValueError):
        doe.capability(np.ones(10), 0.0, 2.0)
    with pytest.raises(ValueError):
        doe.capability(x[:6], 0.0, 9.0, subgroup_size=5)
    with pytest.raises(ValueError):
        doe.capability(x, 0.0, 9.0, subgroup_size=0)


# --------------------------------------------------------- simulated power


def _two_group(n):
    return pd.DataFrame({"x": np.repeat([-1.0, 1.0], n)})


@pytest.mark.slow
def test_simulated_power_matches_analytic_t_test():
    n, effect = 20, 0.8
    res = doe.power_design(
        _two_group(n), "x", {"Intercept": 0.0, "x": effect / 2}, "x", n_sim=4000, seed=1
    )
    exact = doe.power_ttest(effect, n)
    se = np.sqrt(exact * (1 - exact) / 4000)
    assert abs(res.power - exact) < 4 * se
    assert res.ci[0] <= res.power <= res.ci[1]
    assert res.n_sim == 4000 and res.alpha == 0.05


@pytest.mark.slow
def test_simulated_type_one_error_and_monotonicity():
    null = doe.power_design(
        _two_group(20), "x", {"Intercept": 0.0, "x": 0.0}, "x", n_sim=4000, seed=2
    )
    assert abs(null.power - 0.05) < 0.02
    powers = [
        doe.power_design(
            _two_group(15), "x", {"Intercept": 1.0, "x": e}, "x", n_sim=1500, seed=3
        ).power
        for e in (0.1, 0.4, 0.8)
    ]
    assert powers[0] < powers[1] < powers[2]
    a = doe.power_design(
        _two_group(10), "x", {"Intercept": 0.0, "x": 0.5}, "x", n_sim=300, seed=9
    )
    b = doe.power_design(
        _two_group(10), "x", {"Intercept": 0.0, "x": 0.5}, "x", n_sim=300, seed=9
    )
    assert a == b


@pytest.mark.slow
def test_simulated_power_factorial_interaction():
    design = doe.full_factorial({"A": [-1, 1], "B": [-1, 1]}, replicates=4)
    coefs = {"Intercept": 0.0, "A": 0.0, "B": 0.0, "A:B": 1.0}
    res = doe.power_design(
        design, "A + B + A:B", coefs, "A:B", sigma=1.0, n_sim=3000, seed=0
    )
    exact = doe.power_factorial(design[["A", "B"]], effect=2.0, sigma=1.0)
    assert abs(res.power - 0.92) < 0.2  # sanity: large interaction, 16 runs
    assert 0 <= exact <= 1
    joint = doe.power_design(
        design,
        "A + B + A:B",
        {"Intercept": 0, "A": 1.0, "B": 1.0, "A:B": 0.0},
        ["A", "B"],
        n_sim=500,
        seed=1,
    )
    assert joint.power > 0.9


@pytest.mark.slow
def test_simulate_power_with_custom_test():
    def run(rng):
        a, b = rng.normal(0, 1, 20), rng.normal(0.8, 1, 20)
        return stats.ttest_ind(a, b).pvalue

    res = doe.simulate_power(run, n_sim=3000, seed=4)
    assert abs(res.power - doe.power_ttest(0.8, 20)) < 0.04
    k0 = doe.simulate_power(lambda rng: 1.0, n_sim=100)
    assert k0.power == 0.0 and k0.ci[0] == 0.0
    assert k0.ci[1] == pytest.approx(1.96**2 / (100 + 1.96**2), rel=1e-2)
    with pytest.raises(ValueError):
        doe.simulate_power(lambda rng: float("nan"), n_sim=3)
    with pytest.raises(ValueError):
        doe.simulate_power(lambda rng: 0.5, n_sim=0)


@pytest.mark.slow
@pytest.mark.parametrize("family", ["poisson", "binomial"])
def test_simulated_glm_power(family):
    design = pd.DataFrame({"x": np.repeat([-1.0, 1.0], 40)})
    big = doe.power_design(
        design, "x", {"Intercept": 0.0, "x": 1.2}, "x", family=family, n_sim=120, seed=1
    )
    null = doe.power_design(
        design, "x", {"Intercept": 0.0, "x": 0.0}, "x", family=family, n_sim=200, seed=1
    )
    assert big.power > 0.9
    assert null.power < 0.15


def test_power_design_errors():
    design = _two_group(5)
    with pytest.raises(ValueError, match="missing coefficients"):
        doe.power_design(design, "x", {"Intercept": 0.0}, "x")
    with pytest.raises(ValueError, match="not in the model"):
        doe.power_design(design, "x", {"Intercept": 0.0, "x": 1.0}, "zzz")
    with pytest.raises(ValueError, match="family"):
        doe.power_design(design, "x", {"Intercept": 0.0, "x": 1.0}, "x", family="gamma")
    tiny = pd.DataFrame({"x": [-1.0, 1.0]})
    with pytest.raises(ValueError, match="degrees of freedom"):
        doe.power_design(tiny, "x", {"Intercept": 0.0, "x": 1.0}, "x")
