import itertools

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import doe4all as doe
from doe4all._formula import build_model_matrix

GRID3 = doe.full_factorial({"a": [-1.0, 0.0, 1.0], "b": [-1.0, 0.0, 1.0]})
GRID5 = doe.full_factorial({"a": np.linspace(-1, 1, 5), "b": np.linspace(-1, 1, 5)})
QUAD = "a + b + a:b + I(a**2) + I(b**2)"


def _X(df, formula):
    return build_model_matrix(df, formula)[0].to_numpy(float)


def _logdet(X):
    s, ld = np.linalg.slogdet(X.T @ X)
    return ld if s > 0 else -np.inf


# --------------------------------------------------------------- optimal designs


@settings(max_examples=15)
@given(st.integers(3, 6), st.integers(0, 1000))
def test_d_optimal_matches_brute_force(n, seed):
    Xc = _X(GRID3, "a + b")
    best = max(
        _logdet(Xc[list(c)])
        for c in itertools.combinations_with_replacement(range(len(Xc)), n)
    )
    res = doe.optimal_design(GRID3, "a + b", n, "D", seed=seed, n_starts=30)
    assert res.log_det == pytest.approx(best, abs=1e-8)
    assert res.criterion == "D" and len(res.design) == n


@settings(max_examples=12, deadline=None)
@given(st.sampled_from(["A", "I", "G"]), st.integers(8, 12), st.integers(0, 1000))
def test_criteria_beat_random_designs(criterion, n, seed):
    res = doe.optimal_design(GRID5, QUAD, n, criterion, seed=seed, n_starts=6)
    Xc = _X(GRID5, QUAD)
    rng = np.random.default_rng(seed)
    pick = {"A": ("a_value", min), "I": ("i_value", min), "G": ("g_efficiency", max)}[
        criterion
    ]
    for _ in range(15):
        idx = rng.choice(len(Xc), n, replace=False)
        sub = GRID5.iloc[idx].reset_index(drop=True)
        if _logdet(Xc[idx]) == -np.inf:
            continue
        other = doe.optimal_design.__globals__["_metrics"](Xc[idx], Xc)
        value = {"A": other[1], "I": other[2], "G": other[3]}[criterion]
        mine = getattr(res, pick[0])
        assert pick[1](mine, value) == pytest.approx(mine, rel=1e-9)
        del sub


def test_metrics_for_two_level_orthogonal_design():
    full = doe.full_factorial({"x1": [-1, 1], "x2": [-1, 1], "x3": [-1, 1]})
    crit = doe.design_criteria(full, "x1 + x2 + x3", seed=0)
    assert crit["d_efficiency"] == pytest.approx(1.0)
    assert crit["g_efficiency"] == pytest.approx(1.0)
    assert crit["a_value"] == pytest.approx(4 / 8)
    assert crit["n_runs"] == 8 and crit["n_params"] == 4


@given(st.integers(6, 14), st.integers(0, 1000))
def test_mean_spv_over_design_points_equals_p(n, seed):
    rng = np.random.default_rng(seed)
    design = pd.DataFrame(rng.uniform(-1, 1, size=(n, 2)), columns=["a", "b"])
    spv = doe.prediction_variance(design, "a + b", design)
    assert spv.mean() == pytest.approx(3.0)
    assert (spv > 0).all()


def test_fds_curve_properties():
    design = doe.central_composite(2, center=3)
    fds = doe.fds_curve(
        design, "x1 + x2 + x1:x2 + I(x1**2) + I(x2**2)", n_samples=500, seed=1
    )
    assert fds["fraction"].iloc[-1] == 1.0
    assert (np.diff(fds["spv"]) >= 0).all() and (np.diff(fds["fraction"]) > 0).all()
    region = pd.DataFrame(
        np.random.default_rng(0).uniform(-1, 1, size=(300, 2)), columns=["x1", "x2"]
    )
    formula = "x1 + x2"
    direct = np.sort(doe.prediction_variance(design, formula, region))
    fds2 = doe.fds_curve(design, formula, region=region)
    assert np.allclose(fds2["spv"], direct)
    q = fds2["spv"].iloc[149]
    assert (direct <= q).mean() == pytest.approx(fds2["fraction"].iloc[149])
    crit = doe.design_criteria(design, formula, region=region)
    assert crit["i_value"] == pytest.approx(direct.mean())
    assert crit["g_max"] == pytest.approx(direct.max())


@pytest.mark.parametrize("criterion", ["D", "A", "I", "G"])
def test_optimal_design_deterministic_and_valid(criterion):
    a = doe.optimal_design(GRID3, "a + b", 5, criterion, seed=4, n_starts=3)
    b = doe.optimal_design(GRID3, "a + b", 5, criterion, seed=4, n_starts=3)
    pd.testing.assert_frame_equal(a.design, b.design)
    keys = set(map(tuple, GRID3.to_numpy()))
    assert all(tuple(r) in keys for r in a.design.to_numpy())
    assert 0 < a.d_efficiency <= 1 + 1e-9 and 0 < a.g_efficiency <= 1 + 1e-9


def test_optimal_design_errors():
    with pytest.raises(ValueError, match="criterion"):
        doe.optimal_design(GRID3, "a + b", 5, "E")
    with pytest.raises(ValueError):
        doe.optimal_design(GRID3, "a + b + a:b", 2)
    big = pd.DataFrame(
        np.random.default_rng(0).uniform(size=(3200, 2)), columns=["a", "b"]
    )
    with pytest.raises(ValueError, match="G-optimality"):
        doe.optimal_design(big, "a + b", 6, "G", n_starts=1)
    with pytest.raises(ValueError, match="singular"):
        doe.prediction_variance(GRID3.iloc[:2], "a + b", GRID3)
    assert doe.d_optimal(GRID3, "a + b", 4, seed=0).d_efficiency > 0


def test_optimal_design_accepts_valid_small_scale_factors():
    scale = 1e-4
    grid = doe.full_factorial({"a": [-scale, scale], "b": [-scale, scale]})

    criteria = doe.design_criteria(grid, "a + b")
    assert np.isfinite(criteria["log_det"])

    result = doe.optimal_design(grid, "a + b", n_runs=4, seed=0, n_starts=1)
    assert np.isfinite(result.log_det)
    assert len(result.design) == 4


def test_optimal_design_does_not_return_near_singular_design():
    candidates = doe.full_factorial({"a": [-1.0, 0.0, 1.0], "b": [-1.0, 0.0, 1.0]})
    result = doe.optimal_design(candidates, "a + b + a:b", 6, criterion="I", seed=1)
    X = doe.optimal._design_matrices(result.design, "a + b + a:b", result.design)[0]
    assert np.linalg.matrix_rank(X) == 4
    assert np.isfinite(doe.fds_curve(result.design, "a + b + a:b", seed=1)["spv"]).all()


def test_vectorized_d_optimal_is_fast_enough():
    cand = doe.full_factorial(
        {n: np.linspace(-1, 1, 5) for n in "abcd"}
    )  # 625 candidates
    res = doe.d_optimal(cand, "a + b + c + d + a:b + a:c", 14, seed=0, n_starts=2)
    assert len(res.design) == 14 and res.d_efficiency > 0.5


# ------------------------------------------------------------------- augmenting

GEN = "a b c d=ab e=ac f=bc g=abc"


def test_foldover_dealiases_main_effects_from_two_factor_interactions():
    base = doe.fractional_factorial(GEN)
    both = doe.foldover(base)
    assert len(both) == 2 * len(base)
    assert list(both["block"]) == [1] * 8 + [2] * 8
    assert (both.drop(columns="block").iloc[8:].to_numpy() == -base.to_numpy()).all()
    cols = list(base.columns)

    def clash(frame):
        total = 0.0
        for m in cols:
            for p, q in itertools.combinations(cols, 2):
                total += abs(float(frame[m] @ (frame[p] * frame[q])))
        return total

    assert clash(base) > 0  # resolution III: main effects aliased with 2fi
    assert clash(both.drop(columns="block")) == 0  # resolution IV after fold-over


def test_single_factor_foldover_clears_that_factor():
    base = doe.fractional_factorial(GEN)
    res = doe.foldover(base, ["a"])
    cols = [c for c in base.columns if c != "a"]
    for p, q in itertools.combinations(cols, 2):
        assert float(res["a"] @ (res[p] * res[q])) == 0
    assert (res["b"].iloc[8:].to_numpy() == base["b"].to_numpy()).all()
    assert (res["a"].iloc[8:].to_numpy() == -base["a"].to_numpy()).all()


def test_foldover_errors():
    base = doe.fractional_factorial(GEN)
    with pytest.raises(ValueError):
        doe.foldover(base.replace(1, 2))
    with pytest.raises(KeyError):
        doe.foldover(base, ["zzz"])
    with pytest.raises(ValueError):
        doe.foldover(doe.foldover(base))
    with pytest.raises(ValueError):
        doe.foldover(base, [])


@given(st.integers(2, 4), st.integers(0, 5))
def test_axial_points_build_a_central_composite(k, c):
    base = doe.full_factorial({f"x{i + 1}": [-1, 1] for i in range(k)})
    ccd = doe.add_axial_points(base, center=c)
    pd.testing.assert_frame_equal(
        ccd, doe.central_composite(k, center=c), check_dtype=False
    )
    face = doe.add_axial_points(base, face=True)
    assert face.abs().max().max() == 1.0
    assert doe.add_axial_points(base, alpha=2.0).abs().max().max() == 2.0
    assert len(doe.add_center_points(base, 3)) == len(base) + 3
    assert (doe.add_center_points(base, 3).iloc[-3:] == 0).all().all()


def test_axial_points_on_a_fraction_use_fraction_size():
    frac = doe.fractional_factorial("a b c d=abc")
    ccd = doe.add_axial_points(frac)
    assert len(ccd) == 8 + 8
    assert ccd.abs().max().max() == pytest.approx(8**0.25)
    with pytest.raises(ValueError):
        doe.add_axial_points(frac, alpha=-1)
    with pytest.raises(ValueError):
        doe.add_axial_points(frac, alpha=np.inf)
    with pytest.raises(ValueError):
        doe.add_center_points(pd.DataFrame({"a": ["x"]}))


@settings(max_examples=15)
@given(st.integers(1, 5), st.sampled_from(["D", "A", "I"]), st.integers(0, 1000))
def test_augment_d_optimal_keeps_existing_and_improves_on_random(
    n_add, criterion, seed
):
    existing = doe.full_factorial({"a": [-1.0, 1.0], "b": [-1.0, 1.0]})
    n_add = max(n_add, 2)
    out = doe.augment_d_optimal(existing, GRID3, QUAD, n_add, criterion)
    assert len(out) == 4 + n_add
    pd.testing.assert_frame_equal(out.iloc[:4].reset_index(drop=True), existing)
    keys = set(map(tuple, GRID3.to_numpy()))
    assert all(tuple(r) in keys for r in out.iloc[4:].to_numpy())
    X = _X(out, QUAD)
    if criterion == "D" and X.shape[0] >= X.shape[1]:
        rng = np.random.default_rng(seed)
        mine = _logdet(X)
        for _ in range(20):
            extra = GRID3.iloc[rng.integers(0, 9, n_add)]
            other = _logdet(_X(pd.concat([existing, extra]), QUAD))
            assert mine >= other - 1e-6


def test_augment_makes_a_singular_design_estimable():
    existing = doe.full_factorial({"a": [-1.0, 1.0], "b": [-1.0, 1.0]})
    assert _logdet(_X(existing, QUAD)) == -np.inf
    out = doe.augment_d_optimal(existing, GRID3, QUAD, 4)
    assert np.isfinite(_logdet(_X(out, QUAD)))
    with pytest.raises(KeyError):
        doe.augment_d_optimal(existing, GRID3[["a"]], QUAD, 2)


# ----------------------------------------------------------------- Taguchi robust

pos = st.floats(0.1, 100)


@given(
    st.lists(st.lists(pos, min_size=3, max_size=3), min_size=1, max_size=6),
    st.floats(0.2, 5),
)
def test_signal_to_noise_formulas_and_scaling(rows, k):
    y = np.array(rows)
    assume((y.var(axis=1, ddof=1) > 1e-6 * y.mean(axis=1) ** 2).all())
    larger = doe.signal_to_noise(y, "larger")
    smaller = doe.signal_to_noise(y, "smaller")
    nominal = doe.signal_to_noise(y, "nominal")
    assert np.allclose(larger, -10 * np.log10((1 / y**2).mean(axis=1)))
    assert np.allclose(smaller, -10 * np.log10((y**2).mean(axis=1)))
    assert np.allclose(
        nominal, 10 * np.log10(y.mean(axis=1) ** 2 / y.var(axis=1, ddof=1))
    )
    assert np.allclose(doe.signal_to_noise(k * y, "larger"), larger + 20 * np.log10(k))
    assert np.allclose(
        doe.signal_to_noise(k * y, "smaller"), smaller - 20 * np.log10(k)
    )
    assert np.allclose(doe.signal_to_noise(k * y, "nominal"), nominal)
    assert np.allclose(doe.signal_to_noise(1 / y, "smaller"), larger)


def test_signal_to_noise_edge_cases():
    assert np.isinf(doe.signal_to_noise([[2.0, 2.0, 2.0]], "nominal")[0])
    assert doe.signal_to_noise([[10.0, 10.0]], "larger")[0] == pytest.approx(20.0)
    with pytest.raises(ValueError):
        doe.signal_to_noise([[1.0, -1.0]], "larger")
    with pytest.raises(ValueError):
        doe.signal_to_noise([[1.0]], "nominal")
    with pytest.raises(ValueError):
        doe.signal_to_noise([[1.0, 2.0]], "best")
    with pytest.raises(ValueError):
        doe.signal_to_noise([[1.0, np.nan]], "smaller")


def test_crossed_array():
    inner, outer = doe.taguchi("L4"), doe.full_factorial({"n1": [-1, 1], "n2": [-1, 1]})
    cross = doe.crossed_array(inner, outer)
    assert len(cross) == 16
    assert cross.groupby("inner_run").size().eq(4).all()
    assert set(cross.columns) == {
        "c1",
        "c2",
        "c3",
        "n1",
        "n2",
        "inner_run",
        "outer_run",
    }
    with pytest.raises(ValueError):
        doe.crossed_array(inner, inner)


def test_taguchi_analysis_on_saturated_l8():
    inner = doe.taguchi("L8")
    rng = np.random.default_rng(0)
    effect = {"c1": 6.0, "c3": 2.0}
    base = 50 + sum(v * np.where(inner[c] == 1, 1, -1) for c, v in effect.items())
    resp = np.asarray(base)[:, None] + rng.normal(scale=0.5, size=(8, 4))
    res = doe.taguchi_analysis(inner, resp, "larger")
    imp = res.importance
    assert imp.loc["c1", "rank"] == 1 and imp.loc["c3", "rank"] == 2
    assert imp["pct_contribution"].sum() == pytest.approx(100.0)
    assert res.best_levels["c1"] == 1 and res.best_levels["c3"] == 1
    grand = res.sn.mean()
    for f, g in res.level_means.groupby("factor"):
        assert g["mean_sn"].mean() == pytest.approx(grand)
    assert res.predicted_sn >= grand
    assert list(res.level_means.columns) == [
        "factor",
        "level",
        "mean_sn",
        "mean_response",
    ]
    assert res.kind == "larger" and len(res.sn) == 8 and len(res.mean) == 8


def test_taguchi_analysis_errors():
    inner = doe.taguchi("L4")
    with pytest.raises(ValueError):
        doe.taguchi_analysis(inner, np.ones((3, 2)), "smaller")
    with pytest.raises(ValueError, match="infinite"):
        doe.taguchi_analysis(inner, np.ones((4, 3)), "nominal")


def test_safe_inverse_flags_singular_matrices():
    from doe4all.optimal import _safe_inverse

    singular = np.zeros((3, 3))
    singular[0, 0] = 1.0
    stack = np.stack([2 * np.eye(3), singular, 4 * np.eye(3)])
    inv, ok = _safe_inverse(stack)
    assert ok.tolist() == [True, False, True]
    assert np.allclose(inv[0], np.eye(3) / 2) and np.allclose(inv[2], np.eye(3) / 4)


@pytest.mark.parametrize("criterion", ["A", "I", "G"])
def test_optimal_design_survives_batch_inversion_failures(monkeypatch, criterion):
    """Some LAPACK builds raise on near-singular matrices inside a batch (seen on macOS)."""
    real_inv = np.linalg.inv

    def flaky(a):
        if a.ndim == 3 and len(a) > 1:
            raise np.linalg.LinAlgError("Singular matrix")
        return real_inv(a)

    monkeypatch.setattr(np.linalg, "inv", flaky)
    res = doe.optimal_design(GRID3, "a + b", 5, criterion, seed=0, n_starts=2)
    assert len(res.design) == 5 and np.isfinite(res.a_value)
