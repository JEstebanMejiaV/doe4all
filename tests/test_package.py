import inspect
import pathlib
import re

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

import doe4all as d

TESTS = pathlib.Path(__file__).parent


def _public():
    for name in d.__all__:
        if name == "__version__":
            continue
        yield name, getattr(d, name)


def test_all_exports_importable():
    for name in d.__all__:
        assert hasattr(d, name), name


def test_docstrings_for_public_functions():
    for name, obj in _public():
        assert inspect.getdoc(obj), f"{name} lacks a docstring"


def test_type_annotations_for_public_functions():
    for name, obj in _public():
        if not inspect.isfunction(obj):
            continue
        sig = inspect.signature(obj)
        assert (
            sig.return_annotation is not inspect.Signature.empty
        ), f"{name} lacks return type"
        for p in sig.parameters.values():
            if p.name in {"args", "arrays"} and p.kind is p.VAR_POSITIONAL:
                continue
            assert p.annotation is not inspect.Parameter.empty or p.name in {
                "self"
            }, f"{name}.{p.name} lacks annotation"


def test_every_public_name_is_tested():
    text = "\n".join(p.read_text(encoding="utf-8") for p in TESTS.glob("test_*.py"))
    for name, _ in _public():
        assert re.search(rf"\b{name}\b", text), f"no test references {name}"


def test_plot_functions_exported_from_plots_module():
    from doe4all import plots

    for fn in [
        "normal_plot",
        "half_normal_plot",
        "main_effects_plot",
        "interaction_plot",
        "residual_plots",
        "contour_plot",
        "balance_plot",
    ]:
        assert callable(getattr(plots, fn))


# Feature: doe-library, Property 11: Seed determinism
@given(st.integers(0, 10_000))
def test_seed_determinism(seed):
    treat = list("ABCD")
    base = d.full_factorial({"a": [-1, 1], "b": [-1, 1]})
    cand = d.full_factorial({"a": [-1, 0, 1], "b": [-1, 0, 1]})
    calls = [
        lambda: d.randomize(base, seed=seed, replicates=2),
        lambda: d.randomized_block(treat, 3, seed=seed),
        lambda: d.latin_square(treat, seed=seed),
        lambda: d.graeco_latin(treat, list("abcd"), seed=seed),
        lambda: d.bibd(list("ABCDEFG"), 3, seed=seed),
        lambda: d.split_plot({"w": [-1, 1]}, {"s": [-1, 1]}, seed=seed),
        lambda: d.latin_hypercube(8, 3, seed=seed),
        lambda: d.d_optimal(cand, "a + b", 5, seed=seed).design,
    ]
    for call in calls:
        pd.testing.assert_frame_equal(call(), call())
    y = np.random.default_rng(0).normal(size=20)
    assert d.bootstrap_ci(np.mean, y, n_boot=50, seed=seed) == d.bootstrap_ci(
        np.mean, y, n_boot=50, seed=seed
    )


@pytest.mark.parametrize(
    "call,exc",
    [
        (lambda: d.full_factorial({"a": [1, 2]}, replicates="x"), TypeError),
        (lambda: d.latin_hypercube(0, 2), ValueError),
        (lambda: d.randomized_block(["A", "B"], 0), ValueError),
        (lambda: d.sample_size_ttest(0.5, alpha="x"), TypeError),
        (lambda: d.randomize([1, 2, 3]), TypeError),
        (lambda: d.fit(pd.DataFrame({"y": [1.0]}), "y", ""), ValueError),
    ],
)
def test_invalid_arguments(call, exc):
    with pytest.raises(exc):
        call()


def test_result_types():
    cand = d.full_factorial({"a": [-1, 0, 1], "b": [-1, 0, 1]})
    assert isinstance(d.d_optimal(cand, "a + b", 4, seed=0), d.DOptimalResult)
    assert isinstance(d.evaluate_design(cand), d.DesignReport)
    df = d.central_composite(2, center=3)
    df["y"] = (
        1
        + df["x1"]
        - df["x1"] ** 2
        - df["x2"] ** 2
        + 0.1 * df["x1"] * df["x2"]
        + df["x2"]
    )
    assert isinstance(d.fit(df, "y", "x1 + x2"), d.FitResult)
    assert isinstance(d.rsm_fit(df, "y", ["x1", "x2"]), d.RSMResult)
    assert isinstance(d.lenth(pd.Series(np.arange(1.0, 8.0))), d.LenthResult)
    assert d.Target("max", 0, 1).weight == 1.0


def test_new_result_types():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=40)})
    df["y"] = rng.poisson(np.exp(0.3 * df["x"])).astype(float)
    assert isinstance(d.glm(df, "y", "x", family="poisson"), d.GLMResult)
    fac = d.full_factorial({"A": [-1, 1], "B": [-1, 1]}, replicates=3)
    fac["y"] = 1.0 + fac["A"] + rng.normal(size=len(fac))
    assert isinstance(d.select_model(fac, "y", ["A", "B"]), d.SelectionResult)
    cand = d.full_factorial({"a": [-1.0, 0.0, 1.0], "b": [-1.0, 0.0, 1.0]})
    assert isinstance(d.optimal_design(cand, "a + b", 4, seed=0), d.OptimalDesignResult)
    tg = d.taguchi_analysis(d.taguchi("L4"), rng.uniform(1, 2, size=(4, 3)))
    assert isinstance(tg, d.TaguchiResult)
    mix = d.simplex_lattice(3, 2)
    mix["y"] = np.arange(len(mix), dtype=float) ** 2
    assert isinstance(
        d.mixture_fit(mix, "y", ["x1", "x2", "x3"], "linear"), d.MixtureFit
    )
    grr = pd.DataFrame(
        [
            (p, o, 10 + p + 0.1 * o + rng.normal(scale=0.2))
            for p in range(5)
            for o in range(2)
            for _ in range(2)
        ],
        columns=["part", "op", "y"],
    )
    assert isinstance(d.gauge_rr(grr, "y", "part", "op"), d.GaugeRRResult)
    assert isinstance(
        d.capability(rng.normal(10, 1, 50), 5.0, 15.0), d.CapabilityResult
    )
    assert isinstance(d.simulate_power(lambda g: 0.01, n_sim=5), d.PowerResult)
