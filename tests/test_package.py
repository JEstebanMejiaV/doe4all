import inspect
import pathlib
import re

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

import doe4all as doe

TESTS = pathlib.Path(__file__).parent


def _public():
    for name in doe.__all__:
        if name == "__version__":
            continue
        yield name, getattr(doe, name)


def test_all_exports_importable():
    for name in doe.__all__:
        assert hasattr(doe, name), name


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
    base = doe.full_factorial({"a": [-1, 1], "b": [-1, 1]})
    cand = doe.full_factorial({"a": [-1, 0, 1], "b": [-1, 0, 1]})
    calls = [
        lambda: doe.randomize(base, seed=seed, replicates=2),
        lambda: doe.randomized_block(treat, 3, seed=seed),
        lambda: doe.latin_square(treat, seed=seed),
        lambda: doe.graeco_latin(treat, list("abcd"), seed=seed),
        lambda: doe.bibd(list("ABCDEFG"), 3, seed=seed),
        lambda: doe.split_plot({"w": [-1, 1]}, {"s": [-1, 1]}, seed=seed),
        lambda: doe.latin_hypercube(8, 3, seed=seed),
        lambda: doe.d_optimal(cand, "a + b", 5, seed=seed).design,
    ]
    for call in calls:
        pd.testing.assert_frame_equal(call(), call())
    y = np.random.default_rng(0).normal(size=20)
    assert doe.bootstrap_ci(np.mean, y, n_boot=50, seed=seed) == doe.bootstrap_ci(
        np.mean, y, n_boot=50, seed=seed
    )


@pytest.mark.parametrize(
    "call,exc",
    [
        (lambda: doe.full_factorial({"a": [1, 2]}, replicates="x"), TypeError),
        (lambda: doe.latin_hypercube(0, 2), ValueError),
        (lambda: doe.randomized_block(["A", "B"], 0), ValueError),
        (lambda: doe.sample_size_ttest(0.5, alpha="x"), TypeError),
        (lambda: doe.randomize([1, 2, 3]), TypeError),
        (lambda: doe.fit(pd.DataFrame({"y": [1.0]}), "y", ""), ValueError),
    ],
    ids=[
        "factorial-replicates",
        "lhs-size",
        "block-size",
        "sample-alpha",
        "randomize-input",
        "fit-formula",
    ],
)
def test_invalid_arguments(call, exc):
    with pytest.raises(exc):
        call()


def test_result_types():
    cand = doe.full_factorial({"a": [-1, 0, 1], "b": [-1, 0, 1]})
    assert isinstance(doe.d_optimal(cand, "a + b", 4, seed=0), doe.DOptimalResult)
    assert isinstance(doe.evaluate_design(cand), doe.DesignReport)
    df = doe.central_composite(2, center=3)
    df["y"] = (
        1
        + df["x1"]
        - df["x1"] ** 2
        - df["x2"] ** 2
        + 0.1 * df["x1"] * df["x2"]
        + df["x2"]
    )
    assert isinstance(doe.fit(df, "y", "x1 + x2"), doe.FitResult)
    assert isinstance(doe.rsm_fit(df, "y", ["x1", "x2"]), doe.RSMResult)
    assert isinstance(doe.lenth(pd.Series(np.arange(1.0, 8.0))), doe.LenthResult)
    assert doe.Target("max", 0, 1).weight == 1.0


def test_new_result_types():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=40)})
    df["y"] = rng.poisson(np.exp(0.3 * df["x"])).astype(float)
    assert isinstance(doe.glm(df, "y", "x", family="poisson"), doe.GLMResult)
    fac = doe.full_factorial({"A": [-1, 1], "B": [-1, 1]}, replicates=3)
    fac["y"] = 1.0 + fac["A"] + rng.normal(size=len(fac))
    assert isinstance(doe.select_model(fac, "y", ["A", "B"]), doe.SelectionResult)
    cand = doe.full_factorial({"a": [-1.0, 0.0, 1.0], "b": [-1.0, 0.0, 1.0]})
    assert isinstance(
        doe.optimal_design(cand, "a + b", 4, seed=0), doe.OptimalDesignResult
    )
    tg = doe.taguchi_analysis(doe.taguchi("L4"), rng.uniform(1, 2, size=(4, 3)))
    assert isinstance(tg, doe.TaguchiResult)
    mix = doe.simplex_lattice(3, 2)
    mix["y"] = np.arange(len(mix), dtype=float) ** 2
    assert isinstance(
        doe.mixture_fit(mix, "y", ["x1", "x2", "x3"], "linear"), doe.MixtureFit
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
    assert isinstance(doe.gauge_rr(grr, "y", "part", "op"), doe.GaugeRRResult)
    assert isinstance(
        doe.capability(rng.normal(10, 1, 50), 5.0, 15.0), doe.CapabilityResult
    )
    assert isinstance(doe.simulate_power(lambda g: 0.01, n_sim=5), doe.PowerResult)
