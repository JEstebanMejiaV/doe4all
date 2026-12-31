import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

import doe4all as doe
from doe4all._format import format_table, key_values, section


def _results():
    rng = np.random.default_rng(0)
    out = {}
    ccd = doe.central_composite(2, center=4)
    ccd["y"] = (
        5 + ccd["x1"] - 2 * ccd["x2"] - ccd["x1"] ** 2 - ccd["x2"] ** 2
        + rng.normal(scale=0.1, size=len(ccd))
    )  # fmt: skip
    out["fit"] = doe.fit(ccd, "y", "x1 + x2")
    out["rsm"] = doe.rsm_fit(ccd, "y", ["x1", "x2"])
    out["lenth"] = doe.lenth(pd.Series(np.r_[8.0, rng.normal(scale=0.3, size=10)]))
    pois = pd.DataFrame({"x": rng.normal(size=60)})
    pois["y"] = rng.poisson(np.exp(0.4 * pois["x"])).astype(float)
    out["glm"] = doe.glm(pois, "y", "x", family="poisson")
    grp = pd.DataFrame({"g": np.repeat(range(6), 5), "x": rng.normal(size=30)})
    grp["y"] = grp["x"] + np.repeat(rng.normal(size=6), 5) + rng.normal(size=30)
    out["mixed"] = doe.mixed_model(grp, "y", "x", ["g"])
    mix = doe.simplex_lattice(3, 2)
    mix["y"] = np.arange(len(mix), dtype=float) ** 1.5
    out["mixture"] = doe.mixture_fit(mix, "y", ["x1", "x2", "x3"], "linear")
    fac = doe.full_factorial({"A": [-1, 1], "B": [-1, 1], "C": [-1, 1]}, replicates=2)
    fac["y"] = 3 + 2 * fac["A"] + rng.normal(scale=0.3, size=len(fac))
    out["selection"] = doe.select_model(fac, "y", ["A", "B", "C"])
    cand = doe.full_factorial({"a": [-1.0, 0.0, 1.0], "b": [-1.0, 0.0, 1.0]})
    out["optimal"] = doe.optimal_design(cand, "a + b", 5, seed=0)
    out["doptimal"] = doe.d_optimal(cand, "a + b", 5, seed=0)
    out["report"] = doe.evaluate_design(fac[["A", "B", "C"]])
    out["taguchi"] = doe.taguchi_analysis(
        doe.taguchi("L4"), rng.uniform(5, 6, size=(4, 3))
    )
    grr = pd.DataFrame(
        [
            (p, o, 10 + p + 0.2 * o + rng.normal(scale=0.2))
            for p in range(6)
            for o in range(3)
            for _ in range(2)
        ],
        columns=["part", "op", "y"],
    )
    out["grr"] = doe.gauge_rr(grr, "y", "part", "op")
    out["capability"] = doe.capability(rng.normal(10, 0.5, 80), 8.0, 12.0)
    out["power"] = doe.simulate_power(lambda g: g.uniform(), n_sim=50, seed=1)
    out["transform"] = doe.box_cox(np.exp(rng.normal(size=50)))
    return out


RESULTS = _results()

EXPECT = {
    "fit": ["Linear model: y ~ x1 + x2", "R-squared", "Intercept", "std_error"],
    "rsm": ["Response surface analysis", "Stationary point", "eigenvalue", "I(x1**2)"],
    "lenth": ["Lenth", "Pseudo standard error", "Active effects", "0"],
    "glm": ["poisson / log", "Deviance", "AIC", "Intercept"],
    "mixed": ["Fixed effects", "Variance components", "REML", "Residual"],
    "mixture": ["Scheffe", "R-squared", "x1", "ANOVA"],
    "selection": ["Model selection", "Path", "start"],
    "optimal": ["D-optimal design", "G-efficiency", "a"],
    "doptimal": ["D-optimal design", "D-efficiency", "log det"],
    "report": ["Design report", "Runs", "D-efficiency"],
    "taguchi": ["Taguchi analysis", "Factor importance", "Best levels", "c1"],
    "grr": ["Gauge R&R", "Repeatability", "Part-to-Part", "ndc"],
    "capability": ["Process capability", "Cpk", "Expected PPM"],
    "power": ["Simulated power", "Wilson", "Simulations"],
    "transform": ["Power transformation", "Lambda"],
}


@pytest.mark.parametrize("name", sorted(RESULTS))
def test_summary_contents(name):
    res = RESULTS[name]
    text = res.summary()
    assert isinstance(text, str) and text.strip()
    for needle in EXPECT[name]:
        assert needle in text, (name, needle)
    assert str(res) == text
    assert doe.summary(res) == text
    assert res.summary() == text  # deterministic


def test_summary_digits_changes_precision():
    fit = RESULTS["fit"]
    short, long = fit.summary(digits=2), fit.summary(digits=8)
    assert len(long) > len(short)
    value = fit.coefficients.loc["Intercept", "estimate"]
    assert f"{value:.8g}" in long


def test_fit_summary_reports_the_actual_numbers():
    fit = RESULTS["fit"]
    text = fit.summary()
    assert f"{fit.r_squared:.4g}" in text
    for name in fit.coefficients.index:
        assert name in text
    glm = RESULTS["glm"]
    assert f"{glm.deviance:.4g}" in glm.summary()
    assert RESULTS["power"].summary().count("50") >= 1


@given(
    st.lists(st.floats(-1e6, 1e6), min_size=1, max_size=6),
    st.lists(st.integers(-100, 100), min_size=1, max_size=6),
)
def test_format_table_is_aligned(floats, ints):
    n = min(len(floats), len(ints))
    df = pd.DataFrame(
        {"estimate": floats[:n], "count": ints[:n]}, index=[f"row{i}" for i in range(n)]
    )
    lines = format_table(df).split("\n")
    assert len(lines) == n + 1
    assert len({len(line) for line in lines}) == 1  # every line has the same width
    assert lines[0].split()[0] == "estimate"


def test_format_table_cells_and_helpers():
    df = pd.DataFrame(
        {
            "estimate": [1.23456789, np.nan, np.inf],
            "p_value": [0.5, 1e-9, np.nan],
            "ok": [True, False, True],
        },
        index=["a", "b", "c"],
    )
    text = format_table(df, digits=3)
    assert "1.23" in text and "<0.0001" in text and "0.5000" in text and "inf" in text
    assert "True" in text and "False" in text
    assert "a  " in text.split("\n")[1]
    no_index = format_table(df, index=False).split("\n")
    assert not no_index[1].startswith("a")
    assert key_values([("alpha", 0.05), ("name", "x"), ("missing", np.nan)]) == (
        "alpha    0.05\nname     x\nmissing  n/a"
    )
    assert section("Title", "body", "").split("\n") == ["Title", "=====", "", "body"]


def test_generic_summary_function():
    s = pd.Series({"a": 1.0, "b": 2.5}, name="v")
    text = doe.summary(s)
    assert "v" in text and "2.5" in text
    assert doe.summary(5) == "5"
    tab = doe.anova(
        pd.DataFrame({"g": list("aabbcc"), "y": [1.0, 2, 3, 5, 4, 7]}), "y", ["g"]
    )
    out = doe.summary(tab)
    assert "Residual" in out and "Total" in out and "F" in out
